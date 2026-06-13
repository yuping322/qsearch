#!/usr/bin/env python3
"""Batch compute daily Spearman IC for ALL factor expressions in factor_definitions.

Usage:
    python scripts/compute_factor_ic.py              # all pools, fast mode
    python scripts/compute_factor_ic.py --pool hs300 # single pool
    python scripts/compute_factor_ic.py --max-factors 50  # quick test

Stores results in momentum_entries (one row per factor/pool/date).
Clears existing entries for the computed pools first.
"""
import argparse
import logging
import sys
import os
import time
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("compute_ic")

import pandas as pd
import numpy as np
from scipy.stats import spearmanr

from qsearch.governor.governor_db import GovernorDB
from qsearch.governor.data_provider import GovernorDataProvider
from qsearch.lib.expression import compute_factor_values
from qsearch.lib.expression import compute_factor_values

# ── Degenerate factor detection ──

_DEGENERATE_CACHE: dict[str, bool] = {}


def is_degenerate_factor(expr: str, df) -> bool:
    """检测因子是否为退化因子（常量值或零方差）。
    
    退化因子会导致 spearmanr 返回 NaN 或虚假的高相关 ~0.9，
    需要提前跳过。
    """
    import pandas as pd
    if expr in _DEGENERATE_CACHE:
        return _DEGENERATE_CACHE[expr]

    try:
        factor_vals = compute_factor_values(expr, df)
        if factor_vals is None:
            _DEGENERATE_CACHE[expr] = True
            return True
    except Exception:
        _DEGENERATE_CACHE[expr] = True
        return True

    if not isinstance(factor_vals, pd.Series):
        _DEGENERATE_CACHE[expr] = True
        return True
    n_unique = factor_vals.nunique()
    if n_unique <= 1:
        _DEGENERATE_CACHE[expr] = True
        return True
    if n_unique <= 5 and factor_vals.var() < 1e-12:
        _DEGENERATE_CACHE[expr] = True
        return True
    _DEGENERATE_CACHE[expr] = False
    return False


def is_degenerate_ic(ic_series) -> bool:
    """检测 IC 序列是否为退化情况。"""
    if len(ic_series) < 30:
        return True
    mean_ic = ic_series.mean()
    return abs(mean_ic) > 0.8 and ic_series.std() < 0.05




def compute_ic_series(expr: str, df: pd.DataFrame) -> pd.Series | None:
    """Compute daily Spearman IC for one factor expression.
    
    Returns Series[trade_date -> IC] or None on failure.
    """
    try:
        factor_vals = compute_factor_values(expr, df)
        if factor_vals is None:
            return None
    except Exception:
        return None

    # Degenerate check
    n_unique = factor_vals.nunique()
    if n_unique <= 1 or (n_unique <= 5 and factor_vals.var() < 1e-12):
        return None

    tmp = df[["trade_date"]].copy()
    tmp["factor_val"] = factor_vals
    tmp["returns"] = (
        df["returns"] if "returns" in df.columns
        else df.groupby("stock_code")["close"].pct_change()
    )
    tmp = tmp.dropna(subset=["factor_val", "returns"])

    def _spearman_ic(g):
        if len(g) < 10:
            return None
        try:
            ic, _ = spearmanr(g["factor_val"], g["returns"])
            return ic if not np.isnan(ic) else None
        except Exception:
            return None

    ic_series = tmp.groupby("trade_date", sort=True).apply(_spearman_ic, include_groups=False)
    ic_series = ic_series.dropna()
    return ic_series if len(ic_series) >= 30 else None


def main():
    global _DEGENERATE_CACHE
    _DEGENERATE_CACHE = {}
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="governor.db")
    parser.add_argument("--pool", default=None, help="Single pool to compute")
    parser.add_argument("--max-factors", type=int, default=0, help="Limit for testing")
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    args = parser.parse_args()

    pools = [args.pool] if args.pool else ["hs300", "csi500", "csi1000"]
    db = GovernorDB(args.db_path)

    # Load all factor expressions
    with db._get_conn() as conn:
        factors = conn.execute(
            "SELECT id, name, expression FROM factor_definitions ORDER BY id"
        ).fetchall()
    
    logger.info("Loaded %d factor definitions", len(factors))
    if args.max_factors:
        factors = factors[:args.max_factors]
        logger.info("LIMITED to %d factors (max_factors)", len(factors))
        pools = pools[:1]

    total_stored = 0
    total_failed = 0

    for pool in pools:
        logger.info("=" * 60)
        logger.info("Computing IC for pool=%s (%d factors)...", pool, len(factors))
        

        # Clear existing momentum_entries for this pool
        with db._get_conn() as conn:
            deleted = conn.execute("DELETE FROM momentum_entries WHERE pool = ?", (pool,)).rowcount
            conn.commit()
        logger.info("Cleared %d existing entries for pool=%s", deleted, pool)
        # Load price data once per pool
        dp = GovernorDataProvider(data_dir="data")
        df = dp.load_price_data(pool, args.start_date, args.end_date)
        if df is None or len(df) < 100:
            logger.error("Insufficient data for pool %s, skipping", pool)
            continue
        
        df = df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
        original_len = len(df)
        
        pool_success = 0
        pool_failed = 0
        pool_entries = []

        for f in factors:
            fid, name, expr = f["id"], f["name"], f["expression"]
            t0 = time.time()
            
            # 预检：跳过退化因子
            if is_degenerate_factor(expr, df):
                pool_failed += 1
                if pool_failed <= 5 or pool_failed % 100 == 0:
                    logger.debug("  SKIP[%%d/%%d] %%s: degenerate (constant values)", 
                                 pool_failed, len(factors), name)
                continue

            ic_series = compute_ic_series(expr, df)
            dt = time.time() - t0

            if ic_series is None or is_degenerate_ic(ic_series):
                pool_failed += 1
                if fid:
                    with db._get_conn() as conn:
                        conn.execute("UPDATE factor_definitions SET status='degraded' WHERE id=?", (fid,))
                        conn.commit()
                if pool_failed <= 5 or pool_failed % 100 == 0:
                    logger.debug("  FAIL[%d/%d] %s: %.1fs", 
                                 pool_failed, len(factors), name, dt)
                continue

            pool_success += 1
            mean_ic = ic_series.mean()
            ic_ir = mean_ic / max(ic_series.std(), 1e-8)

            # Store as momentum entries
            for date_str, ic_val in ic_series.items():
                pool_entries.append({
                    "factor_expression": expr,
                    "pool": pool,
                    "trade_date": str(date_str.date()) if hasattr(date_str, 'date') else str(date_str),
                    "ic_20d": float(ic_val),
                    "ic_velocity": 0.0,
                    "ic_acceleration": 0.0,
                    "ic_sharpe_60d": 0.0,
                    "ic_win_trend": 0.0,
                    "regime_alignment": 0.0,
                    "cusum_stat": 0.0,
                    "decay_slope": 0.0,
                    "half_life_recent": 0.0,
                    "conviction_score": 0.0,
                })

            if pool_success <= 10 or pool_success % 50 == 0:
                logger.info("  OK[%d/%d] %s: %d days, mean IC=%+.4f, IR=%.2f (%.1fs)",
                           pool_success, len(factors), name,
                           len(ic_series), mean_ic, ic_ir, dt)

        # Bulk insert
        if pool_entries:
            logger.info("Bulk inserting %d momentum entries for pool=%s...", len(pool_entries), pool)
            chunk_size = 5000
            for i in range(0, len(pool_entries), chunk_size):
                chunk = pool_entries[i:i + chunk_size]
                with db._get_conn() as conn:
                    conn.executemany("""
                        INSERT OR IGNORE INTO momentum_entries
                        (factor_expression, pool, trade_date,
                         ic_20d, ic_velocity, ic_acceleration, ic_sharpe_60d,
                         ic_win_trend, regime_alignment, cusum_stat,
                         decay_slope, half_life_recent, conviction_score)
                        VALUES
                        (:factor_expression, :pool, :trade_date,
                         :ic_20d, :ic_velocity, :ic_acceleration, :ic_sharpe_60d,
                         :ic_win_trend, :regime_alignment, :cusum_stat,
                         :decay_slope, :half_life_recent, :conviction_score)
                    """, chunk)
                    conn.commit()
            total_stored += len(pool_entries)

        total_failed += pool_failed
        logger.info("Pool %s: %d OK, %d FAILED, %d entries stored",
                    pool, pool_success, pool_failed, len(pool_entries))

    # Summary
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  IC COMPUTATION SUMMARY")
    print(f"  {datetime.now().isoformat()}")
    print(f"{sep}")
    print(f"  Total factors processed: {len(factors)}")
    print(f"  Total entries stored:    {total_stored}")
    print(f"  Total failed:            {total_failed}")
    print(f"{sep}")

    db.close()


if __name__ == "__main__":
    main()
