#!/usr/bin/env python3
"""
bootstrap_sz50.py — Bootstrap sz50 into Governor coverage

Fills all missing Governor data for sz50 pool:
  Phase 1: Fill missing regime data (2020-01-02 ~ 2023-05-31)
  Phase 2: Compute and store daily IC for all sz50 active factors
  Phase 3: Compute and store momentum entries for all sz50 factors
  Phase 4: Generate ensemble signal for sz50

Usage: cd /Users/fengzhi/Downloads/git2/qsearch && python3 strategies/bootstrap_sz50.py

Safe to re-run: uses INSERT OR IGNORE throughout.
"""

import logging
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Ensure we're in the project root
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())

from qsearch.governor.governor_db import GovernorDB
from qsearch.governor.data_provider import GovernorDataProvider
from qsearch.governor.config import GovernorConfig
from qsearch.governor.regime_atlas import RegimeComputer, RegimeClusterer
from qsearch.lib.expression import compute_factor_values

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("bootstrap_sz50")

POOL = "sz50"
REGIME_START = "2020-01-02"
REGIME_END = "2026-05-26"


def phase1_regime(db, config, dp):
    """Fill missing regime data for sz50 (2020-01-02 ~ 2023-05-31)."""
    logger.info("=" * 60)
    logger.info("PHASE 1: Regime Data")
    logger.info("=" * 60)

    regime_comp = RegimeComputer(dp, config)

    existing = db.get_regimes(POOL, start=REGIME_START, end=REGIME_END)
    logger.info(f"Existing regime entries: {len(existing)}")
    existing_dates = {r["trade_date"] for r in existing} if existing else set()

    t0 = time.time()
    vectors, dates = regime_comp.compute_regime_vectors(POOL, REGIME_START, REGIME_END)
    logger.info(f"Computed {len(dates)} regime vectors in {time.time()-t0:.1f}s")

    if len(vectors) == 0:
        logger.warning("No regime data computed for sz50")
        return vectors, dates, existing_dates

    new_count = 0
    rows_to_insert = []
    for i, (date, vec) in enumerate(zip(dates, vectors)):
        if date not in existing_dates:
            rows_to_insert.append({
                "trade_date": date,
                "pool": POOL,
                "trend": float(vec[0]),
                "volatility": float(vec[1]),
                "liquidity": float(vec[2]),
                "style": float(vec[3]),
                "size": float(vec[4]),
                "dispersion": float(vec[5]),
                "regime_cluster": None,
            })
            new_count += 1

    if rows_to_insert:
        db.insert_regime_batch(rows_to_insert)
    logger.info(f"Inserted {new_count} new regime entries (total: {len(dates)})")

    clusterer = RegimeClusterer(n_clusters=config.k_regimes)
    labels = clusterer.fit(vectors)
    db.update_regime_clusters(POOL, labels)
    n_clusters = len(set(labels))
    logger.info(f"Regime clustering: {n_clusters} clusters from {len(labels)} samples")

    return vectors, dates, existing_dates


def phase2_daily_ic(db, dp, config, dates):
    """Compute daily IC for all sz50 active factors."""
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2: Daily IC Computation")
    logger.info("=" * 60)

    factors = db.get_active_factors(pool=POOL)
    if not factors:
        logger.warning("No active factors found for sz50!")
        return []

    logger.info(f"Computing daily IC for {len(factors)} factors on {POOL}")

    t0 = time.time()
    df = dp.load_price_data(POOL, dates[0] if dates else "2020-01-01", dates[-1] if dates else "2026-05-26")
    if df is None or len(df) < 100:
        logger.error(f"Insufficient price data for {POOL}: {len(df) if df is not None else 'None'}")
        return []
    logger.info(f"Price data: {len(df)} rows, {df['stock_code'].nunique()} stocks in {time.time()-t0:.1f}s")

    df = df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    # Check existing IC entries
    existing_ics = set()
    import sqlite3
    try:
        conn = sqlite3.connect(db.db_path)
        for row in conn.execute(
            "SELECT factor_expression, trade_date FROM daily_ic_entries WHERE pool=?", (POOL,)
        ):
            existing_ics.add((row[0], row[1]))
        conn.close()
    except Exception:
        pass

    results = []
    for f in factors:
        expr = f["expression"]
        logger.info(f"  [{len(results)+1}/{len(factors)}] {expr[:60]}")
        t_factor = time.time()

        try:
            factor_values = compute_factor_values(expr, df)
            if factor_values is None:
                logger.warning("    factor_values=None - skipping")
                continue

            df_tmp = df[["trade_date"]].copy()
            df_tmp["factor_val"] = factor_values
            df_tmp["returns"] = df["returns"] if "returns" in df.columns else df.groupby("stock_code")["close"].pct_change()
            df_tmp = df_tmp.dropna(subset=["factor_val", "returns"])

            ic_series = {}
            n_stocks_per_date = {}
            for date_val, group in df_tmp.groupby("trade_date"):
                if len(group) < 10:
                    continue
                ic_val, _ = spearmanr(group["factor_val"], group["returns"])
                if not np.isnan(ic_val):
                    date_str = str(date_val.date()) if hasattr(date_val, 'date') else str(date_val)
                    ic_series[date_str] = float(ic_val)
                    n_stocks_per_date[date_str] = len(group)

            batch_rows = []
            for date_str, ic_val in ic_series.items():
                if (expr, date_str) not in existing_ics:
                    batch_rows.append({
                        "factor_expression": expr,
                        "pool": POOL,
                        "trade_date": date_str,
                        "ic_value": ic_val,
                        "n_stocks": n_stocks_per_date.get(date_str),
                    })

            if batch_rows:
                db.insert_daily_ic_batch(batch_rows)

            elapsed = time.time() - t_factor
            logger.info(f"    {len(ic_series)} IC days, {len(batch_rows)} new ({elapsed:.1f}s)")
            results.append({
                "factor_expression": expr,
                "ic_series": ic_series,
                "n_days": len(ic_series),
                "n_new": len(batch_rows),
            })

        except Exception as e:
            logger.error(f"    Error: {e}", exc_info=True)
            continue

    total_new_ic = sum(r["n_new"] for r in results)
    logger.info(f"Phase 2 done: {len(results)} factors, {total_new_ic} new IC entries")
    return results


def phase3_momentum(db, ic_results):
    """Compute momentum entries from daily IC data."""
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 3: Momentum Entries")
    logger.info("=" * 60)

    total_new_mom = 0
    total_factors = 0

    for r in ic_results:
        expr = r["factor_expression"]
        ic_series = r["ic_series"]
        if not ic_series:
            continue

        sorted_dates = sorted(ic_series.keys())
        sorted_ics = np.array([ic_series[d] for d in sorted_dates])

        if len(sorted_ics) < 60:
            logger.warning(f"  {expr[:50]}: {len(sorted_ics)} IC days (need 60) - skip")
            continue

        logger.info(f"  [{total_factors+1}] {expr[:60]}")
        t_mom = time.time()

        batch_rows = []
        for i in range(59, len(sorted_ics)):
            date_str = sorted_dates[i]
            window = sorted_ics[:i+1]

            ic_20d = float(window[-20:].mean())
            ic_20d_prev = float(window[-40:-20].mean()) if len(window) >= 40 else ic_20d
            ic_velocity = (ic_20d - ic_20d_prev) / max(20, 1)

            ic_velocity_prev = 0.0
            if len(window) >= 60:
                ic_20d_lag20 = float(window[-40:-20].mean())
                ic_20d_lag40 = float(window[-60:-40].mean())
                ic_velocity_prev = (ic_20d_lag20 - ic_20d_lag40) / max(20, 1)
            ic_acceleration = (ic_velocity - ic_velocity_prev) / max(20, 1)

            ic_sharpe_60d = float(window[-60:].mean() / (window[-60:].std() + 1e-8))
            ic_win_trend = float((window[-20:] > 0).mean())

            regime_alignment = 0.5

            # CUSUM
            if len(window) >= 60:
                recent = window[-60:]
                target_mean = float(np.mean(recent))
                target_std = float(np.std(recent) + 1e-8)
                cusum_pos, cusum_neg = 0.0, 0.0
                max_stat = 0.0
                k = 0.5
                for x in recent:
                    cusum_pos = max(0, cusum_pos + (x - target_mean) / target_std - k)
                    cusum_neg = min(0, cusum_neg + (x - target_mean) / target_std + k)
                    max_stat = max(max_stat, abs(cusum_pos), abs(cusum_neg))
                cusum_stat = float(max_stat)
            else:
                cusum_stat = 0.0

            # Decay slope
            decay_slope = 0.0
            if len(window) >= 120:
                x = np.arange(min(120, len(window)))
                y = window[-len(x):]
                if len(y) > 1:
                    decay_slope = float(np.polyfit(x, y, 1)[0])

            # Half-life
            half_life_recent = 0.0
            if len(window) >= 30:
                recent_hl = window[-60:]
                if np.std(recent_hl) > 1e-10:
                    try:
                        r1 = float(np.corrcoef(recent_hl[:-1], recent_hl[1:])[0, 1])
                        if not np.isnan(r1) and 0 < r1 < 1:
                            half_life_recent = float(np.clip(-np.log(2) / np.log(r1), 1, 365))
                    except Exception:
                        pass

            break_penalty = max(0, 1.0 - cusum_stat / 5.0) if cusum_stat > 2.0 else 1.0
            conviction_score = float(np.clip(
                0.3 * np.tanh(ic_velocity * 500)
                + 0.25 * regime_alignment
                + 0.25 * np.clip(ic_sharpe_60d / 2.0, 0, 1)
                + 0.2 * break_penalty,
                0, 1
            ))

            if cusum_stat > 4.0:
                status = "BREAK"
            elif ic_velocity > 0.001:
                status = "UP"
            elif ic_velocity < -0.001:
                status = "DOWN"
            else:
                status = "FLAT"

            batch_rows.append({
                "factor_expression": expr,
                "pool": POOL,
                "trade_date": date_str,
                "ic_20d": ic_20d,
                "ic_velocity": ic_velocity,
                "ic_acceleration": ic_acceleration,
                "ic_sharpe_60d": ic_sharpe_60d,
                "ic_win_trend": ic_win_trend,
                "regime_alignment": regime_alignment,
                "cusum_stat": cusum_stat,
                "decay_slope": decay_slope,
                "half_life_recent": half_life_recent,
                "conviction_score": conviction_score,
            })

        if batch_rows:
            with db._get_conn() as conn:
                conn.executemany("""
                    INSERT OR IGNORE INTO momentum_entries
                    (factor_expression, pool, trade_date, ic_20d, ic_velocity, ic_acceleration,
                     ic_sharpe_60d, ic_win_trend, regime_alignment, cusum_stat, decay_slope,
                     half_life_recent, conviction_score)
                    VALUES (:factor_expression, :pool, :trade_date, :ic_20d, :ic_velocity, :ic_acceleration,
                            :ic_sharpe_60d, :ic_win_trend, :regime_alignment, :cusum_stat, :decay_slope,
                            :half_life_recent, :conviction_score)
                """, batch_rows)
                conn.commit()

        elapsed = time.time() - t_mom
        logger.info(f"    {len(batch_rows)} momentum entries ({elapsed:.1f}s)")
        total_new_mom += len(batch_rows)
        total_factors += 1

    logger.info(f"Phase 3 done: {total_factors} factors, {total_new_mom} momentum entries")
    return total_new_mom


def phase4_ensemble(db, dp, config):
    """Generate ensemble signal for sz50."""
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 4: Ensemble Signal")
    logger.info("=" * 60)

    from qsearch.governor.adaptive_ensemble import AdaptiveEnsemble
    from qsearch.governor.regime_atlas import AtlasBuilder

    builder = AtlasBuilder(db, dp, None, config)
    ensemble = AdaptiveEnsemble(db, builder, dp, None, config, version=2)

    signal = ensemble.generate_today_signal(POOL, n_stocks=10)

    print(f"\n{'=' * 60}")
    print(f"ENSEMBLE SIGNAL - {POOL}")
    print(f"{'=' * 60}")
    print(f"  Date:        {signal.trade_date}")
    print(f"  Status:      {signal.status}")
    print(f"  Conviction:  {signal.conviction:.4f}")
    print(f"  Factors:     {len(signal.factors_used)}")
    for f in signal.factors_used:
        print(f"    - {f[:80]}")
    print(f"  Stocks:      {len(signal.stocks)}")
    for s in signal.stocks[:5]:
        print(f"    {s['stock_code']}  score={s['score']:.4f}  close={s.get('close', 0):.2f}")
    if len(signal.stocks) > 5:
        print(f"    ... and {len(signal.stocks) - 5} more")
    if signal.message:
        print(f"  Message:     {signal.message}")
    print()

    return signal


def summary_report(db, t_start):
    """Report final state of sz50 data."""
    import sqlite3
    conn = sqlite3.connect(db.db_path)

    print(f"\n{'=' * 60}")
    print(f"BOOTSTRAP SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Elapsed: {time.time() - t_start:.0f}s")

    for table in ["regime_entries", "daily_ic_entries", "momentum_entries",
                   "lifecycle_entries", "ensemble_entries"]:
        try:
            cnt = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE pool='{POOL}'").fetchone()[0]
            if cnt > 0:
                mn, mx = conn.execute(
                    f"SELECT MIN(trade_date), MAX(trade_date) FROM {table} WHERE pool='{POOL}'"
                ).fetchone()
                date_range = f"  {mn} ~ {mx}" if mn else ""
            else:
                date_range = "  (empty)"
            print(f"  {table:25s}: {cnt:>8d}  {date_range}")
        except Exception as e:
            print(f"  {table:25s}: ERROR - {e}")

    n_active = conn.execute(
        "SELECT COUNT(*) FROM active_factors WHERE pool='sz50' AND status='active'"
    ).fetchone()[0]
    print(f"  active_factors (sz50):    {n_active}")

    # Cross-pool comparison
    print("\n  Cross-pool momentum coverage:")
    for pool in ["hs300", "csi500", "csi1000", "csi2000", "sz50"]:
        cnt = conn.execute(
            "SELECT COUNT(DISTINCT trade_date) FROM momentum_entries WHERE pool=?", (pool,)
        ).fetchone()[0]
        if cnt > 0:
            mn, mx = conn.execute(
                "SELECT MIN(trade_date), MAX(trade_date) FROM momentum_entries WHERE pool=?", (pool,)
            ).fetchone()
            print(f"    {pool:10s}: {cnt:>6d} trading days  {mn} ~ {mx}")
        else:
            print(f"    {pool:10s}: NO DATA")

    conn.close()


def main():
    t_start = time.time()
    logger.info("Starting sz50 bootstrap")
    logger.info(f"DB: {os.path.getsize('governor.db')/1024/1024:.0f} MB")

    db = GovernorDB("governor.db")
    db.init_schema()
    dp = GovernorDataProvider(data_dir="data")
    config = GovernorConfig()

    vectors, dates, _ = phase1_regime(db, config, dp)
    ic_results = phase2_daily_ic(db, dp, config, dates)
    phase3_momentum(db, ic_results)
    phase4_ensemble(db, dp, config)
    summary_report(db, t_start)

    db.close()
    logger.info(f"Bootstrap complete in {time.time()-t_start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
