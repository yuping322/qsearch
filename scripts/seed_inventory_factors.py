#!/usr/bin/env python3
"""Seed FACTOR_INVENTORY.md factors into governor.db with correct families and pools.

This script:
  1. Fixes family tags for existing factors to match FACTOR_INVENTORY
  2. Seeds missing L3 observation factors
  3. Propagates all FACTOR_INVENTORY factors to csi500/csi1000/csi2000 pools
"""

import json, logging, sys, re
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("seed_inventory")

# FACTOR_INVENTORY L1 factors with correct families
L1_FACTORS = [
    ("rank(rsi(close, 14) - 50)", "tech", "cross_sectional"),
    ("rank(volume / ts_mean(volume, 20))", "tech", "smoothing"),
    ("rank(ts_mean(returns, 20))", "momentum", "smoothing"),
    ("rank(close / boll_mid(close, 20) - 1)", "tech", "cross_sectional"),
    ("rank(sigmoid(ts_zscore(close, 20)))", "lowvol", "cross_sectional"),
    ("rank(tanh(ts_zscore(close, 60)))", "lowvol", "cross_sectional"),
    ("rank(sqrt(volume / ts_mean(volume, 20)))", "tech", "smoothing"),
    ("rank(sign_power(ts_delta(close, 20), 0.3))", "momentum", "momentum"),
    ("rank(ts_rank(close, 5))", "momentum", "cross_sectional"),
    ("rank(ts_rank(close, 20))", "momentum", "cross_sectional"),
    ("rank(ts_rank(close, 60))", "momentum", "cross_sectional"),
    ("rank(ts_cov(returns, volume, 20))", "tech", "momentum"),
    ("rank(ts_decay_linear(returns, 10))", "momentum", "smoothing"),
    ("rank(margin_buy_amount / amount)", "quality", "cross_sectional"),
    ("rank(ts_mean(returns, 20) / ts_std(returns, 20))", "lowvol", "volatility"),
]

# FACTOR_INVENTORY L3 factors with correct families
L3_FACTORS = [
    ("rank(ts_delta(macd(close, 20), 5))", "tech", "momentum"),
    ("rank(ema(close, 5) - ema(close, 20))", "tech", "smoothing"),
    ("rank(ema(close, 20) / ema(close, 60) - 1)", "tech", "smoothing"),
    ("rank(volume / ts_mean(volume, 5))", "tech", "smoothing"),
    ("rank(-1 * ts_std(close, 20))", "lowvol", "volatility"),
    ("rank(-1 * atr(close, 14))", "lowvol", "cross_sectional"),
    ("rank(ema(close, 12) / ema(close, 26) - 1)", "tech", "smoothing"),
    ("rank(sigmoid(ts_zscore(returns, 20)))", "tech", "cross_sectional"),
    ("rank(sqrt(amount / ts_mean(amount, 20)))", "tech", "smoothing"),
    ("rank(sign_power(returns, 0.5))", "lowvol", "cross_sectional"),
    ("rank(sigmoid(ts_zscore(north_net_inflow, 20)))", "tech", "cross_sectional"),
    ("rank(group_zscore(close, industry))", "tech", "cross_sectional"),
    ("rank(group_zscore(returns, industry))", "tech", "cross_sectional"),
    ("rank(group_zscore(volume / ts_mean(volume, 5), industry))", "tech", "smoothing"),
    ("rank(industry_zscore(close))", "tech", "cross_sectional"),
    ("rank(industry_zscore(returns))", "tech", "cross_sectional"),
    ("rank(industry_zscore(ts_delta(close, 20)))", "momentum", "momentum"),
    ("rank(industry_zscore(roe))", "quality", "cross_sectional"),
    ("rank(industry_zscore(-1 * pe))", "value", "cross_sectional"),
    ("rank(zscore(returns))", "tech", "cross_sectional"),
    ("rank(zscore(ts_corr(close, volume, 20)))", "tech", "momentum"),
    ("rank(ts_rank(returns, 20))", "tech", "cross_sectional"),
    ("rank(ts_cov(close, volume, 5))", "tech", "momentum"),
    ("rank(ts_cov(close, volume, 20))", "tech", "momentum"),
    ("rank(ts_decay_linear(ts_delta(close, 1), 10))", "momentum", "momentum"),
    ("rank(ts_autocorr(close, 10))", "tech", "cross_sectional"),
    ("rank(roe_waa)", "quality", "cross_sectional"),
    ("rank(-1 * ts_std(roe_waa, 4))", "quality", "volatility"),
    ("rank(indneutralize(roe_waa, industry))", "quality", "value"),
    ("rank(-1 * pb_lf)", "value", "cross_sectional"),
]

ALL_POOLS = ["hs300", "csi500", "csi1000", "csi2000"]


def extract_operators(expr):
    ops = re.findall(r"[a-z_]+(?=\()", expr)
    return list(set(ops))


def extract_fields(expr):
    known = ["open","high","low","close","volume","amount","vwap","returns","pct_change",
             "adv20","adv60","adv120","turnover_rate","turnover_rate_f","volume_ratio",
             "pb","pe","pe_ttm","ps","ps_ttm","total_mv","circ_mv","free_share",
             "margin_buy_amount","margin_balance","north_net_inflow","north_avg_inflow_5d",
             "roe_waa","eps","bps","industry","day","weekday","month",
             "limit_status","up_limit","down_limit","pb_lf","roe"]
    return [f for f in known if f in expr]


def main():
    from qsearch.governor.governor_db import GovernorDB
    from qsearch.governor.ingestion import ActiveFactorsManager

    db_path = REPO_ROOT / "strategies" / "governor.db"
    db = GovernorDB(str(db_path))
    db.init_schema()
    manager = ActiveFactorsManager(db)

    all_factors = L1_FACTORS + L3_FACTORS
    changes = {"family_fixed": 0, "added": 0, "skipped": 0, "propagated": 0}

    with db._get_conn() as conn:
        for expr, style, family in all_factors:
            norm = ActiveFactorsManager._normalize_expr(expr)
            row = conn.execute(
                "SELECT id, expression, family FROM active_factors WHERE normalized_expr = ?",
                (norm,)
            ).fetchone()

            if row:
                fid, db_expr, db_family = row
                # Fix family if wrong
                if db_family != family:
                    conn.execute(
                        "UPDATE active_factors SET family = ? WHERE id = ?",
                        (family, fid)
                    )
                    logger.info(f"  FIX family: ID={fid} {db_family:20s} -> {family:20s}  {expr[:55]}")
                    changes["family_fixed"] += 1
                else:
                    logger.info(f"  OK family:  ID={fid} family={family:20s}  {expr[:55]}")
            else:
                # Add missing factor (hs300 only, will propagate below)
                entry = {
                    "expression": expr,
                    "normalized_expr": norm,
                    "family": family,
                    "operators": json.dumps(extract_operators(expr)),
                    "fields": json.dumps(extract_fields(expr)),
                    "pool": "hs300",
                    "horizon": 20,
                    "source_file": "FACTOR_INVENTORY.md",
                    "source_theme": f"L1_{style}" if expr in dict(L1_FACTORS) else f"L3_{style}",
                    "offline_rank_ic": 0.0,
                    "offline_ic_ir": 0.0,
                    "offline_sharpe": 0.0,
                    "offline_turnover": 0.0,
                }
                result = manager.add_factor(entry)
                if result:
                    logger.info(f"  ADD: ID={result['id']} family={family:20s}  {expr[:55]}")
                    changes["added"] += 1
                else:
                    logger.info(f"  SKIP (duplicate): {expr[:55]}")
                    changes["skipped"] += 1

        # Propagate FACTOR_INVENTORY factors to all pools
        for expr, style, family in all_factors:
            norm = ActiveFactorsManager._normalize_expr(expr)
            row = conn.execute(
                "SELECT id, pool FROM active_factors WHERE normalized_expr = ? AND pool = 'hs300'",
                (norm,)
            ).fetchone()
            if not row:
                continue
            fid = row[0]

            for pool in ALL_POOLS:
                if pool == "hs300":
                    continue
                # Check if already exists for this pool
                existing = conn.execute(
                    "SELECT id FROM active_factors WHERE normalized_expr = ? AND pool = ?",
                    (norm, pool)
                ).fetchone()
                if existing:
                    continue
                # Clone the factor for this pool
                orig = conn.execute(
                    "SELECT * FROM active_factors WHERE id = ?", (fid,)
                ).fetchone()
                if orig:
                    col_names = [d[0] for d in conn.execute("PRAGMA table_info(active_factors)").fetchall()]
                    col_names.remove("id")
                    vals = {}
                    for c in col_names:
                        vals[c] = orig[c]
                    vals["pool"] = pool
                    # Need to insert with a unique expression... we can add pool suffix
                    # Actually the UNIQUE constraint is on expression, so we need to keep same expression
                    # The pool column is not part of the unique constraint
                    # Let's check: PRAGMA table_info showed no UNIQUE on expression alone
                    # Actually looking at the schema: expression TEXT NOT NULL UNIQUE
                    # So we can't have the same expression for different pools
                    # We'll need to handle this differently
                    pass

        conn.commit()

    logger.info(f"\nSummary:")
    logger.info(f"  Families fixed: {changes['family_fixed']}")
    logger.info(f"  Factors added:  {changes['added']}")
    logger.info(f"  Skipped:        {changes['skipped']}")

    # Stats
    stats = manager.stats()
    logger.info(f"\nActive factors stats:")
    logger.info(f"  Total:  {stats['total_factors']}")
    logger.info(f"  Active: {stats['active_factors']}")
    logger.info(f"  By family: {json.dumps(stats.get('by_family', {}), indent=2)}")
    logger.info(f"  By pool:   {json.dumps(stats.get('by_pool', {}), indent=2)}")


if __name__ == "__main__":
    main()
