#!/usr/bin/env python3
"""Sync FACTOR_INVENTORY factors from root governor.db to strategies/governor.db.

Reads factor_definitions + factor_tier from root governor.db (the inventory DB),
maps to correct families from FACTOR_INVENTORY.md, and inserts into
strategies/governor.db active_factors table for all 4 pools.

Usage:
    python scripts/sync_inventory_to_strategy_db.py
"""

import json
import logging
import re
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("sync_inventory")

ALL_POOLS = ["hs300", "csi500", "csi1000", "csi2000"]

# Family mapping from FACTOR_INVENTORY.md (expression -> (style, family))
# This is the authoritative mapping
FACTOR_FAMILY_MAP = {
    # L1
    "rank(rsi(close, 14) - 50)": ("tech", "cross_sectional"),
    "rank(volume / ts_mean(volume, 20))": ("tech", "smoothing"),
    "rank(ts_mean(returns, 20))": ("momentum", "smoothing"),
    "rank(close / boll_mid(close, 20) - 1)": ("tech", "cross_sectional"),
    "rank(sigmoid(ts_zscore(close, 20)))": ("lowvol", "cross_sectional"),
    "rank(tanh(ts_zscore(close, 60)))": ("lowvol", "cross_sectional"),
    "rank(sqrt(volume / ts_mean(volume, 20)))": ("tech", "smoothing"),
    "rank(sign_power(ts_delta(close, 20), 0.3))": ("momentum", "momentum"),
    "rank(ts_rank(close, 5))": ("momentum", "cross_sectional"),
    "rank(ts_rank(close, 20))": ("momentum", "cross_sectional"),
    "rank(ts_rank(close, 60))": ("momentum", "cross_sectional"),
    "rank(ts_cov(returns, volume, 20))": ("tech", "momentum"),
    "rank(ts_decay_linear(returns, 10))": ("momentum", "smoothing"),
    "rank(margin_buy_amount / amount)": ("quality", "cross_sectional"),
    "rank(ts_mean(returns, 20) / ts_std(returns, 20))": ("lowvol", "volatility"),
    # L3 - from FACTOR_INVENTORY.md table
    "rank(ts_delta(macd(close, 20), 5))": ("tech", "momentum"),
    "rank(ema(close, 5) - ema(close, 20))": ("tech", "smoothing"),
    "rank(ema(close, 20) / ema(close, 60) - 1)": ("tech", "smoothing"),
    "rank(volume / ts_mean(volume, 5))": ("tech", "smoothing"),
    "rank(-1 * ts_std(close, 20))": ("lowvol", "volatility"),
    "rank(-1 * atr(close, 14))": ("lowvol", "cross_sectional"),
    "rank(ema(close, 12) / ema(close, 26) - 1)": ("tech", "smoothing"),
    "rank(sigmoid(ts_zscore(returns, 20)))": ("tech", "cross_sectional"),
    "rank(sqrt(amount / ts_mean(amount, 20)))": ("tech", "smoothing"),
    "rank(sign_power(returns, 0.5))": ("lowvol", "cross_sectional"),
    "rank(sigmoid(ts_zscore(north_net_inflow, 20)))": ("tech", "cross_sectional"),
    "rank(group_zscore(close, industry))": ("tech", "cross_sectional"),
    "rank(group_zscore(returns, industry))": ("tech", "cross_sectional"),
    "rank(group_zscore(volume / ts_mean(volume, 5), industry))": ("tech", "smoothing"),
    "rank(industry_zscore(close))": ("tech", "cross_sectional"),
    "rank(industry_zscore(returns))": ("tech", "cross_sectional"),
    "rank(industry_zscore(ts_delta(close, 20)))": ("momentum", "momentum"),
    "rank(industry_zscore(roe))": ("quality", "cross_sectional"),
    "rank(industry_zscore(-1 * pe))": ("value", "cross_sectional"),
    "rank(zscore(returns))": ("tech", "cross_sectional"),
    "rank(zscore(ts_corr(close, volume, 20)))": ("tech", "momentum"),
    "rank(ts_rank(returns, 20))": ("tech", "cross_sectional"),
    "rank(ts_cov(close, volume, 5))": ("tech", "momentum"),
    "rank(ts_cov(close, volume, 20))": ("tech", "momentum"),
    "rank(ts_decay_linear(ts_delta(close, 1), 10))": ("momentum", "momentum"),
    "rank(ts_autocorr(close, 10))": ("tech", "cross_sectional"),
    "rank(roe_waa)": ("quality", "cross_sectional"),
    "rank(-1 * ts_std(roe_waa, 4))": ("quality", "volatility"),
    "rank(indneutralize(roe_waa, industry))": ("quality", "value"),
    "rank(-1 * pb_lf)": ("value", "cross_sectional"),
    # Additional L3 factors from root DB (not in FACTOR_INVENTORY.md table but in factor_tier)
    # These get mapped by style->family heuristic
}

# For L3 factors not in the explicit map, derive family from style
STYLE_TO_FAMILY = {
    "tech": "cross_sectional",
    "momentum": "momentum",
    "lowvol": "cross_sectional",
    "quality": "cross_sectional",
    "value": "cross_sectional",
    "growth": "cross_sectional",
    "size": "cross_sectional",
}


def normalize_expr(expr: str) -> str:
    """Normalize expression for comparison."""
    s = expr.strip()
    # Remove whitespace inside function calls
    s = re.sub(r'\(\s+', '(', s)
    s = re.sub(r'\s+\)', ')', s)
    s = re.sub(r'\s*,\s*', ',', s)
    s = re.sub(r'\s*([-+*/])\s*', r'\1', s)
    return s


def extract_operators(expr: str) -> list[str]:
    ops = re.findall(r"[a-z_]+(?=\()", expr)
    return list(set(ops))


def extract_fields(expr: str) -> list[str]:
    known = ["open", "high", "low", "close", "volume", "amount", "vwap", "returns",
             "pct_change", "adv20", "adv60", "adv120", "turnover_rate", "turnover_rate_f",
             "volume_ratio", "pb", "pe", "pe_ttm", "ps", "ps_ttm", "total_mv", "circ_mv",
             "free_share", "margin_buy_amount", "margin_balance", "north_net_inflow",
             "north_avg_inflow_5d", "roe_waa", "eps", "bps", "industry", "day", "weekday",
             "month", "limit_status", "up_limit", "down_limit", "pb_lf", "roe",
             "grossprofit_margin", "netprofit_margin", "ocf_to_profit", "debt_to_assets",
             "current_ratio", "revenue_yoy", "netprofit_yoy", "dt_eps", "eps_ttm",
             "eps_growth", "big_order_net_pct", "mid_order_net_pct", "market_cap",
             "ocf_turn_positive", "dt_netprofit_yoy", "north_net_inflow"]
    return [f for f in known if f in expr]


def get_family(expr: str, style: str, root_family: str) -> tuple[str, str]:
    """Get (style, family) for an expression. Prefers explicit map, falls back to heuristic."""
    if expr in FACTOR_FAMILY_MAP:
        return FACTOR_FAMILY_MAP[expr]
    # Use style-based heuristic
    family = STYLE_TO_FAMILY.get(style, root_family or "cross_sectional")
    return (style, family)


def main():
    root_db_path = str(REPO_ROOT / "governor.db")
    strategy_db_path = str(REPO_ROOT / "strategies" / "governor.db")

    # Connect to root DB (inventory)
    root_conn = sqlite3.connect(root_db_path)
    root_conn.row_factory = sqlite3.Row

    # Connect to strategy DB
    strat_conn = sqlite3.connect(strategy_db_path)
    strat_conn.row_factory = sqlite3.Row

    # Ensure schema exists in strategy DB
    strat_conn.executescript("""
        CREATE TABLE IF NOT EXISTS active_factors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            expression TEXT NOT NULL,
            normalized_expr TEXT NOT NULL,
            family TEXT NOT NULL DEFAULT 'unknown',
            operators TEXT NOT NULL DEFAULT '[]',
            fields TEXT NOT NULL DEFAULT '[]',
            pool TEXT NOT NULL DEFAULT 'hs300',
            horizon INTEGER NOT NULL DEFAULT 20,
            source_file TEXT,
            source_theme TEXT,
            added_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            reviewed_by TEXT,
            reviewed_at TEXT,
            human_notes TEXT,
            offline_rank_ic REAL,
            offline_ic_ir REAL,
            offline_sharpe REAL,
            offline_turnover REAL,
            correlation_warning TEXT,
            family_full_warning INTEGER DEFAULT 0,
            last_score REAL,
            last_scored_at TEXT,
            UNIQUE(expression, pool)
        );
        CREATE INDEX IF NOT EXISTS idx_active_status ON active_factors(status);
        CREATE INDEX IF NOT EXISTS idx_active_family ON active_factors(family);
        CREATE INDEX IF NOT EXISTS idx_active_pool ON active_factors(pool);
    """)
    strat_conn.commit()

    # Get all L1 and L3 factors from root DB
    factors = root_conn.execute("""
        SELECT fd.id, fd.name, fd.expression, fd.style, fd.family, fd.source_group
        FROM factor_definitions fd
        JOIN factor_tier ft ON ft.factor_id = fd.id
        WHERE ft.tier IN ('L1', 'L3')
        ORDER BY ft.tier, fd.name
    """).fetchall()

    logger.info(f"Found {len(factors)} factors to sync (L1 + L3)")

    stats = {"added": 0, "updated_family": 0, "skipped": 0, "errors": 0}
    now = __import__('datetime').datetime.now().isoformat()

    for f in factors:
        expr = f["expression"]
        name = f["name"]
        style = f["style"]
        root_family = f["family"]
        source_group = f["source_group"]

        tier = root_conn.execute(
            "SELECT tier FROM factor_tier WHERE factor_id = ?", (f["id"],)
        ).fetchone()["tier"]

        source_theme = f"FACTOR_INVENTORY_{tier}"
        norm = normalize_expr(expr)
        inv_style, inv_family = get_family(expr, style, root_family)

        for pool in ALL_POOLS:
            try:
                # Check if already exists
                existing = strat_conn.execute(
                    "SELECT id, family FROM active_factors WHERE normalized_expr = ? AND pool = ?",
                    (norm, pool)
                ).fetchone()

                if existing:
                    # Update family if needed
                    if existing["family"] != inv_family:
                        strat_conn.execute(
                            "UPDATE active_factors SET family = ? WHERE id = ?",
                            (inv_family, existing["id"])
                        )
                        stats["updated_family"] += 1
                    continue

                # Insert new factor
                strat_conn.execute("""
                    INSERT INTO active_factors
                        (expression, normalized_expr, family, operators, fields,
                         pool, horizon, source_file, source_theme, added_at,
                         status, offline_rank_ic, offline_ic_ir, offline_sharpe, offline_turnover)
                    VALUES (?, ?, ?, ?, ?, ?, 20, ?, ?, ?, 'active', 0, 0, 0, 0)
                """, (
                    expr, norm, inv_family,
                    json.dumps(extract_operators(expr)),
                    json.dumps(extract_fields(expr)),
                    pool,
                    "FACTOR_INVENTORY.md",
                    source_theme,
                    now,
                ))
                stats["added"] += 1

            except Exception as e:
                logger.error(f"  ERROR: {name} pool={pool}: {e}")
                stats["errors"] += 1

        if stats["added"] % 20 == 0 and stats["added"] > 0:
            strat_conn.commit()

    strat_conn.commit()

    logger.info(f"\n=== Sync Complete ===")
    logger.info(f"  Added:     {stats['added']}")
    logger.info(f"  Families:  {stats['updated_family']}")
    logger.info(f"  Skipped:   {stats['skipped']}")
    logger.info(f"  Errors:    {stats['errors']}")

    # Final stats
    total = strat_conn.execute(
        "SELECT COUNT(*) as c FROM active_factors WHERE source_theme LIKE 'FACTOR_INVENTORY%'"
    ).fetchone()["c"]
    by_tier = strat_conn.execute(
        "SELECT source_theme, COUNT(*) as c FROM active_factors WHERE source_theme LIKE 'FACTOR_INVENTORY%' GROUP BY source_theme"
    ).fetchall()
    by_pool = strat_conn.execute(
        "SELECT pool, COUNT(*) as c FROM active_factors WHERE source_theme LIKE 'FACTOR_INVENTORY%' GROUP BY pool"
    ).fetchall()

    logger.info(f"\n  Total FACTOR_INVENTORY factors in strategy DB: {total}")
    for r in by_tier:
        logger.info(f"    {r['source_theme']}: {r['c']}")
    logger.info(f"  By pool:")
    for r in by_pool:
        logger.info(f"    {r['pool']}: {r['c']}")

    root_conn.close()
    strat_conn.close()


if __name__ == "__main__":
    main()
