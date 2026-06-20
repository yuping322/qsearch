#!/usr/bin/env python3
"""从 root governor.db (factor_definitions + factor_tier) 灌真实因子到 strategies/governor.db active_factors。

用法:
    python scripts/seed_active_factors.py
"""

import json
import logging
import os
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DB = REPO_ROOT / "governor.db"
TARGET_DB = REPO_ROOT / "strategies" / "governor.db"

ALL_POOLS = ["hs300", "csi500", "csi1000", "csi2000"]
ALL_HORIZONS = [5, 20]

# Factors whose names encode pool/horizon (zoo_*, mcts_* patterns)
POOL_HORIZON_RE = re.compile(r"_(hs300|csi500|csi1000|csi2000)h(\d+)$")


def extract_pool_horizon(name: str):
    """从因子名提取 pool 和 horizon，如 zoo_xxx_csi2000h20 -> (csi2000, 20)"""
    m = POOL_HORIZON_RE.search(name)
    if m:
        return m.group(1), int(m.group(2))
    return None, None


def extract_operators(expr: str) -> list[str]:
    ops = set()
    for m in re.finditer(r"(\w[\w.]*)\s*\(", expr):
        ops.add(m.group(1).lower())
    return sorted(ops)


def extract_fields(expr: str) -> list[str]:
    known_fields = {
        "open", "high", "low", "close", "volume", "amount", "vwap", "returns", "cap",
        "roe", "roe_waa", "np_margin", "gp_margin", "net_profit", "eps_ttm",
        "dt_eps", "eps", "bps", "nav", "revenue", "pe", "pb", "ps", "pe_static",
        "ps_static", "pe_ttm", "pb_lf", "roic",
        "yoy_ni", "netprofit_yoy", "equity_yoy", "assets_yoy",
        "dt_netprofit_yoy", "yoy_equity", "yoy_asset", "yoy_pni",
        "current_ratio", "debt_ratio", "debt_to_assets",
        "equity_multiplier", "assets_to_eqt",
        "asset_turnover", "assets_turn", "inv_turnover", "inv_turn",
        "roa", "ocfps", "ocf_to_profit", "cfo_to_np",
        "netprofit_margin", "grossprofit_margin",
        "revenue_yoy", "pct_change", "adv20", "adv60", "adv120",
        "turnover_rate", "turnover_rate_f", "volume_ratio",
        "pb", "pe", "pe_ttm", "ps", "ps_ttm", "total_mv", "circ_mv", "free_share",
        "margin_buy_amount", "margin_balance", "north_net_inflow", "north_avg_inflow_5d",
        # Cross-asset / derivatives fields
        "if_basis", "if_basis_csi500", "ih_basis", "if_basis_csi1000",
        "qvix_300", "qvix_500", "qvix_50",
        "pcr_50etf", "pcr_300etf", "pcr_500etf",
        "rv_300_20d", "iv_300", "hv_iv_spread",
        "turnover_rate",
        "roe_waa", "eps", "bps", "industry", "day", "weekday", "month",
        "limit_status", "up_limit", "down_limit", "pb_lf", "roe",
        "rzye", "net_mf_vol", "sell_lg_vol", "buy_lg_vol", "buy_elg_vol", "sell_elg_vol",
        "buy_md_vol", "sell_md_vol", "trade_count", "trade_circ_mv",
        "lhb_inst_net", "lhb_inst_sell", "lhb_amount", "lhb_stat_appear_times",
        "lhb_stat_inst_net", "gdhs_change_pct", "gdhs_count_current",
        "restricted_circ_pct", "restricted_value", "repurchase_amount", "repurchase_shares",
        "cxg_six_month", "cxg_year_flag", "zt_bombed_flag", "ths_cxfl_flag", "ths_ljqd_flag",
        "event_count", "esg_hz_score", "holder_number_1q", "holder_number_3q",
        "forecast_report_count", "pcf_ttm", "ipo_first_day_return", "ipo_opening_premium",
        "restricted_close_before", "restricted_pre_20d_chg", "goodwill_net_profit_yoy",
        "yjbb_roe", "yjbb_revenue_yoy", "yjyg_change_pct", "dzjy_flag",
        "rzmre", "rzmre_s", "margin_buy_amount", "margin_sell_amount",
        "north_net_inflow", "north_avg_inflow_5d",
        # Cross-asset / derivatives fields
        "if_basis", "if_basis_csi500", "ih_basis", "if_basis_csi1000",
        "qvix_300", "qvix_500", "qvix_50",
        "pcr_50etf", "pcr_300etf", "pcr_500etf",
        "rv_300_20d", "iv_300", "hv_iv_spread",
        "turnover_rate",
        "market_cap", "circulating_market_cap",
        "netprofit_margin", "grossprofit_margin",
        "dt_eps", "netprofit_yoy", "revenue_yoy",
    }
    expr_lower = expr.lower()
    fields = set()
    for word in re.findall(r"\b[a-z_][a-z0-9_]*\b", expr_lower):
        if word in known_fields:
            fields.add(word)
    return sorted(fields)


def normalize_expr(expr: str) -> str:
    return re.sub(r"\s+", "", expr).lower()


def main():
    logger.info(f"Source DB: {SOURCE_DB}")
    logger.info(f"Target DB: {TARGET_DB}")

    # Connect to source
    src = sqlite3.connect(str(SOURCE_DB))
    src.row_factory = sqlite3.Row

    # Connect to target
    tgt = sqlite3.connect(str(TARGET_DB))
    tgt.row_factory = sqlite3.Row

    # Ensure schema exists
    sys.path.insert(0, str(REPO_ROOT))
    from qsearch.governor.governor_db import GovernorDB
    db = GovernorDB(str(TARGET_DB))
    db.init_schema()
    db.init_online_schema()

    # Load all factors from source with tier data
    rows = src.execute("""
        SELECT fd.id, fd.name, fd.expression, fd.style, fd.family,
               fd.source_file, fd.source_group,
               ft.tier, ft.best_sharpe, ft.best_ic, ft.ic_half_life,
               ft.n_pools_evaluated, ft.cross_pool_sharpe_mean,
               ft.cross_pool_sharpe_std, ft.avg_turnover
        FROM factor_definitions fd
        LEFT JOIN factor_tier ft ON ft.factor_id = fd.id
        ORDER BY
            CASE ft.tier
                WHEN 'L1' THEN 1 WHEN 'L2' THEN 2
                WHEN 'L3' THEN 3 WHEN 'L4' THEN 4 ELSE 5
            END,
            ft.best_sharpe DESC
    """).fetchall()

    logger.info(f"Loaded {len(rows)} factors from source DB")

    # Build insert plan
    inserts = 0
    skipped = 0
    errors = 0
    by_tier = {}

    with tgt:
        for r in rows:
            factor = dict(r)
            name = factor["name"]
            expr = factor["expression"]
            style = factor["style"] or "tech"
            family = factor["family"] or "unknown"
            tier = factor["tier"] or "L4"
            sharpe = factor["best_sharpe"] or 0.0
            ic = factor["best_ic"] or 0.0
            ic_half_life = factor["ic_half_life"] or 0.0
            n_pools = factor["n_pools_evaluated"] or 0
            turnover = factor["avg_turnover"] or 1.0

            if not expr:
                skipped += 1
                continue

            # Determine pools and horizons for this factor
            pool_from_name, horizon_from_name = extract_pool_horizon(name)

            if pool_from_name and horizon_from_name:
                # Factor has explicit pool/horizon in name
                pool_horizon_pairs = [(pool_from_name, horizon_from_name)]
            else:
                # Generic factor: expand to all pools and horizons
                pool_horizon_pairs = [(p, h) for p in ALL_POOLS for h in ALL_HORIZONS]

            for pool, horizon in pool_horizon_pairs:
                norm = normalize_expr(expr)
                now = datetime.now().isoformat()

                # Map tier to status
                if tier == "DEPRECATED":
                    status = "rejected"
                elif tier == "L4":
                    status = "inactive"
                else:
                    status = "active"

                source_theme = f"FACTOR_INVENTORY_{tier}"

                try:
                    tgt.execute("""
                        INSERT OR IGNORE INTO active_factors
                        (expression, normalized_expr, family, operators, fields,
                         pool, horizon, source_file, source_theme, source_group,
                         added_at, status, tier,
                         offline_rank_ic, offline_ic_ir, offline_sharpe, offline_turnover)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        expr, norm, family,
                        json.dumps(extract_operators(expr)),
                        json.dumps(extract_fields(expr)),
                        pool, horizon,
                        factor.get("source_file", "FACTOR_INVENTORY.md"),
                        source_theme,
                        factor.get("source_group", ""),
                        now, status, tier,
                        ic, 0.0, sharpe, turnover,
                    ))
                    if tgt.total_changes > 0:
                        inserts += 1
                        by_tier[tier] = by_tier.get(tier, 0) + 1
                    else:
                        skipped += 1
                except Exception as e:
                    logger.warning(f"  Error inserting {name} ({pool}h{horizon}): {e}")
                    errors += 1

    # Report
    logger.info(f"\n{'='*60}")
    logger.info(f"  Migration Complete")
    logger.info(f"{'='*60}")
    logger.info(f"  Inserted: {inserts}")
    logger.info(f"  Skipped:  {skipped}")
    logger.info(f"  Errors:   {errors}")
    logger.info(f"\n  By tier:")
    for t in ["L1", "L2", "L3", "L4", "DEPRECATED"]:
        if t in by_tier:
            logger.info(f"    {t:<12s}: {by_tier[t]:>5}")

    # Verify
    cnt = tgt.execute("SELECT COUNT(*) as c FROM active_factors").fetchone()["c"]
    logger.info(f"\n  Total active_factors: {cnt}")

    by_tier_db = tgt.execute(
        "SELECT tier, COUNT(*) as c FROM active_factors GROUP BY tier ORDER BY tier"
    ).fetchall()
    logger.info(f"\n  By tier in target:")
    for r in by_tier_db:
        logger.info(f"    {r['tier']:<12s}: {r['c']:>5}")

    by_pool = tgt.execute(
        "SELECT pool, COUNT(*) as c FROM active_factors GROUP BY pool ORDER BY pool"
    ).fetchall()
    logger.info(f"\n  By pool:")
    for r in by_pool:
        logger.info(f"    {r['pool']:<12s}: {r['c']:>5}")

    by_theme = tgt.execute(
        "SELECT source_theme, COUNT(*) as c FROM active_factors GROUP BY source_theme ORDER BY source_theme"
    ).fetchall()
    logger.info(f"\n  By source_theme:")
    for r in by_theme:
        logger.info(f"    {r['source_theme']:<25s}: {r['c']:>5}")

    # Check sharpe distribution
    with_sharpe = tgt.execute(
        "SELECT COUNT(*) as c FROM active_factors WHERE offline_sharpe > 0"
    ).fetchone()["c"]
    logger.info(f"\n  Factors with sharpe > 0: {with_sharpe}")

    src.close()
    tgt.close()
    db.close()


if __name__ == "__main__":
    main()
