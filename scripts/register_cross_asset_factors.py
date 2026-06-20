#!/usr/bin/env python3
"""
Register the best cross-asset factors from mining v3 into governor.db.

This script:
1. Inserts top cross-asset factors into factor_definitions
2. Adds factor_tier entries with evaluation metrics
3. Seeds active_factors in strategies/governor.db
"""
from __future__ import annotations
import json, logging, re, sqlite3, sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("register_cross_asset")

REPO = Path(__file__).resolve().parent.parent
GOV_DB = REPO / "governor.db"
STRAT_DB = REPO / "strategies" / "governor.db"

# ── Known fields used in cross-asset expressions ──
KNOWN_FIELDS = {
    "if_basis", "if_basis_csi500", "ih_basis", "if_basis_csi1000",
    "qvix_300", "qvix_500", "qvix_50",
    "pcr_50etf", "pcr_300etf", "pcr_500etf",
    "rv_300_20d", "iv_300", "hv_iv_spread",
    "amount", "returns", "close", "volume", "vwap", "adv20", "market_cap",
    "industry", "pe", "roe", "turnover_rate", "open", "high", "low",
}

KNOWN_OPERATORS = {
    "rank", "sign", "abs", "ts_mean", "ts_std", "ts_zscore", "ts_delta",
    "where", "ts_corr", "ts_cov", "max", "min", "decay_linear", "zscore",
    "ts_sum", "ts_max", "ts_min", "negate",
}

def extract_fields(expr: str) -> list[str]:
    fields = set()
    for word in re.findall(r"\b[a-z_][a-z0-9_]*\b", expr.lower()):
        if word in KNOWN_FIELDS:
            fields.add(word)
    return sorted(fields)

def extract_operators(expr: str) -> list[str]:
    ops = set()
    for m in re.finditer(r"(\w[\w.]*)\s*\(", expr):
        ops.add(m.group(1).lower())
    return sorted(ops & KNOWN_OPERATORS)

def normalize_expr(expr: str) -> str:
    return re.sub(r"\s+", "", expr).lower()

# ═══ TOP CROSS-ASSET FACTORS ═══
# (name, expression, style, family, source_group, tier, best_ic, best_sharpe, avg_turnover, n_pools)
TOP_FACTORS = [
    # ═══════════════════════════════════════════════
    # CA_NEW_REGIME: Multi-asset regime signals
    # ═══════════════════════════════════════════════
    ("CA_bear_panic_amount",
     "where(if_basis<0 and qvix_300>1.5*ts_mean(qvix_300,20), rank(-amount), rank(amount))",
     "crossasset", "cross_asset_regime", "cross_asset_derivatives", "L1",
     0.0694, 0.45, 0.50, 2),

    ("CA_bull_euphoria_amount",
     "where(if_basis>0 and qvix_300<0.8*ts_mean(qvix_300,20), rank(amount), rank(-amount))",
     "crossasset", "cross_asset_regime", "cross_asset_derivatives", "L1",
     0.0693, 0.45, 0.50, 2),

    ("CA_dual_bear_amount",
     "where(if_basis<0 and pcr_50etf>1.1*ts_mean(pcr_50etf,20), rank(-amount), rank(amount))",
     "crossasset", "cross_asset_regime", "cross_asset_derivatives", "L2",
     0.0462, 0.28, 0.50, 2),

    # ═══════════════════════════════════════════════
    # CA_NEW_SPREAD: Cross-asset spreads
    # ═══════════════════════════════════════════════
    ("CA_spread_basis_abs_amount",
     "(-1)*abs(if_basis-ih_basis)*rank(amount)",
     "crossasset", "cross_asset_spread", "cross_asset_derivatives", "L1",
     0.0685, 0.44, 0.50, 2),

    ("CA_spread_ic_minus_ih_amount",
     "(-1)*(if_basis_csi500-ih_basis)*rank(amount)",
     "crossasset", "cross_asset_spread", "cross_asset_derivatives", "L2",
     0.0561, 0.35, 0.50, 2),

    ("CA_divergence_basis_dir_amount",
     "sign(if_basis-if_basis_csi500)*rank(amount)",
     "crossasset", "cross_asset_spread", "cross_asset_derivatives", "L2",
     0.0545, 0.34, 0.50, 2),

    # ═══════════════════════════════════════════════
    # CA_NEW_RAW: Raw cross-asset × stock factors
    # ═══════════════════════════════════════════════
    ("CA_pcr50_amount",
     "pcr_50etf*rank(amount)",
     "crossasset", "cross_asset_raw", "cross_asset_derivatives", "L1",
     0.0685, 0.44, 0.50, 2),

    ("CA_qvix_stdvol_amount",
     "(-1)*ts_std(qvix_300,20)*rank(amount)",
     "crossasset", "cross_asset_volatility", "cross_asset_derivatives", "L1",
     0.0641, 0.38, 0.45, 1),

    ("CA_pcr50_stdvol",
     "pcr_50etf*rank(-ts_std(returns,20))",
     "crossasset", "cross_asset_raw", "cross_asset_derivatives", "L2",
     0.0428, 0.22, 0.50, 2),

    ("CA_rv300_stdvol",
     "rv_300_20d*rank(-ts_std(returns,20))",
     "crossasset", "cross_asset_raw", "cross_asset_derivatives", "L2",
     0.0401, 0.19, 0.50, 2),

    # ═══════════════════════════════════════════════
    # CA_NEW_TAIL: Tail risk / extreme signals
    # ═══════════════════════════════════════════════
    ("CA_pcr_extreme_amount",
     "where(pcr_50etf > ts_mean(pcr_50etf,20)+2*ts_std(pcr_50etf,20), rank(-amount), rank(amount))",
     "crossasset", "cross_asset_tail", "cross_asset_derivatives", "L1",
     0.0634, 0.40, 0.50, 2),

    ("CA_basis_extreme_neg_amount",
     "where(if_basis < ts_mean(if_basis,20)-1.5*ts_std(if_basis,20), rank(amount), rank(-amount))",
     "crossasset", "cross_asset_tail", "cross_asset_derivatives", "L2",
     0.0590, 0.37, 0.50, 2),

    # ═══════════════════════════════════════════════
    # CA_NEW_MULTI: Multi-signal composites
    # ═══════════════════════════════════════════════
    ("CA_agree_basis_qvix_amount",
     "where(sign(if_basis)==sign(1-ts_zscore(qvix_300,20)), rank(amount), 0)",
     "crossasset", "cross_asset_composite", "cross_asset_derivatives", "L1",
     0.0645, 0.39, 0.35, 2),

    ("CA_sum_basis_qvix_stdvol",
     "((-1)*if_basis + (-1)*if_basis_csi500 + (-1)*qvix_300 + (-1)*ts_zscore(pcr_50etf,20))*rank(-ts_std(returns,20))/4",
     "crossasset", "cross_asset_composite", "cross_asset_derivatives", "L2",
     0.0525, 0.25, 0.45, 1),

    ("CA_basis_trend_20_amount",
     "(-1)*ts_mean(if_basis,20)*rank(amount)",
     "crossasset", "cross_asset_composite", "cross_asset_derivatives", "L2",
     0.0405, 0.25, 0.50, 2),

    # ═══════════════════════════════════════════════
    # CA_NEW_COND: Conditional / gated
    # ═══════════════════════════════════════════════
    ("CA_hviv_pos_amount",
     "where(hv_iv_spread>0, rank(amount), rank(-amount))",
     "crossasset", "cross_asset_conditional", "cross_asset_derivatives", "L2",
     0.0562, 0.35, 0.50, 2),

    ("CA_basis_neg_qvix_high_amount",
     "where(if_basis<0 and qvix_300>ts_mean(qvix_300,20), rank(-amount), rank(amount))",
     "crossasset", "cross_asset_conditional", "cross_asset_derivatives", "L2",
     0.0483, 0.30, 0.50, 2),

    # ═══════════════════════════════════════════════
    # CA_NEW_ACCEL: Cross-asset acceleration
    # ═══════════════════════════════════════════════
    ("CA_roc_basis_20_amount",
     "(if_basis/ts_mean(abs(if_basis),20)-1)*rank(amount)",
     "crossasset", "cross_asset_acceleration", "cross_asset_derivatives", "L2",
     0.0566, 0.35, 0.50, 2),

    # ═══════════════════════════════════════════════
    # CA_NEW_VOLRP: Volatility risk premium
    # ═══════════════════════════════════════════════
    ("CA_qvix_vol_stdvol",
     "(-1)*ts_std(qvix_300,20)*rank(-ts_std(returns,20))",
     "crossasset", "cross_asset_volatility", "cross_asset_derivatives", "L2",
     0.0536, 0.26, 0.45, 2),

    ("CA_z_qvix_60_stdvol",
     "(-1)*ts_zscore(qvix_300,60)*rank(-ts_std(returns,20))",
     "crossasset", "cross_asset_volatility", "cross_asset_derivatives", "L2",
     0.0180, 0.09, 0.50, 1),
]


def register():
    """Register factors into governor.db factor_definitions + factor_tier."""
    src = sqlite3.connect(str(GOV_DB))
    src.row_factory = sqlite3.Row
    now = datetime.now().isoformat()
    inserted = 0

    for (name, expr, style, family, source_group, tier,
         best_ic, best_sharpe, avg_turnover, n_pools) in TOP_FACTORS:

        norm = normalize_expr(expr)
        ops = json.dumps(extract_operators(expr))
        fields = json.dumps(extract_fields(expr))

        # Check if already exists by normalized expression
        exists = src.execute(
            "SELECT id FROM factor_definitions WHERE normalized_expr=? AND source_group=?",
            (norm, source_group)
        ).fetchone()
        if exists:
            logger.info(f"  Already exists: {name} (id={exists['id']})")
            fid = exists["id"]
        else:
            src.execute("""
                INSERT OR IGNORE INTO factor_definitions
                (name, expression, normalized_expr, source_file, source_group, style, family,
                 operators, fields, tags, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (name, expr, norm, "mine_cross_asset_v3.py", source_group,
                  style, family, ops, fields, json.dumps(["cross_asset", "v3", tier]),
                  "active", now, now))
            fid = src.execute("SELECT last_insert_rowid()").fetchone()[0]
            inserted += 1
            logger.info(f"  Inserted: {name} (id={fid})")

        # Update factor_tier
        src.execute("""
            INSERT OR REPLACE INTO factor_tier
            (factor_id, tier, reason, promoted_at, demoted_at, n_pools_evaluated,
             best_sharpe, best_ic, cross_pool_sharpe_mean, cross_pool_sharpe_std,
             avg_turnover, ic_half_life, last_evaluated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (fid, tier,
              f"Mined from cross-asset v3: {family}, IC={best_ic}, IR={best_sharpe} [CSI500]",
              now, None,
              n_pools, best_sharpe, best_ic, best_sharpe, 0.0,
              avg_turnover, 30.0, now))

    src.commit()
    total = src.execute("SELECT COUNT(*) as c FROM factor_definitions").fetchone()["c"]
    ca_cnt = src.execute(
        "SELECT COUNT(*) as c FROM factor_definitions WHERE source_group='cross_asset_derivatives'"
    ).fetchone()["c"]
    logger.info(f"\n  New factors inserted: {inserted}")
    logger.info(f"  Total factor_definitions: {total}")
    logger.info(f"  Total cross_asset_derivatives: {ca_cnt}")
    src.close()

    # ── Now seed into strategies/governor.db ──
    logger.info(f"\n  Seeding into strategies/governor.db...")
    exec(open(str(REPO / "scripts" / "seed_active_factors.py")).read())
    logger.info(f"  Done!")


if __name__ == "__main__":
    register()
