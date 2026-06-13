#!/usr/bin/env python3
"""Fix FACTOR_INVENTORY family tags and propagate to all pools."""
import json, logging, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("fix")

# (expression, correct_family) from FACTOR_INVENTORY
FAMILY_MAP = {
    "rank(rsi(close, 14) - 50)": "tech",
    "rank(volume / ts_mean(volume, 20))": "tech",
    "rank(ts_mean(returns, 20))": "momentum",
    "rank(close / boll_mid(close, 20) - 1)": "tech",
    "rank(sigmoid(ts_zscore(close, 20)))": "lowvol",
    "rank(tanh(ts_zscore(close, 60)))": "lowvol",
    "rank(sqrt(volume / ts_mean(volume, 20)))": "tech",
    "rank(sign_power(ts_delta(close, 20), 0.3))": "momentum",
    "rank(ts_rank(close, 5))": "momentum",
    "rank(ts_rank(close, 20))": "momentum",
    "rank(ts_rank(close, 60))": "momentum",
    "rank(ts_cov(returns, volume, 20))": "tech",
    "rank(ts_decay_linear(returns, 10))": "momentum",
    "rank(margin_buy_amount / amount)": "quality",
    "rank(ts_mean(returns, 20) / ts_std(returns, 20))": "lowvol",
    # L3
    "rank(ts_delta(macd(close, 20), 5))": "tech",
    "rank(ema(close, 5) - ema(close, 20))": "tech",
    "rank(ema(close, 20) / ema(close, 60) - 1)": "tech",
    "rank(volume / ts_mean(volume, 5))": "tech",
    "rank(-1 * ts_std(close, 20))": "lowvol",
    "rank(-1 * atr(close, 14))": "lowvol",
    "rank(ema(close, 12) / ema(close, 26) - 1)": "tech",
    "rank(sigmoid(ts_zscore(returns, 20)))": "tech",
    "rank(sqrt(amount / ts_mean(amount, 20)))": "tech",
    "rank(sign_power(returns, 0.5))": "lowvol",
    "rank(sigmoid(ts_zscore(north_net_inflow, 20)))": "tech",
    "rank(group_zscore(close, industry))": "tech",
    "rank(group_zscore(returns, industry))": "tech",
    "rank(group_zscore(volume / ts_mean(volume, 5), industry))": "tech",
    "rank(industry_zscore(close))": "tech",
    "rank(industry_zscore(returns))": "tech",
    "rank(industry_zscore(ts_delta(close, 20)))": "momentum",
    "rank(industry_zscore(roe))": "quality",
    "rank(industry_zscore(-1 * pe))": "value",
    "rank(zscore(returns))": "tech",
    "rank(zscore(ts_corr(close, volume, 20)))": "tech",
    "rank(ts_rank(returns, 20))": "tech",
    "rank(ts_cov(close, volume, 5))": "tech",
    "rank(ts_cov(close, volume, 20))": "tech",
    "rank(ts_decay_linear(ts_delta(close, 1), 10))": "tech",
    "rank(ts_autocorr(close, 10))": "tech",
    "rank(roe_waa)": "quality",
    "rank(-1 * ts_std(roe_waa, 4))": "quality",
    "rank(indneutralize(roe_waa, industry))": "quality",
    "rank(-1 * pb_lf)": "value",
}

def main():
    from qsearch.governor.governor_db import GovernorDB
    from qsearch.governor.ingestion import ActiveFactorsManager

    db_path = REPO_ROOT / "strategies" / "governor.db"
    db = GovernorDB(str(db_path))
    db.init_schema()

    fixed = 0
    with db._get_conn() as conn:
        for expr, correct_family in FAMILY_MAP.items():
            norm = ActiveFactorsManager._normalize_expr(expr)
            row = conn.execute(
                "SELECT id, expression, family FROM active_factors WHERE normalized_expr = ?",
                (norm,)
            ).fetchone()
            if row and row["family"] != correct_family:
                conn.execute(
                    "UPDATE active_factors SET family = ? WHERE id = ?",
                    (correct_family, row["id"])
                )
                logger.info(f"  ID={row['id']:4d}  {row['family']:20s} -> {correct_family:20s}  {expr[:55]}")
                fixed += 1
            elif row:
                logger.info(f"  ID={row['id']:4d}  OK ({row['family']})  {expr[:55]}")
            else:
                logger.info(f"  MISSING: {expr[:55]}")
        conn.commit()

    logger.info(f"\nFixed {fixed} factor families")

    # Show updated stats
    stats_cur = conn.execute("""
        SELECT family, COUNT(*) as cnt FROM active_factors
        WHERE status='active' GROUP BY family ORDER BY cnt DESC
    """)
    logger.info("\nFamily distribution after fix:")
    for row in stats_cur.fetchall():
        logger.info(f"  {row['family']:20s} {row['cnt']}")

if __name__ == "__main__":
    main()
