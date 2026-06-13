#!/usr/bin/env python3
"""Seed active_factors table with curated factors from FACTOR_INVENTORY.md."""
import argparse, json, logging, re, sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("seed")

CURATED_FACTORS = [
    {"expression": "rank(negate(close / open - 1))", "family": "reversal", "pool": "hs300", "horizon": 5},
    {"expression": "rank(-1 * ts_sum(returns, 5))", "family": "reversal", "pool": "hs300", "horizon": 5},
    {"expression": "rank(-1 * ts_sum(returns, 10))", "family": "reversal", "pool": "hs300", "horizon": 10},
    {"expression": "rank(ts_delta(close, 20) / ts_std(close, 20))", "family": "momentum", "pool": "hs300", "horizon": 20},
    {"expression": "rank(ts_delta(close, 60) / ts_std(close, 60))", "family": "momentum", "pool": "hs300", "horizon": 60},
    {"expression": "rank(ts_sum(returns, 5))", "family": "momentum", "pool": "hs300", "horizon": 5},
    {"expression": "rank(scale(ts_delta(close, 10)))", "family": "momentum", "pool": "hs300", "horizon": 10},
    {"expression": "rank(zscore(close / vwap - 1))", "family": "reversal", "pool": "hs300", "horizon": 5},
    {"expression": "rank(ts_mean(close * volume, 5) / ts_mean(volume, 5))", "family": "momentum", "pool": "hs300", "horizon": 5},
    {"expression": "-1 * rank(ts_std(returns, 10))", "family": "volatility", "pool": "hs300", "horizon": 10},
    {"expression": "-1 * rank(ts_std(high / low - 1, 10))", "family": "volatility", "pool": "hs300", "horizon": 10},
    {"expression": "-1 * rank(ts_std(rank(close), 15))", "family": "volatility", "pool": "hs300", "horizon": 15},
    {"expression": "-1 * rank(ts_std(pct_change, 15))", "family": "volatility", "pool": "hs300", "horizon": 15},
    {"expression": "-1 * rank(ema(ts_std(close, 10), 5))", "family": "volatility", "pool": "hs300", "horizon": 10},
    {"expression": "-1 * rank(ts_std(amount, 10))", "family": "volatility", "pool": "hs300", "horizon": 10},
    {"expression": "-1 * rank(ts_std(close * volume, 15))", "family": "volatility", "pool": "hs300", "horizon": 15},
    {"expression": "rank(negate(ts_corr(ts_delta(close,5), ts_delta(volume,5), 15)))", "family": "ts_corr", "pool": "hs300", "horizon": 15},
    {"expression": "rank(negate(ts_corr(close, volume, 10)))", "family": "ts_corr", "pool": "hs300", "horizon": 10},
    {"expression": "rank(decay_linear(ts_corr(high, low, 10), 5))", "family": "ts_corr", "pool": "hs300", "horizon": 10},
    {"expression": "rank(decay_linear(ts_corr(open, close, 20), 10))", "family": "ts_corr", "pool": "hs300", "horizon": 20},
    {"expression": "rank(macd(close, 20))", "family": "technical", "pool": "hs300", "horizon": 20},
    {"expression": "rank(rsi(close, 20))", "family": "technical", "pool": "hs300", "horizon": 20},
    {"expression": "rank(atr(20))", "family": "technical", "pool": "hs300", "horizon": 20},
    {"expression": "rank(obv(close, volume))", "family": "technical", "pool": "hs300", "horizon": 5},
    {"expression": "rank(ema(close, 5) / ema(close, 20))", "family": "technical", "pool": "hs300", "horizon": 20},
    {"expression": "rank(-1 * pb)", "family": "value", "pool": "hs300", "horizon": 20},
    {"expression": "rank(-1 * pe)", "family": "value", "pool": "hs300", "horizon": 20},
    {"expression": "rank(-1 * ps)", "family": "value", "pool": "hs300", "horizon": 20},
    {"expression": "rank(-1 * pe_ttm)", "family": "value", "pool": "hs300", "horizon": 20},
    {"expression": "rank(-1 * ps_ttm)", "family": "value", "pool": "hs300", "horizon": 20},
    {"expression": "rank(-1 * total_mv)", "family": "size", "pool": "hs300", "horizon": 20},
    {"expression": "rank(-1 * circ_mv)", "family": "size", "pool": "hs300", "horizon": 20},
    {"expression": "rank(roe_waa)", "family": "quality", "pool": "hs300", "horizon": 20},
    {"expression": "rank(eps)", "family": "quality", "pool": "hs300", "horizon": 20},
    {"expression": "rank(bps)", "family": "quality", "pool": "hs300", "horizon": 20},
    {"expression": "rank(-1 * ts_corr(ts_delta(margin_buy_amount,5), ts_delta(close,5), 10))", "family": "flow", "pool": "hs300", "horizon": 10},
    {"expression": "rank(-1 * ts_corr(ts_delta(margin_buy_amount,5), ts_delta(close,5), 20))", "family": "flow", "pool": "hs300", "horizon": 20},
    {"expression": "rank(-1 * ts_corr(ts_delta(margin_balance,5), ts_delta(close,5), 10))", "family": "flow", "pool": "hs300", "horizon": 10},
    {"expression": "rank(ts_delta(margin_balance,20) / ts_mean(margin_balance,60))", "family": "flow", "pool": "hs300", "horizon": 20},
    {"expression": "rank(ts_delta(margin_buy_amount,5) / ts_mean(margin_buy_amount,20))", "family": "flow", "pool": "hs300", "horizon": 5},
    {"expression": "rank(north_net_inflow)", "family": "flow", "pool": "hs300", "horizon": 5},
    {"expression": "rank(north_avg_inflow_5d)", "family": "flow", "pool": "hs300", "horizon": 5},
    {"expression": "rank(rank(-1 * pb) * rank(-1 * total_mv))", "family": "value", "pool": "hs300", "horizon": 20},
    {"expression": "rank(rank(-1 * pb) * rank(-1 * turnover_rate_f))", "family": "value", "pool": "hs300", "horizon": 20},
    {"expression": "rank(rank(-1 * pe) * rank(roe_waa))", "family": "quality", "pool": "hs300", "horizon": 20},
    {"expression": "rank(indneutralize(close, industry))", "family": "cross_sectional", "pool": "hs300", "horizon": 5},
    {"expression": "rank(indneutralize(ts_std(returns,10), industry))", "family": "cross_sectional", "pool": "hs300", "horizon": 10},
    {"expression": "rank(indneutralize(ts_delta(close,20), industry))", "family": "cross_sectional", "pool": "hs300", "horizon": 20},
    {"expression": "-1 * rank(turnover_rate_f)", "family": "liquidity", "pool": "hs300", "horizon": 5},
    {"expression": "-1 * rank(volume_ratio)", "family": "liquidity", "pool": "hs300", "horizon": 5},
    {"expression": "rank(-1 * ts_std(turnover_rate, 10))", "family": "liquidity", "pool": "hs300", "horizon": 10},
    {"expression": "rank(sigmoid(ts_std(returns,10)))", "family": "volatility", "pool": "hs300", "horizon": 10},
    {"expression": "rank(tanh(ts_std(returns,10)))", "family": "volatility", "pool": "hs300", "horizon": 10},
    {"expression": "rank(sqrt(volume))", "family": "liquidity", "pool": "hs300", "horizon": 5},
    {"expression": "rank(day)", "family": "seasonality", "pool": "hs300", "horizon": 5},
    {"expression": "rank(weekday)", "family": "seasonality", "pool": "hs300", "horizon": 5},
]

def extract_operators(expr):
    ops = re.findall(r"[a-z_]+(?=\()", expr)
    return list(set(ops))

def extract_fields(expr):
    known = ["open","high","low","close","volume","amount","vwap","returns","pct_change",
             "adv20","adv60","adv120","turnover_rate","turnover_rate_f","volume_ratio",
             "pb","pe","pe_ttm","ps","ps_ttm","total_mv","circ_mv","free_share",
             "margin_buy_amount","margin_balance","north_net_inflow","north_avg_inflow_5d",
             "roe_waa","eps","bps","industry","day","weekday","month",
             "limit_status","up_limit","down_limit"]
    return [f for f in known if f in expr]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pools", nargs="+", default=["hs300","csi500","csi1000"])
    args = parser.parse_args()

    from qsearch.governor.governor_db import GovernorDB
    from qsearch.governor.ingestion import ActiveFactorsManager

    db_path = REPO_ROOT / "strategies" / "governor.db"
    db = GovernorDB(str(db_path))
    db.init_schema()
    manager = ActiveFactorsManager(db)
    with db._get_conn() as conn:
        ActiveFactorsManager.init_schema(conn)

    all_factors = []
    for pool in args.pools:
        factors = CURATED_FACTORS
        if pool == "csi500":
            factors = [{**f, "pool": "csi500"} for f in CURATED_FACTORS]
        elif pool == "csi1000":
            factors = [{**f, "pool": "csi1000"} for f in CURATED_FACTORS]

        for f in factors:
            expr = f["expression"]
            entry = {
                "expression": expr,
                "normalized_expr": ActiveFactorsManager._normalize_expr(expr),
                "family": f["family"],
                "operators": json.dumps(extract_operators(expr)),
                "fields": json.dumps(extract_fields(expr)),
                "pool": f["pool"],
                "horizon": f["horizon"],
                "source_file": "FACTOR_INVENTORY.md",
                "source_theme": "curated_seed",
                "offline_rank_ic": 0.0,
                "offline_ic_ir": 0.0,
                "offline_sharpe": 0.0,
                "offline_turnover": 0.0,
            }
            all_factors.append(entry)

    if args.dry_run:
        logger.info(f"Would seed {len(all_factors)} factors:")
        by_family = {}
        for f in all_factors:
            by_family.setdefault(f["family"], []).append(f)
        for fam, flist in sorted(by_family.items()):
            logger.info(f"  {fam}: {len(flist)} factors")
            for f in flist[:3]:
                logger.info(f"    {f["expression"][:70]}")
            if len(flist) > 3:
                logger.info(f"    ... and {len(flist)-3} more")
        return

    added = 0
    skipped = 0
    for entry in all_factors:
        result = manager.add_factor(entry)
        if result:
            added += 1
        else:
            skipped += 1

    logger.info(f"\nSeeding complete: {added} added, {skipped} skipped/duplicates")
    stats = manager.stats()
    logger.info(f"\nActive factors stats:")
    logger.info(f"  Total: {stats["total_factors"]}")
    logger.info(f"  Active: {stats["active_factors"]}")
    logger.info(f"  By family: {json.dumps(stats["by_family"], indent=2)}")
    logger.info(f"  By pool: {json.dumps(stats["by_pool"], indent=2)}")

if __name__ == "__main__":
    main()
