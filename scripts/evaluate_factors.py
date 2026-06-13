#!/usr/bin/env python3
"""
FACTOR EVALUATION PIPELINE
==========================
完整的因子评估管线：加载真实数据 → 逐个评估所有 active 因子 → 输出可运行报告 → 每日选股。

Usage:
    python scripts/evaluate_factors.py                          # 小规模测试
    python scripts/evaluate_factors.py --pool hs300             # hs300 池子
    python scripts/evaluate_factors.py --pool csi500 --limit 500  # CSI500, 500 只
    python scripts/evaluate_factors.py --skip-selection         # 跳过选股步骤
"""

import argparse
import json
import logging
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_factors")

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "output"

# ─── Skip / known-broken factors ────────────────────────────────
# Factors that fail due to missing data sources, alt-cache mismatches,
# fundamental fields not available, or expression collapse.
# Skipped = excluded from daily_selection and working-count reporting
# but still evaluated for completeness / tracking.
_SKIP_FACTORS: set[int] = {
    # market_cap: no total_share/total_mv in price/fundamental/alt cache
    102, 104, 106, 108, 110,  # L2 factors using market_cap in expression
    214, 216, 218, 220,
    577, 578, 580, 582, 584,
    8925, 9013, 9018, 9028,
    # dt_eps: all dt_* fields are 0 in fundamental cache
    137, 139, 141, 143,
    # asset_growth_ind_neutral: column not in any data source
    94, 96, 98, 100,
    # cxg alt_cache: bare-code mismatch
    715, 751,
    # restricted alt_cache: stocks not covered
    178, 259, 723,
    # yjyg: not loaded via factor-cache path for this pool
    328, 614,
    # fundamental fields not in parquet cache
    263, 297, 332, 674, 755, 9015,
    # expression all NaN — time-series collapse
    # ID=38/132: csi1000-specific; same factor design works for hs300/csi500/csi2000.
    # Root cause: csi1000 stocks have low rzye coverage (10.8% vs 23.7% for hs300),
    # causing ts_cov/ts_corr over a 5-period window to collapse to all NaN.
    38, 132,
    # ID=311/646/709/9020: general expression collapse, likely due to sparse
    # fundamental / alt-cache fields (rzye, roe, restricted_value, etc.)
    311, 646, 709, 9020,
}

_SKIP_REASONS: dict[int, str] = {
    38: "rzye/returns ts_cov all NaN",
    94: "asset_growth_ind_neutral not in any data source",
    96: "asset_growth_ind_neutral not in any data source",
    98: "asset_growth_ind_neutral not in any data source",
    100: "asset_growth_ind_neutral not in any data source",
    102: "market_cap missing",
    104: "market_cap missing",
    106: "market_cap missing",
    108: "market_cap missing",
    110: "market_cap missing",
    132: "expression all NaN",
    137: "dt_eps not in fundamental cache",
    139: "dt_eps not in fundamental cache",
    141: "dt_eps not in fundamental cache",
    143: "dt_eps not in fundamental cache",
    178: "restricted data not available",
    214: "market_cap missing",
    216: "market_cap missing",
    218: "market_cap missing",
    220: "market_cap missing",
    259: "restricted_circ_pct not available",
    263: "gp_margin not in fundamental cache",
    297: "roa not in fundamental cache",
    311: "expression all NaN",
    328: "yjyg_pred_value not in cache",
    332: "roe_waa not in fundamental cache",
    577: "market_cap missing",
    578: "market_cap missing",
    580: "market_cap missing",
    582: "market_cap missing",
    584: "market_cap missing",
    614: "yjyg_change_pct not in cache",
    646: "expression all NaN",
    674: "roe_waa not in fundamental cache",
    709: "all NaN (restricted_value + event_restructuring)",
    715: "cxg_year_flag not available",
    723: "restricted_circ_pct not available",
    751: "cxg_all_time_flag not available",
    755: "debt_to_assets not in fundamental cache",
    8925: "market_cap missing",
    9013: "market_cap missing",
    9015: "debt_to_assets not in fundamental cache",
    9018: "market_cap missing",
    9020: "all NaN (restricted_value + event_restructuring)",
    9028: "market_cap missing",
}




def load_complete_data(
    universe: str = "small_scale",
    start_date: str = "2024-06-01",
    end_date: str = "2024-12-31",
    limit_stocks: int | None = None,
) -> pd.DataFrame:
    """Load complete market data with all factor/fundamental/alt fields.

    1. load_price_data() → OHLCV + money flow + margin
    2. load_fundamental_data() → factor_cache (gdhs, esg, yjbb, forecast, THS flags...)
    3. load_alt_cache() → lhb_daily, lhb_stats, lhb_cum, restricted, cxg
    4. Derived fields: volume_ratio, market_cap
    """
    from qsearch.data.provider import DataProvider

    dp = DataProvider()
    logger.info(f"[Data] Loading {universe} from {start_date} to {end_date}...")

    df = dp.load_price_data(universe, start_date, end_date)
    logger.info(f"  → {len(df)} rows × {len(df.columns)} cols (price data)")

    # Add fundamental data + factor cache
    df = dp.load_fundamental_data(df)
    logger.info(f"  → {len(df)} rows × {len(df.columns)} cols (with fundamentals)")

    # Get all available stock codes (prefixed)
    stock_codes = df["stock_code"].unique().tolist()
    logger.info(f"  Universe has {len(stock_codes)} stocks")

    # Limit stocks for testing
    if limit_stocks and limit_stocks < len(stock_codes):
        # Take a representative sample (first stocks, or sorted)
        import random
        random.seed(42)
        keep_codes = set(random.sample(sorted(stock_codes), limit_stocks))
        df = df[df["stock_code"].isin(keep_codes)]
        logger.info(f"  Limited to {len(keep_codes)} stocks → {len(df)} rows")

    # ─── Alt cache loading ────────────────────────────────────────
    # lhb_daily: has trade_date → normal merge
    lhb_daily = dp.load_alt_cache(["lhb_daily"], stock_codes, start_date, end_date)
    if lhb_daily is not None and len(lhb_daily) > 0:
        lhb_cols = [c for c in lhb_daily.columns if c not in ("stock_code", "trade_date")]
        before = len(df.columns)
        df = df.merge(lhb_daily[["stock_code", "trade_date"] + lhb_cols], 
                      on=["stock_code", "trade_date"], how="left", suffixes=("", "_lhb"))
        logger.info(f"  → [{len(lhb_cols)} new cols] lhb_daily merged (left join)")

    # lhb_cum: no trade_date → merge on stock_code only (cross-sectional cumulative)
    lhb_cum = dp.load_alt_cache(["lhb_cum"], stock_codes)
    if lhb_cum is not None and len(lhb_cum) > 0:
        cum_cols = [c for c in lhb_cum.columns if c not in ("stock_code", "trade_date")]
        df = df.merge(lhb_cum[["stock_code"] + cum_cols], on="stock_code", how="left", suffixes=("", "_cum"))
        logger.info(f"  → [{len(cum_cols)} new cols] lhb_cum merged")

    # lhb_stats: no trade_date → merge on stock_code only (cross-sectional stats)
    lhb_stats = dp.load_alt_cache(["lhb_stats"], stock_codes)
    if lhb_stats is not None and len(lhb_stats) > 0:
        stat_cols = [c for c in lhb_stats.columns if c not in ("stock_code", "trade_date")]
        df = df.merge(lhb_stats[["stock_code"] + stat_cols], on="stock_code", how="left", suffixes=("", "_stat"))
        logger.info(f"  → [{len(stat_cols)} new cols] lhb_stats merged")

    # cxg: no trade_date → merge on stock_code only (static flags)
    cxg = dp.load_alt_cache(["cxg"], stock_codes)
    if cxg is not None and len(cxg) > 0:
        cxg_cols = [c for c in cxg.columns if c not in ("stock_code", "trade_date")]
        df = df.merge(cxg[["stock_code"] + cxg_cols], on="stock_code", how="left", suffixes=("", "_cxg"))
        logger.info(f"  → [{len(cxg_cols)} new cols] cxg merged")

    # restricted: has restricted_date (not trade_date) → forward-fill per stock
    restricted = dp.load_alt_cache(["restricted"], stock_codes)
    if restricted is not None and len(restricted) > 0:
        # restricted has restricted_date instead of trade_date
        # Rename to trade_date, merge on event dates, then ffill per stock
        if "restricted_date" in restricted.columns and "trade_date" not in restricted.columns:
            rest_cols = [c for c in restricted.columns if c not in ("stock_code", "restricted_date", "trade_date")]
            rest_rename = restricted.rename(columns={"restricted_date": "trade_date"})
            rest_rename["trade_date"] = pd.to_datetime(rest_rename["trade_date"])
            rest_rename = rest_rename.sort_values(["stock_code", "trade_date"])
        else:
            rest_cols = [c for c in restricted.columns if c not in ("stock_code", "trade_date")]
            rest_rename = restricted
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.merge(
            rest_rename[["stock_code", "trade_date"] + rest_cols].rename(
                columns={c: f"rest_{c}" for c in rest_cols}
            ),
            on=["stock_code", "trade_date"], how="left", suffixes=("", "_restricted"))
        # Forward-fill per stock for all restricted fields
        df = df.sort_values(["stock_code", "trade_date"])
        for c in [f"rest_{c}" for c in rest_cols]:
            if c in df.columns:
                df[c] = df.groupby("stock_code")[c].transform(lambda x: x.ffill())
        logger.info(f"  → [{len(rest_cols)} new cols] restricted merged (ffilled)")

    # ─── Derived fields ──────────────────────────────────────────
    # volume_ratio
    if "volume" in df.columns and "adv20" in df.columns:
        df["volume_ratio"] = df["volume"] / df["adv20"].replace(0, np.nan)
        logger.info("  → Derived: volume_ratio")

    # market_cap: 优先 close × total_share，其次 total_mv，最后 cap
    # total_share/total_mv 现在来自 tushare daily_basic (data/tushare/daily_basic/)
    if "market_cap" not in df.columns:
        if "close" in df.columns and "total_share" in df.columns:
            df["market_cap"] = df["close"] * df["total_share"]
            logger.info("  → Derived: market_cap (= close × total_share)")
        elif "total_mv" in df.columns:
            df["market_cap"] = df["total_mv"]
            logger.info("  → Alias: market_cap = total_mv (来自 daily_basic)")
        elif "cap" in df.columns:
            df["market_cap"] = df["cap"]
            logger.info("  → Alias: market_cap = cap")
    else:
        logger.info("  → market_cap 已存在（来自 load_fundamental_data 派生）")

    logger.info(f"[Data] Final shape: {len(df)} rows × {len(df.columns)} cols")
    return df


def get_active_factors(pool: str | None = None, source_theme: str | None = None) -> list[dict]:
    """Load active factors from governor.db."""
    from qsearch.governor.governor_db import GovernorDB
    from qsearch.governor.ingestion import ActiveFactorsManager

    db_path = REPO_ROOT / "strategies" / "governor.db"
    db = GovernorDB(str(db_path))
    manager = ActiveFactorsManager(db)
    factors = manager.list_factors(status="active", pool=pool, source_theme=source_theme, limit=5000)
    logger.info(f"[DB] Loaded {len(factors)} active factors")
    return factors


def extract_fields_from_expr(expr: str) -> set[str]:
    """Extract field names from an expression string."""
    known = {
        "open", "high", "low", "close", "volume", "amount", "vwap", "returns",
        "pct_change", "turnover_rate", "turnover_rate_f", "volume_ratio",
        "adv20", "adv60", "adv120", "industry",
        "trade_count",
        # Fundamental / derived extras (validate against parquet)
        "dt_eps", "roe_waa", "roa", "debt_to_assets", "grossprofit_margin", "gp_margin",
        "yjyg_change_pct", "yjyg_pred_value", "event_restructuring",
        "asset_growth_ind_neutral",
        # Money flow
        "net_mf_vol", "buy_lg_vol", "sell_lg_vol", "buy_elg_vol", "sell_elg_vol",
        "buy_md_vol", "sell_md_vol", "buy_sm_vol", "sell_sm_vol",
        "rzye", "rzmre", "margin_balance", "margin_buy_amount", "margin_repay_amount",
        "north_net_inflow", "north_avg_inflow_5d",
        # Factor cache
        "pe", "pb", "ps", "pe_ttm", "ps_ttm", "pe_static", "ps_static",
        "total_mv", "circ_mv",
        "hsgt_hold_pct", "hsgt_hold_shares", "hsgt_hold_value",
        "gdhs_change_pct", "gdhs_count_current", "gdhs_change",
        "esg_hz_score", "esg_hz_grade",
        "forecast_report_count", "forecast_rating_buy", "forecast_positive_ratio",
        "yjbb_roe", "yjbb_revenue_yoy", "yjbb_eps", "yjbb_profit_yoy",
        "goodwill", "goodwill_net_profit", "goodwill_change_pct",
        "scrd_score", "scrd_desire", "scrd_focus",
        "keyword_total_heat", "keyword_max_heat", "keyword_count",
        "ths_lxsz_flag", "ths_ljqs_flag", "ths_cxfl_flag", "ths_cxsl_flag",
        "ths_ljqd_flag", "ths_ljqd_days", "ths_lxxd_flag",
        # Alt cache
        "lhb_inst_sell", "lhb_inst_net", "lhb_inst_buy", "lhb_inst_buy_times", "lhb_inst_sell_times",
        "lhb_total_appear", "lhb_total_net", "lhb_total_buy", "lhb_total_sell",
        "lhb_stat_appear_times", "lhb_stat_inst_net", "lhb_stat_inst_buy", "lhb_stat_inst_sell",
        "lhb_appear_flag", "lhb_amount",
        "restricted_circ_pct", "restricted_value", "restricted_shares", "restricted_close_before",
        "cxg_six_month_flag", "cxg_year_flag", "cxg_all_time_flag",
        # Fundamental / derived
        "market_cap", "cap", "total_share", "float_share",
        "roe", "eps", "eps_ttm", "bps", "netprofit_margin",
        "netprofit_yoy", "revenue", "revenue_yoy",
        "dividend_yield", "dividend_yield_proposal",
    }
    # Match words that could be field names
    found = set()
    for field in known:
        # Use word boundary matching to avoid partial matches
        pattern = r'\b' + re.escape(field) + r'\b'
        if re.search(pattern, expr):
            found.add(field)
    # Also trap bare identifiers that are not operators / keywords
    # (helps catch unregistered field names the expression engine may choke on)
    suspect_parent = re.findall(r'\b([a-z_][a-z_0-9]*(?:[_yoy]|_[pct]))\b', expr)
    # Only keep suspects that look like field names (not operators or numbers)
    ops = {'negate','rank','ts_mean','ts_std','ts_corr','ts_cov','ts_sum','ts_delta',
           'ts_zscore','ts_av_diff','decay_linear','indneutralize','zscore','scale',
           'sigmoid','log','power','sqrt','tanh','mul','div','sub','add','max','min',
           'abs','sign','atr','vpd','industry_zscore','top_n','bottom_n','and','or',
           'not','if_else','gt','lt','gte','lte','eq','approx','nan','inf','null',
           'open','high','low','close','volume','amount','vwap','returns',
           'pct_change','turnover_rate','turnover_rate_f','volume_ratio',
           'adv20','adv60','adv120','industry','trade_count'}
    # Known fields that are already covered above
    for s in suspect_parent:
        if s not in ops and s not in known and re.match(r'^[a-z]', s):
            found.add(s)
    return found


def evaluate_factors(df: pd.DataFrame, factors: list[dict]) -> list[dict]:
    """Evaluate each factor expression on the DataFrame.

    Returns a list of dicts with evaluation results.
    """
    from qsearch.lib.expression import parse_expression

    results = []
    total_rows = len(df)
    
    # Pre-compute sorted date index for progress tracking
    all_dates = sorted(df["trade_date"].unique())
    logger.info(f"[Eval] {len(all_dates)} trading days in data range")

    for i, factor in enumerate(factors):
        fid = factor["id"]
        expr = factor["expression"]
        family = factor.get("family", "unknown")
        pool = factor.get("pool", "?")
        tier = factor.get("tier", "L?")
        name = factor.get("name", f"factor_{fid}")
        
        if i % 20 == 0:
            logger.info(f"[Eval] Progress: {i}/{len(factors)} factors done")

        # Check which fields are missing FIRST (before evaluation may raise)
        needed_fields = extract_fields_from_expr(expr)
        missing_fields = [f for f in needed_fields if f not in df.columns]
        missing_all = all(f not in df.columns for f in needed_fields) if needed_fields else False

        try:
            # Parse expression
            func = parse_expression(expr)
            
            # Evaluate
            df["_eval"] = func(df) if callable(func) else pd.Series(np.nan, index=df.index)
            values = df["_eval"]
            
            # Stats
            n_valid = int(values.notna().sum())
            n_inf = int(np.isinf(values).sum() if hasattr(values, 'values') else 0)
            pct_valid = round(n_valid / total_rows * 100, 2) if total_rows > 0 else 0.0
            
            # Cross-sectional stats on latest date
            latest_date = all_dates[-1]
            latest_mask = df["trade_date"] == latest_date
            latest_vals = values[latest_mask].dropna()
            cs_mean = float(latest_vals.mean()) if len(latest_vals) > 0 else None
            cs_std = float(latest_vals.std()) if len(latest_vals) > 1 else None
            
            # Count stocks with valid values on latest date
            n_stocks_valid = len(latest_vals)

            results.append({
                "factor_id": fid,
                "name": name,
                "tier": tier,
                "family": family,
                "pool": pool,
                "expression": expr,
                "n_valid_rows": n_valid,
                "n_inf_rows": n_inf,
                "total_rows": total_rows,
                "pct_valid": pct_valid,
                "n_stocks_valid_latest": n_stocks_valid,
                "cs_mean_latest": cs_mean,
                "cs_std_latest": cs_std,
                "missing_fields": missing_fields,
                "missing_all_fields": missing_all,
                "works": pct_valid > 0 and missing_all is False,
            })
        except Exception as e:
            results.append({
                "factor_id": fid,
                "name": name,
                "tier": tier,
                "family": family,
                "pool": pool,
                "expression": expr,
                "n_valid_rows": 0,
                "total_rows": total_rows,
                "pct_valid": 0.0,
                "works": False,
                "error": str(e)[:200],
                "missing_fields": missing_fields,
                "missing_all_fields": missing_all,
            })

    if "_eval" in df.columns:
        df.drop(columns=["_eval"], inplace=True)

    return results


def generate_report(results: list[dict]) -> dict:
    """Generate a comprehensive report from evaluation results."""
    # Working factors
    working = [r for r in results if r.get("works")]
    failed = [r for r in results if not r.get("works")]

    report = {
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "total_evaluated": len(results),
            "total_working": len(working),
            "total_failed": len(failed),
        },
        "by_tier": {},
        "by_family": {},
        "by_pool": {},
        "working_details": [],
        "failed_details": [],
    }

    # by tier
    for r in working:
        tier = r["tier"]
        if tier not in report["by_tier"]:
            report["by_tier"][tier] = {"total": 0, "families": Counter(), "pools": Counter()}
        report["by_tier"][tier]["total"] += 1
        report["by_tier"][tier]["families"][r["family"]] += 1
        report["by_tier"][tier]["pools"][r["pool"]] += 1

    # by family
    for r in working:
        fam = r["family"]
        if fam not in report["by_family"]:
            report["by_family"][fam] = {"total": 0, "pct_valid_avg": []}
        report["by_family"][fam]["total"] += 1
        report["by_family"][fam]["pct_valid_avg"].append(r["pct_valid"])

    for fam, data in report["by_family"].items():
        data["pct_valid_avg"] = round(np.mean(data["pct_valid_avg"]), 1) if data["pct_valid_avg"] else 0

    # by pool
    for r in working:
        pool = r["pool"]
        if pool not in report["by_pool"]:
            report["by_pool"][pool] = {"total": 0}
        report["by_pool"][pool]["total"] += 1

    # Working details (top by pct_valid)
    working_sorted = sorted(working, key=lambda x: -x["pct_valid"])
    for r in working_sorted[:50]:
        report["working_details"].append({
            "factor_id": r["factor_id"],
            "tier": r["tier"],
            "family": r["family"],
            "pool": r["pool"],
            "pct_valid": r["pct_valid"],
            "n_stocks_valid_latest": r.get("n_stocks_valid_latest", 0),
            "cs_mean_latest": r.get("cs_mean_latest"),
            "cs_std_latest": r.get("cs_std_latest"),
            "missing_fields": r.get("missing_fields", []),
        })

    # Failed details
    for r in failed[:50]:
        report["failed_details"].append({
            "factor_id": r["factor_id"],
            "tier": r["tier"],
            "family": r["family"],
            "pool": r["pool"],
            "expression": r["expression"],
            "pct_valid": r["pct_valid"],
            "error": r.get("error", ""),
            "missing_fields": r.get("missing_fields", []),
            "missing_all_fields": r.get("missing_all_fields", False),
        })

    # Summary stats
    report["summary"]["by_tier"] = {k: v["total"] for k, v in report["by_tier"].items()}
    report["summary"]["by_family"] = {k: v["total"] for k, v in report["by_family"].items()}
    
    # Total factor count with rank IC backtest (from DB)
    ics = [r.get("offline_rank_ic", 0) for r in results if r.get("offline_rank_ic")]
    
    return report


def print_report(report: dict):
    """Pretty-print the evaluation report."""
    s = report["summary"]
    print("\n" + "=" * 60)
    print("  FACTOR EVALUATION REPORT")
    print("=" * 60)
    print(f"  Total evaluated:  {s['total_evaluated']}")
    print(f"  Working:          {s['total_working']} ({s['total_working']/max(s['total_evaluated'],1)*100:.1f}%)")
    print(f"  Failed:           {s['total_failed']}")

    print(f"\n  ── By Tier ──")
    for tier, count in sorted(s.get("by_tier", {}).items()):
        print(f"    {tier:<6} {count} factors")

    print(f"\n  ── By Family (top working) ──")
    for fam, data in sorted(report.get("by_family", {}).items(), key=lambda x: -x[1]["total"])[:10]:
        print(f"    {fam:<18} {data['total']} factors  avg_pct_valid={data.get('pct_valid_avg', '?')}%")

    print(f"\n  ── By Pool ──")
    for pool, data in sorted(report.get("by_pool", {}).items(), key=lambda x: -x[1]["total"]):
        print(f"    {pool:<10} {data['total']} factors")

    print(f"\n  ── Top Working Factors (by % valid) ──")
    for f in report["working_details"][:15]:
        missing = f"  missing={f['missing_fields']}" if f.get("missing_fields") else ""
        print(f"    ID={f['factor_id']:>5}  {f['tier']:<4}  {f['family']:<15}  "
              f"pool={f['pool']:<8}  valid={f['pct_valid']:>6.2f}%  "
              f"stocks={f['n_stocks_valid_latest']:>4}{missing}")

    print(f"\n  ── Failed Factors (top 10) ──")
    for f in report["failed_details"][:10]:
        if f.get("error"):
            print(f"    ID={f['factor_id']:>5}  ERROR: {f['error'][:80]}")
        elif f.get("missing_all_fields"):
            print(f"    ID={f['factor_id']:>5}  ALL_FIELDS_MISSING: {f['missing_fields']}")
        else:
            print(f"    ID={f['factor_id']:>5}  valid={f['pct_valid']}%  missing={f.get('missing_fields',[])}")

    print("=" * 60)


def daily_selection(df: pd.DataFrame, factors: list[dict], top_n: int = 20, pool_name: str = "all") -> dict:
    # Compute daily stock selection based on working factors.
    # Evaluates each factor expression on the FULL dataframe (to allow time-series
    # windows like ts_mean(returns, 10)), then slices to the latest trading day
    # for cross-sectional ranking and consensus selection.
    from qsearch.lib.expression import parse_expression

    all_dates = sorted(df["trade_date"].unique())
    latest_date = all_dates[-1]
    logger.info(f"[Selection] Latest date: {latest_date.date()}, total dates in full df: {len(all_dates)}")

    working_factors = [f for f in factors if f.get("works")]
    if not working_factors:
        logger.warning("[Selection] No working factors to compute selection")
        return {"error": "no_working_factors", "date": str(latest_date.date())}

    # Evaluate each factor on the FULL df for correct time-series computation
    scores_full = pd.DataFrame(index=df.index)
    scores_full["stock_code"] = df["stock_code"]

    for factor in working_factors:
        fid = factor["factor_id"]
        expr = factor.get("expression", "")
        try:
            func = parse_expression(expr)
            vals = func(df)
            if isinstance(vals, pd.Series):
                vals.index = df.index
            scores_full[f"f{fid}"] = vals
        except Exception as e:
            logger.debug(f"[Selection] factor {fid} failed on full df: {e}")

    # Slice to latest date for cross-sectional ranking
    latest_idx = df["trade_date"] == latest_date
    scores = scores_full[latest_idx].copy()
    scores["close"] = df.loc[latest_idx, "close"].values

    logger.info(f"[Selection] Scoring {len(scores)} stocks for latest date")

    # Cross-sectional rank (percentile) per factor
    rank_cols = [c for c in scores.columns if c.startswith("f") and c != "stock_code" and c != "close"]
    for c in rank_cols:
        scores[f"{c}_rank"] = scores[c].rank(pct=True, na_option="bottom")

    # Composite: average rank across all factors
    rank_c = [f"{c}_rank" for c in rank_cols]
    if rank_c:
        scores["composite_rank"] = scores[rank_c].mean(axis=1)
        logger.info(f"[Selection] Composite rank range: {scores['composite_rank'].min():.4f} - {scores['composite_rank'].max():.4f}")
    else:
        scores["composite_rank"] = 0.5

    # Top / Bottom N
    scores = scores.sort_values("composite_rank", ascending=False)
    n_stocks = len(scores)
    top_n_actual = min(top_n, n_stocks)
    bottom_n_actual = min(top_n, n_stocks)
    top_stocks = scores.head(top_n_actual)
    bottom_stocks = scores.tail(bottom_n_actual)

    # Build output
    selection = {
        "date": str(latest_date.date()),
        "pool": pool_name,
        "total_stocks_in_universe": n_stocks,
        "total_factors_contributing": len(rank_cols),
        "top": [],
        "bottom": [],
        "summary": {},
    }

    for _, row in top_stocks.iterrows():
        stock_info = {
            "stock_code": row["stock_code"],
            "composite_rank": round(float(row["composite_rank"]), 4),
            "close": float(row.get("close", 0)),
        }
        for c in rank_c:
            stock_info[c.replace("_rank", "").replace("f", "factor_")] = round(float(row[c]), 3)
        selection["top"].append(stock_info)

    for _, row in bottom_stocks.iterrows():
        selection["bottom"].append({
            "stock_code": row["stock_code"],
            "composite_rank": round(float(row["composite_rank"]), 4),
            "close": float(row.get("close", 0)),
        })

    selection["summary"] = {
        "n_factors_working": len(working_factors),
        "n_rank_cols_effective": len([c for c in rank_c if scores[c].nunique() > 1]),
        "n_stocks_scored": n_stocks,
    }

    logger.info(f"[Selection] {n_stocks} stocks scored, {top_n_actual} top / {bottom_n_actual} bottom selected")
    return selection

def main():
    parser = argparse.ArgumentParser(description="Evaluate all active factors on real market data")
    parser.add_argument("--pool", default=None, help="Stock pool (hs300, csi500, csi1000, csi2000)")
    parser.add_argument("--source-theme", default=None, help="Filter by source_theme (FACTOR_INVENTORY_L1, etc.)")
    parser.add_argument("--start", default="2025-06-01", help="Start date")
    parser.add_argument("--end", default="2026-06-10", help="End date")
    parser.add_argument("--limit-stocks", type=int, default=None, help="Limit number of stocks (for testing)")
    parser.add_argument("--limit-factors", type=int, default=None, help="Limit number of factors")
    parser.add_argument("--tiers", nargs="*", default=None, help="Filter by tier(s): L1 L2 L3 (default: all)")
    parser.add_argument("--skip-selection", action="store_true", help="Skip daily selection step")
    
    args = parser.parse_args()
    
    pool_name = args.pool or "all (hs300+csi500+csi1000+csi2000)"
    logger.info(f"=== FACTOR EVALUATION: pool={pool_name} ===")

    # Phase 1: Load data
    t0 = time.time()
    df = load_complete_data(
        universe=args.pool or "small_scale",
        start_date=args.start,
        end_date=args.end,
        limit_stocks=args.limit_stocks,
    )
    logger.info(f"[Phase 1] Data loaded in {time.time()-t0:.1f}s")

    # Phase 2: Load & evaluate factors
    factors = get_active_factors(pool=args.pool, source_theme=args.source_theme)
    
    # ─── Filter: tier ───────────────────────────────────────────
    if args.tiers:
        tier_set = set(args.tiers)
        before = len(factors)
        factors = [f for f in factors if f.get("tier", "").strip().upper() in tier_set]
        logger.info(f"[Filter] Tier {args.tiers}: {before} -> {len(factors)} factors")
    
    # ─── Filter: skip known-broken ──────────────────────────────
    before = len(factors)
    factors = [f for f in factors if f.get("id") not in _SKIP_FACTORS]
    skipped_count = before - len(factors)
    if skipped_count:
        logger.info(f"[Filter] Skipped {skipped_count} known-broken factors ({before} -> {len(factors)})")
    
    if args.limit_factors:
        factors = factors[:args.limit_factors]
    
    t1 = time.time()
    results = evaluate_factors(df, factors)
    logger.info(f"[Phase 2] Factors evaluated in {time.time()-t1:.1f}s")

    # Generate report
    report = generate_report(results)
    
    # Save report
    pool_suffix = args.pool or "all"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / f"eval_{pool_suffix}.json"
    with open(report_path, "w") as f:
        # Convert Counter to dict for JSON
        json.dump(report, f, indent=2, default=str, ensure_ascii=False)
    logger.info(f"[Report] Saved to {report_path}")

    # Print summary
    print_report(report)

    # Phase 3: Daily selection (if not skipped)
    if not args.skip_selection:
        t2 = time.time()
        pool_sel = args.pool or "all"
        selection = daily_selection(df, results, pool_name=pool_sel)
        sel_path = OUTPUT_DIR / f"daily_selection_{pool_sel}.json"
        with open(sel_path, "w") as f:
            json.dump(selection, f, indent=2, default=str, ensure_ascii=False)
        logger.info(f"[Selection] Saved to {sel_path} in {time.time()-t2:.1f}s")

        # Print top selections
        print(f"\n{'='*60}")
        print(f"  DAILY STOCK SELECTION ({selection.get('date', '?')})")
        print(f"{'='*60}")
        print(f"  Factors contributing: {selection.get('total_factors_contributing', '?')}")
        print(f"  Stocks in universe:   {selection.get('total_stocks_in_universe', '?')}")
        print(f"\n  ── Top 10 ──")
        for i, s in enumerate(selection.get("top", [])[:10]):
            print(f"    {i+1:>2}. {s['stock_code']:<12} rank={s['composite_rank']:.4f}  close={s.get('close',0):.2f}")
        print(f"  ── Bottom 5 ──")
        for i, s in enumerate(selection.get("bottom", [])[:5]):
            print(f"    {len(selection.get('top',[]))-4+i:>2}. {s['stock_code']:<12} rank={s['composite_rank']:.4f}  close={s.get('close',0):.2f}")
        print(f"{'='*60}")

    total_time = time.time() - t0
    logger.info(f"=== COMPLETE in {total_time:.1f}s ===")


if __name__ == "__main__":
    main()
