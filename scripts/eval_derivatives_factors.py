#!/usr/bin/env python3
"""
Eval Derivatives / Cross-Asset Factors
=======================================
全面的衍生品因子评估：使用 if_basis, qvix, pcr, hv_iv_spread 等跨资产数据
构造因子表达式，计算日度 IC，筛选优质因子，并用于每日选股。

Usage:
    python scripts/eval_derivatives_factors.py                          # hs300, 最近3年
    python scripts/eval_derivatives_factors.py --pool csi500            # 中证500
    python scripts/eval_derivatives_factors.py --pool csi500 --long-history  # 全历史
    python scripts/eval_derivatives_factors.py --skip-selection         # 跳过选股
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from typing import Optional
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_derivatives")

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════
# DERIVATIVES FACTOR EXPRESSIONS
# ═══════════════════════════════════════════════════════════════════════
# Each entry: (expression, name, family, description)
#
# Available cross-asset variables (same for all stocks on a given date):
#   if_basis        : IF期货基差 (HS300)
#   if_basis_csi500 : IC期货基差 (CSI500)  <- user's key focus
#   if_basis_csi1000: IM期货基差 (CSI1000)
#   ih_basis        : IH期货基差 (SZ50)
#   qvix_300        : 300ETF期权隐波
#   qvix_500        : 500ETF期权隐波
#   qvix_50         : 50ETF期权隐波
#   hv_iv_spread    : 隐波-实波差 (沪深300)
#   pcr_50etf       : 50ETF认沽认购比
#   pcr_300etf      : 300ETF认沽认购比
#   pcr_500etf      : 500ETF认沽认购比

DERIVATIVE_EXPRESSIONS = [
    # ── Pure Basis Factors ────────────────────────────────────
    ("(-1)*if_basis",                    "basis_if",       "basis",   "IF基差（负值=看涨）"),
    ("(-1)*if_basis_csi500",             "basis_ic",       "basis",   "IC基差（负值=看涨）"),
    ("(-1)*ih_basis",                    "basis_ih",       "basis",   "IH基差"),
    ("(-1)*if_basis_csi1000",            "basis_im",       "basis",   "IM基差"),

    # ── Basis + Stock Low-Vol Interaction (key thesis) ─────
    ("(-1)*if_basis_csi500 * rank(-ts_std(returns,20))", "basis_lowvol_ic", "basis_stock", "IC基差×低波动（选股核心）"),
    ("(-1)*if_basis * rank(-ts_std(returns,20))",        "basis_lowvol_if", "basis_stock", "IF基差×低波动"),
    ("(-1)*ih_basis * rank(-ts_std(returns,20))",        "basis_lowvol_ih", "basis_stock", "IH基差×低波动"),
    ("(-1)*if_basis_csi1000 * rank(-ts_std(returns,20))","basis_lowvol_im","basis_stock", "IM基差×低波动"),

    # ── Basis + Low Vol (alternative cap-weight) ──────────
    ("(-1)*if_basis_csi500 * rank(-ts_std(returns,20)) * rank(adv20)", "basis_lowvol_liq_ic", "basis_stock", "IC基差×低波动×流动性"),

    # ── Basis + Volume / Amount ───────────────────────────────
    ("(-1)*if_basis_csi500 * rank(amount)", "basis_vol_ic", "basis_vol", "IC基差×成交额"),
    ("(-1)*if_basis * rank(amount)",        "basis_vol_if", "basis_vol", "IF基差×成交额"),

    # ── Basis + Momentum ──────────────────────────────────────
    ("(-1)*if_basis_csi500 * sign(ts_mean(returns,20))",  "basis_mom_ic", "basis_mom", "IC基差×动量方向"),
    ("(-1)*if_basis_csi500 * rank(ts_mean(returns,20))",  "basis_mom_rk_ic", "basis_mom", "IC基差×动量强度"),

    # ── Basis Spreads ────────────────────────────────────────
    ("(-1)*(if_basis-if_basis_csi500)",                       "bias_ic_minus_if",     "basis_spread", "IF-IC基差跨市场"),
    ("(-1)*(if_basis_csi500-if_basis)*rank(-ts_std(returns,20))", "bias_spread_lowvol","basis_spread","基差跨市场×低波动"),
    ("(-1)*(if_basis_csi500-if_basis)*rank(ts_mean(returns,20))","bias_spread_mom","basis_spread", "基差跨市场×动量"),

    # ── Basis Trend / Momentum Signals ─────────────────────
    ("(-1)*sign(ts_delta(if_basis_csi500,5))",           "basis_ic_trend_5d",  "basis_trend",   "IC基差5日方向"),
    ("(-1)*sign(ts_mean(if_basis_csi500,20))",           "basis_ic_sma20",     "basis_trend",   "IC基差20日均线"),
    ("(-1)*ts_zscore(if_basis_csi500,20)",               "basis_ic_zscore20",  "basis_trend",   "IC基差20日zscore"),
    ("(-1)*sign(ts_mean(if_basis_csi500,20)-ts_mean(if_basis_csi500,60))*rank(-ts_std(returns,20))", "basis_mtrend_lowvol","basis_trend_stock","基差趋势交叉×低波动"),

    # ── QVIX (Implied Vol) Factors ──────────────────────────
    ("(-1)*qvix_50",                     "iv_50",          "iv",       "50ETF隐波水平"),
    ("(-1)*qvix_300",                    "iv_300",         "iv",       "300ETF隐波水平"),
    ("(-1)*qvix_500",                    "iv_500",         "iv",       "500ETF隐波水平"),
    ("(-1)*ts_delta(qvix_50,5)",         "iv_50_trend5",   "iv_trend", "50ETF隐波5日变化"),

    # ── QVIX + Stock Attributes ────────────────────────────
    ("(-1)*qvix_50 * rank(-ts_std(returns,20))",  "iv_lowvol_50",       "iv_stock",  "50隐波×低波动"),
    ("(-1)*qvix_300 * rank(-ts_std(returns,20))", "iv_lowvol_300",      "iv_stock",  "300隐波×低波动"),
    ("(-1)*qvix_50 * rank(amount)",               "iv_volume_50",       "iv_vol",    "50隐波×成交额"),
    ("(-1)*qvix_300 * rank(amount)",              "iv_volume_300",      "iv_vol",    "300隐波×成交额"),
    ("(-1)*qvix_300 * rank(ts_mean(returns,20))", "iv_mom_300",         "iv_stock",  "300隐波×动量"),

    # ── HV-IV Spread ────────────────────────────────────────
    ("(-1)*hv_iv_spread",                               "hv_iv_raw",      "hv_iv",     "隐实波差（负=隐波较便宜）"),
    ("(-1)*ts_delta(hv_iv_spread,5)",                   "hv_iv_trend5",   "hv_iv",     "隐实波差5日变化"),
    ("(-1)*hv_iv_spread * rank(-ts_std(returns,20))",   "hv_iv_lowvol",   "hv_iv_stock","隐实波差×低波动"),
    ("(-1)*hv_iv_spread * rank(amount)",                "hv_iv_volume",   "hv_iv_vol", "隐实波差×成交额"),

    # ── PCR (Put/Call Ratio) Factors ────────────────────────
    ("(-1)*pcr_50etf",                   "pcr_50",         "pcr",       "50ETF认沽认购比"),
    ("(-1)*pcr_300etf",                  "pcr_300",        "pcr",       "300ETF认沽认购比"),
    ("(-1)*ts_delta(pcr_50etf,5)",       "pcr_50_trend5",  "pcr_trend", "50ETF PCR 5日变化"),
    ("(-1)*ts_zscore(pcr_50etf,20)",     "pcr_50_zscore20","pcr_trend", "50ETF PCR 20日zscore"),
    ("(-1)*pcr_50etf * rank(-ts_std(returns,20))",   "pcr_lowvol_50",    "pcr_stock", "50PCR×低波动"),
    ("(-1)*pcr_300etf * rank(-ts_std(returns,20))",  "pcr_lowvol_300",   "pcr_stock", "300PCR×低波动"),

    # ── Cross-Domain Combinations ──────────────────────────
    ("(-1)*(if_basis_csi500+qvix_50)*rank(-ts_std(returns,20))",   "basis_iv_lowvol","multi_stock","IC基差+50隐波×低波动"),
    ("(-1)*(if_basis_csi500+pcr_50etf)*rank(-ts_std(returns,20))", "basis_pcr_lowvol","multi_stock","IC基差+50PCR×低波动"),
    ("(-1)*(if_basis_csi500+hv_iv_spread)*rank(-ts_std(returns,20))","basis_hviv_lowvol","multi_stock","IC基差+隐实波差×低波动"),

    # ── Regime Change Factors ──────────────────────────────
    ("(-1)*sign(ts_zscore(qvix_300,20)-ts_zscore(qvix_300,60))*rank(-ts_std(returns,20))", "iv_regime_lowvol","regime_stock","隐波短vs长期变化×低波动"),
    ("(-1)*sign(ts_mean(if_basis_csi500,5)-ts_mean(if_basis_csi500,20))*rank(-ts_std(returns,20))", "basis_regime_lowvol","regime_stock","IC基差短vs长均线×低波动"),

    # ── Further Mixed Signals ──────────────────────────────
    ("(-1)*if_basis_csi500*rank(-ts_std(returns,20))*rank(ts_mean(returns,20))", "basis_lowvol_mom","mixed","IC基差×低波动×动量"),
    ("(-1)*(if_basis_csi500+qvix_300+pcr_50etf)/3*rank(-ts_std(returns,20))", "composite_risk_lowvol","mixed","综合风险指标×低波动"),
]


def load_market_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load price data with cross-asset fields merged in."""
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(REPO_ROOT / "data"))
    logger.info("Loading %s %s ~ %s ...", pool, start_date, end_date)
    t0 = time.time()
    df = dp.load_price_data(pool, start_date, end_date)
    logger.info("Loaded: %d rows, %d stocks, %d dates (%.1fs)",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique(),
                time.time() - t0)
    return df


def compute_daily_ic(factor_vals: pd.Series, fwd_ret: pd.Series) -> Optional[float]:
    """Rank IC on a single date."""
    mask = factor_vals.notna() & fwd_ret.notna()
    if mask.sum() < 15:
        return None
    try:
        ic, _ = spearmanr(factor_vals[mask], fwd_ret[mask])
        return ic if not np.isnan(ic) else None
    except Exception:
        return None


def compute_daily_ic_series(expr: str, df: pd.DataFrame, horizon: int = 5) -> Optional[pd.Series]:
    """Compute daily IC series for an expression at given horizon."""
    from qsearch.lib.expression import compute_factor_values

    try:
        factor_vals = compute_factor_values(expr, df)
    except Exception as e:
        logger.warning("  FAILED: %s — %s", expr[:60], e)
        return None

    if factor_vals is None or not isinstance(factor_vals, pd.Series):
        return None
    if factor_vals.nunique() <= 1:
        return None

    fwd_col = f"ret_{horizon}d"
    if fwd_col not in df.columns:
        df[fwd_col] = df.groupby("stock_code")["close"].pct_change(periods=-horizon).shift(-horizon)

    tmp = pd.DataFrame({
        "trade_date": df["trade_date"],
        "factor_val": factor_vals,
        "fwd_ret": df[fwd_col],
    }).dropna(subset=["factor_val", "fwd_ret"])

    daily_ics = {}
    for date, g in tmp.groupby("trade_date", sort=True):
        ic = compute_daily_ic(g["factor_val"], g["fwd_ret"])
        if ic is not None:
            daily_ics[date] = ic

    if not daily_ics:
        return None
    return pd.Series(daily_ics, index=pd.to_datetime(list(daily_ics.keys())))


def run_ic_screening(expressions, df: pd.DataFrame, horizon: int = 5,
                     rank_by: str = "ic_ir", top_n: int = 20) -> pd.DataFrame:
    """Run IC screening for a list of expressions."""
    results = []
    total = len(expressions)

    for idx, (expr, name, family, desc) in enumerate(expressions):
        logger.info("[%d/%d] %s (%s)", idx+1, total, name, family)
        t0 = time.time()
        ic_series = compute_daily_ic_series(expr, df, horizon)
        elapsed = time.time() - t0

        if ic_series is None or len(ic_series) == 0:
            continue

        ic_mean = ic_series.mean()
        ic_std = ic_series.std()
        ic_ir = ic_mean / max(ic_std, 1e-10)
        ic_pos_ratio = (ic_series > 0).mean()
        ic_sharpe = ic_mean / max(ic_std, 1e-10) * np.sqrt(252)

        results.append({
            "expression": expr,
            "name": name,
            "family": family,
            "description": desc,
            "ic_mean": ic_mean,
            "ic_std": ic_std,
            "ic_ir": ic_ir,
            "ic_pos_ratio": ic_pos_ratio,
            "ic_sharpe": ic_sharpe,
            "num_days": len(ic_series),
            "elapsed_s": round(elapsed, 2),
        })
        logger.info("  IC=%+.4f IR=%.3f Pos=%.1f%% (%d days) [%.1fs]",
                    ic_mean, ic_ir, ic_pos_ratio*100, len(ic_series), elapsed)

    if not results:
        logger.warning("No valid factors found!")
        return pd.DataFrame()

    result_df = pd.DataFrame(results)

    # Ranking
    if rank_by == "ic_mean":
        result_df["rank_score"] = result_df["ic_mean"].abs()
    elif rank_by == "ic_ir":
        result_df["rank_score"] = result_df["ic_ir"].abs()
    elif rank_by == "ic_sharpe":
        result_df["rank_score"] = result_df["ic_sharpe"].abs()
    else:
        result_df["rank_score"] = result_df["ic_ir"].abs()

    result_df = result_df.sort_values("rank_score", ascending=False).reset_index(drop=True)
    result_df["rank"] = range(1, len(result_df) + 1)
    result_df["ic_sign"] = np.sign(result_df["ic_mean"])

    return result_df


def build_combined_signal(ic_df: pd.DataFrame, df: pd.DataFrame,
                          top_k: int = 5, min_ic: float = 0.02) -> pd.DataFrame:
    """Build a combined factor signal from top-K factors with positive IC.

    Uses equal-weighted rank aggregation.
    Returns a DataFrame with daily (trade_date, stock_code, combined_signal).
    """
    from qsearch.lib.expression import compute_factor_values

    # Select top-K factors with positive IC
    candidates = ic_df[ic_df["ic_mean"] > min_ic].head(top_k)
    if len(candidates) == 0:
        logger.warning("No positive-IC factors above %.2f, using absolute IC", min_ic)
        candidates = ic_df.head(top_k).copy()
        for i, row in candidates.iterrows():
            if row["ic_mean"] < 0:
                neg_expr = f"(-1)*({row['expression']})"
                candidates.at[i, "expression"] = neg_expr
                candidates.at[i, "ic_mean"] = -row["ic_mean"]

    logger.info("Building combined signal from %d factors:", len(candidates))
    for i, row in candidates.iterrows():
        logger.info("  [%d] %s (IC=%.4f)", i+1, row["name"], row["ic_mean"])

    all_ranks = []
    for i, row in candidates.iterrows():
        try:
            fv = compute_factor_values(row["expression"], df)
            if fv is None:
                continue
            rank_df = pd.DataFrame({
                "trade_date": df["trade_date"],
                "stock_code": df["stock_code"],
                "rank_val": fv.groupby(df["trade_date"]).rank(pct=True),
            })
            all_ranks.append(rank_df.set_index(["trade_date", "stock_code"])["rank_val"])
        except Exception as e:
            logger.warning("  Failed to compute %s: %s", row["name"], e)
            continue

    if not all_ranks:
        return pd.DataFrame()

    combined = pd.concat(all_ranks, axis=1).mean(axis=1).rename("combined_signal")
    return combined.reset_index()


def compute_top_stocks(signal_df: pd.DataFrame, top_pct: float = 0.1) -> dict:
    """For each date, select top stocks."""
    results = {}
    for date in sorted(signal_df["trade_date"].unique()):
        day_data = signal_df[signal_df["trade_date"] == date].copy()
        if len(day_data) == 0:
            continue
        threshold = day_data["combined_signal"].quantile(1 - top_pct)
        top_stocks = day_data[day_data["combined_signal"] >= threshold].sort_values("combined_signal", ascending=False)

        bottom_threshold = day_data["combined_signal"].quantile(top_pct)
        bottom_stocks = day_data[day_data["combined_signal"] <= bottom_threshold].sort_values("combined_signal")

        results[date] = {
            "top_stocks": top_stocks.head(20)[["stock_code", "combined_signal"]].values.tolist(),
            "top_count": len(top_stocks),
            "bottom_stocks": bottom_stocks.head(20)[["stock_code", "combined_signal"]].values.tolist(),
        }
    return results


def get_benchmark_name(pool: str) -> str:
    mapping = {"hs300": "沪深300", "csi500": "中证500", "csi1000": "中证1000", "sz50": "上证50"}
    return mapping.get(pool, pool.upper())


def print_top_factors(result_df: pd.DataFrame, title: str = ""):
    """Print formatted table of top factors."""
    print(f"\n{'='*100}")
    print(f"  FACTOR RANKING {title}")
    print(f"{'='*100}")
    print(f"  {'Rank':>4s}  {'Name':22s}  {'IC':>8s}  {'IR':>8s}  {'Sharpe':>8s}  {'Pos%':>6s}  {'Days':>5s}  {'Family':14s}  Description")
    print(f"  {'-'*4}  {'-'*22}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*6}  {'-'*5}  {'-'*14}  -----------")
    for i, row in result_df.head(30).iterrows():
        desc_short = row["description"][:30]
        print(f"  {row['rank']:4d}  {row['name']:22s}  {row['ic_mean']:+8.4f}  {row['ic_ir']:8.3f}  {row['ic_sharpe']:8.2f}  {row['ic_pos_ratio']*100:5.1f}%  {row['num_days']:5d}  {row['family']:14s}  {desc_short}")


def print_stock_selection(selection: dict, pool: str):
    """Print latest stock picks."""
    sorted_dates = sorted(selection.keys())
    print(f"\n{'='*100}")
    print(f"  STOCK SELECTION — {pool.upper()} — Last {len(sorted_dates)} trading days")
    print(f"{'='*100}")

    for date in sorted_dates[-5:]:
        data = selection[date]
        print(f"\n  ── {date.strftime('%Y-%m-%d')} ({data['top_count']} stocks in top decile) ──")
        stocks = data["top_stocks"][:10]
        print(f"  Top picks:  ", end="")
        for s_code, s_val in stocks:
            print(f"{s_code} ", end="")
        print()

    last_date = sorted_dates[-1]
    print(f"\n  ── {last_date.strftime('%Y-%m-%d')} Bottom stocks ──")
    bottoms = selection[last_date]["bottom_stocks"][:10]
    for s_code, s_val in bottoms:
        print(f"    {s_code}: signal={s_val:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="hs300", choices=["hs300", "csi500", "csi1000", "sz50"])
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--horizon", type=int, default=5, help="Forward return horizon (days)")
    parser.add_argument("--top-n", type=int, default=30, help="Top N factors to display")
    parser.add_argument("--select-top-k", type=int, default=5, help="Top K factors for stock selection")
    parser.add_argument("--long-history", action="store_true", help="Use full available history")
    parser.add_argument("--skip-selection", action="store_true", help="Skip stock selection step")
    parser.add_argument("--output", help="Output CSV path for factor IC results")
    args = parser.parse_args()

    if args.start_date:
        start_date = args.start_date
    elif args.long_history:
        start_date = "2015-01-01"
    else:
        start_date = "2023-06-01"

    if args.end_date:
        end_date = args.end_date
    else:
        end_date = datetime.now().strftime("%Y-%m-%d")

    horizon = args.horizon
    pool = args.pool
    benchmark_name = get_benchmark_name(pool)

    logger.info("="*70)
    logger.info("Derivatives Factor Evaluation")
    logger.info(f"  Pool:     {pool} ({benchmark_name})")
    logger.info(f"  Period:   {start_date} ~ {end_date}")
    logger.info(f"  Horizon:  {horizon}d forward return")
    logger.info(f"  Factors:  {len(DERIVATIVE_EXPRESSIONS)}")
    logger.info("="*70)

    # Step 1: Load Data
    t_total = time.time()
    df = load_market_data(pool, start_date, end_date)
    if len(df) == 0:
        logger.error("No data loaded!")
        return

    # Check cross-asset data availability
    ca_cols = [c for c in df.columns if c in {
        "if_basis", "if_basis_csi500", "if_basis_csi1000", "ih_basis",
        "qvix_300", "qvix_500", "qvix_50",
        "hv_iv_spread",
        "pcr_50etf", "pcr_300etf", "pcr_500etf",
    }]
    logger.info("Cross-asset columns available: %s", ca_cols)
    for col in ca_cols:
        valid = df[col].notna().sum()
        logger.info("  %s: %d valid days", col, valid)

    # Compute forward returns
    fwd_col = f"ret_{horizon}d"
    if fwd_col not in df.columns:
        df = df.sort_values(["stock_code", "trade_date"]).copy()
        df[fwd_col] = df.groupby("stock_code")["close"].pct_change(periods=-horizon).shift(-horizon)

    logger.info("Data ready: %d rows, forward returns computed", len(df))

    # Step 2: IC Screening
    result_df = run_ic_screening(DERIVATIVE_EXPRESSIONS, df, horizon, rank_by="ic_ir")
    if result_df.empty:
        logger.error("No valid factors!")
        return

    # Step 3: Print Rankings
    print_top_factors(result_df, f"({pool}, {horizon}d, {start_date}~{end_date})")

    # Summary by family
    print(f"\n{'='*70}")
    print(f"  SUMMARY BY FACTOR FAMILY")
    print(f"{'='*70}")
    family_stats = result_df.groupby("family").agg(
        count=("ic_mean", "count"),
        mean_ic=("ic_mean", "mean"),
        mean_ic_abs=("ic_mean", lambda x: x.abs().mean()),
        best_ic=("ic_mean", "max"),
    ).sort_values("mean_ic_abs", ascending=False)
    print(f"  {'Family':16s}  {'Count':>5s}  {'Mean IC':>8s}  {'Mean |IC|':>9s}  {'Best IC':>8s}")
    print(f"  {'-'*16}  {'-'*5}  {'-'*8}  {'-'*9}  {'-'*8}")
    for fam, row in family_stats.iterrows():
        print(f"  {fam:16s}  {row['count']:5.0f}  {row['mean_ic']:+8.4f}  {row['mean_ic_abs']:9.4f}  {row['best_ic']:+8.4f}")

    # Save results
    output_path = args.output or str(OUTPUT_DIR / f"derivatives_factors_{pool}.csv")
    result_df.to_csv(output_path, index=False)
    logger.info("Results saved to %s", output_path)

    # Save JSON summary
    summary = {
        "pool": pool,
        "period": f"{start_date}~{end_date}",
        "horizon": horizon,
        "total_factors": len(result_df),
        "top_factors": result_df.head(10)[["name", "ic_mean", "ic_ir", "ic_sharpe", "family"]].to_dict("records"),
    }
    summary_path = OUTPUT_DIR / f"derivatives_summary_{pool}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Summary saved to %s", summary_path)

    # Step 4: Stock Selection
    if not args.skip_selection and len(result_df) >= 3:
        logger.info("\n" + "="*70)
        logger.info("BUILDING COMBINED SIGNAL & SELECTING STOCKS")
        logger.info("="*70)

        signal_df = build_combined_signal(result_df, df, top_k=args.select_top_k)
        if len(signal_df) > 0:
            selection = compute_top_stocks(signal_df, top_pct=0.1)
            print_stock_selection(selection, pool)

            sel_path = OUTPUT_DIR / f"derivatives_selection_{pool}.csv"
            signal_df.to_csv(sel_path, index=False)
            logger.info("Selection saved to %s", sel_path)

    elapsed = time.time() - t_total
    logger.info(f"\nTotal time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
