#!/usr/bin/env python3
"""Cross-asset factor cross-correlation & redundancy analysis.

Loads top factors from screening, computes pairwise daily IC correlations,
clusters redundant factors, and identifies top non-redundant candidates.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cross_asset_correlation")

from qsearch.lib.expression import compute_factor_values


def load_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir="data")
    logger.info("Loading %s %s ~ %s ...", pool, start_date, end_date)
    t0 = time.time()
    df = dp.load_price_data(pool, start_date, end_date)
    logger.info("Loaded: %d rows, %d stocks, %d dates (%.1fs)",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique(),
                time.time() - t0)
    return df


def compute_daily_ic(factor_vals: pd.Series, fwd_ret: pd.Series) -> float | None:
    mask = factor_vals.notna() & fwd_ret.notna()
    if mask.sum() < 10:
        return None
    try:
        ic, _ = spearmanr(factor_vals[mask], fwd_ret[mask])
        return ic if not np.isnan(ic) else None
    except Exception:
        return None


def compute_daily_ic_series(expr: str, df: pd.DataFrame, horizon: int = 5) -> pd.Series:
    """Compute daily IC series for an expression at given horizon."""
    try:
        factor_vals = compute_factor_values(expr, df)
    except Exception:
        return pd.Series(dtype=float)
    if factor_vals is None or not isinstance(factor_vals, pd.Series):
        return pd.Series(dtype=float)
    if factor_vals.nunique() <= 1:
        return pd.Series(dtype=float)

    fwd_col = f"ret_{horizon}d"
    tmp = df[["trade_date"]].copy()
    tmp["factor_val"] = factor_vals
    tmp["fwd_ret"] = df[fwd_col]
    tmp = tmp.dropna(subset=["factor_val", "fwd_ret"])

    daily_ics = []
    dates = []
    for date, g in tmp.groupby("trade_date", sort=True):
        ic = compute_daily_ic(g["factor_val"], g["fwd_ret"])
        if ic is not None:
            daily_ics.append(ic)
            dates.append(date)

    return pd.Series(daily_ics, index=pd.to_datetime(dates))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="hs300", choices=["hs300", "csi500", "csi1000"])
    parser.add_argument("--start-date", default="2015-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--output")
    parser.add_argument("--screen-results", help="CSV from screen_cross_asset_factors.py")
    args = parser.parse_args()

    if args.screen_results:
        screen_df = pd.read_csv(args.screen_results)
        # Get top N expressions by mean |IC|
        top_exprs = (
            screen_df.groupby("expression")["mean_ic_abs"]
            .mean()
            .sort_values(ascending=False)
            .head(args.top_n)
        )
        expressions = list(top_exprs.index)
        logger.info("Using top %d expressions from screen results", len(expressions))
        print(f"\n  Top {len(expressions)} expressions from screening:")
        for i, expr in enumerate(expressions):
            print(f"  [{i+1:2d}] IC={top_exprs[expr]:.4f}  {expr}")
    else:
        # Fallback: hardcoded top candidates
        expressions = [
            "rank(amount)",
            "rank(-ts_std(returns,20))",
            "rank(ts_mean(returns,20))",
            "(-1)*qvix_50*rank(amount)",
            "(-1)*qvix_300*rank(-ts_std(returns,20))",
            "(-1)*qvix_300*rank(amount)",
            "(-1) * if_basis_csi500 * rank(amount)",
            "(-1)*(if_basis-if_basis_csi500)*rank(amount)",
            "(-1)*(if_basis-if_basis_csi500)*rank(-ts_std(returns,20))",
            "(-1)*qvix_50*rank(-ts_std(returns,20))",
            "(-1)*(if_basis-ih_basis)*rank(-ts_std(returns,20))",
            "(-1) * if_basis * rank(adv20)",
            "(-1) * if_basis_csi500 * rank(-ts_std(returns, 20))",
            "(-1) * ts_zscore(qvix_500, 20) * rank(-ts_std(returns, 20))",
            "(-1) * if_basis * rank(amount)",
            "(-1) * ih_basis * rank(-ts_std(returns, 20))",
            "(-1) * if_basis * rank(ts_mean(returns, 20))",
            "(-1) * if_basis_csi500 * sign(ts_mean(returns, 20))",
            "(-1)*sign(ts_mean(if_basis,20)-ts_mean(if_basis,60))*rank(-ts_std(returns,20))",
            "(-1)*sign(ts_zscore(qvix_300,20)-ts_zscore(qvix_300,60))*rank(-ts_std(returns,20))",
        ]

    # Load data with forward returns
    df = load_data(args.pool, args.start_date, args.end_date)
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    fwd_col = f"ret_{args.horizon}d"
    if fwd_col not in df.columns:
        df[fwd_col] = df.groupby("stock_code")["close"].pct_change(periods=-args.horizon).shift(-args.horizon)

    # Compute daily IC series for each expression
    logger.info("Computing daily IC for %d expressions (5d horizon)...", len(expressions))
    ic_series = {}
    for expr in expressions:
        series = compute_daily_ic_series(expr, df, args.horizon)
        if len(series) > 0:
            ic_series[expr] = series
            logger.info("  %s: %.4f (±%.4f), %d days",
                        expr[:60], series.mean(), series.std(), len(series))

    if len(ic_series) < 3:
        logger.error("Too few valid expressions")
        return

    # Build correlation matrix
    ic_df = pd.DataFrame(ic_series)
    corr = ic_df.corr(method="spearman")

    print(f"\n{'='*80}")
    print(f"  PAIRWISE IC CORRELATION ({args.pool}, {args.horizon}d)")
    print(f"{'='*80}")
    print(f"\n  Correlation matrix ({len(corr)} expressions):")
    print(f"  {'Expr':>4s}", end="")
    for j in range(len(corr)):
        print(f"  {j+1:>6d}", end="")
    print()
    for i, expr in enumerate(corr.index):
        print(f"  [{i+1:>2d}]", end="")
        for j in range(len(corr)):
            print(f"  {corr.iloc[i,j]:6.3f}", end="")
        print(f"    {expr[:50]}")

    # Summary: high-correlation pairs
    print(f"\n{'='*80}")
    print(f"  HIGH-CORRELATION PAIRS (|rho| > 0.7)")
    print(f"{'='*80}")
    high_pairs = []
    for i in range(len(corr.index)):
        for j in range(i+1, len(corr.columns)):
            val = corr.iloc[i, j]
            if abs(val) > 0.7:
                high_pairs.append((i, j, val, corr.index[i], corr.columns[j]))
    if high_pairs:
        for i, j, val, ei, ej in sorted(high_pairs, key=lambda x: -abs(x[2])):
            print(f"  [{i+1}] {ei:55s}  ↔  [{j+1}] {ej:55s}  ρ={val:.3f}")
    else:
        print("  None found")

    # Check which cross-asset factors add value beyond baseline
    print(f"\n{'='*80}")
    print(f"  INCREMENTAL VALUE OVER BASELINES")
    print(f"{'='*80}")
    baselines = ["rank(amount)", "rank(-ts_std(returns,20))", "rank(ts_mean(returns,20))"]
    available_baselines = [b for b in baselines if b in corr.index]
    other_exprs = [e for e in corr.index if e not in available_baselines]

    if available_baselines:
        # For each other expression, find its correlation to the nearest baseline
        for expr in other_exprs:
            max_corr_with_baseline = max(abs(corr.loc[expr, b]) for b in available_baselines)
            ic_val = ic_series[expr].mean()
            print(f"  {expr:55s}  IC={ic_val:+.4f}  max_corr_with_baseline={max_corr_with_baseline:.3f}")

    # Clustering: average linkage based on 1 - |corr|
    print(f"\n{'='*80}")
    print(f"  NON-REDUNDANT CANDIDATE FACTORS")
    print(f"{'='*80}")

    # Simple greedy selection: start with best IC, then add factors with low max correlation
    sorted_exprs = sorted(ic_series, key=lambda e: abs(ic_series[e].mean()), reverse=True)
    selected = [sorted_exprs[0]]
    for expr in sorted_exprs[1:]:
        if expr in selected:
            continue
        max_corr_with_selected = max(abs(corr.loc[expr, s]) for s in selected if expr != s and s in corr.columns)
        if max_corr_with_selected < 0.70:
            selected.append(expr)

    print(f"\n  Greedy selection (|ρ| < 0.70 threshold): {len(selected)} factors")
    for i, expr in enumerate(selected):
        ic_m = ic_series[expr].mean()
        ic_ir = ic_m / max(ic_series[expr].std(), 1e-8)
        print(f"  [{i+1}] IC={ic_m:+.4f} IR={ic_ir:.3f}  {expr}")

    if args.output:
        corr.to_csv(args.output)
        logger.info("Saved correlation matrix to %s", args.output)

    # Summary
    print(f"\n{'='*80}")
    print(f"  SUMMARY — {args.pool} {args.horizon}d")
    print(f"{'='*80}")
    print(f"  Expressions analyzed: {len(ic_series)}")
    print(f"  Non-redundant subset: {len(selected)}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
