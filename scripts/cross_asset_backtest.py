#!/usr/bin/env python3
"""Standalone backtest for cross-asset derived factors.

Loads price data via DataProvider (which auto-merges cross-asset fields),
computes factor values, and runs a multi-period backtest.

Usage:
    .venv/bin/python scripts/cross_asset_backtest.py \\
        --pool csi500 \\
        --expression "(-1)*qvix_300*rank(-ts_std(returns,20))" \\
        --horizons 1 5 10 20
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
logger = logging.getLogger("cross_asset_backtest")

from qsearch.lib.expression import compute_factor_values


def load_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir="data")
    logger.info("Loading %s %s ~ %s ...", pool, start_date, end_date)
    t0 = time.time()
    df = dp.load_price_data(pool, start_date, end_date)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    logger.info("Loaded: %d rows, %d stocks, %d dates (%.1fs)",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique(),
                time.time() - t0)
    cross_cols = [c for c in df.columns if c.startswith(("if_","ih_","qvix_","pcr_","hv_","iv_","rv_"))]
    logger.info("Cross-asset columns present: %s", cross_cols)
    return df


def compute_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    for h in horizons:
        col = f"ret_{h}d"
        if col not in df.columns:
            df[col] = df.groupby("stock_code")["close"].pct_change(periods=-h).shift(-h)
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


def long_short_return(factor_vals: pd.Series, fwd_ret: pd.Series, n_groups: int = 5) -> float | None:
    """Long top quintile, short bottom quintile, equal-weighted return spread."""
    mask = factor_vals.notna() & fwd_ret.notna()
    if mask.sum() < 20:
        return None
    vals = factor_vals[mask]
    rets = fwd_ret[mask]
    q = vals.rank(pct=True)
    top = rets[q > 0.8].mean()
    bot = rets[q < 0.2].mean()
    if pd.isna(top) or pd.isna(bot):
        return None
    return float(top - bot)


def run_backtest(df: pd.DataFrame, expression: str, horizons: list[int]) -> dict:
    """Full backtest: daily IC + long-short returns + time series."""
    logger.info("Computing factor: %s", expression)
    t0 = time.time()
    factor_vals = compute_factor_values(expression, df)
    if factor_vals is None or not isinstance(factor_vals, pd.Series):
        return {"error": "Factor computation failed"}
    logger.info("Factor computed (%.1fs): %d values, %.1f unique",
                time.time() - t0, len(factor_vals), factor_vals.nunique())

    if factor_vals.nunique() <= 1:
        return {"error": "Constant factor — no signal"}

    results = {}
    for h in horizons:
        fwd_col = f"ret_{h}d"
        tmp = df[["trade_date"]].copy()
        tmp["factor"] = factor_vals
        tmp["fwd_ret"] = df[fwd_col]

        daily_ic = {}
        daily_ls = {}
        for date, g in tmp.groupby("trade_date", sort=True):
            ic = compute_daily_ic(g["factor"], g["fwd_ret"])
            if ic is not None:
                daily_ic[date] = ic
            ls = long_short_return(g["factor"], g["fwd_ret"])
            if ls is not None:
                daily_ls[date] = ls

        ic_s = pd.Series(daily_ic)
        ls_s = pd.Series(daily_ls)

        if len(ic_s) < 20:
            results[f"{h}d"] = {"error": f"Insufficient data: {len(ic_s)} days"}
            continue

        results[f"{h}d"] = {
            "n_days": len(ic_s),
            "mean_ic": round(float(ic_s.mean()), 5),
            "std_ic": round(float(ic_s.std()), 5),
            "ic_ir": round(float(ic_s.mean() / max(ic_s.std(), 1e-8)), 3),
            "pos_pct": round(float((ic_s > 0).mean()), 3),
            "t_stat": round(float(ic_s.mean() / (ic_s.std() / np.sqrt(len(ic_s)))), 3),
            "mean_ls": round(float(ls_s.mean()), 6) if len(ls_s) > 0 else None,
            "std_ls": round(float(ls_s.std()), 6) if len(ls_s) > 0 else None,
            "ls_ir": round(float(ls_s.mean() / max(ls_s.std(), 1e-8)), 3) if len(ls_s) > 0 else None,
            "ls_winrate": round(float((ls_s > 0).mean()), 3) if len(ls_s) > 0 else None,
        }

    return results


def print_results(results: dict, expression: str):
    print(f"\n{'='*80}")
    print(f"  BACKTEST RESULTS")
    print(f"  Factor: {expression}")
    print(f"{'='*80}")
    for horizon, r in sorted(results.items()):
        if "error" in r:
            print(f"  {horizon}: ERROR — {r['error']}")
            continue
        print(f"\n  {horizon} — {r['n_days']} trading days")
        print(f"  {'IC':>10s} {'IR':>6s} {'Pos%':>6s} {'t-stat':>7s}  |  {'LS Ret':>10s} {'LS IR':>6s} {'LS Win%':>7s}")
        print(f"  {'-'*10} {'-'*6} {'-'*6} {'-'*7}  |  {'-'*10} {'-'*6} {'-'*7}")
        print(f"  {r['mean_ic']:+10.4f} {r['ic_ir']:6.2f} {r['pos_pct']:5.0%} {r['t_stat']:+7.1f}  |  ", end="")
        if r.get('mean_ls') is not None:
            print(f"{r['mean_ls']:+10.4f} {r['ls_ir']:6.2f} {r['ls_winrate']:5.0%}")
        else:
            print(f"{'N/A':>10s}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500", choices=["hs300", "csi500", "csi1000"])
    parser.add_argument("--expression", required=True)
    parser.add_argument("--start-date", default="2015-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--output")
    args = parser.parse_args()

    df = load_data(args.pool, args.start_date, args.end_date)
    df = compute_forward_returns(df, args.horizons)

    results = run_backtest(df, args.expression, args.horizons)
    print_results(results, args.expression)

    if args.output:
        import json
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Saved to %s", args.output)


if __name__ == "__main__":
    main()
