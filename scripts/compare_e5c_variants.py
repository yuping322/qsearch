#!/usr/bin/env python3
"""Compare all E5c factor variants using OHLCV-only factors.

方向一: Runs all 17 variants against the same factor-computed panel,
compares daily LS returns, IC, and turnover characteristics.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "short_alpha_admission_system" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from short_alpha_admission.strategies.e5c import (
    _compute_embedded_factors,
    _apply_variant_scoring,
    VARIANTS,
    factor_cross_sectional_zscore,
)
from short_alpha_admission.market_data.local_tushare import LocalTushareProvider
from short_alpha_admission.market_data.contracts import DataRequest

DATA_ROOT = "/Users/yuping/Downloads/git"
START = "2021-01-04"
END = "2026-06-12"
TOP_PCT = 0.25
HOLD_DAYS = [3, 5, 10]


def load_and_compute():
    """Load raw data and compute embedded factors once."""
    provider = LocalTushareProvider(DATA_ROOT)
    lb_start = "2020-10-01"
    request = DataRequest.build(start=lb_start, end=END)
    daily = provider.read("stock_daily", request)
    if daily.empty:
        raise RuntimeError("stock_daily empty")
    print(f"Loaded {len(daily):,} rows, {daily.trade_date.nunique()} dates, "
          f"{daily.stock_code.nunique()} stocks")
    panel = _compute_embedded_factors(daily)
    # clip to evaluation period
    panel = panel[panel["trade_date"] >= START].copy()
    print(f"Factor panel: {len(panel):,} rows, {panel.trade_date.nunique()} dates")
    return panel


def add_forward_column(panel: pd.DataFrame, horizon: int, col_name: str = "fwd_ret") -> None:
    """Add forward return column to panel in-place."""
    panel.sort_values(["stock_code", "trade_date"], inplace=True)
    fwd = panel.groupby("stock_code")["close"].transform(
        lambda x: x.shift(-horizon) / x - 1
    )
    panel[col_name] = fwd


def daily_ls_ic(score: pd.Series, panel: pd.DataFrame, fwd_column: str,
                top_pct: float) -> pd.DataFrame:
    """Daily long-short return and IC for a score series.

    Uses panel's trade_date and stock_code for proper alignment.
    """
    aligned = panel[["trade_date", "stock_code"]].copy()
    aligned["score"] = score.values
    aligned["fwd"] = panel[fwd_column].values
    rows = []
    for dt, grp in aligned.groupby("trade_date", sort=True):
        grp = grp.dropna(subset=["score", "fwd"])
        if len(grp) < 30:
            continue
        q = grp["score"].rank(method="first", pct=True)
        top = grp["fwd"][q >= 1 - top_pct].mean()
        bot = grp["fwd"][q <= top_pct].mean()
        ls_ret = top - bot
        rank_corr = grp["score"].rank().corr(grp["fwd"].rank())
        rows.append({"trade_date": dt, "ls_ret": ls_ret,
                      "ic": rank_corr if pd.notna(rank_corr) else 0.0,
                      "n": len(grp)})
    result = pd.DataFrame(rows)
    return result.set_index("trade_date") if not result.empty else pd.DataFrame()


def summary(perf: pd.DataFrame) -> dict:
    if perf.empty:
        return {"n_days": 0, "mean_ls": 0.0, "sharpe": 0.0, "win_rate": 0.0,
                "mean_ic": 0.0, "ic_sharpe": 0.0, "max_dd": 0.0,
                "total_ls": 0.0}
    ls = perf["ls_ret"].dropna().astype(float)
    ic = perf["ic"].dropna().astype(float)
    if ls.empty:
        return {"n_days": 0, "mean_ls": 0.0, "sharpe": 0.0, "win_rate": 0.0,
                "mean_ic": 0.0, "ic_sharpe": 0.0, "max_dd": 0.0,
                "total_ls": 0.0}
    cum = (1 + ls).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    return {
        "n_days": len(ls),
        "mean_ls": float(ls.mean()),
        "sharpe": float(ls.mean() / ls.std() * (252**0.5)) if ls.std() > 0 else 0.0,
        "win_rate": float((ls > 0).mean()),
        "mean_ic": float(ic.mean()),
        "ic_sharpe": float(ic.mean() / ic.std() * (252**0.5)) if ic.std() > 0 else 0.0,
        "max_dd": float(dd),
        "total_ls": float(ls.sum()),
    }


def main():
    t0 = time.time()
    print("Loading data and computing factors...")
    panel = load_and_compute()
    print(f"Data ready in {time.time()-t0:.1f}s")

    # Determine which variants have all required factor columns
    factor_cols = set(panel.columns)
    viable = []
    for vname in sorted(VARIANTS):
        cfg = VARIANTS[vname]
        needed = set(cfg.get("gate_factors", []) + cfg.get("alpha_factors", [])
                     + cfg.get("extra_factors", []))
        missing = needed - factor_cols
        if missing:
            print(f"  {vname}: skipping — missing factors: {missing}")
        else:
            viable.append(vname)

    print(f"\nComparing {len(viable)}/{len(VARIANTS)} viable variants\n")

    # For each variant and each hold period
    all_rows = []
    # Pre-allocate a dict of fwd columns so we don't recompute
    fwd_cols = {}
    for hold in HOLD_DAYS:
        col = f"fwd_{hold}d"
        add_forward_column(panel, hold, col)
        fwd_cols[hold] = col
    for hold in HOLD_DAYS:
        fwd_col = fwd_cols[hold]
        print(f"\n{'='*60}")
        print(f"Hold days: {hold}")
        print(f"{'='*60}")
        header = f"{'Variant':<28} {'Sharpe':>7} {'IC':>7} {'IC_Sharpe':>9} {'WR':>5} {'nDays':>6}"
        print(header)
        print("-" * len(header))
        for vname in viable:
            score = _apply_variant_scoring(panel, vname)
            perf = daily_ls_ic(score, panel, fwd_col, TOP_PCT)
            s = summary(perf)
            all_rows.append({
                "variant": vname,
                "hold_days": hold,
                **s,
            })
            if s["n_days"] > 0:
                print(f"{vname:<28} {s['sharpe']:>7.2f} {s['mean_ic']:>7.4f} "
                      f"{s['ic_sharpe']:>9.2f} {s['win_rate']:>5.2f} "
                      f"{s['n_days']:>6}")

    # Rank by Sharpe across hold periods
    result = pd.DataFrame(all_rows)
    out_path = ROOT / "output" / "short_alpha_review" / "e5c_variant_comparison.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)

    # Print best per hold period
    print(f"\n{'='*60}")
    print("Best variant per hold period (by Sharpe):")
    for hold in HOLD_DAYS:
        sub = result[result["hold_days"] == hold].sort_values("sharpe", ascending=False)
        if not sub.empty:
            best = sub.iloc[0]
            print(f"  Hold {hold}d: {best['variant']:<24} "
                  f"Sharpe {best['sharpe']:.2f} IC {best['mean_ic']:.4f}")

    # Rank overall across all periods (mean rank)
    result["sharpe_rank"] = result.groupby("hold_days")["sharpe"].rank(ascending=False)
    overall = result.groupby("variant")["sharpe_rank"].mean().sort_values()
    print(f"\nOverall ranking (lower avg rank = better across all hold periods):")
    for variant, rank in overall.items():
        print(f"  {variant:<28} avg_rank={rank:.2f}")

    print(f"\nResults saved to {out_path}")
    print(f"Total time: {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
