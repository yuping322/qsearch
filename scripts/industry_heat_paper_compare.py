#!/usr/bin/env python3
"""
Industry Heat — v3 vs v4 Paper Trade Comparison.

Compares the two live variants side by side:
  v3 (tradable_diffusion_v3):  high-conviction gate, Sharpe 3.27
  v4 (tradable_diffusion_v4):  multi-tier regime + flow_ratio + resid_mom, 76% activation

Produces:
  1. Signal date overlap rate
  2. Stock-level Jaccard similarity on overlap days
  3. Return correlation
  4. Monthly performance comparison
  5. Regime-specific performance breakdown

Usage:
  PYTHONPATH=short_alpha_admission_system/src:scripts ./scripts/industry_heat_paper_compare.py
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "short_alpha_admission_system" / "src"))

from industry_heat_v3_research import (
    build_panel, strategy_baseline, strategy_v4_regime, strategy_v8_v4_v1_v2,
    backtest_v3, metrics,
)

OUT = ROOT / "output" / "industry_heat_v3_comprehensive"


def main() -> int:
    ap = argparse.ArgumentParser(description="Industry Heat v3 vs v4 paper comparison")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--cost-bps", type=float, default=15.0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    print(f"Paper Comparison: Industry Heat v3 vs v4")
    print(f"  Period: {args.start} -> {args.end}")
    print(f"  Cost: {args.cost_bps}bps rt")

    panel = build_panel(ROOT, args.start, args.end, "csi1000")
    if panel.empty:
        print("ERROR: empty panel")
        return 1
    print(f"  Panel: {len(panel):,} rows, {panel['trade_date'].nunique()} dates, {panel['stock_code'].nunique()} codes")

    sig_v3 = strategy_baseline(panel)
    sig_v4 = strategy_v4_regime(panel)
    sig_v8 = strategy_v8_v4_v1_v2(panel)

    daily_v3 = backtest_v3(sig_v3, panel, cost_bps=args.cost_bps)
    daily_v4 = backtest_v3(sig_v4, panel, cost_bps=args.cost_bps)
    daily_v8 = backtest_v3(sig_v8, panel, cost_bps=args.cost_bps)

    m_v3 = metrics(daily_v3["net_ret"])
    m_v4 = metrics(daily_v4["net_ret"])
    m_v8 = metrics(daily_v8["net_ret"])

    # ── 1. Date overlap ──
    v3_dates = set(daily_v3["signal_date"])
    v4_dates = set(daily_v4["signal_date"])
    v8_dates = set(daily_v8["signal_date"])

    v3v4_common = v3_dates & v4_dates
    v3v8_common = v3_dates & v8_dates
    v4v8_common = v4_dates & v8_dates

    print(f"\n{'=' * 60}")
    print("1. SIGNAL DATE OVERLAP")
    print(f"{'=' * 60}")
    print(f"  v3 (baseline): {len(v3_dates)} signal dates")
    print(f"  v4 (regime):   {len(v4_dates)} signal dates")
    print(f"  v8 (v4+v1+v2): {len(v8_dates)} signal dates")
    print(f"  v3 ∩ v4:   {len(v3v4_common)} ({len(v3v4_common) / max(len(v3_dates | v4_dates), 1) * 100:.1f}% union)")
    print(f"  v3 ∩ v8:   {len(v3v8_common)} ({len(v3v8_common) / max(len(v3_dates | v8_dates), 1) * 100:.1f}% union)")
    print(f"  v4 ∩ v8:   {len(v4v8_common)} ({len(v4v8_common) / max(len(v4_dates | v8_dates), 1) * 100:.1f}% union)")
    print(f"  Only v4: {len(v4_dates - v3_dates)}, Only v3: {len(v3_dates - v4_dates)}")

    # ── 2. Stock overlap on common dates (Jaccard) ──
    sig_v3["signal_date"] = sig_v3["trade_date"]
    sig_v4["signal_date"] = sig_v4["trade_date"]
    sig_v8["signal_date"] = sig_v8["trade_date"]

    jaccards_v3v4, jaccards_v3v8 = [], []
    for d in sorted(v3v4_common):
        s3 = set(sig_v3[sig_v3["signal_date"] == d]["stock_code"])
        s4 = set(sig_v4[sig_v4["signal_date"] == d]["stock_code"])
        if s3 and s4:
            jaccards_v3v4.append(len(s3 & s4) / len(s3 | s4))
    for d in sorted(v3v8_common):
        s3 = set(sig_v3[sig_v3["signal_date"] == d]["stock_code"])
        s8 = set(sig_v8[sig_v8["signal_date"] == d]["stock_code"])
        if s3 and s8:
            jaccards_v3v8.append(len(s3 & s8) / len(s3 | s8))

    print(f"\n{'=' * 60}")
    print("2. STOCK-LEVEL OVERLAP (Jaccard)")
    print(f"{'=' * 60}")
    if jaccards_v3v4:
        print(f"  v3 vs v4: mean J={np.mean(jaccards_v3v4):.3f}, median={np.median(jaccards_v3v4):.3f}, n={len(jaccards_v3v4)}")
    if jaccards_v3v8:
        print(f"  v3 vs v8: mean J={np.mean(jaccards_v3v8):.3f}, median={np.median(jaccards_v3v8):.3f}, n={len(jaccards_v3v8)}")

    # ── 3. Return correlation ──
    common_v3v4 = daily_v3.set_index("signal_date").join(
        daily_v4.set_index("signal_date"), how="inner", lsuffix="_v3", rsuffix="_v4"
    )
    common_v3v8 = daily_v3.set_index("signal_date").join(
        daily_v8.set_index("signal_date"), how="inner", lsuffix="_v3", rsuffix="_v8"
    )
    common_v4v8 = daily_v4.set_index("signal_date").join(
        daily_v8.set_index("signal_date"), how="inner", lsuffix="_v4", rsuffix="_v8"
    )

    print(f"\n{'=' * 60}")
    print("3. RETURN CORRELATION")
    print(f"{'=' * 60}")
    if len(common_v3v4) > 1:
        r = common_v3v4["net_ret_v3"].corr(common_v3v4["net_ret_v4"])
        print(f"  v3 vs v4 (common dates, n={len(common_v3v4)}): {r:.4f}")
    if len(common_v3v8) > 1:
        r = common_v3v8["net_ret_v3"].corr(common_v3v8["net_ret_v8"])
        print(f"  v3 vs v8 (common dates, n={len(common_v3v8)}): {r:.4f}")
    if len(common_v4v8) > 1:
        r = common_v4v8["net_ret_v4"].corr(common_v4v8["net_ret_v8"])
        print(f"  v4 vs v8 (common dates, n={len(common_v4v8)}): {r:.4f}")

    # ── 4. V4 performance by regime tier ──
    regime_counts = panel.drop_duplicates("trade_date")[["trade_date", "gate_count"]].set_index("trade_date")
    v4_aligned = daily_v4.set_index("signal_date").join(regime_counts, how="left")

    print(f"\n{'=' * 60}")
    print("4. V4 PERFORMANCE BY REGIME TIER")
    print(f"{'=' * 60}")
    for gc in [3, 2, 1]:
        sub = v4_aligned[v4_aligned["gate_count"] == gc]
        if len(sub) > 1:
            m = metrics(sub["net_ret"])
            print(f"  gate_count={gc}: n={m['n_days']}, Sharpe={m['sharpe']:.3f}, Ret={m['total_return'] * 100:.1f}%, DD={m['max_drawdown'] * 100:.1f}%")

    # ── 5. Monthly comparison ──
    print(f"\n{'=' * 60}")
    print("5. MONTHLY COMPARISON")
    print(f"{'=' * 60}")

    v3_monthly = daily_v3.copy()
    v3_monthly["month"] = pd.to_datetime(v3_monthly["signal_date"]).dt.to_period("M")
    v3_monthly = v3_monthly.groupby("month")["net_ret"].sum()

    v4_monthly = daily_v4.copy()
    v4_monthly["month"] = pd.to_datetime(v4_monthly["signal_date"]).dt.to_period("M")
    v4_monthly = v4_monthly.groupby("month")["net_ret"].sum()

    monthly_compare = pd.DataFrame({"v3": v3_monthly, "v4": v4_monthly}).fillna(0)
    monthly_compare["v3_win_month"] = monthly_compare["v3"] > monthly_compare["v4"]
    print(f"  v3 wins months: {monthly_compare['v3_win_month'].sum()}/{len(monthly_compare)} ({monthly_compare['v3_win_month'].mean() * 100:.0f}%)")
    print(f"  v3 positive months: {(monthly_compare['v3'] > 0).sum()}/{len(monthly_compare)}")
    print(f"  v4 positive months: {(monthly_compare['v4'] > 0).sum()}/{len(monthly_compare)}")
    print(f"\n  Top 5 v3 months:")
    print(monthly_compare.nlargest(5, "v3")[["v3", "v4"]].to_string())
    print(f"\n  Top 5 v4 months:")
    print(monthly_compare.nlargest(5, "v4")[["v4", "v3"]].to_string())

    # ── 6. Summary ──
    print(f"\n{'=' * 60}")
    print("6. SUMMARY")
    print(f"{'=' * 60}")
    print(f"  {'Metric':<30} {'v3_baseline':<15} {'v4_regime':<15} {'v8_v4v1v2':<15}")
    print(f"  {'-' * 30} {'-' * 15} {'-' * 15} {'-' * 15}")
    print(f"  {'Sharpe':<30} {m_v3['sharpe']:<15.3f} {m_v4['sharpe']:<15.3f} {m_v8['sharpe']:<15.3f}")
    print(f"  {'Total Return':<30} {m_v3['total_return'] * 100:<15.1f}% {m_v4['total_return'] * 100:<15.1f}% {m_v8['total_return'] * 100:<15.1f}%")
    print(f"  {'Max DD':<30} {m_v3['max_drawdown'] * 100:<15.1f}% {m_v4['max_drawdown'] * 100:<15.1f}% {m_v8['max_drawdown'] * 100:<15.1f}%")
    print(f"  {'Signal Days':<30} {m_v3['n_days']:<15} {m_v4['n_days']:<15} {m_v8['n_days']:<15}")
    print(f"  {'Win Rate':<30} {m_v3['win_rate']:<15.3f} {m_v4['win_rate']:<15.3f} {m_v8['win_rate']:<15.3f}")
    print(f"  {'Mean Daily Ret':<30} {m_v3['mean'] * 100:<15.4f}% {m_v4['mean'] * 100:<15.4f}% {m_v8['mean'] * 100:<15.4f}%")

    # Save monthly comparison
    monthly_compare.to_csv(OUT / "monthly_comparison_v3_v4.csv")
    print(f"\n  Monthly data saved to {OUT}/monthly_comparison_v3_v4.csv")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
