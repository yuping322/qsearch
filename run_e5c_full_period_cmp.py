#!/usr/bin/env python3
"""E5c full-period variant comparison — 2021-01 to 2026-07, top 8 variants only.

Loads data once, computes factors once, evaluates each variant across the full
5.5-year period with per-regime and per-year breakdown.

Usage:
    python3 run_e5c_full_period_cmp.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "short_alpha_admission_system" / "src"))

from short_alpha_admission.market_data import local_provider_from_config
from short_alpha_admission.market_data.contracts import DataRequest
from short_alpha_admission.data import zscore
from short_alpha_admission.strategies.e5c import (
    VARIANTS,
    _load_raw_data,
    _compute_embedded_factors,
    _apply_variant_scoring,
    _resolve_regime_variant,
    regime_detect_fallback,
    _industry_neutralise,
    _load_industry,
)

ROOT = Path(".")
PROJECT_ROOT = Path("short_alpha_admission_system")
START = "2021-01-01"
END = "2026-07-10"
TOP_PCT = 0.25
MAX_TOP_N = 50
OUTPUT_ROOT = Path("output/short_alpha_review/runs")

# Top 8 variants from 2024-2025 comparison, plus baseline + regime-aware
TARGET_VARIANTS = [
    # Top performers from 2024-2025 comparison
    "s4_value_trend",       # pure alpha: pb_inv+high_pct_52w+vwap_ratio+mom_10
    "s2_multisource",       # mom_10+high_pct_52w gate + ic_sma20+pb_inv+vwap alpha
    "value_plus",           # #1 (Sharpe 15.49): value gate + vwap alpha
    "value_momentum_gate",  # value+Mom gate
    "value_plus_pure",      # stock_daily-only value
    "vwap_momentum",        # vwap_ratio+ mom_ic gate

    # Weight / gate ratio experiments
    "e2_gate",              # lowvol_ic + vol_ic gate
    "e6_gate",              # iv_lowvol_50 + mtrend_lowvol gate
    "e6_gate_60_40",        # e6 gate 60/40
    "e6_gate_40_60",        # e6 gate 40/60
    "e6_plus_extra",        # e6 + A+ extra factors
    "e6_s4_hybrid",         # e6 gate + S4 alpha
    "value_gate_80_20",     # value gate 80/20
    "value_gate_40_60",     # value gate 40/60
    "weight_equal",         # 1/3 equal-weight
    "weight_50_25_25",      # 50/25/25 weight

    # A+ factor variants
    "a_plus",               # default gate + A+ alpha factors
    "a_plus_ps",            # A+ + ps_inv (should = a_plus)
    "mom_lowvol_defensive", # defensive: gate + turnover_reverse alpha
    "e5c_s2_hybrid",        # s2 gate + e5c alpha

    # Industry variants (requires industry_pit data)
    "industry_neutral",     # fully industry-neutralised (all factors)
    "industry_gate_only",   # gate factors only industry-neutralised

    # Baselines
    "value_gate",           # value gate baseline
    "e5c",                  # default baseline

    # New variants v4 (方向一): added 2026-07-15
    "value_trend_hybrid",   # value gate + trend alpha (high_pct_52w)
    "alpha_blend",          # pure alpha blend: pb_inv+vwap+ic_sma20+turnover+high_pct_52w
    "s4_boosted",           # S4 value trend + ic_sma20 boost
    "value_heavy",          # heavy value gate 60/40
    "alpha_concentrated",   # max alpha: gate 20/80, strongest alpha emphasis

    # 方向一 new variants (2026-07-15): pe_inv + value combos
    "value_gate_pe_inv",    # value gate + pe_inv alpha (A+ C8)
    "value_triple_gate",    # triple value: pb_inv+turnover_reverse+pe_inv gate, ic_sma20+vwap alpha
    "value_defensive",      # value gate + mtrend_lowvol defense
    "value_vwap_gate",      # value+vwap gate (vwap is only test-improving A+)
    "s2_value_gate",        # S2 momentum gate + value alpha
]

# Period definitions
PERIODS = {
    "2021_bull":   ("2021-01-01", "2021-12-31"),
    "2022_bear":   ("2022-01-01", "2022-12-31"),
    "2023_bear":   ("2023-01-01", "2023-12-31"),
    "2024_bull":   ("2024-01-01", "2024-12-31"),
    "2025_bull":   ("2025-01-01", "2025-12-31"),
    "2026_ytd":    ("2026-01-01", "2026-07-10"),
    "bear_2223":   ("2022-01-01", "2023-12-31"),
    "bull_2425":   ("2024-01-01", "2025-12-31"),
    "full_period": ("2021-01-01", "2026-07-10"),
}


def sharpe_annual(series: pd.Series, periods: int = 242) -> float:
    if len(series) < 5:
        return 0.0
    return float(np.sqrt(periods) * series.mean() / series.std()) if series.std() > 1e-10 else 0.0


def max_drawdown(series: pd.Series) -> float:
    cum = (1 + series).cumprod()
    return float((cum / cum.cummax() - 1).min())


def simulate_variant(
    panel: pd.DataFrame,
    variant: str,
    top_pct: float = TOP_PCT,
    regime: str | None = None,
    industry_neutralise: bool = False,
    provider=None,
    start: str = START,
    end: str = END,
) -> dict:
    """Compute daily portfolio returns for one variant."""
    use_variant = _resolve_regime_variant(variant, regime)
    working = panel.copy()

    if industry_neutralise:
        # Load industry data before neutralising (方向二)
        if provider is not None:
            _load_industry(working, provider, start, end)
        working = _industry_neutralise(working)

    working["score"] = _apply_variant_scoring(working, use_variant)
    working["rank_pct"] = working.groupby("trade_date")["score"].rank(pct=True)
    selected = working[working["rank_pct"].ge(1 - top_pct)].copy()

    if selected.empty:
        return {"variant": variant, "resolved": use_variant, "error": "no selection"}

    selected["target_weight"] = 1.0 / selected.groupby("trade_date")["stock_code"].transform("count")

    if "next_day_ret" in selected.columns:
        selected["pnl_contribution"] = selected["target_weight"] * selected["next_day_ret"]
        daily_pnl = selected.groupby("trade_date")["pnl_contribution"].sum().sort_index()
    else:
        daily_pnl = pd.Series(dtype=float)

    return {
        "variant": variant,
        "resolved": use_variant,
        "daily_pnl": daily_pnl,
        "error": "insufficient data" if (daily_pnl.empty or len(daily_pnl) < 5) else None,
    }


def compute_metrics(daily_pnl: pd.Series) -> dict:
    """Compute performance metrics from a daily PnL series."""
    if daily_pnl.empty or len(daily_pnl) < 5:
        return {"n_days": 0, "ann_return": 0, "sharpe": 0, "max_drawdown": 0,
                "calmar_ratio": 0, "win_rate": 0, "volatility": 0}
    ann_return = float(daily_pnl.mean() * 242)
    sharpe = sharpe_annual(daily_pnl)
    mdd = max_drawdown(daily_pnl)
    calmar = ann_return / abs(mdd) if abs(mdd) > 1e-10 else 0.0
    win_rate = float((daily_pnl > 0).mean())
    volatility = float(daily_pnl.std() * np.sqrt(242))
    return {
        "n_days": len(daily_pnl),
        "ann_return": round(ann_return, 6),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(mdd, 6),
        "calmar_ratio": round(calmar, 4),
        "win_rate": round(win_rate, 4),
        "volatility": round(volatility, 6),
    }


def main():
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] === E5c Full-Period Variant Comparison ===", flush=True)
    print(f"  Period: {START} → {END}", flush=True)
    print(f"  Variants: {len(TARGET_VARIANTS)}", flush=True)

    # ── Load config and data provider ──
    from short_alpha_admission.config import load_config
    config = load_config(
        Path("/tmp/e5c_value_gate_config.yaml"),
        run_id="e5c_full_cmp", start=START, end=END,
        output_root=OUTPUT_ROOT,
    )
    provider = local_provider_from_config(ROOT, PROJECT_ROOT, config.data)

    # ── Load raw data (warmup included) ──
    t1 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Loading data...", flush=True)
    panel = _load_raw_data(provider, START, END)
    print(f"  Loaded {len(panel):,} rows, {panel['stock_code'].nunique()} stocks, "
          f"{panel['trade_date'].nunique()} dates ({time.time()-t1:.1f}s)", flush=True)

    if panel.empty:
        print("ERROR: empty panel", flush=True)
        return

    # ── Compute embedded factors once ──
    t1 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Computing embedded factors...", flush=True)
    panel = _compute_embedded_factors(panel)
    print(f"  Factors computed ({time.time()-t1:.1f}s)", flush=True)

    # Add next_day_ret for portfolio simulation
    # pct_change is daily return in % units (e.g. 1.5 = 1.5% return)
    panel["next_day_ret"] = panel.groupby("stock_code")["pct_change"].shift(-1)

    # Filter to signal period
    signal_panel = panel[panel["trade_date"] >= pd.Timestamp(START)].copy()
    # Drop warmup-only rows (before START) to reduce size
    panel.drop(panel[panel["trade_date"] < pd.Timestamp(START)].index, inplace=True)

    print(f"  Signal rows: {len(signal_panel):,}", flush=True)

    # ── Run all variants ──
    t1 = time.time()
    all_results: dict[str, dict] = {}
    full_pnls: dict[str, pd.Series] = {}

    print(f"[{time.strftime('%H:%M:%S')}] Running {len(TARGET_VARIANTS)} variants...", flush=True)
    for vname in TARGET_VARIANTS:
        is_industry_variant = vname in ("industry_gate_only", "industry_neutral")
        result = simulate_variant(signal_panel, vname, industry_neutralise=is_industry_variant, provider=provider)
        all_results[vname] = result
        if result.get("daily_pnl") is not None and not result.get("error"):
            full_pnls[vname] = result["daily_pnl"]
        metrics = compute_metrics(result.get("daily_pnl", pd.Series(dtype=float)))
        print(f"    {vname:28s} Sharpe={metrics['sharpe']:.4f}  Ret={metrics['ann_return']:.4f}  DD={metrics['max_drawdown']:.4f}", flush=True)

    # ── Regime-aware variant ──
    regime = regime_detect_fallback(signal_panel)
    resolved = _resolve_regime_variant("e5c", regime)
    print(f"  Current regime: {regime}")
    print(f"  Regime-aware routes to: {resolved}")
    regime_result = simulate_variant(signal_panel, "e5c", regime=regime)
    all_results["regime_aware"] = regime_result
    if regime_result.get("daily_pnl") is not None and not regime_result.get("error"):
        full_pnls["regime_aware"] = regime_result["daily_pnl"]
    rm = compute_metrics(regime_result.get("daily_pnl", pd.Series(dtype=float)))
    print(f"    regime_aware (→{regime_result.get('resolved','?')})  Sharpe={rm['sharpe']:.4f}", flush=True)

    # ── Per-period breakdown ──
    print(f"\n[{time.strftime('%H:%M:%S')}] Computing per-period breakdown...", flush=True)
    period_summary_rows = []
    for vname, result in all_results.items():
        dpnl = result.get("daily_pnl", pd.Series(dtype=float))
        if dpnl.empty:
            continue
        for period_name, (p_start, p_end) in PERIODS.items():
            mask = (dpnl.index >= pd.Timestamp(p_start)) & (dpnl.index <= pd.Timestamp(p_end))
            period_pnl = dpnl[mask]
            metrics = compute_metrics(period_pnl)
            if metrics["n_days"] > 0:
                period_summary_rows.append({
                    "variant": vname,
                    "resolved": result.get("resolved", vname),
                    "period": period_name,
                    **metrics,
                })

    period_df = pd.DataFrame(period_summary_rows)

    # ── Overall ranking ──
    overall_rows = []
    for vname, result in all_results.items():
        metrics = compute_metrics(result.get("daily_pnl", pd.Series(dtype=float)))
        overall_rows.append({
            "variant": vname,
            "resolved": result.get("resolved", vname),
            **metrics,
        })
    overall_df = pd.DataFrame(overall_rows).sort_values("sharpe", ascending=False).reset_index(drop=True)

    # ── Print results ──
    print(f"\n{'='*90}")
    print(f"FULL-PERIOD RANKING (Sharpe) — {START} → {END}  [{time.time()-t0:.0f}s]")
    print(f"{'='*90}")
    print(f"{'Rank':<5} {'Variant':30s} {'Sharpe':>8} {'AnnRet':>8} {'DD':>10} {'WR':>6} {'Days':>6}")
    print(f"{'-'*5} {'-'*30} {'-'*8} {'-'*8} {'-'*10} {'-'*6} {'-'*6}")
    for i, (_, row) in enumerate(overall_df.iterrows()):
        print(f"{i+1:<5} {row['variant']:30s} {row['sharpe']:>8.4f} {row['ann_return']:>8.4f} {row['max_drawdown']:>10.4f} {row['win_rate']:>6.3f} {row['n_days']:>6}")

    # ── Per-period summary ──
    print(f"\n{'='*90}")
    # Check if industry data actually made a difference
    ind_test = period_df[(period_df["variant"] == "industry_gate_only") & (period_df["period"] == "full_period")]
    e5c_test = period_df[(period_df["variant"] == "e5c") & (period_df["period"] == "full_period")]
    if not ind_test.empty and not e5c_test.empty:
        diff = abs(ind_test.iloc[0]["sharpe"] - e5c_test.iloc[0]["sharpe"])
        status = "INDUSTRY DATA WORKING" if diff > 0.01 else "INDUSTRY DATA HAS ZERO EFFECT"
        print(f"  industry_gate_only vs e5c Sharpe diff: {diff:.4f} -- {status}")
    print(f"PER-PERIOD SHARPE COMPARISON")
    print(f"{'='*90}")
    periods_display = ["2021_bull", "2022_bear", "2023_bear", "2024_bull", "2025_bull", "2026_ytd", "bear_2223", "bull_2425"]
    header = f"{'Variant':30s}" + "".join(f"{p:>10s}" for p in periods_display)
    print(header)
    print(f"{'-'*30}" + "".join(f"{'-'*10}" for _ in periods_display))

    for _, row in overall_df.iterrows():
        vname = row["variant"]
        vals = []
        for p in periods_display:
            match = period_df[(period_df["variant"] == vname) & (period_df["period"] == p)]
            sh = match["sharpe"].values[0] if len(match) > 0 else 0
            vals.append(f"{sh:>10.4f}")
        print(f"{vname:30s}" + "".join(vals))

    # ── Bear-market ranking ──
    bear_df = period_df[period_df["period"] == "bear_2223"].sort_values("sharpe", ascending=False).reset_index(drop=True)
    print(f"\n{'='*90}")
    print(f"BEAR MARKET RANKING (2022-2023)")
    print(f"{'='*90}")
    print(f"{'Rank':<5} {'Variant':30s} {'Sharpe':>8} {'AnnRet':>8} {'DD':>10} {'WR':>6}")
    print(f"{'-'*5} {'-'*30} {'-'*8} {'-'*8} {'-'*10} {'-'*6}")
    for i, (_, row) in enumerate(bear_df.iterrows()):
        print(f"{i+1:<5} {row['variant']:30s} {row['sharpe']:>8.4f} {row['ann_return']:>8.4f} {row['max_drawdown']:>10.4f} {row['win_rate']:>6.3f}")

    # ── Correlation matrix of top 6 ──
    top6_names = overall_df[~overall_df["variant"].isin(["e5c", "regime_aware", "industry_gate_only"])].head(6)["variant"].tolist()
    if not top6_names:
        top6_names = overall_df.head(6)["variant"].tolist()
    available = [n for n in top6_names if n in full_pnls]
    if len(available) >= 3:
        corr_panel = pd.concat({n: full_pnls[n] for n in available}, axis=1)
        corr_matrix = corr_panel.corr()
        print(f"\nTop-6 correlation matrix:\n{corr_matrix.to_string(float_format='%.4f')}")

    # ── Save ──
    out_dir = OUTPUT_ROOT / "runs" / "e5c_full_period_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    overall_df.to_csv(out_dir / "full_period_ranking.csv", index=False)
    period_df.to_csv(out_dir / "period_breakdown.csv", index=False)

    # Also save full PnL for later analysis
    pnl_df = pd.DataFrame(full_pnls)
    if not pnl_df.empty:
        pnl_df.to_parquet(out_dir / "daily_pnls.parquet")

    # JSON summary
    summary = {
        "period": f"{START} → {END}",
        "variants_tested": len(TARGET_VARIANTS) + 1,
        "total_dates": len(signal_panel["trade_date"].unique()),
        "total_stocks": int(signal_panel["stock_code"].nunique()),
        "total_rows": len(signal_panel),
        "runtime_seconds": round(time.time() - t0, 1),
        "results": overall_df.drop(columns=["error"], errors="ignore").to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print(f"\n[{time.strftime('%H:%M:%S')}] Results saved to {out_dir}", flush=True)
    print(f"  Total runtime: {time.time()-t0:.1f}s", flush=True)

    best = overall_df.iloc[0]
    print(f"\n🏆 Best overall: {best['variant']} (Sharpe {best['sharpe']:.4f})", flush=True)


if __name__ == "__main__":
    main()
