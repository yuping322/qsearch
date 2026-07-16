#!/usr/bin/env python3
"""E5c variant comparison — signal-level Sharpe across all 24 variants.

Loads data once, computes all variants, simulates equal-weight portfolios,
and reports Sharpe / return / drawdown for each.  Top-N variants can then
be promoted to a full system backtest.

Usage:
    python3 compare_e5c_variants.py [--period 2024-2025] [--output-dir runs/e5c_variant_cmp]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ── Project imports ──
sys.path.insert(0, str(Path(__file__).resolve().parent / "short_alpha_admission_system" / "src"))

from short_alpha_admission.market_data import DataRequest
from short_alpha_admission.market_data.provider import MarketDataProvider
from short_alpha_admission.market_data import local_provider_from_config
from short_alpha_admission.data import zscore
from short_alpha_admission.strategies.e5c import (
    VARIANTS,
    _load_raw_data,
    _compute_embedded_factors,
    _apply_variant_scoring,
    _resolve_regime_variant,
    regime_detect_fallback,
    _industry_neutralise,
)

ROOT = Path(".")
PROJECT_ROOT = Path("short_alpha_admission_system")
# ── Config ──
START = "2024-01-01"
END = "2025-12-31"
TOP_PCT = 0.25
OUTPUT_ROOT = Path("output/short_alpha_review/runs")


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
) -> dict:
    """Compute daily portfolio returns for one variant using signal-level simulation.

    Returns a dict with metrics + daily returns for portfolio aggregation.
    """
    use_variant = _resolve_regime_variant(variant, regime)
    working = panel.copy()
    
    if industry_neutralise:
        working = _industry_neutralise(working)
    
    working["score"] = _apply_variant_scoring(working, use_variant)

    # Rank and select top percentile per date
    working["rank_pct"] = working.groupby("trade_date")["score"].rank(pct=True)
    selected = working[working["rank_pct"].ge(1 - top_pct)].copy()

    if selected.empty:
        return {"variant": variant, "resolved": use_variant, "error": "no selection", "sharpe": 0.0}

    # Equal-weight within each date
    selected["target_weight"] = 1.0 / selected.groupby("trade_date")["stock_code"].transform("count")

    # Simulate daily PnL (assumes daily_ret column exists from compute_embedded_factors)
    if "daily_ret" in selected.columns:
        selected["pnl_contribution"] = selected["target_weight"] * selected["daily_ret"]
        daily_pnl = selected.groupby("trade_date")["pnl_contribution"].sum().sort_index()
    else:
        daily_pnl = pd.Series(dtype=float)

    if daily_pnl.empty or len(daily_pnl) < 5:
        return {"variant": variant, "resolved": use_variant, "error": "insufficient data", "sharpe": 0.0}

    ann_return = float(daily_pnl.mean() * 242)
    sharpe = sharpe_annual(daily_pnl)
    mdd = max_drawdown(daily_pnl)
    calmar = ann_return / abs(mdd) if abs(mdd) > 1e-10 else 0.0
    win_rate = float((daily_pnl > 0).mean())
    volatility = float(daily_pnl.std() * np.sqrt(242))

    return {
        "variant": variant,
        "resolved": use_variant,
        "n_days": len(daily_pnl),
        "ann_return": round(ann_return, 6),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(mdd, 6),
        "calmar_ratio": round(calmar, 4),
        "win_rate": round(win_rate, 4),
        "volatility": round(volatility, 6),
        "daily_pnl": daily_pnl,
    }


def main():
    print(f"[{time.strftime('%H:%M:%S')}] Loading data: {START} → {END}", flush=True)

    # Load data provider
    from short_alpha_admission.config import RunConfig, load_config
    config = load_config(
        Path("/tmp/e5c_value_gate_config.yaml"),
        run_id="e5c_variant_cmp",
        start=START, end=END,
        output_root=OUTPUT_ROOT,
    )
    provider = local_provider_from_config(ROOT, PROJECT_ROOT, config.data)

    panel = _load_raw_data(provider, START, END)
    if panel.empty:
        print("ERROR: empty panel", flush=True)
        return

    print(f"  Loaded {len(panel):,} rows, {panel['stock_code'].nunique()} stocks, {panel['trade_date'].nunique()} dates", flush=True)

    # Compute embedded factors once
    panel = _compute_embedded_factors(panel)
    print(f"  Factors computed: {[c for c in panel.columns if c.startswith('factor_')]}", flush=True)

    # Filter to signal period (warmup done)
    signal_panel = panel[panel["trade_date"] >= pd.Timestamp(START)].copy()
    print(f"  Signal rows: {len(signal_panel):,}", flush=True)

    # ── Run all variants ──
    variant_names = sorted(VARIANTS)
    results = []
    daily_pnls: dict[str, pd.Series] = {}

    print(f"  Running {len(variant_names)} variants...", flush=True)
    for vname in variant_names:
        cfg = VARIANTS[vname]
        result = simulate_variant(signal_panel, vname)
        results.append(result)
        if "daily_pnl" in result and not result.get("error"):
            daily_pnls[vname] = result.pop("daily_pnl")
        print(f"    {vname:30s} Sharpe={result.get('sharpe', 0):.4f}  AnnRet={result.get('ann_return', 0):.4f}  DD={result.get('max_drawdown', 0):.4f}", flush=True)

    # ── Regime-aware variant ──
    regime = regime_detect_fallback(signal_panel)
    print(f"\n  Detected regime: {regime}", flush=True)
    regime_result = simulate_variant(signal_panel, "e5c", regime=regime)
    print(f"    regime_aware (e5c → {regime_result['resolved']:s}) Sharpe={regime_result['sharpe']:.4f}", flush=True)
    results.append(regime_result)
    if "daily_pnl" in regime_result:
        daily_pnls["regime_aware"] = regime_result.pop("daily_pnl")

    # ── Industry-neutral variants ──
    for vname in ["e5c", "value_gate"]:
        in_result = simulate_variant(signal_panel, vname, industry_neutralise=True)
        in_label = f"{vname}_industry_neutral"
        in_result["variant"] = in_label
        print(f"    {in_label:30s} Sharpe={in_result['sharpe']:.4f}", flush=True)
        results.append(in_result)
        if "daily_pnl" in in_result:
            daily_pnls[in_label] = in_result.pop("daily_pnl")

    # ── Rank and report ──
    df = pd.DataFrame(results)
    df_ranked = df.sort_values("sharpe", ascending=False).reset_index(drop=True)
    
    print(f"\n{'='*80}")
    print(f"VARIANT RANKING (Sharpe) — {START} → {END}")
    print(f"{'='*80}")
    print(f"{'Rank':<5} {'Variant':30s} {'Resolved':25s} {'Sharpe':>8} {'AnnRet':>8} {'DD':>10} {'Calmar':>8} {'WR':>6}")
    print(f"{'-'*5} {'-'*30} {'-'*25} {'-'*8} {'-'*8} {'-'*10} {'-'*8} {'-'*6}")
    for i, row in df_ranked.iterrows():
        print(f"{i+1:<5} {row['variant']:30s} {str(row.get('resolved','')):25s} {row['sharpe']:>8.4f} {row['ann_return']:>8.4f} {row['max_drawdown']:>10.4f} {row['calmar_ratio']:>8.4f} {row['win_rate']:>6.3f}")

    # ── Save results ──
    out_dir = OUTPUT_ROOT / "e5c_variant_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df_ranked.to_csv(out_dir / "variant_ranking.csv", index=False)
    
    summary = df_ranked.drop(columns=["error"], errors="ignore").to_dict(orient="records")
    (out_dir / "variant_ranking.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    
    print(f"\nResults saved to {out_dir}", flush=True)

    # ── Correlation matrix of top 10 variants ──
    top10 = df_ranked.head(10)
    top10_names = [r["variant"] for r in top10.to_dict("records") if r["variant"] in daily_pnls]
    if len(top10_names) >= 3:
        corr_panel = pd.concat({n: daily_pnls[n] for n in top10_names}, axis=1)
        corr_matrix = corr_panel.corr()
        print(f"\nTop-10 correlation matrix:\n{corr_matrix.to_string(float_format='%.4f')}")

    best_variant = df_ranked.iloc[0]["variant"]
    best_sharpe = df_ranked.iloc[0]["sharpe"]
    print(f"\n🏆 Best variant: {best_variant} (Sharpe {best_sharpe:.4f})", flush=True)

    # Print commands for full backtest
    print(f"\nTo run full backtest on best variant:")
    print(f"  python3 run_e5c_value_gate.py")
    print(f"(current backtest still running for e5c_value_gate)", flush=True)


if __name__ == "__main__":
    main()
