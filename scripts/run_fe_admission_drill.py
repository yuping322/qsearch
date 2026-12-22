#!/usr/bin/env python3
"""End-to-end QSearch -> factor-evaluation -> factor-compute admission drill CLI.

Loads candidate seed expressions from ``themes_v10.json`` (or a custom JSON file),
runs Gate 0 future-perturbation causality redline + hardened 6/7-gate
``factor-evaluation`` batch admission, and exports strict JSON audit certificates
and a ``factor-compute`` registration manifest.

Usage:
    # Synthetic multi-regime PIT drill on themes_v10 Batch 1 + lookahead canary
    python scripts/run_fe_admission_drill.py --synthetic-drill --batch 1

    # Real PIT Parquet/CSV long-format market panel
    python scripts/run_fe_admission_drill.py --panel-path /path/to/pit_panel.parquet \
        --batch all --report-out output/fe_audit_report.json \
        --manifest-out output/factor_compute_manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from qsearch.engine.fe_admission_bridge import (
    FEAdmissionConfig,
    long_to_wide_panel,
    run_fe_batch_admission,
)


def _load_theme_seed_expressions(
    theme_file: Path,
    *,
    batch: str = "1",
    max_seeds_per_theme: int = 3,
) -> dict[str, str]:
    """Extract named seed expressions from themes_v10.json."""
    themes = json.loads(theme_file.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for idx, item in enumerate(themes, start=1):
        name = str(item.get("name", f"theme_{idx}"))
        if batch != "all" and not name.startswith(f"[B{batch}]"):
            continue
        seeds = item.get("seed_hints", [])[:max_seeds_per_theme]
        for s_idx, expr in enumerate(seeds, start=1):
            key = f"t{idx:02d}_s{s_idx:02d}"
            out[key] = str(expr)
    return out


def _build_synthetic_pit_panel(
    *,
    seed: int = 20261220,
    n_dates: int = 320,
    n_assets: int = 35,
) -> pd.DataFrame:
    """Build a deterministic synthetic long PIT panel covering OHLCV + common fundamental fields."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_dates)
    assets = [f"S{i:03d}" for i in range(n_assets)]

    latent = np.zeros((n_dates, n_assets), dtype=np.float64)
    style = np.zeros((n_dates, n_assets), dtype=np.float64)
    for t in range(n_dates):
        if t == 0:
            latent[t] = rng.normal(0.0, 1.0, n_assets)
            style[t] = rng.normal(0.0, 1.0, n_assets)
        else:
            latent[t] = 0.94 * latent[t - 1] + rng.normal(0.0, 0.34, n_assets)
            style[t] = 0.98 * style[t - 1] + rng.normal(0.0, 0.15, n_assets)

    daily_ret = np.zeros((n_dates, n_assets), dtype=np.float64)
    for t in range(2, n_dates):
        daily_ret[t] = (
            0.0020 * latent[t - 2]
            + 0.0015 * style[t - 2]
            + rng.normal(0.0, 0.015, n_assets)
        )
    close = 25.0 * np.exp(np.cumsum(daily_ret, axis=0))
    open_p = close * (1.0 + rng.normal(0.0, 0.001, size=close.shape))
    high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.0, 0.012, size=close.shape))
    low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.0, 0.012, size=close.shape))
    volume = rng.uniform(2e5, 8e6, size=close.shape)
    volume[100:105, 0] = 0.0  # suspended stock
    amount = close * volume

    # Fundamental-like PIT signals correlated with latent alpha or noise
    ocf_to_profit = 0.8 + 0.35 * latent + rng.normal(0.0, 0.25, size=close.shape)
    fcf_to_ni_ttm = 0.5 + 0.30 * latent + rng.normal(0.0, 0.30, size=close.shape)
    sloan_accruals_ttm = -0.05 - 0.08 * latent + rng.normal(0.0, 0.05, size=close.shape)
    fcf_margin_ttm = 0.12 + 0.05 * latent + rng.normal(0.0, 0.04, size=close.shape)
    roe_stability_8q = 1.5 + 0.4 * latent + rng.normal(0.0, 0.5, size=close.shape)
    grossprofit_margin = 0.30 + 0.08 * style + rng.normal(0.0, 0.06, size=close.shape)
    inv_turn = 4.0 + rng.normal(0.0, 1.0, size=close.shape)
    assets_turn = 0.8 + rng.normal(0.0, 0.2, size=close.shape)
    goodwill_asset_ratio = np.clip(0.05 + rng.normal(0.0, 0.03, size=close.shape), 0.0, 0.5)
    industries = [f"IND_{i % 5}" for i in range(n_assets)]

    rows = []
    for t, d in enumerate(dates):
        for j, s in enumerate(assets):
            rows.append(
                {
                    "trade_date": d,
                    "stock_code": s,
                    "open": float(open_p[t, j]),
                    "high": float(high[t, j]),
                    "low": float(low[t, j]),
                    "close": float(close[t, j]),
                    "volume": float(volume[t, j]),
                    "amount": float(amount[t, j]),
                    "returns": float(daily_ret[t, j]),
                    "mktcap": float(style[t, j]),
                    "industry": industries[j],
                    "ocf_to_profit": float(ocf_to_profit[t, j]),
                    "fcf_to_ni_ttm": float(fcf_to_ni_ttm[t, j]),
                    "sloan_accruals_ttm": float(sloan_accruals_ttm[t, j]),
                    "fcf_margin_ttm": float(fcf_margin_ttm[t, j]),
                    "roe_stability_8q": float(roe_stability_8q[t, j]),
                    "grossprofit_margin": float(grossprofit_margin[t, j]),
                    "inv_turn": float(inv_turn[t, j]),
                    "assets_turn": float(assets_turn[t, j]),
                    "goodwill_asset_ratio": float(goodwill_asset_ratio[t, j]),
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run QSearch -> factor-evaluation 6/7-gate admission drill"
    )
    parser.add_argument("--theme-file", default="themes_v10.json", help="Path to theme JSON file")
    parser.add_argument("--batch", default="1", choices=["1", "2", "3", "all"])
    parser.add_argument("--max-seeds-per-theme", type=int, default=3)
    parser.add_argument("--panel-path", default="", help="Optional real PIT parquet/csv path")
    parser.add_argument("--synthetic-drill", action="store_true", help="Run built-in PIT drill")
    parser.add_argument("--include-canary", action="store_true", default=True)
    parser.add_argument("--report-out", default="", help="Optional JSON audit report output path")
    parser.add_argument("--manifest-out", default="", help="Optional factor-compute manifest path")
    args = parser.parse_args(argv)

    if args.panel_path:
        p = Path(args.panel_path)
        long_df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    elif args.synthetic_drill:
        long_df = _build_synthetic_pit_panel()
    else:
        print("Specify either --panel-path or --synthetic-drill.", file=sys.stderr)
        return 2

    style_cols = tuple(c for c in ("mktcap",) if c in long_df.columns)
    industry_col = "industry" if "industry" in long_df.columns else None
    panel = long_to_wide_panel(
        long_df,
        execution_price_col="open" if "open" in long_df.columns else None,
        volume_col="volume" if "volume" in long_df.columns else None,
        style_cols=style_cols,
        industry_col=industry_col,
    )

    candidates = _load_theme_seed_expressions(
        Path(args.theme_file),
        batch=args.batch,
        max_seeds_per_theme=args.max_seeds_per_theme,
    )
    if args.include_canary:
        candidates["canary_lookahead_shift"] = "ts_shift(close, -1) / close - 1"

    cfg = FEAdmissionConfig(
        n_tranches=4,
        stress_cost_multiplier=2.0,
        min_stress_top_active_excess=0.0,
        min_icir=0.45,
        min_neutralized_icir=0.30,
        min_ic_retention=0.40,
        fdr_alpha=0.10,
    )

    report = run_fe_batch_admission(
        panel=panel,
        long_df=long_df,
        candidate_expressions=candidates,
        config=cfg,
    )

    print(f"Total candidates:      {len(candidates)}")
    print(f"Causality violations:  {list(report.causality_violations)}")
    print(f"MAIN_POOL admitted:    {list(report.main_pool)}")
    print(f"GATE_ONLY admitted:    {list(report.gate_only)}")
    print(f"ENTRY_OVERLAY:         {list(report.entry_overlay)}")
    print(f"REJECTED:              {len(report.rejected)}")

    if args.report_out:
        report.save_report(args.report_out)
        print(f"Saved audit report -> {args.report_out}")
    if args.manifest_out:
        m_path = Path(args.manifest_out)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        manifest = report.to_factor_compute_manifest()
        m_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved factor-compute manifest -> {args.manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
