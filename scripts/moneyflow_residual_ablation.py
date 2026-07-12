#!/usr/bin/env python3
"""Moneyflow repair ablation and residual checks.

This is a research-only script. It reuses the project's DataProvider,
Evaluator and expression parser, then writes a compact evidence pack for:

- full structured moneyflow repair
- structure-only repair
- moneyflow-only / aggressive / defensive variants
- residual IC after removing price-repair and structure baselines
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qsearch.data.provider import DataProvider
from qsearch.engine.evaluator import Evaluator


FORMULAS: dict[str, str] = {
    "flow_stable_value_turn": (
        "rank(zscore(net_mf_vol) + zscore(negate(pb)) "
        "+ zscore(negate(ts_corr(close, volume, 20))) "
        "+ zscore(negate(ts_std(returns, 20))) "
        "+ zscore(negate(turnover_rate_f)) + zscore(negate(circ_mv)))"
    ),
    "flow_stable_value_turn_no_mv": (
        "rank(zscore(net_mf_vol) + zscore(negate(pb)) "
        "+ zscore(negate(ts_corr(close, volume, 20))) "
        "+ zscore(negate(ts_std(returns, 20))) "
        "+ zscore(negate(turnover_rate_f)))"
    ),
    "structure_stable_value_turn": (
        "rank(zscore(negate(pb)) + zscore(negate(ts_corr(close, volume, 20))) "
        "+ zscore(negate(ts_std(returns, 20))) "
        "+ zscore(negate(turnover_rate_f)) + zscore(negate(circ_mv)))"
    ),
    "moneyflow_only": "rank(zscore(net_mf_vol))",
    "moneyflow_low_turnover": "rank(zscore(net_mf_vol) + zscore(negate(turnover_rate_f)))",
    "flow_netmf_tech": "rank(zscore(net_mf_vol) + zscore(-ts_corr(close, volume, 20)))",
    "flow_calm_flow_turn": (
        "rank(zscore(net_mf_vol) + zscore(negate(ts_std(returns, 60))) "
        "+ zscore(negate(abs(close / vwap - 1))) "
        "+ zscore(negate(turnover_rate_f)) + zscore(negate(circ_mv)))"
    ),
    "anti_mom_decay_repair": (
        "rank(decay_linear(zscore(negate(ts_mean(returns, 20))) "
        "+ zscore(ts_mean(returns, 5)) "
        "+ zscore(negate(abs(close / vwap - 1))) "
        "+ zscore(negate(ts_std(returns, 20))), 5))"
    ),
    "component_pb_inv": "rank(zscore(negate(pb)))",
    "component_price_volume_stable": "rank(zscore(negate(ts_corr(close, volume, 20))))",
    "component_low_vol_20": "rank(zscore(negate(ts_std(returns, 20))))",
    "component_low_turnover": "rank(zscore(negate(turnover_rate_f)))",
    "component_small_mv": "rank(zscore(negate(circ_mv)))",
}


RESIDUAL_TESTS: dict[str, tuple[str, list[str]]] = {
    "full_resid_price_repair": ("flow_stable_value_turn", ["anti_mom_decay_repair"]),
    "full_resid_structure": ("flow_stable_value_turn", ["structure_stable_value_turn"]),
    "full_resid_components_no_mf": (
        "flow_stable_value_turn",
        [
            "component_pb_inv",
            "component_price_volume_stable",
            "component_low_vol_20",
            "component_low_turnover",
            "component_small_mv",
        ],
    ),
    "moneyflow_resid_structure": ("moneyflow_only", ["structure_stable_value_turn"]),
    "flow_netmf_tech_resid_structure": ("flow_netmf_tech", ["structure_stable_value_turn"]),
}


def _year_from_index(s: pd.Series) -> pd.Series:
    return pd.Series(
        pd.to_datetime(s.index.get_level_values("trade_date")).year,
        index=s.index,
        name="year",
    )


def _neutralize_by_date(target: pd.Series, controls: list[pd.Series]) -> pd.Series:
    pieces: list[pd.Series] = []
    control_frame = pd.concat(controls, axis=1)
    control_frame.columns = [f"x{i}" for i in range(len(controls))]
    df = pd.concat([target.rename("y"), control_frame], axis=1).replace([np.inf, -np.inf], np.nan)

    for date, g in df.groupby(level="trade_date", sort=False):
        g = g.dropna()
        if len(g) < max(20, len(controls) + 5):
            continue
        y = g["y"].rank(pct=True).to_numpy(dtype=float)
        x = g.drop(columns=["y"]).rank(pct=True).to_numpy(dtype=float)
        finite = np.isfinite(y) & np.isfinite(x).all(axis=1)
        y = y[finite]
        x = x[finite]
        if len(y) < max(20, len(controls) + 5):
            continue
        y = y - np.mean(y)
        x = x - np.mean(x, axis=0, keepdims=True)
        x = np.column_stack([np.ones(len(x)), x])
        try:
            with np.errstate(all="ignore"):
                beta, *_ = np.linalg.lstsq(x, y, rcond=None)
                fitted = x @ beta
            if not np.isfinite(fitted).all():
                continue
            resid = y - fitted
        except np.linalg.LinAlgError:
            continue
        pieces.append(pd.Series(resid, index=g.index[finite], name=target.name))

    if not pieces:
        return pd.Series(dtype=float, name=target.name)
    return pd.concat(pieces).sort_index()


def _rankic_by_year(factor: pd.Series, fwd: pd.Series) -> pd.DataFrame:
    common = factor.dropna().index.intersection(fwd.dropna().index)
    if len(common) == 0:
        return pd.DataFrame(columns=["year", "rank_ic", "n_dates"])
    aligned = pd.concat([factor.loc[common].rename("factor"), fwd.loc[common].rename("ret")], axis=1)
    aligned["year"] = _year_from_index(aligned["factor"])
    rows = []
    for year, yg in aligned.groupby("year"):
        ics = []
        for _, dg in yg.groupby(level="trade_date", sort=False):
            if len(dg) < 20:
                continue
            ic = dg["factor"].rank().corr(dg["ret"].rank())
            if pd.notna(ic):
                ics.append(float(ic))
        rows.append({"year": int(year), "rank_ic": float(np.mean(ics)) if ics else np.nan, "n_dates": len(ics)})
    return pd.DataFrame(rows)


def _metrics_row(name: str, metrics: dict) -> dict:
    fields = [
        "rank_ic",
        "ic_mean",
        "ic_ir",
        "rank_ir",
        "sharpe",
        "turnover",
        "max_drawdown",
        "annual_return",
        "ic_win_rate",
        "metric_path",
        "n_stocks_evaluated",
        "n_dates_evaluated",
    ]
    return {"factor": name, **{f: metrics.get(f) for f in fields}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="csi1000")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2026-07-03")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--delay", type=int, default=1)
    ap.add_argument("--output-dir", default="output/moneyflow_residual_ablation")
    args = ap.parse_args()

    outdir = ROOT / args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)

    ev = Evaluator(
        data_provider=DataProvider(),
        universe=args.universe,
        start_date=args.start,
        end_date=args.end,
        horizon=args.horizon,
        delay=args.delay,
        use_mock_fallback=False,
    )
    ev._ensure_data_loaded(args.horizon)
    parser = ev._make_parse_wrapper()

    factor_values: dict[str, pd.Series] = {}
    metric_rows: list[dict] = []
    yearly_parts: list[pd.DataFrame] = []

    for name, formula in FORMULAS.items():
        fv = parser(formula, ev._price_df).replace([np.inf, -np.inf], np.nan)
        fv.name = name
        factor_values[name] = fv
        metrics = ev._compute_real_metrics(fv, args.horizon)
        metric_rows.append(_metrics_row(name, metrics))
        y = _rankic_by_year(fv, ev._forward_returns)
        y.insert(0, "factor", name)
        yearly_parts.append(y)

    residual_meta = {}
    for name, (target, controls) in RESIDUAL_TESTS.items():
        resid = _neutralize_by_date(factor_values[target], [factor_values[c] for c in controls])
        resid.name = name
        factor_values[name] = resid
        metrics = ev._compute_real_metrics(resid, args.horizon)
        metric_rows.append(_metrics_row(name, metrics))
        y = _rankic_by_year(resid, ev._forward_returns)
        y.insert(0, "factor", name)
        yearly_parts.append(y)
        residual_meta[name] = {"target": target, "controls": controls, "n": int(resid.notna().sum())}

    metrics_df = pd.DataFrame(metric_rows)
    yearly_df = pd.concat(yearly_parts, ignore_index=True)

    metrics_path = outdir / "ablation_residual_metrics.csv"
    yearly_path = outdir / "ablation_residual_yearly_ic.csv"
    meta_path = outdir / "ablation_residual_meta.json"
    md_path = outdir / "ablation_residual_report.md"

    metrics_df.to_csv(metrics_path, index=False)
    yearly_df.to_csv(yearly_path, index=False)
    meta_path.write_text(
        json.dumps(
            {
                "universe": args.universe,
                "start": args.start,
                "end": args.end,
                "horizon": args.horizon,
                "delay": args.delay,
                "residual_tests": residual_meta,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    key = metrics_df.set_index("factor")
    lines = [
        "# Moneyflow Repair Ablation / Residual Report",
        "",
        f"- universe: `{args.universe}`",
        f"- period: `{args.start}` to `{args.end}`",
        f"- horizon: `{args.horizon}`",
        f"- delay: `{args.delay}`",
        "",
        "## Core Metrics",
        "",
        "| factor | rank_ic | sharpe | turnover | metric_path |",
        "|---|---:|---:|---:|---|",
    ]
    for name in metrics_df["factor"]:
        r = key.loc[name]
        lines.append(
            f"| {name} | {float(r['rank_ic']):.6f} | {float(r['sharpe']):.4f} | "
            f"{float(r['turnover']):.4f} | {r['metric_path']} |"
        )

    lines += [
        "",
        "## Interpretation Hooks",
        "",
        "- `full_resid_structure` is the cleanest quick check for incremental moneyflow information after the structure-only baseline.",
        "- `full_resid_price_repair` checks whether the composite is more than price repair.",
        "- `moneyflow_resid_structure` checks whether raw moneyflow survives after removing the structural profile.",
        "- Treat this as a same-engine research pass, not a final production backtest.",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"wrote {metrics_path}")
    print(f"wrote {yearly_path}")
    print(f"wrote {md_path}")
    print(metrics_df[["factor", "rank_ic", "sharpe", "turnover", "metric_path"]].to_string(index=False))


if __name__ == "__main__":
    main()
