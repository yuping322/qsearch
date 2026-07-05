"""Build and validate the next beta+alpha experiment bundle.

This script is intentionally lightweight:
- it does not invent new modeling logic
- it inspects the current factor cache
- it emits the six experiment specs from the roadmap
- it flags missing inputs before any real backtest is attempted

The goal is to make the next execution step concrete and reproducible.
"""

from __future__ import annotations

import argparse
import os
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATES = [
    PROJECT_ROOT / "data_cache" / "factors",
    PROJECT_ROOT.parent / "analysis_v2" / "data_cache" / "factors",
    Path(os.environ.get("QSEARCH_FACTOR_DIR", "")),
]
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class ExperimentSpec:
    exp_id: str
    gate: list[str]
    alpha: list[str]
    purpose: str
    expected_behavior: str
    holding_days: int = 3
    universe: str = "csi1000"
    abstract_gate: list[str] | None = None
    abstract_alpha: list[str] | None = None


PROXY_MAP: dict[str, list[str]] = {
    "corr_c10_amt20": ["factor_basis_ic_sma20", "factor_basis_mtrend_lowvol"],
    "limit_turnover_event": ["factor_hv_iv_trend5", "factor_iv_50_trend5", "factor_pcr_50_trend5"],
    "trend_efficiency": ["factor_basis_ic_trend_5d", "factor_basis_mtrend_lowvol"],
    "limit_stats": ["factor_hv_iv_trend5", "factor_basis_lowvol_ih"],
    "industry_heat": ["factor_basis_lowvol_ic", "factor_basis_lowvol_if"],
    "money_flow": ["factor_basis_vol_ic", "factor_hv_iv_volume"],
    "northbound": ["north_net_inflow", "north_flow_ratio", "north_momentum"],
    "market_breadth": ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
    "volatility": ["factor_iv_lowvol_50", "factor_basis_vol_ic"],
    "price_position": ["factor_basis_mtrend_lowvol", "factor_basis_lowvol_ih"],
}


EXPERIMENTS: list[ExperimentSpec] = [
    ExperimentSpec(
        exp_id="E1",
        gate=[],
        alpha=["factor_basis_ic_sma20"],
        purpose="主 alpha 基线",
        expected_behavior="在无 gate 条件下确认主 alpha 是否仍为正且有容量。",
        abstract_alpha=["corr_c10_amt20"],
    ),
    ExperimentSpec(
        exp_id="E2",
        gate=["factor_basis_lowvol_ic", "factor_basis_vol_ic"],
        alpha=["factor_basis_ic_sma20"],
        purpose="板块筛选",
        expected_behavior="确认板块/资金筛选是否能抬高主 alpha 的有效性。",
        abstract_gate=["industry_heat", "money_flow"],
        abstract_alpha=["corr_c10_amt20"],
    ),
    ExperimentSpec(
        exp_id="E3",
        gate=["factor_basis_ic_trend_5d", "factor_hv_iv_trend5"],
        alpha=["factor_hv_iv_trend5", "factor_iv_50_trend5"],
        purpose="情绪开关",
        expected_behavior="确认增强项是否只在情绪和涨停窗口里显著。",
        abstract_gate=["trend_efficiency", "limit_stats"],
        abstract_alpha=["limit_turnover_event"],
    ),
    ExperimentSpec(
        exp_id="E4",
        gate=["factor_basis_ic_trend_5d", "factor_hv_iv_trend5"],
        alpha=["factor_basis_ic_sma20", "factor_hv_iv_trend5"],
        purpose="底仓+增强",
        expected_behavior="确认增强项叠加到底仓后是否真正提升 D3，而不是稀释。",
        abstract_gate=["trend_efficiency", "limit_stats"],
        abstract_alpha=["corr_c10_amt20", "limit_turnover_event"],
    ),
    ExperimentSpec(
        exp_id="E5a",
        gate=["factor_basis_mom_ic"],
        alpha=["factor_basis_ic_sma20"],
        purpose="E5子实验A",
        expected_behavior="确认 mom_ic 单独是否足以形成有效入口。",
        abstract_gate=["northbound", "market_breadth"],
        abstract_alpha=["corr_c10_amt20"],
    ),
    ExperimentSpec(
        exp_id="E5b",
        gate=["factor_basis_mtrend_lowvol"],
        alpha=["factor_basis_ic_sma20"],
        purpose="E5子实验B",
        expected_behavior="确认 mtrend_lowvol 单独是否足以形成有效入口。",
        abstract_gate=["northbound", "market_breadth"],
        abstract_alpha=["corr_c10_amt20"],
    ),
    ExperimentSpec(
        exp_id="E5c",
        gate=["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
        alpha=["factor_basis_ic_sma20"],
        purpose="E5子实验C",
        expected_behavior="确认两者叠加是否显著优于单因子。",
        abstract_gate=["northbound", "market_breadth"],
        abstract_alpha=["corr_c10_amt20"],
    ),
    ExperimentSpec(
        exp_id="E6",
        gate=["factor_iv_lowvol_50", "factor_basis_mtrend_lowvol"],
        alpha=["factor_basis_ic_sma20", "factor_hv_iv_trend5"],
        purpose="风险温度",
        expected_behavior="确认温度计型 gate 是否能帮助回避弱期。",
        abstract_gate=["volatility", "price_position"],
        abstract_alpha=["corr_c10_amt20", "limit_turnover_event"],
    ),
]


def _resolve_factor_dir() -> Path | None:
    for candidate in DEFAULT_CANDIDATES:
        if not candidate:
            continue
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None


def _collect_available_columns() -> set[str]:
    factor_dir = _resolve_factor_dir()
    if factor_dir is None:
        return set()
    cols: set[str] = set()
    for pq in sorted(factor_dir.rglob("factors.parquet")):
        try:
            df = pd.read_parquet(pq, columns=None)
        except Exception:
            continue
        cols.update(df.columns.astype(str).tolist())
    return cols


def _check_required_columns(cols: set[str], spec: ExperimentSpec) -> list[str]:
    required = set(spec.gate) | set(spec.alpha)
    return sorted(c for c in required if c not in cols)


def _map_proxies(names: list[str]) -> dict[str, list[str]]:
    return {name: [x for x in PROXY_MAP.get(name, []) if x] for name in names}


def _write_plan(specs: Iterable[ExperimentSpec], missing_map: dict[str, list[str]]) -> Path:
    payload = {
        "experiments": [
            {
                **asdict(spec),
                "abstract_gate": spec.abstract_gate or [],
                "abstract_alpha": spec.abstract_alpha or [],
                "missing_inputs": missing_map.get(spec.exp_id, []),
                "proxy_candidates": {
                    "gate": _map_proxies(spec.abstract_gate or spec.gate),
                    "alpha": _map_proxies(spec.abstract_alpha or spec.alpha),
                },
            }
            for spec in specs
        ]
    }
    out = OUTPUT_DIR / "beta_alpha_next_experiments_plan.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _write_md(specs: Iterable[ExperimentSpec], missing_map: dict[str, list[str]]) -> Path:
    lines = [
        "# Beta + Alpha Experiment Plan",
        "",
        "| ID | Abstract Gate | Abstract Alpha | Real Gate | Real Alpha | Missing Inputs |",
        "|---|---|---|---|---|---|",
    ]
    for spec in specs:
        abstract_gate = ", ".join(spec.abstract_gate or spec.gate) if (spec.abstract_gate or spec.gate) else "none"
        abstract_alpha = ", ".join(spec.abstract_alpha or spec.alpha)
        gate = ", ".join(spec.gate) if spec.gate else "none"
        alpha = ", ".join(spec.alpha)
        miss = ", ".join(missing_map.get(spec.exp_id, [])) if missing_map.get(spec.exp_id) else "none"
        lines.append(f"| {spec.exp_id} | {abstract_gate} | {abstract_alpha} | {gate} | {alpha} | {miss} |")
    out = OUTPUT_DIR / "beta_alpha_next_experiments_plan.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate beta+alpha experiment bundle")
    parser.add_argument("--check-only", action="store_true", help="Only validate inputs; do not write output")
    args = parser.parse_args()

    cols = _collect_available_columns()
    if not cols:
        print("No factor parquet files found. Set QSEARCH_FACTOR_DIR or place data_cache/factors in repo/sibling analysis_v2.")
        return 2

    missing_map: dict[str, list[str]] = {}
    for spec in EXPERIMENTS:
        missing_map[spec.exp_id] = _check_required_columns(cols, spec)

    print("Available factor columns:", len(cols))
    for spec in EXPERIMENTS:
        miss = missing_map[spec.exp_id]
        status = "OK" if not miss else f"missing: {', '.join(miss)}"
        print(f"{spec.exp_id}: {status}")

    if args.check_only:
        return 0

    plan_json = _write_plan(EXPERIMENTS, missing_map)
    plan_md = _write_md(EXPERIMENTS, missing_map)
    print(f"\nWrote: {plan_json}")
    print(f"Wrote: {plan_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
