from __future__ import annotations

import json

import pandas as pd

from short_alpha_admission.longitudinal import build_longitudinal_review
from short_alpha_admission.review_health import health_check_board
from short_alpha_admission.review_gate import activation_gate_board
from short_alpha_admission.config import PeriodSpec


def _write_run(root, run_id: str, value: float) -> None:
    root.mkdir(parents=True)
    manifest = {
        "run_id": run_id,
        "start": "2021-01-01",
        "end": "2026-01-01",
        "primary_scenario": "next_vwap_15bp_2pct",
        "periods": {"research": ["2021-01-01", "2022-12-31"], "validation": ["2023-01-01", "2024-12-31"], "lockbox": ["2025-01-01", "2026-12-31"]},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    dates = pd.date_range("2025-01-01", periods=2, freq="D")
    daily = pd.DataFrame({
        "strategy_id": "test_strategy", "strategy_version": "v1", "scenario_id": "next_vwap_15bp_2pct",
        "trade_date": dates, "net_return": [value, value], "gross_return": [value, value],
        "capital_usage": [0.5, 0.5], "active_positions": [2, 2],
    })
    daily.to_parquet(root / "all_strategy_daily_pnl.parquet", index=False)
    pd.DataFrame({"strategy_id": "test_strategy", "trade_date": dates, "net_return": [value, value]}).to_parquet(root / "regime_history.parquet", index=False)
    pd.DataFrame({"trade_date": dates, "strategy_id": "test_strategy", "weight_multiplier": [1.0, 0.0], "regime_status": ["RISK_ON_DIFFUSION", "STRESS"], "enabled": [True, False]}).to_csv(root / "activation_plan_daily.csv", index=False)


def test_longitudinal_review_keeps_conflict_and_health_evidence(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_run(first, "first", 0.01)
    _write_run(second, "second", 0.02)
    output = build_longitudinal_review([first, second], tmp_path / "out")
    assert (output / "longitudinal_conflicts.csv").exists()
    assert len(pd.read_csv(output / "longitudinal_conflicts.csv")) > 0
    assert not pd.read_csv(output / "review_health_check_board.csv").empty
    assert not pd.read_csv(output / "review_activation_gate_board.csv").empty
    payload = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert payload["daily_conflict_count"] > 0


def test_health_execution_metrics_are_segment_specific():
    dates = pd.to_datetime(["2025-01-02", "2025-01-03", "2026-01-02"])
    daily = pd.DataFrame({
        "strategy_id": ["s"] * 3,
        "strategy_version": ["v1"] * 3,
        "trade_date": dates,
        "net_return": [0.01, 0.01, -0.01],
        "active_positions": [1, 1, 1],
        "capital_usage": [0.1, 0.1, 0.1],
    })
    executions = pd.DataFrame({
        "strategy_id": ["s", "s", "s"],
        "entry_date": dates,
        "can_enter": [True, False, True],
        "fill_ratio": [1.0, 0.0, 0.5],
        "open_gap": [0.01, 0.02, 0.03],
    })
    regime = pd.DataFrame({"trade_date": dates, "status": ["RISK_ON", "RISK_ON", "STRESS"]})
    board = health_check_board(
        daily,
        executions=executions,
        regime_history=regime,
        periods=PeriodSpec(research=("2025-01-01", "2025-12-31"), validation=("2026-01-01", "2026-12-31"), lockbox=("2027-01-01", "2027-12-31")),
    )
    year_2025 = board[(board.segment_type == "year") & (board.segment_value == "2025")].iloc[0]
    year_2026 = board[(board.segment_type == "year") & (board.segment_value == "2026")].iloc[0]
    assert year_2025.signal_count == 2
    assert year_2026.signal_count == 1
    assert year_2025.tradable_signal_rate == 0.5
    assert year_2026.tradable_signal_rate == 1.0


def test_activation_gate_reports_same_day_counterfactual():
    dates = pd.date_range("2025-01-01", periods=3, freq="D")
    daily = pd.DataFrame({"strategy_id": "s", "trade_date": dates, "net_return": [0.01, -0.02, 0.01]})
    activation = pd.DataFrame({
        "strategy_id": "s", "trade_date": dates,
        "weight_multiplier": [1.0, 0.0, 0.5],
        "regime_status": ["RISK_ON"] * 3,
        "enabled": [True, False, True],
    })
    board = activation_gate_board(daily, activation)
    row = board.iloc[0]
    assert row.counterfactual_status == "same_days_neutral_vs_policy"
    assert row.neutral_total_return != row.policy_total_return
    assert "policy_minus_neutral_ann" in board.columns
