from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "short_alpha_admission_system" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from short_alpha_admission.accounting import calendarize_daily, daily_pnl
from short_alpha_admission.decision import decision_table
from short_alpha_admission.execution import ExecutionConfig, apply_execution
from short_alpha_admission.schema import normalise_signals, validate_signals


def test_signal_schema_and_rolling_tranche_accounting() -> None:
    signals = normalise_signals(
        pd.DataFrame({
            "signal_date": pd.to_datetime(["2024-01-02"]),
            "stock_code": ["sz.000001"],
            "score": [1.0],
            "target_weight": [1.0],
        }),
        "fixture", "v1", 3, "window", "test", "fixture",
    )
    validate_signals(signals)
    prices = pd.DataFrame({
        "trade_date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]),
        "stock_code": ["sz.000001"] * 4,
        "open": [10.0, 10.1, 10.2, 10.3],
        "high": [10.2, 10.3, 10.4, 10.5],
        "close": [10.0, 10.2, 10.3, 10.4],
        "vwap": [10.0, 10.1, 10.2, 10.3],
        "amount": [100_000_000.0] * 4,
    })
    executions = apply_execution(signals, prices, ExecutionConfig())
    daily, holdings = daily_pnl(executions, prices)
    assert executions["can_enter"].all()
    assert len(daily) == 3
    assert len(holdings) == 3
    assert float(daily["capital_usage"].max()) <= 1.0


def test_locked_limit_or_gap_is_not_tradable() -> None:
    signals = normalise_signals(
        pd.DataFrame({
            "signal_date": pd.to_datetime(["2024-01-02"]),
            "stock_code": ["sz.000001"],
            "score": [1.0],
            "target_weight": [1.0],
        }),
        "fixture", "v1", 1, "window", "test", "fixture",
    )
    prices = pd.DataFrame({
        "trade_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
        "stock_code": ["sz.000001"] * 2,
        "open": [10.0, 11.0],
        "high": [10.0, 11.0],
        "close": [10.0, 11.0],
        "vwap": [10.0, 11.0],
        "amount": [100_000_000.0] * 2,
    })
    executions = apply_execution(signals, prices, ExecutionConfig(max_open_gap=0.05))
    assert not executions["can_enter"].iloc[0]
    assert executions["reject_reason"].iloc[0] == "GAP_TOO_HIGH"


def _prices(code: str, start: str, values: list[tuple[float, float, float, float, float]]) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=len(values))
    return pd.DataFrame(
        {
            "trade_date": dates,
            "stock_code": [code] * len(values),
            "open": [row[0] for row in values],
            "high": [row[1] for row in values],
            "close": [row[2] for row in values],
            "vwap": [row[3] for row in values],
            "amount": [row[4] for row in values],
            "volume": [1_000_000.0] * len(values),
        }
    )


def test_three_overlapping_d3_cohorts_never_leverage() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    signals = normalise_signals(
        pd.DataFrame(
            {
                "signal_date": dates,
                "stock_code": ["sz.000001"] * 3,
                "score": [1.0, 1.0, 1.0],
                "target_weight": [1.0, 1.0, 1.0],
            }
        ),
        "fixture", "v1", 3, "window", "test", "fixture",
    )
    prices = _prices("sz.000001", "2024-01-02", [(10, 10, 10, 10, 1e9)] * 8)
    executions = apply_execution(signals, prices, ExecutionConfig(entry_model="next_open"))
    daily, holdings = daily_pnl(executions, prices)
    assert holdings["tranche_id"].nunique() == 3
    assert daily["capital_usage"].max() <= 1.0 + 1e-12
    assert daily.loc[daily["capital_usage"].idxmax(), "active_tranches"] == 3


def test_execution_rejects_limit_st_and_suspension_and_caps_partial_fill() -> None:
    signal_date = pd.Timestamp("2024-01-02")
    signals = normalise_signals(
        pd.DataFrame(
            {
                "signal_date": [signal_date] * 4,
                "stock_code": ["sz.000001", "sz.000002", "sz.000003", "sz.000004"],
                "score": [1.0] * 4,
                "target_weight": [0.25] * 4,
            }
        ),
        "fixture", "v1", 1, "window", "test", "fixture",
    )
    rows = []
    for code, entry_open, amount, volume, up_limit, is_st in [
        ("sz.000001", 10.0, 25_000_000.0, 1_000_000.0, None, False),
        ("sz.000002", 11.0, 100_000_000.0, 1_000_000.0, 11.0, False),
        ("sz.000003", 10.0, 100_000_000.0, 0.0, None, False),
        ("sz.000004", 10.0, 100_000_000.0, 1_000_000.0, None, True),
    ]:
        rows.extend(
            [
                {"trade_date": signal_date, "stock_code": code, "open": 10.0, "high": 10.0, "close": 10.0, "vwap": 10.0, "amount": 100_000_000.0, "volume": 1_000_000.0, "up_limit": None, "down_limit": None, "is_st_static": False},
                {"trade_date": signal_date + pd.offsets.BDay(1), "stock_code": code, "open": entry_open, "high": entry_open, "close": entry_open, "vwap": entry_open, "amount": amount, "volume": volume, "up_limit": up_limit, "down_limit": None, "is_st_static": is_st},
            ]
        )
    executions = apply_execution(signals, pd.DataFrame(rows), ExecutionConfig(entry_model="next_open"))
    result = executions.set_index("stock_code")
    assert result.loc["sz.000002", "reject_reason"] == "LIMIT_UP_LOCKED"
    assert result.loc["sz.000003", "reject_reason"] == "SUSPENDED"
    assert result.loc["sz.000004", "reject_reason"] == "ST_BLOCKED_STATIC"
    assert 0 < result.loc["sz.000001", "fill_ratio"] < 1


def test_exit_cost_is_charged_on_final_holding_day() -> None:
    signals = normalise_signals(
        pd.DataFrame({"signal_date": [pd.Timestamp("2024-01-02")], "stock_code": ["sz.000001"], "score": [1.0], "target_weight": [1.0]}),
        "fixture", "v1", 2, "window", "test", "fixture",
    )
    prices = _prices(
        "sz.000001", "2024-01-02", [(10, 10, 10, 10, 1e9), (10, 10, 10, 10, 1e9), (10, 11, 11, 10, 1e9), (11, 11, 11, 11, 1e9)],
    )
    executions = apply_execution(signals, prices, ExecutionConfig(one_way_cost=0.0015, entry_model="next_open"))
    daily, holdings = daily_pnl(executions, prices)
    assert len(holdings) == 2
    assert holdings.iloc[0]["entry_cost"] > 0 and holdings.iloc[0]["exit_cost"] == 0
    assert holdings.iloc[-1]["entry_cost"] == 0 and holdings.iloc[-1]["exit_cost"] > 0
    assert daily["net_return"].sum() == pytest.approx(0.05 - 0.0015)


def test_duplicate_price_primary_key_is_rejected() -> None:
    signals = normalise_signals(
        pd.DataFrame({"signal_date": [pd.Timestamp("2024-01-02")], "stock_code": ["sz.000001"], "score": [1.0], "target_weight": [1.0]}),
        "fixture", "v1", 1, "window", "test", "fixture",
    )
    prices = _prices("sz.000001", "2024-01-02", [(10, 10, 10, 10, 1e9)] * 2)
    duplicated = pd.concat([prices, prices.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        apply_execution(signals, duplicated, ExecutionConfig())


def test_execution_contract_keeps_scenario_capacity_and_lot_fields() -> None:
    signals = normalise_signals(
        pd.DataFrame({"signal_date": [pd.Timestamp("2024-01-02")], "stock_code": ["sz.000001"], "score": [1.0], "target_weight": [0.25]}),
        "fixture", "v1", 1, "window", "test", "fixture",
    )
    prices = _prices("sz.000001", "2024-01-02", [(10, 10, 10, 10, 1e8)] * 3)
    out = apply_execution(signals, prices, ExecutionConfig(entry_model="next_vwap", scenario_id="s1", participation_rate=0.01))
    assert out.loc[0, "scenario_id"] == "s1"
    assert out.loc[0, "entry_model"] == "next_vwap"
    assert out.loc[0, "participation_rate"] == pytest.approx(0.01)
    assert out.loc[0, "filled_shares"] % 100 == 0
    assert out.loc[0, "execution_status"] in {"FILLED", "PARTIAL", "REJECTED"}


def test_calendarize_daily_preserves_scenario_and_capital_matched_excess() -> None:
    daily = pd.DataFrame({
        "strategy_id": ["fixture"], "strategy_version": ["v1"], "scenario_id": ["s1"],
        "trade_date": [pd.Timestamp("2024-01-03")], "gross_return": [0.01],
        "entry_cost_return": [0.001], "exit_cost_return": [0.0], "net_return": [0.009],
        "net_excess": [0.0], "capital_usage": [0.5], "cash_weight": [0.5],
        "active_positions": [1], "active_tranches": [1], "requested_notional": [100.0],
        "filled_notional": [80.0], "capital_base_cny": [1000.0],
    })
    benchmark = pd.DataFrame({"trade_date": [pd.Timestamp("2024-01-03")], "daily_return": [0.004]})
    out = calendarize_daily(daily, benchmark[["trade_date"]], benchmark)
    row = out.iloc[0]
    assert row["scenario_id"] == "s1"
    assert row["full_benchmark_excess"] == pytest.approx(0.005)
    assert row["capital_matched_excess"] == pytest.approx(0.007)
    assert row["turnover"] == pytest.approx(0.08)


def test_partial_open_tranche_is_marked_without_exit_cost() -> None:
    signals = normalise_signals(
        pd.DataFrame({"signal_date": [pd.Timestamp("2024-01-02")], "stock_code": ["sz.000001"], "score": [1.0], "target_weight": [1.0]}),
        "fixture", "v1", 3, "window", "test", "fixture",
    )
    prices = _prices("sz.000001", "2024-01-02", [(10, 10, 10, 10, 1e8), (10, 11, 11, 10, 1e8)])
    executions = apply_execution(signals, prices, ExecutionConfig(entry_model="next_open", min_amount_cny=0))
    daily, holdings = daily_pnl(executions, prices, cost=0.0015)
    assert not holdings.empty
    assert holdings["exit_status"].eq("open_at_end").all()
    assert holdings["exit_cost"].sum() == pytest.approx(0.0)
    assert daily["turnover"].sum() == pytest.approx(executions["filled_notional"].sum() / executions["capital_base_cny"].iloc[0])


def test_decision_requires_both_oos_periods_and_blocks_source_data() -> None:
    strategy = pd.DataFrame({"strategy_id": ["fixture"], "strategy_version": ["v1"]})
    periods = pd.DataFrame({
        "strategy_id": ["fixture"], "strategy_version": ["v1"], "scenario_id": ["s1"],
        "period_label": ["lockbox"], "mean": [0.01], "sharpe": [1.0], "max_drawdown": [-0.05],
    })
    engineering = pd.DataFrame({
        "strategy_id": ["fixture"], "engineering_status": ["PASS"], "data_status": ["BLOCK"],
        "data_issues": ["source_missing"], "trial_census_status": ["complete"],
    })
    out = decision_table(strategy, periods, engineering, primary_scenario="s1")
    assert out.loc[0, "admission_decision"] == "DataBlocked"
    assert "data_blocked" in out.loc[0, "decision_reason"]


def test_decision_does_not_promote_without_validation_period() -> None:
    strategy = pd.DataFrame({"strategy_id": ["fixture"], "strategy_version": ["v1"]})
    periods = pd.DataFrame({
        "strategy_id": ["fixture"], "strategy_version": ["v1"], "scenario_id": ["s1"],
        "period_label": ["lockbox"], "mean": [0.01], "sharpe": [1.0], "max_drawdown": [-0.05],
    })
    engineering = pd.DataFrame({
        "strategy_id": ["fixture"], "engineering_status": ["PASS"], "data_status": ["PASS"],
        "data_issues": [""], "trial_census_status": ["complete"],
    })
    assert decision_table(strategy, periods, engineering, primary_scenario="s1").loc[0, "admission_decision"] == "Watch"
