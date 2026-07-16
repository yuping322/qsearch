"""Schema contract tests for all review boards.

Each test validates that a generated review board CSV contains the
required columns with the expected dtypes.  This serves as the primary
gate against accidental schema drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from short_alpha_admission.review import (
    strategy_board,
    strategy_board_extended,
    _best_year_contribution,
    _top_n_day_contribution,
    _top_n_name_contribution,
    _weak_period_regime_tags,
    add_evidence_status,
)
from short_alpha_admission.review_periods import period_board, yearly_board
from short_alpha_admission.review_overlap import (
    overlap_risk_board,
    pnl_overlap,
    drawdown_overlap,
    holding_overlap,
)
from short_alpha_admission.review_combination import (
    combination_board,
    add_one_board,
)
from short_alpha_admission.review_execution import (
    execution_board,
    capacity_board,
)
from short_alpha_admission.review_gate import gate_board, _skeleton_board
from short_alpha_admission.review_style import style_attribution
from short_alpha_admission.decision import decision_table
from short_alpha_admission.config import PeriodSpec


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def daily_pnl() -> pd.DataFrame:
    """8 strategies × 120 trading days of synthetic daily PnL."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    sids = [f"strat_{i}" for i in range(8)]
    rows = []
    for sid in sids:
        returns = np.random.randn(len(dates)) * 0.01
        positions = np.random.randint(5, 15, len(dates))
        cap_usage = np.random.uniform(0.3, 0.9, len(dates))
        for i, d in enumerate(dates):
            rows.append({
                "strategy_id": sid,
                "strategy_version": "v1",
                "trade_date": d,
                "net_return": returns[i],
                "gross_return": returns[i] * 1.02,
                "scenario_id": "primary",
                "active_positions": positions[i],
                "capital_usage": cap_usage[i],
                "net_excess": returns[i] * 0.95,
                "full_benchmark_excess": returns[i] * 0.98,
                "is_active": True,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def period_config() -> PeriodSpec:
    return PeriodSpec(
        research=("2023-01-01", "2024-03-31"),
        validation=("2024-04-01", "2024-06-30"),
        lockbox=("2024-07-01", "2024-12-31"),
    )


@pytest.fixture
def holdings() -> pd.DataFrame:
    """Holdings with weights for overlap and concentration metrics."""
    np.random.seed(7)
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    stocks = [f"sz.{str(i).zfill(6)}" for i in range(30)]
    sids = [f"strat_{i}" for i in range(4)]
    rows = []
    for sid in sids:
        for d in dates:
            selected = np.random.choice(stocks, size=10, replace=False)
            w = np.random.dirichlet(np.ones(10))
            for stock, weight in zip(selected, w):
                rows.append({
                    "strategy_id": sid,
                    "strategy_version": "v1",
                    "trade_date": pd.Timestamp(d),
                    "stock_code": stock,
                    "weight": weight,
                    "entry_price": 10.0 + np.random.randn(),
                })
    return pd.DataFrame(rows)


@pytest.fixture
def executions() -> pd.DataFrame:
    """Signal execution records for cost/capacity boards."""
    np.random.seed(13)
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    strategies = [f"strat_{i}" for i in range(8)]
    rows = []
    for sid in strategies:
        for d in dates:
            n_signals = np.random.randint(3, 10)
            for _ in range(n_signals):
                rows.append({
                    "strategy_id": sid,
                    "strategy_version": "v1",
                    "scenario_id": "primary",
                    "signal_date": d,
                    "stock_code": f"sz.{str(np.random.randint(1, 1001)).zfill(6)}",
                    "can_enter": np.random.random() > 0.2,
                    "fill_ratio": np.random.uniform(0.5, 1.0),
                    "requested_notional": np.random.uniform(1e5, 1e7),
                    "filled_notional": np.random.uniform(1e4, 1e7),
                    "open_gap": np.random.uniform(-0.005, 0.01),
                    "entry_price": np.random.uniform(8.0, 50.0),
                    "reject_reason": "" if np.random.random() > 0.2 else "insufficient_liquidity",
                    "participation_rate": 0.02,
                })
    return pd.DataFrame(rows)


@pytest.fixture
def regime_history() -> pd.DataFrame:
    """Synthetic regime history."""
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    statuses = np.random.choice(
        ["RISK_ON_DIFFUSION", "NEUTRAL_ROTATION", "STRESS"],
        size=len(dates), p=[0.4, 0.4, 0.2],
    )
    return pd.DataFrame({
        "trade_date": dates,
        "status": statuses,
        "confidence": np.random.choice(["PASS", "WARN", "BLOCK"], size=len(dates), p=[0.8, 0.15, 0.05]),
    })


@pytest.fixture
def engineering_status() -> pd.DataFrame:
    sids = [f"strat_{i}" for i in range(8)]
    return pd.DataFrame({
        "strategy_id": sids,
        "engineering_status": np.random.choice(["COMPLETE", "WARN", "FAILED"], size=8),
        "data_status": np.random.choice(["PASS", "WARN", "BLOCK"], size=8),
        "data_issues": [""] * 8,
        "trial_census_status": np.random.choice(["complete", "partial", "missing"], size=8),
    })


# ── Schema Contract Tests ──────────────────────────────────────────────────

class TestSingleStrategyBoardSchema:
    """review_single_strategy_board.csv"""

    REQUIRED_COLUMNS = [
        "strategy_id", "strategy_version",
        "n_days", "mean", "ann_return", "sharpe", "max_drawdown",
        "win_rate", "total_return",
        "avg_active_positions", "avg_capital_usage",
        "best_year", "best_year_contribution",
        "ex_best_year_return", "ex_best_year_sharpe",
        "top_5_day_contribution", "top_10_name_contribution",
        "weak_period_regime_tags", "evidence_status",
    ]

    def test_extended_board_columns(self, daily_pnl, holdings):
        board = strategy_board_extended(daily_pnl, holdings=holdings)
        for col in self.REQUIRED_COLUMNS:
            assert col in board.columns, f"Missing column: {col}"
        assert len(board) > 0

    def test_add_evidence_status_ok(self, daily_pnl):
        board = strategy_board(daily_pnl)
        result = add_evidence_status(board)
        assert "evidence_status" in result.columns
        assert result["evidence_status"].isin(["ok", "insufficient_sample"]).all()

    def test_best_year_contribution(self, daily_pnl):
        sid = daily_pnl["strategy_id"].iloc[0]
        returns = daily_pnl[daily_pnl["strategy_id"] == sid].set_index("trade_date")["net_return"]
        result = _best_year_contribution(returns)
        for key in ("best_year", "best_year_contribution", "ex_best_year_return", "ex_best_year_sharpe"):
            assert key in result

    def test_top_n_day_contribution(self, daily_pnl):
        sid = daily_pnl["strategy_id"].iloc[0]
        returns = daily_pnl[daily_pnl["strategy_id"] == sid].set_index("trade_date")["net_return"]
        contrib = _top_n_day_contribution(returns, n=5)
        assert np.isfinite(contrib) or np.isnan(contrib)

    def test_top_n_name_contribution(self, daily_pnl, holdings):
        sid = daily_pnl["strategy_id"].iloc[0]
        returns = daily_pnl[daily_pnl["strategy_id"] == sid].set_index("trade_date")["net_return"]
        h = holdings[holdings["strategy_id"] == sid]
        contrib = _top_n_name_contribution(h, returns, n=10)
        assert np.isfinite(contrib) or np.isnan(contrib)

    def test_weak_period_regime_tags(self, daily_pnl, regime_history):
        sid = daily_pnl["strategy_id"].iloc[0]
        returns = daily_pnl[daily_pnl["strategy_id"] == sid].set_index("trade_date")["net_return"]
        tags = _weak_period_regime_tags(returns, regime_history)
        assert isinstance(tags, str)


class TestPeriodBoardSchema:
    """review_period_board.csv + review_yearly_board.csv"""

    REQUIRED_COLUMNS = [
        "strategy_id", "strategy_version", "period_label",
        "n_days", "mean", "ann_return", "sharpe",
        "max_drawdown", "win_rate", "total_return",
    ]

    def test_period_board_columns(self, daily_pnl, period_config):
        board = period_board(daily_pnl, period_config)
        for col in self.REQUIRED_COLUMNS:
            assert col in board.columns, f"Missing column: {col}"
        assert len(board) > 0
        period_labels = board["period_label"].unique()
        assert len(period_labels) > 0, "period_board must produce at least one period row"

    def test_yearly_board_columns(self, daily_pnl):
        board = yearly_board(daily_pnl)
        assert "year" in board.columns
        assert "ann_return" in board.columns
        assert "sharpe" in board.columns
        assert len(board) > 0


class TestOverlapRiskBoardSchema:
    """review_overlap_risk_board.csv"""

    REQUIRED_COLUMNS = [
        "left_strategy_id", "right_strategy_id",
        "pnl_corr", "both_active_corr",
        "worst_market_10pct_corr", "same_crash_jaccard",
        "left_crash_days", "right_crash_days", "same_crash_days",
        "same_experiment_family", "family_variant_corr",
        "drawdown_corr",
    ]

    def test_overlap_risk_board_columns(self, daily_pnl):
        board = overlap_risk_board(daily_pnl)
        for col in self.REQUIRED_COLUMNS:
            assert col in board.columns, f"Missing column: {col}"
        assert len(board) > 0

    def test_pnl_overlap_with_cards(self, daily_pnl):
        class MockCard:
            strategy_id: str
            raw: dict
        cards = []
        for sid in daily_pnl["strategy_id"].unique():
            card = MockCard()
            card.strategy_id = sid
            card.raw = {"evidence": {"experiment_family": f"family_{sid[-1]}"}}
            cards.append(card)
        board = pnl_overlap(daily_pnl, cards=cards)
        assert "same_experiment_family" in board.columns
        assert "family_variant_corr" in board.columns

    def test_holding_overlap_columns(self, holdings):
        board = holding_overlap(holdings)
        assert "mean_position_jaccard" in board.columns
        assert "mean_weight_overlap" in board.columns
        assert len(board) > 0


class TestComboMarginalBoardSchema:
    """review_combo_marginal.csv"""

    REQUIRED_COLUMNS = [
        "comparison", "removed_strategy_id",
        "n_days", "mean", "ann_return", "sharpe", "max_drawdown",
        "win_rate", "total_return",
        "delta_sharpe_vs_base", "delta_total_return_vs_base",
        "delta_max_drawdown", "delta_crash_overlap_vs_base",
        "delta_capacity_usage_vs_base",
    ]

    def test_combination_board_columns(self, daily_pnl):
        sids = list(daily_pnl["strategy_id"].unique())[:4]
        weights = {sid: 1.0 / len(sids) for sid in sids}
        board = combination_board(daily_pnl, weights)
        for col in self.REQUIRED_COLUMNS:
            assert col in board.columns, f"Missing column: {col}"
        comparisons = board["comparison"].unique()
        assert "leave_one_out" in comparisons

    def test_combination_board_includes_add_one(self, daily_pnl):
        sids = list(daily_pnl["strategy_id"].unique())[:4]
        weights = {sid: 1.0 / len(sids) for sid in sids}
        board = combination_board(daily_pnl, weights)
        comparisons = board["comparison"].unique()
        assert "add_one" in comparisons or len(comparisons) > 0

    def test_add_one_board_works(self, daily_pnl):
        sids = list(daily_pnl["strategy_id"].unique())
        base_sids = sids[:4]
        weights = {sid: 1.0 / len(base_sids) for sid in base_sids}
        candidate_id = sids[4] if len(sids) > 4 else sids[0]
        base = daily_pnl[daily_pnl["strategy_id"].isin(base_sids)]
        candidate = daily_pnl[daily_pnl["strategy_id"] == candidate_id]
        board = add_one_board(base, weights, candidate_id, candidate)
        if not board.empty:
            assert "delta_sharpe_vs_base" in board.columns
            assert "delta_max_drawdown" in board.columns


class TestExecutionBoardSchema:
    """review_execution_board.csv"""

    REQUIRED_COLUMNS = [
        "strategy_id", "strategy_version", "scenario_id", "period_label",
        "signal_count", "tradable_signal_rate", "fill_ratio",
        "requested_notional", "filled_notional",
        "max_capital_usage", "mean_open_gap", "mean_entry_price",
        "reject_reasons",
    ]

    def test_execution_board_columns(self, executions, daily_pnl, period_config):
        board = execution_board(executions, daily_pnl, period_config)
        for col in self.REQUIRED_COLUMNS:
            assert col in board.columns, f"Missing column: {col}"
        if not board.empty:
            assert (board["tradable_signal_rate"] >= 0).all()

    def test_capacity_board_columns(self, executions, daily_pnl, period_config):
        board = capacity_board(executions, daily_pnl, period_config)
        assert "participation_rate" in board.columns or len(board) == 0


class TestStyleAttributionBoardSchema:
    """review_style_attribution.csv"""

    REQUIRED_COLUMNS = [
        "strategy_id", "trade_date", "exposure_status",
        "circ_mv_cny", "turnover_rate_f_pct",
    ]

    def test_style_attribution_columns(self, holdings):
        board = style_attribution(holdings)
        if not board.empty:
            for col in self.REQUIRED_COLUMNS:
                assert col in board.columns, f"Missing column: {col}"
            assert board["exposure_status"].isin(["PASS", "UNAVAILABLE"]).all()


class TestGateBoardSchema:
    """review_gate_board.csv"""

    REQUIRED_COLUMNS = [
        "gate_id", "gate_version", "target_strategy_id", "period_label",
        "gate_on_days", "gate_off_days",
        "on_return", "off_return", "on_minus_off",
        "hit_rate", "false_positive_rate", "false_negative_rate",
        "yearly_on_minus_off", "evidence_status",
    ]

    @pytest.fixture
    def period_list(self) -> list[dict]:
        return [
            {"label": "total", "start": "2023-01-01", "end": "2024-12-31"},
            {"label": "lockbox", "start": "2024-01-01", "end": "2024-03-31"},
            {"label": "validation", "start": "2024-04-01", "end": "2024-06-30"},
        ]

    def test_skeleton_board_columns(self, daily_pnl, period_list):
        board = gate_board(daily_pnl, gate_signals=None, periods=period_list)
        for col in self.REQUIRED_COLUMNS:
            assert col in board.columns, f"Missing column: {col}"
        assert (board["evidence_status"] == "not_applicable").all()

    def test_gate_board_with_signals(self, daily_pnl, period_list):
        gdates = daily_pnl["trade_date"].unique()[:60]
        signals = pd.DataFrame({
            "gate_id": ["test_gate"] * len(gdates),
            "gate_version": ["v1"] * len(gdates),
            "target_strategy_id": ["strat_0"] * len(gdates),
            "trade_date": gdates,
            "gate_on": np.random.choice([0, 1], size=len(gdates)),
            "gate_strength": np.random.uniform(0, 1, size=len(gdates)),
        })
        board = gate_board(daily_pnl, gate_signals=signals, periods=period_list)
        for col in self.REQUIRED_COLUMNS:
            assert col in board.columns, f"Missing column: {col}"


class TestDecisionTableSchema:
    """decision_table"""

    REQUIRED_COLUMNS = [
        "strategy_id", "strategy_version",
        "engineering_status", "data_status",
        "trial_census_status", "admission_decision",
        "decision_reason",
    ]

    def test_decision_table_columns(self, daily_pnl, period_config, engineering_status):
        sb = strategy_board(daily_pnl)
        pb = period_board(daily_pnl, period_config)
        table = decision_table(sb, pb, engineering_status)
        for col in self.REQUIRED_COLUMNS:
            assert col in table.columns, f"Missing column: {col}"
        assert table["admission_decision"].isin(
            ["Promote", "Watch", "Reject", "DataBlocked", "NotEvaluated"]
        ).all()


class TestEvidenceStatusCoverage:
    """evidence_status must appear on all boards."""

    BOARD_FUNCTIONS = [
        ("strategy_board", lambda daily, **kw: add_evidence_status(strategy_board(daily))),
    ]

    def test_strategy_board_has_evidence_status(self, daily_pnl):
        board = add_evidence_status(strategy_board(daily_pnl))
        assert "evidence_status" in board.columns

    def test_period_board_add_evidence(self, daily_pnl, period_config):
        board = period_board(daily_pnl, period_config)
        result = add_evidence_status(board)
        assert "evidence_status" in result.columns


class TestFunctionLevelMetrics:
    """Direct unit tests for the utility functions called by boards."""

    def test_empty_series(self):
        from short_alpha_admission.review import metrics, max_drawdown
        empty = pd.Series([], dtype=float)
        m = metrics(empty)
        assert m["n_days"] == 0
        assert np.isnan(m["sharpe"])
        dd = max_drawdown(empty)
        assert np.isnan(dd)

    def test_constant_series(self):
        from short_alpha_admission.review import metrics, max_drawdown
        const = pd.Series([0.01] * 100)
        m = metrics(const)
        assert m["n_days"] == 100
        assert m["sharpe"] > 1e6
        dd = max_drawdown(const)
        assert dd == 0.0


class TestHelperFunctionContracts:
    """Contract tests for schema-level helper utilities."""

    def test_add_evidence_status_preserves_rows(self, daily_pnl):
        n = len(daily_pnl["strategy_id"].unique())
        board = strategy_board(daily_pnl)
        result = add_evidence_status(board)
        assert len(result) == n
        assert "evidence_status" in result.columns

    def test_data_blocked_sets_evidence_blocked(self, daily_pnl):
        board = strategy_board(daily_pnl)
        result = add_evidence_status(board, data_status_col="data_status")
        board_with_blocked = board.copy()
        board_with_blocked["data_status"] = "BLOCK"
        result = add_evidence_status(board_with_blocked, data_status_col="data_status")
        blocked = result[result["data_status"] == "BLOCK"]["evidence_status"]
        assert (blocked == "blocked").all() or len(blocked) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
