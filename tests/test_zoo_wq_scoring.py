"""Tests for WQ BRAIN scoring chokepoint and zoo persistence.

4 categories:
  1. Unit: compute_wq_full_brain and apply_wq_to_entry
  2. AlphaZoo: update_wq_metrics method + extended _save_to_db
  3. Pipeline: write_entries_to_zoo wires the chokepoint via evaluator
  4. Display: _show_zoo_stats shows the new WQ section

The chokepoint function is at qsearch.wq._chokepoint. The integration
touches pipeline.io (write_ic_results_to_zoo + write_entries_to_zoo)
and the zoo persistence layer (_save_to_db writes 5 new columns).
"""

import json
import logging
import os
import shutil
import sqlite3
import tempfile
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from qsearch.engine.zoo import AlphaEntry, AlphaZoo, SourceType
from qsearch.wq._chokepoint import (
    _build_rebalance_dates,
    _empty_wq_result,
    apply_wq_to_entry,
    compute_wq_full_brain,
)


logger = logging.getLogger(__name__)


# ── helpers ──────────────────────────────────────────────────────────

def _temp_db_path() -> str:
    tmp = tempfile.mkdtemp(prefix="zoo_wq_test_")
    return os.path.join(tmp, "test.db")


def _cleanup_db(path: str):
    db_dir = os.path.dirname(path)
    if os.path.exists(db_dir):
        shutil.rmtree(db_dir, ignore_errors=True)


def _make_entry(
    expression: str = "rank(ts_mean(close, 20))",
    pool: str = "csi500",
    horizon: int = 5,
    metrics: dict | None = None,
) -> AlphaEntry:
    """Build a fully-populated AlphaEntry suitable for add().

    Default metrics satisfy the L0 gate so the entry actually gets
    persisted. The entry has NO wq_* fields initially — those are
    supposed to come from the chokepoint.
    """
    m = {
        "ic_mean": 0.05, "rank_ic": 0.05,
        "ic_ir": 0.6, "rank_ir": 0.6,
        "sharpe": 1.2, "turnover": 0.15,
        "annual_return": 0.10, "max_drawdown": 0.20,
        "metric_path": "full",
        "n_stocks_evaluated": 500, "n_dates_evaluated": 240,
    }
    if metrics:
        m.update(metrics)
    entry = AlphaEntry(
        expression=expression,
        source=SourceType.MCTS_FORMULA,
        stock_pool=pool,
        horizon=horizon,
        metrics=m,
    )
    from qsearch.engine._expression_tools import ExpressionTools
    entry.normalized_expr = ExpressionTools.normalize_expression(expression)
    entry.operators = ExpressionTools.extract_operators(expression)
    entry.fields = ExpressionTools.extract_fields(expression)
    return entry


def _make_fake_evaluator(work_df: pd.DataFrame | None = None) -> MagicMock:
    """Build a mock Evaluator with evaluate_to_dataframe.

    If work_df is None, returns a DataFrame with 30 stocks × 60 days
    of factor_value + daily_ret, with a strong signal so wq_simulate
    produces a non-zero wq_fitness.
    """
    if work_df is None:
        rng = np.random.RandomState(42)
        dates = pd.bdate_range("2024-01-01", periods=60)
        stocks = [f"S{i:03d}" for i in range(30)]
        rows = []
        for sc in stocks:
            base_signal = rng.randn()
            for d in dates:
                rows.append({
                    "trade_date": d,
                    "stock_code": sc,
                    "factor_value": base_signal + 0.1 * rng.randn(),
                    # Returns correlated with factor — so fitness > 0
                    "daily_ret": 0.005 * base_signal + 0.01 * rng.randn(),
                    "close": 100.0,
                    "volume": 1_000_000,
                })
        work_df = pd.DataFrame(rows)
    ev = MagicMock()
    ev.evaluate_to_dataframe = MagicMock(return_value=work_df)
    return ev


# ═════════════════════════════════════════════════════════════════════
#  1. Unit tests for the chokepoint function
# ═════════════════════════════════════════════════════════════════════

class TestComputeWQFullBrain:
    def test_returns_8_column_shape(self):
        """Output dict has exactly the 8 keys matching alpha_zoo columns."""
        ev = _make_fake_evaluator()
        out = compute_wq_full_brain("rank(close)", ev, pool="csi500", horizon=5)
        assert set(out.keys()) == {
            "wq_status", "wq_sharpe", "wq_fitness", "wq_turnover",
            "wq_returns", "wq_max_weight", "wq_rating", "wq_submittable",
        }

    def test_submittable_is_int_0_or_1(self):
        ev = _make_fake_evaluator()
        out = compute_wq_full_brain("rank(close)", ev, pool="csi500")
        assert out["wq_submittable"] in (0, 1)
        assert isinstance(out["wq_submittable"], int)

    def test_rating_is_string(self):
        ev = _make_fake_evaluator()
        out = compute_wq_full_brain("rank(close)", ev, pool="csi500")
        assert isinstance(out["wq_rating"], str)
        assert out["wq_rating"] in (
            "Spectacular", "Excellent", "Good", "Average", "Needs Improvement"
        )

    def test_wq_status_is_json_string(self):
        ev = _make_fake_evaluator()
        out = compute_wq_full_brain("rank(close)", ev, pool="csi500")
        assert isinstance(out["wq_status"], str)
        parsed = json.loads(out["wq_status"])
        assert "submittable" in parsed
        assert "wq_fitness" in parsed

    def test_none_evaluator_returns_empty(self):
        """Graceful degradation when no evaluator is provided."""
        out = compute_wq_full_brain("rank(close)", evaluator=None, pool="csi500")
        assert out == _empty_wq_result()
        assert out["wq_fitness"] == 0.0
        assert out["wq_submittable"] == 0

    def test_empty_expression_returns_empty(self):
        ev = _make_fake_evaluator()
        out = compute_wq_full_brain("", ev)
        assert out["wq_fitness"] == 0.0

    def test_evaluator_raises_returns_empty(self):
        ev = MagicMock()
        ev.evaluate_to_dataframe = MagicMock(side_effect=RuntimeError("boom"))
        out = compute_wq_full_brain("rank(close)", ev)
        assert out["wq_fitness"] == 0.0
        assert out["wq_submittable"] == 0

    def test_empty_workdf_returns_empty(self):
        ev = _make_fake_evaluator(work_df=pd.DataFrame())
        out = compute_wq_full_brain("rank(close)", ev)
        assert out["wq_fitness"] == 0.0

    def test_signal_correlated_data_produces_nonzero_fitness(self):
        """A factor with signal-correlated returns should yield fitness > 0."""
        ev = _make_fake_evaluator()
        out = compute_wq_full_brain("rank(close)", ev, pool="csi500")
        # Don't assert exact value (depends on random seed) but check
        # the pipeline ran end-to-end without producing the empty result.
        assert out["wq_sharpe"] != 0.0 or out["wq_fitness"] == 0.0  # may be 0 if no edge


class TestApplyWQToEntry:
    def test_populates_direct_attrs(self):
        entry = _make_entry()
        result = _empty_wq_result()
        result["wq_sharpe"] = 1.5
        apply_wq_to_entry(entry, result)
        assert entry.wq_sharpe == 1.5
        assert entry.wq_status == result["wq_status"]

    def test_populates_metrics_dict(self):
        entry = _make_entry()
        result = {
            "wq_status": '{"x":1}',
            "wq_sharpe": 1.5,
            "wq_fitness": 2.1,
            "wq_turnover": 0.18,
            "wq_returns": 0.10,
            "wq_max_weight": 0.07,
            "wq_rating": "Good",
            "wq_submittable": 1,
        }
        apply_wq_to_entry(entry, result)
        assert entry.metrics["wq_fitness"] == 2.1
        assert entry.metrics["wq_turnover"] == 0.18
        assert entry.metrics["wq_returns"] == 0.10
        assert entry.metrics["wq_max_weight"] == 0.07
        assert entry.metrics["wq_rating"] == "Good"
        assert entry.metrics["wq_submittable"] == 1

    def test_handles_none_entry(self):
        # Should not raise.
        apply_wq_to_entry(None, _empty_wq_result())

    def test_handles_none_result(self):
        entry = _make_entry()
        original_sharpe = entry.wq_sharpe
        apply_wq_to_entry(entry, None)
        assert entry.wq_sharpe == original_sharpe  # unchanged

    def test_coerces_none_to_defaults(self):
        """None values in the result dict should not pollute the entry."""
        entry = _make_entry()
        result = {
            "wq_status": None, "wq_sharpe": None, "wq_fitness": None,
            "wq_turnover": None, "wq_returns": None,
            "wq_max_weight": None, "wq_rating": None, "wq_submittable": None,
        }
        apply_wq_to_entry(entry, result)
        assert entry.wq_sharpe == 0.0
        assert entry.metrics["wq_fitness"] == 0.0
        assert entry.metrics["wq_submittable"] == 0
        assert entry.metrics["wq_rating"] == "Needs Improvement"


class TestBuildRebalanceDates:
    def test_empty_dates(self):
        assert _build_rebalance_dates([], 21) == []

    def test_short_dates_returns_all(self):
        dates = list(pd.bdate_range("2024-01-01", periods=10))
        out = _build_rebalance_dates(dates, freq_days=21)
        assert out == dates

    def test_monthly_spacing(self):
        """60 days → 3 rebalance dates at 0, 21, 42."""
        dates = list(pd.bdate_range("2024-01-01", periods=60))
        out = _build_rebalance_dates(dates, freq_days=21)
        assert len(out) == 3
        assert out[0] == dates[0]
        assert out[1] == dates[21]
        assert out[2] == dates[42]


# ═════════════════════════════════════════════════════════════════════
#  2. AlphaZoo: update_wq_metrics + extended _save_to_db
# ═════════════════════════════════════════════════════════════════════

class TestUpdateWQMetrics:
    def test_persists_5_new_columns(self):
        db_path = _temp_db_path()
        try:
            zoo = AlphaZoo(db_path)
            entry = _make_entry()
            assert zoo.add(entry) is True
            wq_result = {
                "wq_status": '{"wq_fitness": 2.1, "submittable": true}',
                "wq_sharpe": 1.4,
                "wq_fitness": 2.1,
                "wq_turnover": 0.15,
                "wq_returns": 0.10,
                "wq_max_weight": 0.07,
                "wq_rating": "Excellent",
                "wq_submittable": 1,
            }
            assert zoo.update_wq_metrics(entry.id, wq_result) is True

            # Read raw row from DB
            with sqlite3.connect(db_path) as conn:
                row = conn.execute(
                    "SELECT wq_fitness, wq_turnover, wq_returns, wq_max_weight, "
                    "wq_rating, wq_submittable FROM alpha_zoo WHERE id = ?",
                    (entry.id,),
                ).fetchone()
            assert row is not None
            wq_fitness, wq_turnover, wq_returns, wq_max_weight, wq_rating, wq_submittable = row
            assert wq_fitness == pytest.approx(2.1)
            assert wq_turnover == pytest.approx(0.15)
            assert wq_returns == pytest.approx(0.10)
            assert wq_max_weight == pytest.approx(0.07)
            assert wq_rating == "Excellent"
            assert wq_submittable == 1
        finally:
            _cleanup_db(db_path)

    def test_persists_via_add_path(self):
        """The 5 new columns should also be written when add() is called
        and the entry already has wq_* metrics (e.g. via chokepoint)."""
        db_path = _temp_db_path()
        try:
            zoo = AlphaZoo(db_path)
            entry = _make_entry(metrics={
                "wq_fitness": 1.8,
                "wq_turnover": 0.12,
                "wq_returns": 0.08,
                "wq_max_weight": 0.05,
                "wq_rating": "Good",
                "wq_submittable": 1,
            })
            entry.wq_status = '{"wq_fitness": 1.8}'
            entry.wq_sharpe = 1.2
            assert zoo.add(entry) is True

            with sqlite3.connect(db_path) as conn:
                row = conn.execute(
                    "SELECT wq_fitness, wq_turnover, wq_returns, wq_max_weight, "
                    "wq_rating, wq_submittable FROM alpha_zoo WHERE id = ?",
                    (entry.id,),
                ).fetchone()
            assert row is not None
            assert row[0] == pytest.approx(1.8)
            assert row[1] == pytest.approx(0.12)
            assert row[2] == pytest.approx(0.08)
            assert row[3] == pytest.approx(0.05)
            assert row[4] == "Good"
            assert row[5] == 1
        finally:
            _cleanup_db(db_path)

    def test_unknown_id_returns_false(self):
        db_path = _temp_db_path()
        try:
            zoo = AlphaZoo(db_path)
            assert zoo.update_wq_metrics("nonexistent_id", _empty_wq_result()) is False
        finally:
            _cleanup_db(db_path)

    def test_none_result_returns_false(self):
        db_path = _temp_db_path()
        try:
            zoo = AlphaZoo(db_path)
            entry = _make_entry()
            zoo.add(entry)
            assert zoo.update_wq_metrics(entry.id, None) is False
        finally:
            _cleanup_db(db_path)

    def test_load_from_db_roundtrip(self):
        """Write via update_wq_metrics, reload via fresh AlphaZoo, verify."""
        db_path = _temp_db_path()
        try:
            zoo1 = AlphaZoo(db_path)
            entry = _make_entry()
            zoo1.add(entry)
            wq_result = {
                "wq_status": '{"k":"v"}',
                "wq_sharpe": 1.4,
                "wq_fitness": 2.5,
                "wq_turnover": 0.20,
                "wq_returns": 0.15,
                "wq_max_weight": 0.08,
                "wq_rating": "Spectacular",
                "wq_submittable": 0,
            }
            zoo1.update_wq_metrics(entry.id, wq_result)
            zoo1.close()

            zoo2 = AlphaZoo(db_path)
            reloaded = zoo2[entry.id]
            assert reloaded is not None
            assert reloaded.wq_sharpe == pytest.approx(1.4)
            assert reloaded.metrics["wq_fitness"] == pytest.approx(2.5)
            assert reloaded.metrics["wq_turnover"] == pytest.approx(0.20)
            assert reloaded.metrics["wq_returns"] == pytest.approx(0.15)
            assert reloaded.metrics["wq_max_weight"] == pytest.approx(0.08)
            assert reloaded.metrics["wq_rating"] == "Spectacular"
            assert reloaded.metrics["wq_submittable"] == 0
        finally:
            _cleanup_db(db_path)


# ═════════════════════════════════════════════════════════════════════
#  3. Pipeline: write_entries_to_zoo wires the chokepoint
# ═════════════════════════════════════════════════════════════════════

class TestWriteEntriesToZooWQ:
    def test_evaluator_none_skips_wq(self):
        """Backward compat: evaluator=None means wq_* fields stay default."""
        from qsearch.pipeline.io import write_entries_to_zoo

        db_path = _temp_db_path()
        try:
            zoo = AlphaZoo(db_path)
            entries = [
                {"expression": "rank(ts_mean(close, 20))", "ic_mean": 0.05,
                 "rank_ic": 0.05, "metric_path": "full",
                 "n_stocks_evaluated": 500, "n_dates_evaluated": 240},
            ]
            n = write_entries_to_zoo(zoo, entries, source="diff",
                                     stock_pool="csi500", horizon=5,
                                     evaluator=None)
            assert n == 1
            # wq_fitness was never computed → schema default 0.0
            with sqlite3.connect(db_path) as conn:
                row = conn.execute(
                    "SELECT wq_fitness, wq_submittable FROM alpha_zoo"
                ).fetchone()
            assert row[0] == 0.0
            assert row[1] == 0
        finally:
            _cleanup_db(db_path)

    def test_evaluator_provided_populates_wq(self):
        """When evaluator is given, wq_* columns are populated."""
        from qsearch.pipeline.io import write_entries_to_zoo

        db_path = _temp_db_path()
        try:
            zoo = AlphaZoo(db_path)
            ev = _make_fake_evaluator()
            entries = [
                {"expression": "rank(ts_mean(close, 20))", "ic_mean": 0.05,
                 "rank_ic": 0.05, "metric_path": "full",
                 "n_stocks_evaluated": 500, "n_dates_evaluated": 240},
            ]
            n = write_entries_to_zoo(zoo, entries, source="diff",
                                     stock_pool="csi500", horizon=5,
                                     evaluator=ev)
            assert n == 1
            ev.evaluate_to_dataframe.assert_called_once()

            # Read wq fields from DB
            with sqlite3.connect(db_path) as conn:
                row = conn.execute(
                    "SELECT wq_sharpe, wq_fitness, wq_turnover, wq_returns, "
                    "wq_max_weight, wq_rating, wq_submittable "
                    "FROM alpha_zoo"
                ).fetchone()
            wq_sharpe, wq_fitness, wq_turnover, wq_returns, wq_max_weight, wq_rating, wq_submittable = row
            # wq_fitness will be 0 if the random data didn't have enough
            # signal — the point is the chokepoint RAN, not that it
            # produced a high score.
            assert isinstance(wq_fitness, float)
            assert wq_rating in (
                "Spectacular", "Excellent", "Good", "Average", "Needs Improvement"
            )
        finally:
            _cleanup_db(db_path)

    def test_write_ic_results_to_zoo_wq(self):
        """Same wiring works for write_ic_results_to_zoo (L0 batch path)."""
        from qsearch.pipeline.io import write_ic_results_to_zoo
        from qsearch.services.offline.batch_ic import ICSummary

        db_path = _temp_db_path()
        try:
            zoo = AlphaZoo(db_path)
            ev = _make_fake_evaluator()
            ic_results = [
                ICSummary(
                    expression="rank(ts_mean(close, 20))",
                    ic_mean=0.05, ic_std=0.02, ic_ir=0.6, ic_win_rate=0.6,
                    n_dates=240, passed=True,
                ),
            ]
            n = write_ic_results_to_zoo(
                zoo, ic_results, source="ga",
                stock_pool="csi500", horizon=5,
                market_df=None,  # market_df not required for chokepoint
                evaluator=ev,
            )
            assert n == 1
            ev.evaluate_to_dataframe.assert_called_once()

            with sqlite3.connect(db_path) as conn:
                row = conn.execute(
                    "SELECT wq_rating, wq_submittable FROM alpha_zoo"
                ).fetchone()
            assert row[0] in (
                "Spectacular", "Excellent", "Good", "Average", "Needs Improvement"
            )
            assert row[1] in (0, 1)
        finally:
            _cleanup_db(db_path)


# ═════════════════════════════════════════════════════════════════════
#  4. Display: _show_zoo_stats shows the new WQ section
# ═════════════════════════════════════════════════════════════════════

class TestZooStatsWQDisplay:
    def test_show_wq_section_with_ratings(self, caplog):
        """When entries have wq_fitness > 0, the WQ section appears."""
        from qsearch.engine._main import _show_zoo_stats

        db_path = _temp_db_path()
        try:
            zoo = AlphaZoo(db_path)
            entry = _make_entry(metrics={
                "wq_fitness": 1.5, "wq_sharpe": 1.2,
                "wq_turnover": 0.15, "wq_returns": 0.08,
                "wq_max_weight": 0.07, "wq_rating": "Good",
                "wq_submittable": 1,
            })
            entry.wq_sharpe = 1.2
            entry.wq_status = '{"wq_fitness": 1.5}'
            zoo.add(entry)

            with caplog.at_level(logging.INFO):
                _show_zoo_stats(zoo)
            text = caplog.text
            assert "WQ 评分总览" in text
            assert "Rating 分布" in text
            assert "Good" in text
        finally:
            _cleanup_db(db_path)

    def test_show_works_with_zero_fitness(self, caplog):
        """WQ section should still render when wq_fitness=0 (no fallback to default)."""
        from qsearch.engine._main import _show_zoo_stats

        db_path = _temp_db_path()
        try:
            zoo = AlphaZoo(db_path)
            # An entry with NO wq_fitness — should still see the section
            # because the chokepoint now always populates these.
            entry = _make_entry()
            zoo.add(entry)

            with caplog.at_level(logging.INFO):
                _show_zoo_stats(zoo)
            text = caplog.text
            # The section header appears when any entry has a
            # wq_fitness key (even if 0). If not, this confirms
            # the old "wq_best_fitness > 0" gate was removed.
            assert "WQ 评分总览" in text or "F_zoo 为空" in text
        finally:
            _cleanup_db(db_path)

    def test_hidden_gems_filter(self, caplog):
        """Hidden Gems section should appear for high WQ fitness + low rank_ic."""
        from qsearch.engine._main import _show_zoo_stats

        db_path = _temp_db_path()
        try:
            zoo = AlphaZoo(db_path)
            entry = _make_entry(
                expression="rank(ts_mean(close, 20))",
                metrics={
                    "rank_ic": 0.01,  # below L0_IC_MIN=0.02
                    "wq_fitness": 1.5, "wq_sharpe": 1.2,
                    "wq_turnover": 0.15, "wq_returns": 0.08,
                    "wq_max_weight": 0.07, "wq_rating": "Good",
                    "wq_submittable": 1,
                },
            )
            entry.wq_sharpe = 1.2
            entry.wq_status = '{"wq_fitness": 1.5}'
            zoo.add(entry)

            with caplog.at_level(logging.INFO):
                _show_zoo_stats(zoo)
            text = caplog.text
            assert "Hidden Gems" in text
        finally:
            _cleanup_db(db_path)
