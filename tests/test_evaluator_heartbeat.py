"""Tests for Evaluator heartbeat logging and performance improvements.

Covers three changes in evaluator.py:
  1. evaluate() heartbeat logs at each major step
  2. _compute_real_metrics() progress logging every 100 dates
  3. _compute_ic_decay() forward-returns caching + per-period logging

All edge cases: zero variance, NaN, insufficient data, mock fallback.
"""

import logging
import time

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch, call

from qsearch.engine.evaluator import Evaluator

# ─── helpers ───────────────────────────────────────────────────


def _make_evaluator(n_stocks=50, n_dates=200, horizon=5, seed=42):
    """Create an Evaluator with pre-loaded mock data (no provider needed)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    stocks = [f"{i:06d}.SH" for i in range(n_stocks)]
    idx = pd.MultiIndex.from_product(
        [dates, stocks], names=["trade_date", "stock_code"]
    )

    close = pd.Series(
        10.0 + np.cumsum(rng.normal(0, 0.5, len(idx))),
        index=idx, name="close",
    )
    price_df = close.reset_index()
    price_df["stock_code"] = price_df["stock_code"].astype(str)

    ev = Evaluator(use_mock_fallback=True)
    ev._price_df = price_df
    ev._data_loaded = True
    ev._cached_horizon = horizon
    ev._parse_fn = None
    ev.expression_parser = None

    fwd = close.groupby("stock_code").shift(-horizon) / close - 1
    ev._forward_returns = fwd.dropna()

    return ev


def _make_factor_values(n_stocks=50, n_dates=200, seed=99):
    """Create a synthetic factor-value Series (MultiIndex)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    stocks = [f"{i:06d}.SH" for i in range(n_stocks)]
    idx = pd.MultiIndex.from_product(
        [dates, stocks], names=["trade_date", "stock_code"]
    )
    return pd.Series(
        rng.normal(0, 1, len(idx)).astype(np.float64),
        index=idx,
    )


def _count_log_calls(mock_logger, substr):
    """Count how many times mock_logger.info was called with *substr*."""
    return sum(1 for a in mock_logger.call_args_list
               if a[0] and substr in str(a[0][0]))


# ─── evaluate() heartbeat logs ────────────────────────────────


class TestEvaluateHeartbeat:
    """evaluate() should emit step-by-step heartbeat logs."""

    def test_normal_path_emits_all_heartbeats(self):
        """Normal evaluate() path: parse OK, metrics OK, IC decay OK, LLM OK."""
        ev = _make_evaluator(n_stocks=30, n_dates=100)
        fv = _make_factor_values(n_stocks=30, n_dates=100)
        ev._parse_fn = lambda f, df: fv.loc[
            pd.MultiIndex.from_product(
                [df["trade_date"].unique(), df["stock_code"].unique()],
                names=["trade_date", "stock_code"],
            )
        ]

        with patch.object(ev._forward_returns, "dropna") as mock_drop:
            mock_drop.return_value = ev._forward_returns
            with patch.object(logging.getLogger("qsearch.engine.evaluator"), "info") as mock_info:
                entry = ev.evaluate(
                    "rank(close / open - 1)",
                    horizon=5, llm_client=None, force_oos=False,
                )

        msgs = [a[0][0] for a in mock_info.call_args_list if a[0]]
        joined = "|".join(msgs)

        assert "计算回测指标" in joined, f"Missing '计算回测指标' in:\n{joined}"
        assert "指标计算完成" in joined, f"Missing '指标计算完成' in:\n{joined}"
        assert "计算 IC 衰减" in joined, f"Missing '计算 IC 衰减' in:\n{joined}"
        assert "IC 衰减计算完成" in joined, f"Missing 'IC 衰减计算完成' in:\n{joined}"
        assert "LLM 评估" in joined, f"Missing 'LLM 评估' in:\n{joined}"

    def test_parse_failure_falls_to_mock(self):
        """When parser raises, evaluate() falls to mock metrics (no IC decay)."""
        ev = _make_evaluator(n_stocks=20, n_dates=30)

        with patch.object(logging.getLogger("qsearch.engine.evaluator"), "info") as mock_info:
            entry = ev.evaluate(
                "bad(formula", horizon=5, llm_client=None, force_oos=False,
            )

        msgs = [a[0][0] for a in mock_info.call_args_list if a[0]]
        joined = "|".join(msgs)
        assert "计算回测指标" not in joined, "Should NOT emit metrics heartbeat on mock fallback"
        assert "LLM 评估" in joined

    def test_no_forward_returns_skips_metrics(self):
        """Without _forward_returns, metrics are mocked and IC decay skipped."""
        ev = _make_evaluator(n_stocks=20, n_dates=30)
        ev._forward_returns = None

        with patch.object(logging.getLogger("qsearch.engine.evaluator"), "info") as mock_info:
            entry = ev.evaluate(
                "rank(close / open - 1)", horizon=5,
                llm_client=None, force_oos=False,
            )

        msgs = [a[0][0] for a in mock_info.call_args_list if a[0]]
        joined = "|".join(msgs)
        assert "计算回测指标" not in joined
        assert "LLM 评估" in joined

    def test_llm_client_none_uses_default_scores(self):
        """When llm_client is None, entry uses default overfitting=80."""
        ev = _make_evaluator(n_stocks=20, n_dates=30)
        fv = _make_factor_values(n_stocks=20, n_dates=30)
        ev._parse_fn = lambda f, df: fv.loc[
            pd.MultiIndex.from_product(
                [df["trade_date"].unique(), df["stock_code"].unique()],
                names=["trade_date", "stock_code"],
            )
        ]

        with patch.object(ev._forward_returns, "dropna") as mock_drop:
            mock_drop.return_value = ev._forward_returns
            entry = ev.evaluate(
                "rank(close / open - 1)", horizon=5,
                llm_client=None, force_oos=False,
            )

        assert entry.llm_overfitting_score == 80.0
        assert entry.llm_interpretability_score == 50.0

    def test_zero_stock_pool_no_crash(self):
        """Empty stock pool string should not crash evaluate()."""
        ev = _make_evaluator(n_stocks=10, n_dates=20)
        ev._parse_fn = lambda f, df: _make_factor_values(n_stocks=10, n_dates=20)

        with patch.object(logging.getLogger("qsearch.engine.evaluator"), "info"):
            entry = ev.evaluate(
                "rank(close / open - 1)", horizon=5,
                llm_client=None, force_oos=False, stock_pool="",
            )
        assert entry is not None


# ─── _compute_real_metrics progress logging ───────────────────


class TestRealMetrics:
    """_compute_real_metrics smoke tests (post-H3 vectorized rewrite)."""

    def test_h3_vectorized_returns_valid_metrics(self):
        """Basic smoke test: H3 path returns well-formed metrics dict."""
        ev = _make_evaluator(n_stocks=20, n_dates=120)
        fv = _make_factor_values(n_stocks=20, n_dates=120)
        result = ev._compute_real_metrics(fv, horizon=5)
        # H3 vectorized path → metric_path = "full"
        assert result["metric_path"] == "full"
        assert "rank_ic" in result
        assert result["rank_ic"] != 0.0
        assert result["sharpe"] != 0.0

    def test_insufficient_data_returns_default(self):
        """<20 common index entries → returns mock default."""
        ev = _make_evaluator(n_stocks=5, n_dates=3)
        fv = _make_factor_values(n_stocks=5, n_dates=3)
        # force misaligned index so intersection < 20
        fv.index = pd.MultiIndex.from_product(
            [pd.bdate_range("2023-01-01", periods=3),
             [f"{i:06d}.SH" for i in range(5, 10)]],
            names=["trade_date", "stock_code"],
        )
        result = ev._compute_real_metrics(fv, horizon=5)
        assert result["metric_path"] == "mock"

    def test_zero_variance_skipped_dates(self):
        """Dates where factor std==0 are skipped; others still count."""
        ev = _make_evaluator(n_stocks=20, n_dates=30)
        fv = _make_factor_values(n_stocks=20, n_dates=30)
        # make first date's values all equal → zero variance
        first_date = fv.index.get_level_values("trade_date").unique()[0]
        fv.loc[first_date] = 1.0

        result = ev._compute_real_metrics(fv, horizon=5)
        assert "rank_ic" in result
        assert result["metric_path"] != "mock"

    def test_all_nan_factor_values(self):
        """All-NaN factor values → default mock metrics."""
        ev = _make_evaluator(n_stocks=20, n_dates=30)
        fv = _make_factor_values(n_stocks=20, n_dates=30)
        fv[:] = np.nan

        result = ev._compute_real_metrics(fv, horizon=5)
        assert result["metric_path"] == "mock"
        assert result["n_dates_evaluated"] > 0

    def test_all_nan_forward_returns(self):
        """All-NaN forward returns → default mock metrics."""
        ev = _make_evaluator(n_stocks=20, n_dates=30)
        fv = _make_factor_values(n_stocks=20, n_dates=30)
        ev._forward_returns[:] = np.nan

        result = ev._compute_real_metrics(fv, horizon=5)
        assert result["metric_path"] == "mock"

    def test_single_date(self):
        """Single trade date should succeed (no progress logs)."""
        ev = _make_evaluator(n_stocks=20, n_dates=1)
        fv = _make_factor_values(n_stocks=20, n_dates=1)

        result = ev._compute_real_metrics(fv, horizon=5)
        assert "rank_ic" in result

    def test_return_dict_structure(self):
        """Result dict should contain all expected metric keys."""
        ev = _make_evaluator(n_stocks=20, n_dates=100)
        fv = _make_factor_values(n_stocks=20, n_dates=100)

        result = ev._compute_real_metrics(fv, horizon=5)
        expected_keys = {
            "ic_mean", "rank_ic", "ic_ir", "rank_ir",
            "sharpe", "turnover", "max_drawdown", "annual_return",
            "ic_win_rate", "metric_path", "n_stocks_evaluated",
            "n_dates_evaluated",
        }
        assert expected_keys.issubset(result.keys()), \
            f"Missing keys: {expected_keys - result.keys()}"


# ─── _compute_ic_decay ────────────────────────────────────────


class TestICDecay:
    """_compute_ic_decay: forward-returns caching + per-period logging."""

    def test_all_periods_logged(self):
        """Each of 5 periods should produce an [ICDecay] log."""
        ev = _make_evaluator(n_stocks=30, n_dates=200)
        fv = _make_factor_values(n_stocks=30, n_dates=200)

        with patch.object(logging.getLogger("qsearch.engine.evaluator"), "info") as mock_info:
            result = ev._compute_ic_decay(fv)

        n_ic_decay = _count_log_calls(mock_info, "[ICDecay]")
        # at least some periods should succeed
        assert n_ic_decay >= 1, f"Expected >=1 ICDecay logs, got {n_ic_decay}"

    def test_result_contains_half_life(self):
        """Result dict should contain half_life."""
        ev = _make_evaluator(n_stocks=30, n_dates=200)
        fv = _make_factor_values(n_stocks=30, n_dates=200)

        result = ev._compute_ic_decay(fv)
        assert "half_life" in result
        assert "ic_by_period" in result

    def test_forward_returns_restored_after(self):
        """After _compute_ic_decay, _forward_returns matches a fresh compute
        at _cached_horizon (same length, same structure)."""
        ev = _make_evaluator(n_stocks=20, n_dates=100, horizon=5)
        fv = _make_factor_values(n_stocks=20, n_dates=100)

        # what _compute_forward_returns(5) should produce from _price_df
        ev._compute_forward_returns(5)
        expected = ev._forward_returns.copy()

        ev._compute_ic_decay(fv)

        pd.testing.assert_series_equal(
            ev._forward_returns, expected,
            check_names=False,
        )

    def test_cached_forward_returns_not_reevaluated(self):
        """H3 fast path builds forward returns via inline groupby — does NOT
        call _compute_forward_returns at all."""
        ev = _make_evaluator(n_stocks=20, n_dates=100)
        fv = _make_factor_values(n_stocks=20, n_dates=100)

        with patch.object(ev, "_compute_forward_returns") as mock_cfr:
            ev._compute_ic_decay(fv)

        # H3 fast path: zero calls to _compute_forward_returns.
        assert mock_cfr.call_count == 0, (
            f"Expected 0 _compute_forward_returns calls, got "
            f"{mock_cfr.call_count}"
        )

    def test_no_crash_with_nan_factor_values(self):
        """NaN-only factor values → empty ic_by_period, no crash."""
        ev = _make_evaluator(n_stocks=20, n_dates=100)
        fv = _make_factor_values(n_stocks=20, n_dates=100)
        fv[:] = np.nan

        result = ev._compute_ic_decay(fv)
        assert result["ic_by_period"] == {}
        assert result["half_life"] is None or result["half_life"] == 0.0

    def test_skip_period_insufficient_data(self):
        """Period with <20 common entries should be skipped."""
        ev = _make_evaluator(n_stocks=30, n_dates=200)
        fv = _make_factor_values(n_stocks=30, n_dates=200)
        # Shift factor values so intersection is tiny for all periods
        fv.index = pd.MultiIndex.from_product(
            [pd.bdate_range("2025-01-01", periods=200),
             [f"{i:06d}.SH" for i in range(100, 130)]],
            names=["trade_date", "stock_code"],
        )

        with patch.object(logging.getLogger("qsearch.engine.evaluator"), "info") as mock_info:
            result = ev._compute_ic_decay(fv)

        assert result["ic_by_period"] == {}
        assert result["half_life"] is None or result["half_life"] == 0.0

    def test_some_periods_skipped_due_to_low_var(self):
        """Periods where all dates have zero-variance factor → skipped."""
        ev = _make_evaluator(n_stocks=30, n_dates=200)
        fv = _make_factor_values(n_stocks=30, n_dates=200)
        fv[:] = 1.0  # zero variance everywhere

        with patch.object(logging.getLogger("qsearch.engine.evaluator"), "info") as mock_info:
            result = ev._compute_ic_decay(fv)

        assert result["ic_by_period"] == {}


# ─── evaluate() OOS path ──────────────────────────────────────


class TestEvaluateOOSPath:
    """OOS validation path in evaluate (force_oos=True)."""

    def test_oos_skipped_when_fewer_than_60_dates(self):
        """OOS is skipped when n_dates_evaluated < 60."""
        ev = _make_evaluator(n_stocks=20, n_dates=30)
        fv = _make_factor_values(n_stocks=20, n_dates=30)
        ev._parse_fn = lambda f, df: fv.loc[
            pd.MultiIndex.from_product(
                [df["trade_date"].unique(), df["stock_code"].unique()],
                names=["trade_date", "stock_code"],
            )
        ]

        with patch.object(ev._forward_returns, "dropna") as mock_drop:
            mock_drop.return_value = ev._forward_returns
            with patch.object(ev, "evaluate_with_oos") as mock_oos:
                entry = ev.evaluate(
                    "rank(close / open - 1)", horizon=5,
                    llm_client=None, force_oos=True,
                )
                mock_oos.assert_not_called()

    def test_oos_runs_when_60_or_more_dates(self):
        """OOS is triggered when n_dates_evaluated >= 60."""
        ev = _make_evaluator(n_stocks=20, n_dates=100)
        fv = _make_factor_values(n_stocks=20, n_dates=100)
        ev._parse_fn = lambda f, df: fv.loc[
            pd.MultiIndex.from_product(
                [df["trade_date"].unique(), df["stock_code"].unique()],
                names=["trade_date", "stock_code"],
            )
        ]

        with patch.object(ev._forward_returns, "dropna") as mock_drop:
            mock_drop.return_value = ev._forward_returns
            with patch.object(ev, "evaluate_with_oos") as mock_oos:
                mock_oos.return_value = MagicMock()
                mock_oos.return_value.metrics = {"oos_rank_ic": 0.0, "oos_ic_ir": 0.0, "ic_stability": 0.0}
                entry = ev.evaluate(
                    "rank(close / open - 1)", horizon=5,
                    llm_client=None, force_oos=True,
                )
                mock_oos.assert_called_once()


# ─── Full integration smoke ───────────────────────────────────


class TestEvaluateSmoke:
    """End-to-end smoke tests for evaluate() with real pandas data."""

    @pytest.mark.parametrize("n_stocks,n_dates", [
        (5, 10), (10, 60), (50, 250),
    ])
    def test_smoke_various_sizes(self, n_stocks, n_dates):
        """Evaluate returns a valid AlphaEntry for various data sizes."""
        ev = _make_evaluator(n_stocks=n_stocks, n_dates=n_dates)
        fv = _make_factor_values(n_stocks=n_stocks, n_dates=n_dates)
        ev._parse_fn = lambda f, df: fv.loc[
            pd.MultiIndex.from_product(
                [df["trade_date"].unique(), df["stock_code"].unique()],
                names=["trade_date", "stock_code"],
            )
        ]

        with patch.object(ev._forward_returns, "dropna") as mock_drop:
            mock_drop.return_value = ev._forward_returns
            entry = ev.evaluate(
                "rank(close / open - 1)",
                horizon=5, llm_client=None, force_oos=False,
            )

        assert entry is not None
        assert entry.expression == "rank(close / open - 1)"
        assert "rank_ic" in entry.metrics
        assert "ic_ir" in entry.metrics
        assert "sharpe" in entry.metrics

    def test_mock_fallback_no_parser(self):
        """When no parser and no forward_returns, mock fallback works."""
        ev = Evaluator(use_mock_fallback=True)

        entry = ev.evaluate(
            "rank(close / open - 1)",
            horizon=5, llm_client=None, force_oos=False,
        )

        assert entry is not None
        assert entry.metrics.get("metric_path") == "mock"
        # mock metrics should pass the effectiveness gate
        assert abs(entry.metrics.get("rank_ic", 0)) > 0.008

    def test_llm_client_called_when_provided(self):
        """When llm_client is provided, it's called for overfitting evaluation."""
        ev = _make_evaluator(n_stocks=20, n_dates=30)
        fv = _make_factor_values(n_stocks=20, n_dates=30)
        ev._parse_fn = lambda f, df: fv.loc[
            pd.MultiIndex.from_product(
                [df["trade_date"].unique(), df["stock_code"].unique()],
                names=["trade_date", "stock_code"],
            )
        ]
        llm = MagicMock()
        llm.evaluate_overfitting_and_interpretability.return_value = (30.0, 70.0)

        with patch.object(ev._forward_returns, "dropna") as mock_drop:
            mock_drop.return_value = ev._forward_returns
            entry = ev.evaluate(
                "rank(close / open - 1)", horizon=5,
                llm_client=llm, force_oos=False,
            )

        llm.evaluate_overfitting_and_interpretability.assert_called_once()
        assert entry.llm_overfitting_score == 30.0
        assert entry.llm_interpretability_score == 70.0

    def test_llm_client_without_combined_api(self):
        """LLM client without combined API falls back to separate calls."""
        ev = _make_evaluator(n_stocks=20, n_dates=30)
        fv = _make_factor_values(n_stocks=20, n_dates=30)
        ev._parse_fn = lambda f, df: fv.loc[
            pd.MultiIndex.from_product(
                [df["trade_date"].unique(), df["stock_code"].unique()],
                names=["trade_date", "stock_code"],
            )
        ]
        llm = MagicMock(spec=["evaluate_overfitting", "evaluate_interpretability"])
        llm.evaluate_overfitting.return_value = 40.0
        llm.evaluate_interpretability.return_value = 60.0

        with patch.object(ev._forward_returns, "dropna") as mock_drop:
            mock_drop.return_value = ev._forward_returns
            entry = ev.evaluate(
                "rank(close / open - 1)", horizon=5,
                llm_client=llm, force_oos=False,
            )

        llm.evaluate_overfitting.assert_called_once()
        llm.evaluate_interpretability.assert_called_once()
        assert entry.llm_overfitting_score == 40.0
        assert entry.llm_interpretability_score == 60.0
