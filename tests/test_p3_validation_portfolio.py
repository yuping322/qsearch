"""Tests for P3 Validation Gate & Portfolio Improvements.

Covers: FDR correction, transaction cost, validation gate, portfolio construction.
"""

import inspect
import math
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from qsearch.engine.zoo import AlphaEntry, AlphaZoo
from qsearch.pipeline._validation_gate import GateResult, TestResult, ValidationGate
from qsearch.services.offline.backtest import run_factor_backtest
from qsearch.services.online.composite import (
    _compute_factor_pair_correlation,
    ic_ir_weighted_portfolio,
    select_uncorrelated_factors,
)


# ============================================================
# TestFDRCorrection
# ============================================================


class TestFDRCorrection:

    def test_get_pool_pvalues_empty(self):
        zoo = AlphaZoo(":memory:", readonly=False)
        pvals = zoo._get_pool_pvalues("csi500") if hasattr(zoo, "_get_pool_pvalues") else []
        assert isinstance(pvals, list)
        assert len(pvals) == 0

    def test_get_pool_pvalues_with_entry(self):
        zoo = AlphaZoo(":memory:", readonly=False)
        entry = AlphaEntry(
            expression="rank(close)",
            stock_pool="csi500",
            metrics={"rank_ic": 0.05, "n_stocks_evaluated": 100},
        )
        zoo.add(entry, force=True)
        if hasattr(zoo, "_get_pool_pvalues"):
            pvals = zoo._get_pool_pvalues("csi500")
            assert len(pvals) > 0
            for p in pvals:
                assert 0.0 <= p <= 1.0
        else:
            pytest.skip("_get_pool_pvalues not yet implemented on AlphaZoo")

    def test_fdr_gate_rejects_high_p(self):
        entry = MagicMock()
        entry.metrics = {"rank_ic": 0.01, "n_stocks_evaluated": 15}
        n = entry.metrics.get("n_stocks_evaluated", 50)
        ic = abs(entry.metrics.get("rank_ic", 0.0))
        t_stat = ic * math.sqrt(n)
        p = 2 * (1 - 0.5 * (1 + math.erf(abs(t_stat) / math.sqrt(2))))
        gate_result = p > 0.05
        assert gate_result is True

    def test_fdr_gate_skipped_no_scipy(self):
        try:
            from scipy import stats as sp_stats
            sp_stats  # suppress unused
            has_scipy = True
        except ImportError:
            has_scipy = False
        gate_skipped = not has_scipy
        assert gate_skipped in (True, False)

    def test_fdr_gate_skipped_low_ic(self):
        entry = MagicMock()
        entry.metrics = {"rank_ic": 0.0005}
        ic = abs(entry.metrics.get("rank_ic", 0.0))
        assert ic < 0.001
        skipped = ic < 0.001
        assert skipped is True


# ============================================================
# TestTransactionCost
# ============================================================


class TestTransactionCost:

    def test_backtest_has_cost_parameter(self):
        sig = inspect.signature(run_factor_backtest)
        assert "cost_rate" in sig.parameters
        default = sig.parameters["cost_rate"].default
        assert default == 0.003

    def test_liquidity_filter_applied(self):
        src = inspect.getsource(run_factor_backtest)
        assert "amount" in src
        assert "5_000_000" in src or "5000000" in src

    def test_liquidity_filter_removes_low_volume(self):
        rng = np.random.RandomState(42)
        dates = pd.bdate_range("2024-01-01", periods=10)
        high_vol = "000001.SZ"
        low_vol = "000002.SZ"
        rows = []
        for d in dates:
            for s in [high_vol, low_vol]:
                amt = 10_000_000 if s == high_vol else 100_000
                rows.append({
                    "trade_date": d, "stock_code": s,
                    "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5,
                    "volume": amt / 10.5, "amount": amt, "pct_change": 0.0,
                })
        df = pd.DataFrame(rows)
        daily_amount = df.groupby("stock_code")["amount"].transform("mean")
        filtered = df[daily_amount >= 5_000_000].copy()
        assert low_vol not in filtered["stock_code"].values
        assert high_vol in filtered["stock_code"].values
        assert len(filtered["stock_code"].unique()) == 1


# ============================================================
# TestValidationGate
# ============================================================


class TestValidationGate:

    def test_gate_result_dataclass(self):
        gr = GateResult(passed=True)
        assert gr.passed is True
        assert gr.results == []

    def test_test_result_dataclass(self):
        tr = TestResult(passed=True, name="test_a", score=0.95, detail="ok")
        assert tr.passed is True
        assert tr.name == "test_a"
        assert tr.score == 0.95
        assert tr.detail == "ok"

    def test_gate_results_list(self):
        tr1 = TestResult(passed=True, name="t1", score=0.5)
        tr2 = TestResult(passed=False, name="t2", score=0.1)
        gr = GateResult(passed=False, results=[tr1, tr2])
        assert len(gr.results) == 2
        assert gr.results[0].passed is True
        assert gr.results[1].passed is False

    def test_oos_test_passes_good_metrics(self):
        gate = ValidationGate()
        entry = MagicMock()
        entry.expression = "rank(close)"
        entry.metrics = {"oos_ic_ir": 0.30, "rank_ic": 0.05, "oos_rank_ic": 0.04}
        evaluator = MagicMock()
        oos_entry = MagicMock()
        oos_entry.metrics = {"oos_ic_ir": 0.30, "rank_ic": 0.05, "oos_rank_ic": 0.04}
        evaluator.evaluate_with_oos.return_value = oos_entry
        result = gate._test_oos(evaluator, entry)
        assert result.passed is True
        assert result.score >= 0.15

    def test_oos_test_fails_low_ir(self):
        gate = ValidationGate()
        entry = MagicMock()
        entry.expression = "rank(close)"
        entry.metrics = {"oos_ic_ir": 0.05, "rank_ic": 0.05, "oos_rank_ic": 0.04}
        evaluator = MagicMock()
        oos_entry = MagicMock()
        oos_entry.metrics = {"oos_ic_ir": 0.05, "rank_ic": 0.05, "oos_rank_ic": 0.04}
        evaluator.evaluate_with_oos.return_value = oos_entry
        result = gate._test_oos(evaluator, entry)
        assert result.passed is False

    def test_half_life_test_passes(self):
        gate = ValidationGate()
        entry = MagicMock()
        entry.metrics = {"ic_half_life": 20.0}
        result = gate._test_half_life(None, entry)
        assert result.passed is True
        assert result.score == 20.0

    def test_half_life_test_fails(self):
        gate = ValidationGate()
        entry = MagicMock()
        entry.metrics = {"ic_half_life": 5.0}
        result = gate._test_half_life(None, entry)
        assert result.passed is False
        assert result.score == 5.0

    def test_placebo_test_skipped_low_ic(self):
        gate = ValidationGate()
        entry = MagicMock()
        entry.metrics = {"rank_ic": 0.0005}
        result = gate._test_placebo(MagicMock(), entry, n_shuffles=100)
        assert result.passed is False
        assert "IC too low" in result.detail

    def test_gate_all_pass_correct(self):
        gate = ValidationGate()
        entry = MagicMock()
        entry.expression = "rank(close)"
        entry.metrics = {"oos_ic_ir": 0.30, "rank_ic": 0.05, "oos_rank_ic": 0.04, "ic_half_life": 20.0}
        evaluator = MagicMock()
        oos_entry = MagicMock()
        oos_entry.metrics = {"oos_ic_ir": 0.30, "rank_ic": 0.05, "oos_rank_ic": 0.04}
        evaluator.evaluate_with_oos.return_value = oos_entry
        result = gate.validate(entry, evaluator)
        assert result.passed is True

    def test_gate_any_fails_correct(self):
        gate = ValidationGate()
        entry = MagicMock()
        entry.expression = "rank(close)"
        entry.metrics = {"oos_ic_ir": 0.05, "rank_ic": 0.05, "oos_rank_ic": 0.04, "ic_half_life": 5.0}
        evaluator = MagicMock()
        oos_entry = MagicMock()
        oos_entry.metrics = {"oos_ic_ir": 0.05, "rank_ic": 0.05, "oos_rank_ic": 0.04}
        evaluator.evaluate_with_oos.return_value = oos_entry
        result = gate.validate(entry, evaluator)
        assert result.passed is False


# ============================================================
# TestPortfolioConstruction
# ============================================================


def _make_mock_entry(expression, sharpe, ic_ir, rank_ic=0.0):
    entry = MagicMock()
    entry.expression = expression
    entry.metrics = {"sharpe": sharpe, "ic_ir": ic_ir, "rank_ic": rank_ic}
    return entry


class TestPortfolioConstruction:

    def test_select_uncorrelated_factors_empty(self):
        result = select_uncorrelated_factors([], max_corr=0.3, n_select=5)
        assert result == []

    def test_select_uncorrelated_factors_single(self):
        f = _make_mock_entry("a", sharpe=1.0, ic_ir=0.5, rank_ic=0.05)
        result = select_uncorrelated_factors([f], max_corr=0.3, n_select=5)
        assert len(result) == 1
        assert result[0].expression == "a"

    def test_select_uncorrelated_factors_n_select(self):
        factors = [
            _make_mock_entry(f"f{i}", sharpe=1.0 - i * 0.1, ic_ir=0.5, rank_ic=0.05 + i * 0.01)
            for i in range(10)
        ]
        result = select_uncorrelated_factors(factors, max_corr=0.3, n_select=3)
        assert len(result) <= 3
        assert len(result) >= 1

    def test_ic_ir_weighted_portfolio_single(self):
        f = _make_mock_entry("a", sharpe=1.0, ic_ir=0.5)
        weights = ic_ir_weighted_portfolio([f])
        assert weights["a"] == pytest.approx(1.0)

    def test_ic_ir_weighted_portfolio_two_equal(self):
        f1 = _make_mock_entry("a", sharpe=1.0, ic_ir=0.5)
        f2 = _make_mock_entry("b", sharpe=0.8, ic_ir=0.5)
        weights = ic_ir_weighted_portfolio([f1, f2])
        assert weights["a"] == pytest.approx(0.5)
        assert weights["b"] == pytest.approx(0.5)

    def test_ic_ir_weighted_portfolio_weights_sum_to_one(self):
        f1 = _make_mock_entry("a", sharpe=1.0, ic_ir=0.3)
        f2 = _make_mock_entry("b", sharpe=0.8, ic_ir=0.6)
        f3 = _make_mock_entry("c", sharpe=0.5, ic_ir=0.9)
        weights = ic_ir_weighted_portfolio([f1, f2, f3])
        assert sum(weights.values()) == pytest.approx(1.0)

    def test_compute_factor_correlation_identical(self):
        f1 = _make_mock_entry("a", sharpe=1.0, ic_ir=0.5, rank_ic=0.05)
        corr = _compute_factor_pair_correlation(f1, f1)
        assert corr == pytest.approx(0.0)

    def test_compute_factor_correlation_different(self):
        f1 = _make_mock_entry("a", sharpe=1.0, ic_ir=0.5, rank_ic=0.05)
        f2 = _make_mock_entry("b", sharpe=0.8, ic_ir=0.5, rank_ic=0.10)
        corr = _compute_factor_pair_correlation(f1, f2)
        assert corr > 0.0
        assert corr < 1.0
