"""Comprehensive tests for ga_adapter.py — all paths, edge cases, failure modes."""
import logging
from unittest.mock import MagicMock, patch, ANY

import numpy as np
import pytest

from qsearch.pipeline.context import PipelineConfig
from qsearch.pipeline.ga_adapter import run_ga_stage


# ── Helpers ──────────────────────────────────────────────────────────

def _make_mock_ic_summary(expression: str, ic_mean: float = 0.05, ic_ir: float = 0.5):
    obj = MagicMock()
    obj.expression = expression
    obj.ic_mean = ic_mean
    obj.ic_std = 0.02
    obj.ic_ir = ic_ir
    obj.ic_win_rate = 0.6
    obj.n_dates = 100
    obj.passed = True
    return obj


def _make_mock_ga_result(passed: list, best_fitness: float = 0.75):
    result = MagicMock()
    result.passed = passed
    best = MagicMock()
    best.fitness = best_fitness
    result.best = best
    result.to_zoo_entries.return_value = [
        {
            "expression": ic.expression,
            "ic_mean": ic.ic_mean,
            "rank_ic": ic.ic_mean,
            "ic_ir": ic.ic_ir,
        }
        for ic in passed
    ]
    return result


def _make_mock_market_df(n_stocks: int = 50, n_days: int = 60):
    import pandas as pd
    import itertools

    dates = pd.bdate_range("2024-01-01", periods=n_days)
    codes = [f"Stock{i:04d}" for i in range(n_stocks)]
    rows = []
    for code, d in itertools.product(codes, dates):
        rows.append({
            "stock_code": code,
            "trade_date": d,
            "close": 100.0,
            "open": 100.0,
            "high": 105.0,
            "low": 95.0,
            "volume": 1e6,
            "amount": 1e8,
            "vwap": 100.5,
            "returns": 0.0,
            "adv20": 1e6,
        })
    return pd.DataFrame(rows)


def _make_mock_ctx(stock_pools=None):
    if stock_pools is None:
        stock_pools = ["hs300"]
    cfg = PipelineConfig()
    cfg.stock_pools = stock_pools
    cfg.ga_population_size = 150
    cfg.ga_n_generations = 15
    cfg.ga_n_seeds_from_zoo = 20
    cfg.ga_ic_threshold = 0.02
    cfg.ga_ic_ir_threshold = 0.3
    cfg.horizon = 5

    ctx = MagicMock()
    ctx.cfg = cfg
    ctx.zoo = MagicMock()
    ctx.get_market_df_for_ga.return_value = _make_mock_market_df()
    ctx.zoo.get_top_expressions.return_value = [
        "rank(ts_corr(close, volume, 10))",
        "rank(ts_mean(close, 20))",
    ]
    return ctx


# ══════════════════════════════════════════════════════════════════════
#  Tests — all patch the defining module for locally-imported functions
# ══════════════════════════════════════════════════════════════════════

class TestRunGaStageHappyPath:
    """Normal operation — verify correct flow through all steps."""

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_basic_flow(self, mock_write, MockGASearch):
        passed_ics = [
            _make_mock_ic_summary("rank(close / open - 1)", 0.05, 0.6),
            _make_mock_ic_summary("rank(ts_corr(close, volume, 10))", 0.04, 0.5),
        ]
        mock_result = _make_mock_ga_result(passed_ics)
        mock_ga = MagicMock()
        mock_ga.run.return_value = mock_result
        MockGASearch.return_value = mock_ga
        mock_write.return_value = 2

        ctx = _make_mock_ctx()
        stats = run_ga_stage(ctx, stock_pools=["hs300"])

        MockGASearch.assert_called_once()
        call_kwargs = MockGASearch.call_args[1]
        assert call_kwargs["population_size"] == 150
        assert call_kwargs["n_generations"] == 15
        assert len(call_kwargs["seed_expressions"]) == 2
        assert call_kwargs["ic_threshold"] == 0.02
        assert call_kwargs["ic_ir_threshold"] == 0.3
        assert call_kwargs["themes"] == []

        mock_ga.run.assert_called_once()
        _, run_kwargs = mock_ga.run.call_args
        assert run_kwargs["verbose"] is True

        mock_write.assert_called_once()
        write_args = mock_write.call_args[1]
        assert write_args["source"] == "ga"
        assert write_args["stock_pool"] == "hs300"
        assert write_args["horizon"] == 5

        assert "hs300" in stats
        assert stats["hs300"]["total"] == 150
        assert stats["hs300"]["passed"] == 2
        assert stats["hs300"]["written"] == 2
        assert stats["hs300"]["best_fitness"] == 0.75
        assert stats["hs300"]["time_h"] >= 0

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_custom_pop_gen(self, mock_write, MockGASearch):
        passed_ics = [_make_mock_ic_summary("rank(close)")]
        mock_result = _make_mock_ga_result(passed_ics)
        mock_ga = MagicMock()
        mock_ga.run.return_value = mock_result
        MockGASearch.return_value = mock_ga
        mock_write.return_value = 1

        ctx = _make_mock_ctx()
        stats = run_ga_stage(ctx, stock_pools=["hs300"],
                              population_size=50, n_generations=5)

        assert MockGASearch.call_args[1]["population_size"] == 50
        assert MockGASearch.call_args[1]["n_generations"] == 5
        assert stats["hs300"]["total"] == 50

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_with_themes(self, mock_write, MockGASearch):
        passed_ics = [_make_mock_ic_summary("ts_std(returns, 20)")]
        mock_result = _make_mock_ga_result(passed_ics)
        mock_ga = MagicMock()
        mock_ga.run.return_value = mock_result
        MockGASearch.return_value = mock_ga
        mock_write.return_value = 1

        themes = [MagicMock(), MagicMock()]
        ctx = _make_mock_ctx()
        stats = run_ga_stage(ctx, stock_pools=["hs300"], themes=themes)

        assert MockGASearch.call_args[1]["themes"] == themes
        assert stats["hs300"]["written"] == 1


class TestRunGaStageEmptyOrEdge:
    """Edge cases: empty seeds, empty results, empty pools, missing data."""

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_empty_seeds(self, mock_write, MockGASearch):
        passed_ics = [_make_mock_ic_summary("rank(close)", 0.03, 0.4)]
        mock_result = _make_mock_ga_result(passed_ics)
        mock_ga = MagicMock()
        mock_ga.run.return_value = mock_result
        MockGASearch.return_value = mock_ga
        mock_write.return_value = 1

        ctx = _make_mock_ctx()
        ctx.zoo.get_top_expressions.return_value = []
        stats = run_ga_stage(ctx, stock_pools=["hs300"])

        assert MockGASearch.call_args[1]["seed_expressions"] == []
        assert stats["hs300"]["written"] == 1

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_no_passed_factors(self, mock_write, MockGASearch):
        mock_result = _make_mock_ga_result([])
        mock_ga = MagicMock()
        mock_ga.run.return_value = mock_result
        MockGASearch.return_value = mock_ga

        ctx = _make_mock_ctx()
        stats = run_ga_stage(ctx, stock_pools=["hs300"])

        mock_write.assert_not_called()
        assert stats["hs300"]["passed"] == 0
        assert stats["hs300"]["written"] == 0
        assert stats["hs300"]["best_fitness"] == 0.75

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_empty_stock_pools(self, mock_write, MockGASearch):
        ctx = _make_mock_ctx()
        stats = run_ga_stage(ctx, stock_pools=[])

        MockGASearch.assert_not_called()
        mock_write.assert_not_called()
        assert stats == {}

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    @patch("qsearch.infra.rust_bridge.eval_batch")
    def test_eval_batch_fails_gracefully(self, mock_eval, mock_write, MockGASearch):
        passed_ics = [_make_mock_ic_summary("rank(close)", 0.05, 0.6)]
        mock_result = _make_mock_ga_result(passed_ics)
        mock_write.return_value = 1
        mock_eval.side_effect = RuntimeError("Rust fail")

        mock_ga = MagicMock()
        mock_ga.run.return_value = mock_result
        MockGASearch.return_value = mock_ga

        ctx = _make_mock_ctx()
        stats = run_ga_stage(ctx, stock_pools=["hs300"])

        assert stats["hs300"]["written"] == 1
        assert stats["hs300"]["passed"] == 1


class TestRunGaStageWriteFailures:
    """Zoo write failures — partial or complete."""

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_zoo_partial_write(self, mock_write, MockGASearch):
        passed_ics = [
            _make_mock_ic_summary("rank(close)", 0.05, 0.6),
            _make_mock_ic_summary("ts_mean(close, 20)", 0.04, 0.5),
            _make_mock_ic_summary("rank(ts_corr(close, volume, 10))", 0.03, 0.4),
        ]
        mock_result = _make_mock_ga_result(passed_ics)
        mock_ga = MagicMock()
        mock_ga.run.return_value = mock_result
        MockGASearch.return_value = mock_ga
        mock_write.return_value = 2

        ctx = _make_mock_ctx()
        stats = run_ga_stage(ctx, stock_pools=["hs300"])

        assert stats["hs300"]["passed"] == 3
        assert stats["hs300"]["written"] == 2

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_write_raises_exception(self, mock_write, MockGASearch):
        passed_ics = [_make_mock_ic_summary("rank(close)", 0.05, 0.6)]
        mock_result = _make_mock_ga_result(passed_ics)
        mock_ga = MagicMock()
        mock_ga.run.return_value = mock_result
        MockGASearch.return_value = mock_ga
        mock_write.side_effect = RuntimeError("DB locked")

        ctx = _make_mock_ctx()
        with pytest.raises(RuntimeError, match="DB locked"):
            run_ga_stage(ctx, stock_pools=["hs300"])


class TestRunGaStageMultiPool:
    """Multiple stock pools — verify each is processed independently."""

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_two_pools(self, mock_write, MockGASearch):
        passed_ics = [
            _make_mock_ic_summary("rank(close)", 0.05, 0.6),
            _make_mock_ic_summary("rank(volume)", 0.04, 0.5),
        ]
        mock_result = _make_mock_ga_result(passed_ics)

        def ga_side_effect(**kwargs):
            return mock_result

        MockGASearch.side_effect = lambda **kw: MagicMock(run=MagicMock(return_value=mock_result))
        mock_write.side_effect = [1, 2]

        ctx = _make_mock_ctx()
        ctx.get_market_df_for_ga.side_effect = lambda p: _make_mock_market_df(
            n_stocks=50 if p == "hs300" else 100
        )

        stats = run_ga_stage(ctx, stock_pools=["hs300", "csi500"])

        assert set(stats.keys()) == {"hs300", "csi500"}
        assert MockGASearch.call_count == 2
        assert mock_write.call_count == 2

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    def test_pool_data_load_fails(self, MockGASearch):
        """If get_market_df_for_ga raises, the error propagates."""
        passed_ics = [_make_mock_ic_summary("rank(close)", 0.05, 0.6)]
        mock_result = _make_mock_ga_result(passed_ics)

        def ga_side(**kw):
            return MagicMock(run=MagicMock(return_value=mock_result))

        MockGASearch.side_effect = ga_side

        ctx = _make_mock_ctx()

        def _side_effect(pool):
            if pool == "hs300":
                return _make_mock_market_df()
            raise ValueError(f"Unknown pool: {pool}")

        ctx.get_market_df_for_ga.side_effect = _side_effect

        with pytest.raises(ValueError, match="Unknown pool"):
            run_ga_stage(ctx, stock_pools=["hs300", "csi500"])


class TestRunGaStageDataEdgeCases:
    """Edge cases around market data."""

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_single_stock_single_day(self, mock_write, MockGASearch):
        # Single stock/single day is now skipped by ga_adapter (MIN_STOCKS=30, MIN_DATES=60)
        import pandas as pd
        df = pd.DataFrame({
            "stock_code": ["Stock0001"],
            "trade_date": [pd.Timestamp("2024-01-02")],
            "close": [100.0],
            "open": [99.0],
            "high": [101.0],
            "low": [98.0],
            "volume": [1_000_000],
            "amount": [100_000_000],
            "vwap": [100.0],
            "returns": [0.01],
            "adv20": [1_000_000],
        })
        passed_ics = [_make_mock_ic_summary("rank(close)", 0.05, 0.6)]
        mock_result = _make_mock_ga_result(passed_ics)
        mock_ga = MagicMock()
        mock_ga.run.return_value = mock_result
        MockGASearch.return_value = mock_ga
        mock_write.return_value = 1

        ctx = _make_mock_ctx()
        ctx.get_market_df_for_ga.return_value = df
        stats = run_ga_stage(ctx, stock_pools=["hs300"])

        # Pool is skipped due to n_stocks < MIN_STOCKS_FOR_GA
        assert stats["hs300"]["passed"] == 0
        assert stats["hs300"]["written"] == 0
        assert stats["hs300"].get("skipped") in ("small_pool", "short_window")

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_large_data_no_crash(self, mock_write, MockGASearch):
        df = _make_mock_market_df(n_stocks=300, n_days=252)
        passed_ics = [_make_mock_ic_summary("rank(close)", 0.05, 0.6)]
        mock_result = _make_mock_ga_result(passed_ics)
        mock_ga = MagicMock()
        mock_ga.run.return_value = mock_result
        MockGASearch.return_value = mock_ga
        mock_write.return_value = 1

        ctx = _make_mock_ctx()
        ctx.get_market_df_for_ga.return_value = df
        stats = run_ga_stage(ctx, stock_pools=["hs300"])

        assert stats["hs300"]["passed"] == 1


class TestRunGaStageGAFailures:
    """GASearch itself fails or returns malformed results."""

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    def test_ga_run_raises(self, MockGASearch):
        mock_ga = MagicMock()
        mock_ga.run.side_effect = RuntimeError("GA crash")
        MockGASearch.return_value = mock_ga

        ctx = _make_mock_ctx()
        with pytest.raises(RuntimeError, match="GA crash"):
            run_ga_stage(ctx, stock_pools=["hs300"])

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    def test_result_has_no_best_and_no_passed(self, MockGASearch):
        result = MagicMock()
        result.passed = []
        result.best = None
        mock_ga = MagicMock()
        mock_ga.run.return_value = result
        MockGASearch.return_value = mock_ga

        ctx = _make_mock_ctx()
        with patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo") as mock_write:
            stats = run_ga_stage(ctx, stock_pools=["hs300"])

        mock_write.assert_not_called()
        assert stats["hs300"]["passed"] == 0
        assert stats["hs300"]["written"] == 0
        # When result.best is None, best_fitness should be 0.0
        assert stats["hs300"]["best_fitness"] == 0.0


class TestRunGaStageZooInteractions:
    """Verify zoo method calls during the stage."""

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_zoo_get_top_expressions_called(self, mock_write, MockGASearch):
        passed_ics = [_make_mock_ic_summary("rank(close)", 0.05, 0.6)]
        mock_result = _make_mock_ga_result(passed_ics)
        mock_ga = MagicMock()
        mock_ga.run.return_value = mock_result
        MockGASearch.return_value = mock_ga
        mock_write.return_value = 1

        ctx = _make_mock_ctx()
        run_ga_stage(ctx, stock_pools=["hs300"])

        ctx.zoo.get_top_expressions.assert_called_once_with(
            k=20, min_rank_ic=0.02, stock_pool="hs300", sort_by="ic_ir"
        )

    @patch("qsearch.pipeline.ga_adapter.GASearch")
    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_market_df_for_ga_called(self, mock_write, MockGASearch):
        passed_ics = [_make_mock_ic_summary("rank(close)", 0.05, 0.6)]
        mock_result = _make_mock_ga_result(passed_ics)
        mock_ga = MagicMock()
        mock_ga.run.return_value = mock_result
        MockGASearch.return_value = mock_ga
        mock_write.return_value = 1

        ctx = _make_mock_ctx()
        run_ga_stage(ctx, stock_pools=["hs300"])

        ctx.get_market_df_for_ga.assert_called_once_with("hs300")


# ══════════════════════════════════════════════════════════════════════
#  Real GASearch integration tests (no mock on GASearch)
# ══════════════════════════════════════════════════════════════════════

def _real_market_df():
    import pandas as pd
    n_stocks = 50
    n_days = 60
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    codes = [f"S{i:04d}" for i in range(n_stocks)]
    rows = []
    np.random.seed(42)
    for code in codes:
        price = 100.0
        for d in dates:
            ret = np.random.randn() * 0.02
            price *= (1 + ret)
            rows.append({
                "stock_code": code,
                "trade_date": d,
                "close": price,
                "open": price * (1 + np.random.randn() * 0.005),
                "high": price * 1.01,
                "low": price * 0.99,
                "volume": int(np.random.uniform(5e5, 2e6)),
                "amount": price * int(np.random.uniform(5e5, 2e6)),
                "vwap": price * (1 + np.random.randn() * 0.002),
                "returns": ret,
                "adv20": 1_000_000,
            })
    return pd.DataFrame(rows)


class TestRunGaStageRealGA:
    """Run GA for real with a tiny market DataFrame to verify end-to-end wiring."""

    @pytest.fixture(autouse=True)
    def _seed_random(self):
        import random as rnd
        old = rnd.getstate()
        rnd.seed(42)
        yield
        rnd.setstate(old)

    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_real_ga_small_data(self, mock_write):
        mock_write.return_value = 2

        ctx = _make_mock_ctx()
        ctx.get_market_df_for_ga.return_value = _real_market_df()
        ctx.zoo.get_top_expressions.return_value = [
            "rank(ts_corr(close, volume, 10))",
            "rank(ts_mean(close, 20))",
            "rank(close/open - 1)",
        ]

        stats = run_ga_stage(
            ctx, stock_pools=["hs300"],
            population_size=10, n_generations=3,
        )

        assert "hs300" in stats
        assert stats["hs300"]["total"] == 10
        assert stats["hs300"]["time_h"] >= 0
        assert isinstance(stats["hs300"]["best_fitness"], float)
        mock_write.assert_called_once()
        _, kwargs = mock_write.call_args
        assert kwargs["stock_pool"] == "hs300"

    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_real_ga_empty_seeds(self, mock_write):
        mock_write.return_value = 1

        ctx = _make_mock_ctx()
        ctx.get_market_df_for_ga.return_value = _real_market_df()
        ctx.zoo.get_top_expressions.return_value = []

        stats = run_ga_stage(
            ctx, stock_pools=["hs300"],
            population_size=8, n_generations=2,
        )

        assert "hs300" in stats
        assert stats["hs300"]["total"] == 8

    @patch("qsearch.pipeline.ga_adapter.write_entries_to_zoo")
    def test_real_ga_maybe_no_passed(self, mock_write):
        """With very few generations, possibly no factor passes IC threshold."""
        ctx = _make_mock_ctx()
        ctx.get_market_df_for_ga.return_value = _real_market_df()
        ctx.zoo.get_top_expressions.return_value = []

        stats = run_ga_stage(
            ctx, stock_pools=["hs300"],
            population_size=6, n_generations=1,
        )

        assert "hs300" in stats
        assert stats["hs300"]["passed"] >= 0
        # write should only be called if there are passed factors
        if stats["hs300"]["passed"] == 0:
            mock_write.assert_not_called()
        else:
            mock_write.assert_called_once()
