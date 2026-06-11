"""Tests for PipelineConfig and PipelineContext — defaults, lazy init, error handling."""
import logging
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch, PropertyMock

import pandas as pd
import pytest

from qsearch.pipeline.context import PipelineConfig, PipelineContext
from qsearch.core.defaults import DEFAULT_BASE_FACTORS
from qsearch.core.thresholds import L0_IC_MIN, L0_IR_MIN


# ================================================================
# PipelineConfig defaults and date methods
# ================================================================

class TestPipelineConfigDefaults:
    """Default values for all PipelineConfig fields."""

    def test_default_mode(self):
        cfg = PipelineConfig()
        assert cfg.mode == "all"

    def test_default_db_path(self):
        cfg = PipelineConfig()
        assert cfg.db_path == "alpha_zoo.db"

    def test_default_output_json(self):
        cfg = PipelineConfig()
        assert cfg.output_json == "candidates.json"

    def test_default_llm_type(self):
        cfg = PipelineConfig()
        assert cfg.llm_type == "deepseek"

    def test_default_llm_concurrent(self):
        cfg = PipelineConfig()
        assert cfg.llm_concurrent == 5

    def test_default_secondary_llm(self):
        cfg = PipelineConfig()
        assert cfg.secondary_llm_type == ""

    def test_default_enable_cross_review(self):
        cfg = PipelineConfig()
        assert cfg.enable_cross_review is False

    def test_default_mcts_params(self):
        cfg = PipelineConfig()
        assert cfg.mcts_target_iters == 100000  # increased for deeper search
        assert cfg.mcts_max_hours == 8
        assert cfg.mcts_budget == 10
        assert cfg.mcts_max_iter_per_search == 100  # increased for more iterations
        assert cfg.mcts_enable_diff_optimize is False
        assert cfg.mcts_diff_iters == 2000
        assert cfg.mcts_diff_harden_iters == 1500
        assert cfg.mcts_parallel is True
        assert cfg.mcts_workers == 4

    def test_default_ga_params(self):
        cfg = PipelineConfig()
        assert cfg.ga_population_size == 200
        assert cfg.ga_n_generations == 30
        assert cfg.ga_n_seeds_from_zoo == 20
        assert cfg.ga_ic_threshold == L0_IC_MIN
        assert cfg.ga_ic_ir_threshold == L0_IR_MIN

    def test_default_llm_agent_params(self):
        cfg = PipelineConfig()
        assert cfg.llm_n_rounds == 10
        assert cfg.llm_n_per_round == 20
        assert cfg.llm_enable_crossover is True
        assert cfg.llm_enable_mutation is True

    def test_default_level_params(self):
        cfg = PipelineConfig()
        assert cfg.level_0_ic_threshold == L0_IC_MIN
        assert cfg.level_0_ir_threshold == L0_IR_MIN
        assert cfg.level_2_enable is True

    def test_default_stock_pools(self):
        cfg = PipelineConfig()
        assert "csi500" in cfg.stock_pools
        assert "hs300" in cfg.stock_pools

    def test_default_dates(self):
        cfg = PipelineConfig()
        assert cfg.start_date == ""
        assert cfg.end_date == ""
        assert cfg.lookback_years == 3
        assert cfg.horizon == 5

    def test_default_max_seeds(self):
        cfg = PipelineConfig()
        assert cfg.max_seeds == 20

    def test_default_smart_params(self):
        cfg = PipelineConfig()
        assert cfg.smart_n_themes == 3
        assert cfg.smart_mcts_probe_iters == 200
        assert cfg.smart_mcts_deep_iters == 500
        assert cfg.smart_mcts_max_rounds == 2
        assert cfg.smart_diff_iters == 600
        assert cfg.smart_diff_harden == 400
        assert cfg.smart_ga_population == 150
        assert cfg.smart_ga_generations == 15
        assert cfg.smart_theme_file == ""
        assert cfg.smart_skip_diff is False
        assert cfg.smart_skip_ga is False
        assert cfg.smart_skip_gate is False
        assert cfg.smart_resume == ""
        assert cfg.no_kb_writeback is False

    def test_default_seed_formulas(self):
        cfg = PipelineConfig()
        assert len(cfg.seed_formulas) == 24
        assert "rank(close / open - 1)" in cfg.seed_formulas
        assert "rank(pe_ttm) - rank(roe)" in cfg.seed_formulas
        assert "rank(revenue_yoy)" in cfg.seed_formulas
        assert "sign(north_net_inflow) * rank(returns)" in cfg.seed_formulas
        assert "rank(margin_balance / volume)" in cfg.seed_formulas
        assert "rank(-1*pe/ts_mean(pe,60))" not in cfg.seed_formulas
        assert "rank(zscore(pe) - zscore(pb))" not in cfg.seed_formulas

    def test_default_base_factors(self):
        assert "close" in DEFAULT_BASE_FACTORS
        assert "volume" in DEFAULT_BASE_FACTORS
        assert "adv20" in DEFAULT_BASE_FACTORS
        assert "pe" in DEFAULT_BASE_FACTORS
        assert "roe" in DEFAULT_BASE_FACTORS
        assert "eps_ttm" in DEFAULT_BASE_FACTORS
        assert "np_margin" in DEFAULT_BASE_FACTORS
        assert len(DEFAULT_BASE_FACTORS) == len(set(DEFAULT_BASE_FACTORS))
        assert len(DEFAULT_BASE_FACTORS) >= 33


class TestPipelineConfigEffectiveDates:
    """effective_start_date and effective_end_date methods."""

    def test_effective_start_date_uses_start_date_when_set(self):
        cfg = PipelineConfig(start_date="2023-01-01")
        assert cfg.effective_start_date() == "2023-01-01"

    def test_effective_start_date_computes_from_lookback_when_unset(self):
        cfg = PipelineConfig(start_date="", lookback_years=2)
        expected = (datetime.now() - timedelta(days=365 * 2)).strftime("%Y-%m-%d")
        assert cfg.effective_start_date() == expected

    def test_effective_end_date_uses_end_date_when_set(self):
        cfg = PipelineConfig(end_date="2025-12-31")
        assert cfg.effective_end_date() == "2025-12-31"

    def test_effective_end_date_computes_from_now_when_unset(self):
        cfg = PipelineConfig(end_date="", lookback_years=3)
        expected = datetime.now().strftime("%Y-%m-%d")
        assert cfg.effective_end_date() == expected

    def test_effective_dates_with_missing_lookback_years(self):
        cfg = PipelineConfig(start_date="", end_date="", lookback_years=5)
        expected_end = datetime.now().strftime("%Y-%m-%d")
        expected_start = (datetime.strptime(expected_end, "%Y-%m-%d") - timedelta(days=365 * 5)).strftime("%Y-%m-%d")
        assert cfg.effective_start_date() == expected_start
        assert cfg.effective_end_date() == expected_end

    def test_effective_dates_with_lookback_years_zero(self):
        cfg = PipelineConfig(start_date="", end_date="", lookback_years=0)
        expected_end = datetime.now().strftime("%Y-%m-%d")
        expected_start = expected_end
        assert cfg.effective_start_date() == expected_start

    def test_effective_start_does_not_mutate_config(self):
        cfg = PipelineConfig(start_date="", lookback_years=3)
        original_lookback = cfg.lookback_years
        cfg.effective_start_date()
        assert cfg.lookback_years == original_lookback

    def test_effective_end_does_not_mutate_config(self):
        cfg = PipelineConfig(end_date="", lookback_years=3)
        cfg.effective_end_date()
        assert cfg.end_date == ""


# ================================================================
# PipelineConfig factory / constructor edge cases
# ================================================================

class TestPipelineConfigConstruction:
    """Custom construction scenarios."""

    def test_overrides_defaults(self):
        cfg = PipelineConfig(mode="smart", llm_type="deepseek", db_path="custom.db")
        assert cfg.mode == "smart"
        assert cfg.llm_type == "deepseek"
        assert cfg.db_path == "custom.db"

    def test_seed_formulas_with_empty_list(self):
        cfg = PipelineConfig(seed_formulas=[])
        assert cfg.seed_formulas == []

    def test_copies_stock_pools(self):
        cfg = PipelineConfig(stock_pools=["hs300"])
        assert cfg.stock_pools == ["hs300"]

    def test_lookback_years_affects_start_date(self):
        cfg = PipelineConfig(start_date="", lookback_years=10)
        expected = (datetime.now() - timedelta(days=365 * 10)).strftime("%Y-%m-%d")
        assert cfg.effective_start_date() == expected


# ================================================================
# PipelineContext lazy properties
# ================================================================

class TestPipelineContextInit:
    """PipelineContext.__init__ stores config and resets caches."""

    def test_stores_config(self):
        cfg = PipelineConfig()
        ctx = PipelineContext(cfg)
        assert ctx.cfg is cfg

    def test_initial_caches_are_none(self):
        ctx = PipelineContext(PipelineConfig())
        assert ctx._zoo is None
        assert ctx._provider is None
        assert ctx._evaluator is None
        assert ctx._llm is None
        assert ctx._secondary_llm is None
        assert ctx._data_cache == {}


class TestPipelineContextZoo:
    """zoo property lazy initialization."""

    def test_zoo_lazy_init(self):
        cfg = PipelineConfig(db_path=":memory:")
        ctx = PipelineContext(cfg)
        assert ctx._zoo is None
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            mock_zoo = MagicMock()
            MockZoo.return_value = mock_zoo
            zoo = ctx.zoo
            MockZoo.assert_called_once_with(":memory:")
            assert zoo is mock_zoo
            assert ctx._zoo is mock_zoo

    def test_zoo_reuses_instance(self):
        cfg = PipelineConfig(db_path=":memory:")
        ctx = PipelineContext(cfg)
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            MockZoo.return_value = MagicMock()
            z1 = ctx.zoo
            z2 = ctx.zoo
            MockZoo.assert_called_once()
            assert z1 is z2

    def test_zoo_logged_when_opened(self, caplog):
        cfg = PipelineConfig(db_path=":memory:")
        ctx = PipelineContext(cfg)
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            mock_zoo = MagicMock()
            mock_zoo.__len__ = MagicMock(return_value=42)
            MockZoo.return_value = mock_zoo
            with caplog.at_level(logging.INFO):
                _ = ctx.zoo
                assert "AlphaZoo opened" in caplog.text
                assert "42 factors" in caplog.text


class TestPipelineContextProvider:
    """provider property lazy initialization."""

    def test_provider_lazy_init(self):
        ctx = PipelineContext(PipelineConfig())
        assert ctx._provider is None
        with patch("qsearch.data.provider.DataProvider") as MockProvider:
            mock_prov = MagicMock()
            MockProvider.return_value = mock_prov
            prov = ctx.provider
            MockProvider.assert_called_once()
            assert prov is mock_prov
            assert ctx._provider is mock_prov

    def test_provider_reuses_instance(self):
        ctx = PipelineContext(PipelineConfig())
        with patch("qsearch.data.provider.DataProvider") as MockProvider:
            MockProvider.return_value = MagicMock()
            p1 = ctx.provider
            p2 = ctx.provider
            MockProvider.assert_called_once()
            assert p1 is p2


class TestPipelineContextLLM:
    """llm property lazy initialization."""

    def test_llm_lazy_init(self):
        cfg = PipelineConfig(llm_type="mock")
        ctx = PipelineContext(cfg)
        assert ctx._llm is None
        with patch("qsearch.engine.create_llm") as mock_create:
            mock_llm = MagicMock()
            mock_create.return_value = mock_llm
            llm = ctx.llm
            mock_create.assert_called_once_with("mock")
            assert llm is mock_llm

    def test_llm_reuses_instance(self):
        cfg = PipelineConfig(llm_type="mock")
        ctx = PipelineContext(cfg)
        with patch("qsearch.engine.create_llm") as mock_create:
            mock_create.return_value = MagicMock()
            l1 = ctx.llm
            l2 = ctx.llm
            mock_create.assert_called_once()
            assert l1 is l2

    def test_llm_creates_for_each_type(self):
        for llm_type in ("mock", "deepseek", "openai"):
            cfg = PipelineConfig(llm_type=llm_type)
            ctx = PipelineContext(cfg)
            with patch("qsearch.engine.create_llm") as mock_create:
                mock_create.return_value = MagicMock()
                _ = ctx.llm
                mock_create.assert_called_once_with(llm_type)


class TestPipelineContextSecondaryLLM:
    """secondary_llm property — conditional lazy init."""

    def test_secondary_llm_returns_none_when_not_configured(self):
        cfg = PipelineConfig(secondary_llm_type="")
        ctx = PipelineContext(cfg)
        assert ctx.secondary_llm is None

    def test_secondary_llm_creates_when_configured(self):
        cfg = PipelineConfig(secondary_llm_type="openai")
        ctx = PipelineContext(cfg)
        with patch("qsearch.engine.create_llm") as mock_create:
            mock_llm = MagicMock()
            mock_create.return_value = mock_llm
            llm = ctx.secondary_llm
            mock_create.assert_called_once_with("openai")
            assert llm is mock_llm

    def test_secondary_llm_reuses_instance(self):
        cfg = PipelineConfig(secondary_llm_type="openai")
        ctx = PipelineContext(cfg)
        with patch("qsearch.engine.create_llm") as mock_create:
            mock_create.return_value = MagicMock()
            l1 = ctx.secondary_llm
            l2 = ctx.secondary_llm
            mock_create.assert_called_once()
            assert l1 is l2

    def test_secondary_llm_still_none_for_empty_string_after_access(self):
        cfg = PipelineConfig(secondary_llm_type="")
        ctx = PipelineContext(cfg)
        result = ctx.secondary_llm
        assert result is None
        # internal state should stay None
        assert ctx._secondary_llm is None


# ================================================================
# PipelineContext evaluator
# ================================================================

class TestPipelineContextEvaluator:
    """get_evaluator lazy initialization."""

    def test_get_evaluator_lazy_init(self):
        cfg = PipelineConfig(start_date="2024-01-01", end_date="2024-12-31", horizon=5)
        ctx = PipelineContext(cfg)
        assert ctx._evaluator is None
        with patch("qsearch.engine.evaluator.Evaluator") as MockEval:
            mock_eval = MagicMock()
            MockEval.return_value = mock_eval
            ctx._provider = MagicMock()
            eval_inst = ctx.get_evaluator("hs300")
            MockEval.assert_called_once()
            assert eval_inst is mock_eval

    def test_get_evaluator_reuses_instance(self):
        ctx = PipelineContext(PipelineConfig(start_date="2024-01-01"))
        with patch("qsearch.engine.evaluator.Evaluator") as MockEval:
            # Make the mock behave like a real Evaluator with universe="hs300"
            # so the universe != pool check works as expected.
            mock_eval = MagicMock()
            mock_eval.universe = "hs300"
            MockEval.return_value = mock_eval
            ctx._provider = MagicMock()
            e1 = ctx.get_evaluator()
            e2 = ctx.get_evaluator()
            MockEval.assert_called_once()
            assert e1 is e2

    def test_get_evaluator_default_pool(self):
        cfg = PipelineConfig(start_date="2024-01-01")
        ctx = PipelineContext(cfg)
        with patch("qsearch.engine.evaluator.Evaluator") as MockEval:
            MockEval.return_value = MagicMock()
            ctx._provider = MagicMock()
            _ = ctx.get_evaluator()
            _, kwargs = MockEval.call_args
            assert kwargs["universe"] == "hs300"


# ================================================================
# PipelineContext get_market_df
# ================================================================

class TestPipelineContextMarketData:
    """get_market_df — data loading, caching, evaluator cache warming."""

    def _make_df(self, n_days=2, n_stocks=1):
        import numpy as np
        dates = pd.bdate_range("2024-01-02", periods=n_days)
        codes = [f"00000{i}.SZ" for i in range(1, n_stocks + 1)]
        rows = []
        for d in dates:
            for c in codes:
                rows.append({"trade_date": d, "stock_code": c, "close": 10.0})
        return pd.DataFrame(rows)

    def test_get_market_df_caches_results(self):
        cfg = PipelineConfig(start_date="2024-01-01", end_date="2024-12-31")
        ctx = PipelineContext(cfg)
        provider = MagicMock()
        df = self._make_df()
        provider.load_price_data.return_value = df
        ctx._provider = provider
        with patch("qsearch.engine.evaluator._DATA_CACHE", {}) as mock_cache:
                result1 = ctx.get_market_df("hs300")
                result2 = ctx.get_market_df("hs300")
                provider.load_price_data.assert_called_once()
                assert result1 is result2

    def test_get_market_df_different_pools_different_keys(self):
        cfg = PipelineConfig(start_date="2024-01-01", end_date="2024-12-31")
        ctx = PipelineContext(cfg)
        provider = MagicMock()
        df = self._make_df()
        provider.load_price_data.return_value = df
        ctx._provider = provider
        with patch("qsearch.engine.evaluator._DATA_CACHE", {}) as mock_cache:
                ctx.get_market_df("hs300")
                ctx.get_market_df("csi500")
                assert provider.load_price_data.call_count == 2

    def test_get_market_df_warms_evaluator_cache(self):
        cfg = PipelineConfig(start_date="2024-01-01", end_date="2024-12-31")
        ctx = PipelineContext(cfg)
        provider = MagicMock()
        df = self._make_df()
        provider.load_price_data.return_value = df
        ctx._provider = provider
        eval_cache = {}
        with patch("qsearch.engine.evaluator._DATA_CACHE", eval_cache):
                ctx.get_market_df("hs300")
                key = "hs300_2024-01-01_2024-12-31"
                assert key in eval_cache

    def test_get_market_df_for_ga_delegates(self):
        cfg = PipelineConfig(start_date="2024-01-01", end_date="2024-12-31")
        ctx = PipelineContext(cfg)
        provider = MagicMock()
        df = self._make_df()
        provider.load_price_data.return_value = df
        ctx._provider = provider
        with patch("qsearch.engine.evaluator._DATA_CACHE", {}):
                result = ctx.get_market_df_for_ga("hs300")
                assert result is not None

    def test_get_market_df_cache_key_includes_dates(self):
        cfg = PipelineConfig(start_date="2024-01-01", end_date="2024-12-31")
        ctx = PipelineContext(cfg)
        assert "hs300_2024-01-01_2024-12-31" not in ctx._data_cache
        provider = MagicMock()
        df = self._make_df()
        provider.load_price_data.return_value = df
        ctx._provider = provider
        with patch("qsearch.engine.evaluator._DATA_CACHE", {}):
                ctx.get_market_df("hs300")
                assert "hs300_2024-01-01_2024-12-31" in ctx._data_cache


# ================================================================
# PipelineContext close
# ================================================================

class TestPipelineContextClose:
    """close() lifecycle."""

    def test_close_closes_zoo_if_opened(self):
        cfg = PipelineConfig(db_path=":memory:")
        ctx = PipelineContext(cfg)
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            mock_zoo = MagicMock()
            MockZoo.return_value = mock_zoo
            _ = ctx.zoo
            ctx.close()
            mock_zoo.close.assert_called_once()

    def test_close_noop_when_zoo_not_opened(self):
        ctx = PipelineContext(PipelineConfig())
        ctx.close()

    def test_close_called_twice_no_error(self):
        cfg = PipelineConfig(db_path=":memory:")
        ctx = PipelineContext(cfg)
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            mock_zoo = MagicMock()
            MockZoo.return_value = mock_zoo
            _ = ctx.zoo
            ctx.close()
            ctx.close()  # should not raise
            mock_zoo.close.assert_called()

    def test_close_logs_message(self, caplog):
        cfg = PipelineConfig(db_path=":memory:")
        ctx = PipelineContext(cfg)
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            MockZoo.return_value = MagicMock()
            _ = ctx.zoo
            with caplog.at_level(logging.INFO):
                ctx.close()
                assert "AlphaZoo closed" in caplog.text


# ================================================================
# PipelineContext integration / compound scenarios
# ================================================================

class TestPipelineContextIntegration:
    """Multiple lazy properties accessed together."""

    def test_zoo_and_provider_independent(self):
        ctx = PipelineContext(PipelineConfig(db_path=":memory:"))
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            MockZoo.return_value = MagicMock()
            with patch("qsearch.data.provider.DataProvider") as MockProv:
                MockProv.return_value = MagicMock()
                z = ctx.zoo
                p = ctx.provider
                assert z is not None
                assert p is not None
                assert z is not p

    def test_get_market_df_uses_effective_dates(self):
        cfg = PipelineConfig(start_date="", end_date="", lookback_years=1)
        ctx = PipelineContext(cfg)
        provider = MagicMock()
        df = pd.DataFrame({
            "trade_date": pd.to_datetime(["2024-01-02"]),
            "stock_code": ["000001.SZ"],
            "close": [10.0],
        })
        provider.load_price_data.return_value = df
        ctx._provider = provider
        with patch("qsearch.engine.evaluator._DATA_CACHE", {}):
                ctx.get_market_df("hs300")
                _, kwargs = provider.load_price_data.call_args
                assert kwargs["universe"] == "hs300"

    def test_zoo_and_llm_independent(self):
        ctx = PipelineContext(PipelineConfig(db_path=":memory:", llm_type="mock"))
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            MockZoo.return_value = MagicMock()
            with patch("qsearch.engine._batch_run.create_llm") as MockCreate:
                MockCreate.return_value = MagicMock()
                z = ctx.zoo
                l = ctx.llm
                assert z is not None
                assert l is not None
                assert z is not l

    def test_secondary_llm_does_not_create_on_llm_access(self):
        cfg = PipelineConfig(secondary_llm_type="openai", llm_type="mock")
        ctx = PipelineContext(cfg)
        with patch("qsearch.engine._batch_run.create_llm") as MockCreate:
            MockCreate.return_value = MagicMock()
            _ = ctx.llm
            assert ctx._secondary_llm is None
