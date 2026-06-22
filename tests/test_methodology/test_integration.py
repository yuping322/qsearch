"""Tests for methodology integration classes."""
from __future__ import annotations

import pytest
from qsearch.methodology.integration import MethodologyRouter, MethodologyGate, PortfolioAdvisor
from qsearch.methodology.taxonomy import FactorTaxonomy, FactorCategory
from qsearch.methodology.search_strategy import SearchEngineType
from qsearch.methodology.evaluation_protocol import EvaluationStage, EvaluationProtocol
from qsearch.methodology.portfolio_methodology import AllocationMethod


class TestMethodologyRouter:
    """Test MethodologyRouter."""

    def test_select_strategy_default(self):
        router = MethodologyRouter()
        strategy = router.select_strategy()
        assert strategy.engine_type == SearchEngineType.MCTS  # default evidence=3

    def test_select_strategy_high_evidence(self):
        router = MethodologyRouter()
        strategy = router.select_strategy(evidence_level=5)
        assert strategy.engine_type == SearchEngineType.SMART
        assert strategy.budget == 400

    def test_to_search_config(self):
        router = MethodologyRouter()
        strategy = router.select_strategy(evidence_level=4)
        config = router.to_search_config(strategy, pool="csi1000", horizon=20)
        assert config["search_type"] == "smart"
        assert config["pool"] == "csi1000"
        assert config["horizon"] == 20
        assert config["budget"] == 300

    def test_to_search_config_with_overrides(self):
        router = MethodologyRouter()
        strategy = router.select_strategy(evidence_level=3)
        config = router.to_search_config(
            strategy, operators=["rank", "ts_mean"], required_fields=["close"]
        )
        assert "rank" in config["operators"]
        assert "close" in config["required_fields"]

    def test_get_engine_priority(self):
        router = MethodologyRouter()
        priorities = router.get_engine_priority("fundamental", 4)
        assert len(priorities) >= 2
        assert priorities[0].engine_type == SearchEngineType.GA

    def test_should_use_llm(self):
        router = MethodologyRouter()
        assert router.should_use_llm("fundamental", 3) is True
        assert router.should_use_llm("calendar", 5) is False

    def test_should_use_regime_adaptive(self):
        router = MethodologyRouter()
        assert router.should_use_regime_adaptive("price_momentum") is True
        assert router.should_use_regime_adaptive("calendar") is False

    def test_get_orthogonal_capacity(self):
        router = MethodologyRouter()
        assert router.get_orthogonal_capacity("fundamental") == 4
        assert router.get_orthogonal_capacity("vwap") == 1
        assert router.get_orthogonal_capacity("unknown") == 1  # fallback

    def test_total_orthogonal_capacity(self):
        router = MethodologyRouter()
        assert router.total_orthogonal_capacity() == 35

    def test_custom_taxonomy(self):
        tax = FactorTaxonomy()
        router = MethodologyRouter(taxonomy=tax)
        # Empty taxonomy still has CATEGORY_META defaults
        assert router.total_orthogonal_capacity() == 35


class TestMethodologyGate:
    """Test MethodologyGate."""

    def test_get_required_stages(self):
        gate = MethodologyGate()
        stages = gate.get_required_stages(4)
        assert len(stages) == 4

    def test_check_stage_passes(self):
        gate = MethodologyGate()
        passed, reason = gate.check_stage(
            EvaluationStage.L1_FULL_IS,
            {"rank_ic": 0.05, "ic_ir": 0.8, "sharpe": 1.2, "turnover": 0.1},
        )
        assert passed is True

    def test_check_stage_fails(self):
        gate = MethodologyGate()
        passed, reason = gate.check_stage(
            EvaluationStage.L1_FULL_IS,
            {"rank_ic": 0.01, "ic_ir": 0.1, "sharpe": 0.2, "turnover": 0.5},
        )
        assert passed is False

    def test_check_stage_l0_with_n_stocks(self):
        gate = MethodologyGate()
        # With small pool (n_stocks=300), IR threshold is relaxed
        # base=0.3 * sqrt(300/2000) = 0.3 * 0.387 = 0.116
        # ic_ir=0.15 > 0.116, so this should pass
        # sharpe_min for L0 is 0.5 (from StageThreshold default)
        passed, reason = gate.check_stage(
            EvaluationStage.L0_QUICK,
            {"rank_ic": 0.03, "ic_ir": 0.15, "sharpe": 0.6, "turnover": 0.2},
            n_stocks=300,
        )
        assert passed is True, f"Expected pass, got: {reason}"

    def test_should_skip_stage(self):
        gate = MethodologyGate()
        assert gate.should_skip_stage(EvaluationStage.L0_QUICK, 5, "momentum") is True
        assert gate.should_skip_stage(EvaluationStage.L0_QUICK, 1, "momentum") is False

    def test_rank_candidates(self):
        gate = MethodologyGate()
        candidates = [
            {"rank_ic": 0.05, "ic_ir": 0.8, "sharpe": 1.2, "turnover": 0.1},
            {"rank_ic": 0.02, "ic_ir": 0.3, "sharpe": 0.5, "turnover": 0.3},
            {"rank_ic": 0.01, "ic_ir": 0.1, "sharpe": 0.2, "turnover": 0.5},
        ]
        ranked = gate.rank_candidates(candidates)
        assert len(ranked) == 3
        # First should be highest IC
        assert ranked[0]["rank_ic"] == 0.05

    def test_rank_candidates_empty(self):
        gate = MethodologyGate()
        assert gate.rank_candidates([]) == []

    def test_rank_candidates_with_none_values(self):
        gate = MethodologyGate()
        candidates = [
            {"rank_ic": None, "ic_ir": None, "sharpe": 0, "turnover": None},
        ]
        ranked = gate.rank_candidates(candidates)
        assert len(ranked) == 1


class TestPortfolioAdvisor:
    """Test PortfolioAdvisor."""

    def test_for_evidence_level(self):
        advisor = PortfolioAdvisor()
        pm = advisor.for_evidence_level(5)
        assert pm.allocation_method == AllocationMethod.VOL_PARITY
        assert pm.max_factors_per_pool == 5

    def test_for_strategy_type_low_vol(self):
        advisor = PortfolioAdvisor()
        pm = advisor.for_strategy_type("low_vol")
        assert pm.name == "low_vol"
        assert pm.max_factors_per_pool == 3

    def test_for_strategy_type_momentum(self):
        advisor = PortfolioAdvisor()
        pm = advisor.for_strategy_type("momentum")
        assert pm.name == "momentum"
        assert pm.rebalance_frequency == "weekly"

    def test_for_strategy_type_regime_adaptive(self):
        advisor = PortfolioAdvisor()
        pm = advisor.for_strategy_type("regime_adaptive")
        assert pm.name == "regime_adaptive"

    def test_for_strategy_type_unknown(self):
        advisor = PortfolioAdvisor()
        pm = advisor.for_strategy_type("unknown")
        assert pm.allocation_method == AllocationMethod.EQUAL_WEIGHT  # fallback E3

    def test_suggest_allocation_equal_weight(self):
        advisor = PortfolioAdvisor()
        alloc = advisor.suggest_allocation(
            ["csi500", "csi1000", "hs300"],
            method=AllocationMethod.EQUAL_WEIGHT,
        )
        assert len(alloc) == 3
        for v in alloc.values():
            assert v == pytest.approx(1.0 / 3)

    def test_suggest_allocation_default(self):
        advisor = PortfolioAdvisor()
        alloc = advisor.suggest_allocation(
            ["csi500", "csi1000"],
            method=AllocationMethod.VOL_PARITY,
        )
        assert len(alloc) == 4  # default pool_allocation has 4 pools

    def test_suggest_allocation_empty_pools(self):
        advisor = PortfolioAdvisor()
        alloc = advisor.suggest_allocation([], method=AllocationMethod.EQUAL_WEIGHT)
        assert alloc == {}
