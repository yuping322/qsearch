"""Tests for SearchStrategyDecisionTree."""
from __future__ import annotations

import pytest
from qsearch.methodology.search_strategy import (
    SearchStrategy, SearchStrategyDecisionTree, SearchEngineType,
)


class TestSearchStrategyDecisionTree:
    """Test the search strategy decision tree."""

    def test_evidence_5_returns_smart(self):
        s = SearchStrategyDecisionTree.for_evidence_level(5)
        assert s.engine_type == SearchEngineType.SMART
        assert s.budget == 400

    def test_evidence_4_returns_smart(self):
        s = SearchStrategyDecisionTree.for_evidence_level(4)
        assert s.engine_type == SearchEngineType.SMART
        assert s.budget == 300

    def test_evidence_3_returns_mcts(self):
        s = SearchStrategyDecisionTree.for_evidence_level(3)
        assert s.engine_type == SearchEngineType.MCTS
        assert s.budget == 200

    def test_evidence_2_returns_mcts_low_budget(self):
        s = SearchStrategyDecisionTree.for_evidence_level(2)
        assert s.engine_type == SearchEngineType.MCTS
        assert s.budget == 100

    def test_evidence_1_returns_quick_eval(self):
        s = SearchStrategyDecisionTree.for_evidence_level(1)
        assert s.engine_type == SearchEngineType.QUICK_EVAL

    def test_calendar_returns_quick_eval_only(self):
        strategies = SearchStrategyDecisionTree.for_category("calendar")
        assert len(strategies) == 1
        assert strategies[0].engine_type == SearchEngineType.QUICK_EVAL

    def test_event_driven_returns_quick_eval_only(self):
        strategies = SearchStrategyDecisionTree.for_category("event_driven")
        assert len(strategies) == 1
        assert strategies[0].engine_type == SearchEngineType.QUICK_EVAL

    def test_fundamental_returns_ga_first(self):
        strategies = SearchStrategyDecisionTree.for_category("fundamental")
        assert len(strategies) >= 1
        assert strategies[0].engine_type == SearchEngineType.GA

    def test_fundamental_high_evidence_adds_mcts(self):
        strategies = SearchStrategyDecisionTree.for_category("fundamental", evidence_level=4)
        types = [s.engine_type for s in strategies]
        assert SearchEngineType.GA in types
        assert SearchEngineType.MCTS in types

    def test_capital_flow_returns_ga_then_mcts(self):
        strategies = SearchStrategyDecisionTree.for_category("capital_flow")
        types = [s.engine_type for s in strategies]
        assert types == [SearchEngineType.GA, SearchEngineType.MCTS]

    def test_volatility_returns_mcts_first(self):
        strategies = SearchStrategyDecisionTree.for_category("volatility")
        assert strategies[0].engine_type == SearchEngineType.MCTS

    def test_volatility_high_evidence_adds_diff(self):
        strategies = SearchStrategyDecisionTree.for_category("volatility", evidence_level=4)
        types = [s.engine_type for s in strategies]
        assert SearchEngineType.MCTS in types
        assert SearchEngineType.DIFF in types

    def test_price_momentum_returns_mcts_first(self):
        strategies = SearchStrategyDecisionTree.for_category("price_momentum")
        assert strategies[0].engine_type == SearchEngineType.MCTS

    def test_price_reversal_returns_mcts_first(self):
        strategies = SearchStrategyDecisionTree.for_category("price_reversal")
        assert strategies[0].engine_type == SearchEngineType.MCTS

    def test_vwap_returns_quick_eval_then_mcts(self):
        strategies = SearchStrategyDecisionTree.for_category("vwap")
        types = [s.engine_type for s in strategies]
        assert types == [SearchEngineType.QUICK_EVAL, SearchEngineType.MCTS]

    def test_default_category_returns_smart(self):
        strategies = SearchStrategyDecisionTree.for_category("composite")
        assert strategies[0].engine_type == SearchEngineType.SMART

    def test_should_use_llm_low_evidence(self):
        assert SearchStrategyDecisionTree.should_use_llm(1, "calendar") is True
        assert SearchStrategyDecisionTree.should_use_llm(2, "price_momentum") is True

    def test_should_use_llm_high_evidence_simple_category(self):
        assert SearchStrategyDecisionTree.should_use_llm(5, "calendar") is False
        assert SearchStrategyDecisionTree.should_use_llm(5, "volatility") is False

    def test_should_use_llm_complex_category(self):
        assert SearchStrategyDecisionTree.should_use_llm(5, "fundamental") is True
        assert SearchStrategyDecisionTree.should_use_llm(5, "composite") is True

    def test_should_use_regime_adaptive(self):
        assert SearchStrategyDecisionTree.should_use_regime_adaptive("price_momentum") is True
        assert SearchStrategyDecisionTree.should_use_regime_adaptive("price_reversal") is True
        assert SearchStrategyDecisionTree.should_use_regime_adaptive("volatility") is True
        assert SearchStrategyDecisionTree.should_use_regime_adaptive("regime_conditioned") is True

    def test_should_not_use_regime_adaptive(self):
        assert SearchStrategyDecisionTree.should_use_regime_adaptive("calendar") is False
        assert SearchStrategyDecisionTree.should_use_regime_adaptive("fundamental") is False
        assert SearchStrategyDecisionTree.should_use_regime_adaptive("vwap") is False


class TestSearchStrategy:
    """Test SearchStrategy factory methods."""

    def test_quick_eval_factory(self):
        s = SearchStrategy.quick_eval(budget=50)
        assert s.engine_type == SearchEngineType.QUICK_EVAL
        assert s.budget == 50
        assert s.priority == 0

    def test_mcts_factory(self):
        s = SearchStrategy.mcts(budget=300)
        assert s.engine_type == SearchEngineType.MCTS
        assert s.budget == 300
        assert s.priority == 1

    def test_ga_factory(self):
        s = SearchStrategy.ga(budget=400)
        assert s.engine_type == SearchEngineType.GA
        assert s.budget == 400
        assert s.priority == 2

    def test_diff_factory(self):
        s = SearchStrategy.diff(budget=150)
        assert s.engine_type == SearchEngineType.DIFF
        assert s.budget == 150
        assert s.priority == 3

    def test_smart_factory(self):
        s = SearchStrategy.smart(budget=500)
        assert s.engine_type == SearchEngineType.SMART
        assert s.budget == 500
        assert s.priority == 0

    def test_default_budget(self):
        s = SearchStrategy(engine_type=SearchEngineType.MCTS)
        assert s.budget == 200

    def test_extra_fields(self):
        s = SearchStrategy(engine_type=SearchEngineType.MCTS, extra={"max_depth": 10})
        assert s.extra["max_depth"] == 10
