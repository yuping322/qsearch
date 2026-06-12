"""Tests for SearchBiasAdjuster"""
import pytest
from qsearch.feedback import SearchBias, SearchBiasAdjuster


class TestSearchBiasAdjuster:
    def test_adjust_themes(self):
        """主题调整"""
        adjuster = SearchBiasAdjuster()
        bias = SearchBias(
            preferred_families=["momentum"],
            avoid_operators=["ts_delta"],
        )
        themes = ["value_factor", "momentum_factor", "ts_delta_strategy"]
        adjusted = adjuster.adjust_theme_generation(bias, themes)
        assert "momentum_factor" in adjusted
        assert "ts_delta_strategy" not in adjusted

    def test_adjust_mcts(self):
        """MCTS 参数调整"""
        adjuster = SearchBiasAdjuster()
        bias = SearchBias(
            preferred_operators=["ts_mean", "rank"],
            avoid_operators=["ts_delta"],
        )
        config = {"ucb_c": 1.4, "max_depth": 5}
        adjusted = adjuster.adjust_mcts_params(bias, config)
        assert adjusted["restricted_operators"] == ["ts_mean", "rank"]
        assert adjusted["forbidden_operators"] == ["ts_delta"]

    def test_adjust_ga(self):
        """GA 参数调整"""
        adjuster = SearchBiasAdjuster()
        bias = SearchBias(
            preferred_operators=["ts_mean"],
            preferred_fields=["close", "volume"],
        )
        config = {"population_size": 100}
        adjusted = adjuster.adjust_ga_params(bias, config)
        assert adjusted["init_bias_operators"] == ["ts_mean"]
        assert adjusted["mutation_bias_fields"] == ["close", "volume"]

    def test_merge_biases(self):
        """偏置融合"""
        adjuster = SearchBiasAdjuster()
        global_bias = {"preferred_operators": ["op1", "op2", "op3"]}
        run_bias = {"preferred_operators": ["op2", "op4"]}
        merged = adjuster.merge_biases(global_bias, run_bias, global_weight=0.8)
        assert "merged" in merged or "preferred_operators" in merged

    def test_empty_bias(self):
        """空偏置"""
        adjuster = SearchBiasAdjuster()
        themes = ["a", "b"]
        adjusted = adjuster.adjust_theme_generation(SearchBias(), themes)
        assert adjusted == themes
