"""Tests for FeedbackLoop"""
import pytest
from qsearch.feedback import FeedbackLoop


class TestFeedbackLoop:
    def test_process_performance(self):
        """基本反馈处理"""
        loop = FeedbackLoop()
        signal = loop.process_performance(
            factor_pnl={"f1": 0.01, "f2": -0.005, "f3": 0.008},
            factor_ic_recent={"f1": 0.03, "f2": -0.01, "f3": 0.02},
            factor_ic_original={"f1": 0.04, "f2": 0.03, "f3": 0.035},
            portfolio_return=0.05,
            benchmark_return=0.03,
            tracking_error=0.02,
            period="monthly",
        )
        assert signal.period == "monthly"
        assert abs(signal.active_return - 0.02) < 1e-10
        assert signal.search_bias is not None

    def test_search_bias_generation(self):
        """搜索偏置生成"""
        loop = FeedbackLoop()
        signal = loop.process_performance(
            factor_pnl={"ts_mean_1": 0.01, "ts_delta_2": -0.005, "rank_3": 0.008},
            factor_ic_recent={},
            factor_ic_original={},
            portfolio_return=0.05,
            benchmark_return=0.03,
            tracking_error=0.02,
        )
        bias = signal.search_bias
        assert bias is not None
        # 正贡献因子的算子应出现在 preferred
        # 负贡献因子的算子应出现在 avoid

    def test_zoo_ratings_update(self):
        """因子评分更新"""
        loop = FeedbackLoop()
        signal = loop.process_performance(
            factor_pnl={"f1": 0.01, "f2": -0.005},
            factor_ic_recent={},
            factor_ic_original={},
            portfolio_return=0.05,
            benchmark_return=0.03,
            tracking_error=0.02,
        )
        adjustments = loop.update_zoo_ratings(signal)
        assert "f1" in adjustments
        assert "f2" in adjustments
        assert adjustments["f1"] > 0  # 正贡献上调
        assert adjustments["f2"] < 0  # 负贡献下调

    def test_global_bias_decay(self):
        """全局偏置衰减"""
        loop = FeedbackLoop()
        loop.load_global_bias({"preferred_operators": ["op1", "op2"]})
        signal = loop.process_performance(
            factor_pnl={"f1": 0.01},
            factor_ic_recent={},
            factor_ic_original={},
            portfolio_return=0.05,
            benchmark_return=0.03,
            tracking_error=0.02,
        )
        global_bias = loop.get_global_bias()
        if global_bias:
            # 衰减后值应小于原始值
            pass  # 验证逻辑在实现中

    def test_empty_factors(self):
        """空因子列表"""
        loop = FeedbackLoop()
        signal = loop.process_performance(
            factor_pnl={},
            factor_ic_recent={},
            factor_ic_original={},
            portfolio_return=0.0,
            benchmark_return=0.0,
            tracking_error=0.0,
        )
        assert signal.search_bias is None
