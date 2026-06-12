"""Tests for ConcentratedSelector"""
import pytest
import numpy as np
from qsearch.portfolio._selector import ConcentratedSelector


class TestConcentratedSelector:
    def test_basic_selection(self):
        """基本选择功能：从 100 只股票中选 top 20"""
        rng = np.random.RandomState(42)
        scores = {f"stock_{i}": float(rng.rand()) for i in range(100)}
        selector = ConcentratedSelector()
        result = selector.select(scores, max_positions=20)
        assert len(result) == 20
        assert all(w > 0 for _, w in result)
        assert abs(sum(w for _, w in result) - 1.0) < 1e-6

    def test_low_conviction_reduces_positions(self):
        """低共识时减少持仓"""
        rng = np.random.RandomState(42)
        scores = {f"stock_{i}": float(rng.rand()) for i in range(100)}
        selector = ConcentratedSelector()
        result = selector.select(scores, max_positions=20, conviction=0.3)
        assert len(result) <= 10

    def test_very_low_conviction_equal_weight(self):
        """低共识时等权分配"""
        rng = np.random.RandomState(42)
        scores = {f"stock_{i}": float(rng.rand()) for i in range(100)}
        selector = ConcentratedSelector()
        result = selector.select(scores, max_positions=20, conviction=0.2)
        weights = [w for _, w in result]
        assert max(weights) - min(weights) < 1e-6  # 等权

    def test_high_conviction_softmax(self):
        """高共识时 Softmax 加权"""
        rng = np.random.RandomState(42)
        scores = {f"stock_{i}": float(rng.rand()) for i in range(100)}
        selector = ConcentratedSelector()
        result = selector.select(scores, max_positions=20, conviction=0.9)
        weights = [w for _, w in result]
        # Softmax 应该产生不均匀的权重分布
        assert max(weights) > min(weights) * 2

    def test_empty_scores(self):
        """空输入返回空列表"""
        selector = ConcentratedSelector()
        result = selector.select({}, max_positions=20)
        assert result == []

    def test_min_score_filter(self):
        """剔除低分股票"""
        scores = {"a": 0.9, "b": 0.1, "c": 0.8}
        selector = ConcentratedSelector()
        result = selector.select(scores, max_positions=5, min_score=0.5)
        assert len(result) == 2
        assert all(s in ["a", "c"] for s, _ in result)
