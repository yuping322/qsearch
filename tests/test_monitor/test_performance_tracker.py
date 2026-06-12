"""Tests for PerformanceTracker"""
import pytest
import numpy as np
from qsearch.monitor import PerformanceTracker


class TestPerformanceTracker:
    def test_equity_curve(self):
        """净值曲线计算"""
        tracker = PerformanceTracker()
        returns = [0.01, -0.005, 0.02, 0.015, -0.01]
        for i, r in enumerate(returns):
            tracker.update("hs300", r, 0.0, f"2025-06-{i+1:02d}")
        curve = tracker.get_equity_curve("hs300")
        expected = np.cumprod(1 + np.array(returns))
        assert np.allclose(curve, expected)

    def test_performance_summary(self):
        """绩效摘要"""
        tracker = PerformanceTracker()
        rng = np.random.RandomState(42)
        for i in range(30):
            tracker.update("hs300", float(rng.randn() * 0.01), float(rng.randn() * 0.01),
                          f"2025-06-{i+1:02d}")
        summary = tracker.get_summary("hs300", "1m")
        assert summary.n_trading_days == 30
        assert isinstance(summary.sharpe_ratio, float)
        assert isinstance(summary.max_drawdown, float)

    def test_empty_pool(self):
        """空池"""
        tracker = PerformanceTracker()
        summary = tracker.get_summary("unknown")
        assert summary.n_trading_days == 0

    def test_active_return(self):
        """超额收益"""
        tracker = PerformanceTracker()
        for i in range(10):
            tracker.update("hs300", 0.01, 0.005, f"2025-06-{i+1:02d}")
        summary = tracker.get_summary("hs300")
        assert summary.active_return > 0
