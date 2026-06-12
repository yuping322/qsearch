"""Tests for SlippageMonitor"""
import pytest
from qsearch.monitor import SlippageMonitor, ExecutionRecord


class TestSlippageMonitor:
    def test_basic_stats(self):
        """基本滑点统计"""
        monitor = SlippageMonitor()
        for i in range(10):
            monitor.record_execution(ExecutionRecord(
                trade_date=f"2025-06-{i+1:02d}",
                pool="hs300",
                actual_slippage=0.001,
                expected_slippage=0.0005,
            ))
        stats = monitor.get_slippage_stats("hs300")
        assert stats.n_observations == 10
        assert abs(stats.mean_slippage - 0.001) < 1e-10

    def test_trend_detection(self):
        """滑点趋势检测"""
        monitor = SlippageMonitor()
        for i in range(30):
            monitor.record_execution(ExecutionRecord(
                trade_date=f"2025-06-{i+1:02d}",
                pool="hs300",
                actual_slippage=0.001 + i * 0.0001,
                expected_slippage=0.0005,
            ))
        stats = monitor.get_slippage_stats("hs300")
        assert stats.trend == "rising"

    def test_empty_pool(self):
        """空池返回默认统计"""
        monitor = SlippageMonitor()
        stats = monitor.get_slippage_stats("unknown")
        assert stats.n_observations == 0

    def test_critical_alert(self):
        """严重滑点告警"""
        monitor = SlippageMonitor()
        monitor.record_execution(ExecutionRecord(
            trade_date="2025-06-01",
            pool="hs300",
            actual_slippage=0.02,  # > critical threshold
            expected_slippage=0.0005,
        ))
        stats = monitor.get_slippage_stats("hs300")
        assert stats.alert_level == "critical"
