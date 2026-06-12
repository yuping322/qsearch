"""Tests for PoisonGuard"""
import pytest
import numpy as np
from qsearch.monitor import PoisonGuard


class TestPoisonGuard:
    def test_normal_market(self):
        """正常市场"""
        guard = PoisonGuard()
        report = guard.check("hs300", [0.03, 0.02, 0.04], [0.3, 0.4, 0.35], [0.2, 0.3, 0.25], "2025-06-01")
        assert not report.is_poisoned
        assert report.severity == "none"

    def test_ic_collapse(self):
        """IC 崩塌"""
        guard = PoisonGuard()
        report = guard.check("hs300", [-0.02, -0.03, -0.015], [0.3, 0.4], [0.2, 0.3], "2025-06-01")
        assert report.ic_collapse
        assert report.dimensions_triggered >= 1

    def test_correlation_collapse(self):
        """相关性崩塌"""
        guard = PoisonGuard()
        report = guard.check("hs300", [0.03, 0.02], [0.85, 0.9, 0.88], [0.2, 0.3], "2025-06-01")
        assert report.correlation_collapse
        assert report.dimensions_triggered >= 1

    def test_multi_dimension_critical(self):
        """多维度崩塌触发 critical"""
        guard = PoisonGuard()
        report = guard.check("hs300", [-0.02, -0.03], [0.85, 0.9], [0.6, 0.7], "2025-06-01")
        assert report.dimensions_triggered >= 2
        assert report.is_poisoned
        assert report.severity == "liquidate"

    def test_confirm_days(self):
        """确认天数"""
        guard = PoisonGuard()
        # 连续 3 天触发
        for i in range(3):
            guard.check("hs300", [-0.02, -0.03], [0.85, 0.9], [0.6, 0.7], f"2025-06-{i+1:02d}")
        report = guard.check("hs300", [-0.02, -0.03], [0.85, 0.9], [0.6, 0.7], "2025-06-04")
        assert report.confirm_days_remaining <= 0
