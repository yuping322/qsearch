"""Tests for DecayAlert"""
import pytest
import numpy as np
from qsearch.monitor import DecayAlert


class TestDecayAlert:
    def test_healthy_factor(self):
        """健康因子"""
        alert = DecayAlert()
        ic = [0.03] * 60
        vel = [0.002] * 60
        conv = [0.7] * 60
        report = alert.check_factor("test_factor", "hs300", ic, vel, conv)
        assert not report.is_decaying
        assert not report.should_retire

    def test_decaying_factor(self):
        """衰减因子"""
        alert = DecayAlert()
        ic = np.linspace(0.03, -0.02, 60).tolist()
        vel = np.linspace(0.002, -0.003, 60).tolist()
        conv = np.linspace(0.7, 0.3, 60).tolist()
        report = alert.check_factor("test_factor", "hs300", ic, vel, conv)
        assert report.is_decaying

    def test_retire_threshold(self):
        """自动退役阈值"""
        alert = DecayAlert()
        # 持续衰减超过 retire threshold (decay_retire_threshold = -0.05 IC/月)
        # 用更极端的衰减：从 0.05 到 -0.10 在 60 天内
        # decay_slope = (-0.10 - 0.05) / (60/22) = -0.15 / 2.727 = -0.055 < -0.05
        ic = np.linspace(0.05, -0.10, 60).tolist()
        vel = np.linspace(0.002, -0.008, 60).tolist()
        conv = np.linspace(0.7, 0.2, 60).tolist()
        report = alert.check_factor("test_factor", "hs300", ic, vel, conv)
        assert report.should_retire

    def test_auto_retire(self):
        """自动退役"""
        alert = DecayAlert()
        reports = [
            alert.check_factor("f1", "hs300", [0.03] * 60, [0.002] * 60, [0.7] * 60),
            alert.check_factor("f2", "hs300", np.linspace(0.05, -0.10, 60).tolist(),
                               np.linspace(0.002, -0.008, 60).tolist(), np.linspace(0.7, 0.2, 60).tolist()),
        ]
        retired = alert.auto_retire(reports)
        assert "f2" in retired
        assert "f1" not in retired

    def test_ewma_smoothing(self):
        """EWMA 平滑"""
        alert = DecayAlert()
        # 噪声数据
        ic = [0.03] * 60
        vel = [0.005, -0.005, 0.005, -0.005] * 15  # 震荡
        conv = [0.7] * 60
        report1 = alert.check_factor("f1", "hs300", ic, vel[:60], conv)
        report2 = alert.check_factor("f1", "hs300", ic, vel[:60], conv)
        # EWMA 应该使平滑后的 velocity 更稳定
        assert abs(report2.ic_velocity_ewma) < max(abs(v) for v in vel[:60])
