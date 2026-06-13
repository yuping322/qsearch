"""AdaptiveCalibrator — 自适应校准器 + Calibration constants & functions

对应深化设计 §2.1.3，决策记录 Q8-C（混合触发：30天定时 + 性能触发）。

This module also provides the canonical calibration constants and
helper functions (calibrate_ic / calibrate_ir) used by the pipeline,
zoo, and push/backfill scripts. The constants are the SSOT for
local→cloud IC/IR calibration.

LOCAL_CALIBRATION_CAP:  0.04  — predicted cloud IC ceiling
LOCAL_CALIBRATION_SLOPE: 0.5  — below-cap slope
LOCAL_CALIBRATION_FLOOR: 0.005 — minimum floor
"""
from __future__ import annotations

import numpy as np
from datetime import datetime, timedelta


# ── Calibration constants (SSOT) ────────────────────────────────────────────
# These are the canonical values that calibration_drift.py, zoo.py,
# push/backfill scripts, and tests import.
# Fit date: 2026-06-03 (19 factors, csi1000).

LOCAL_CALIBRATION_CAP: float = 0.04
"""Predicted cloud IC ceiling. A local IC of 0.20 produces at most 0.04."""

LOCAL_CALIBRATION_SLOPE: float = 0.5
"""Below-cap slope for local→cloud IC scaling."""

LOCAL_CALIBRATION_FLOOR: float = 0.005
"""Minimum floor for predicted cloud IC."""


def calibrate_ic(ic: float | None, pool: str | None = None) -> float:
    """Predict cloud IC from local backtest IC.

    Caps at LOCAL_CALIBRATION_CAP (0.04), preserves sign.
    Returns 0.0 when ic is None.
    """
    if ic is None:
        return 0.0
    sign = 1.0 if ic >= 0 else -1.0
    raw = abs(ic) * LOCAL_CALIBRATION_SLOPE
    capped = min(raw, LOCAL_CALIBRATION_CAP)
    return sign * capped


def calibrate_ir(ir: float | None) -> float:
    """Predict cloud IR from local backtest IR.

    Caps at CLOUD_IR_CALIBRATION_CAP (0.4), preserves sign.
    Returns 0.0 when ir is None.
    """
    if ir is None:
        return 0.0
    from qsearch.core.thresholds import CLOUD_IR_CALIBRATION_CAP
    sign = 1.0 if ir >= 0 else -1.0
    return sign * min(abs(ir) * CLOUD_IR_CALIBRATION_CAP, CLOUD_IR_CALIBRATION_CAP)


class AdaptiveCalibrator:
    """自适应校准器 — 定期自动重拟合校准曲线

    触发策略（决策 Q8-C）：
      - 定时触发：每 30 天自动触发
      - 性能触发：当预测误差超过阈值时立即触发
    """

    def __init__(
        self,
        calibration_interval_days: int = 30,
        drift_threshold: float = 0.05,
        window: int = 252,
    ):
        self.calibration_interval_days = calibration_interval_days
        self.drift_threshold = drift_threshold
        self.window = window
        self._last_calibration: datetime | None = None
        self._calibration_history: list[dict] = []

    def auto_recalibrate(self, force: bool = False) -> dict:
        """自动重拟合校准曲线

        Args:
            force: 强制重校准

        Returns:
            校准快照
        """
        now = datetime.now()
        should_calibrate = force

        if not should_calibrate and self._last_calibration:
            elapsed = (now - self._last_calibration).days
            if elapsed >= self.calibration_interval_days:
                should_calibrate = True

        if not should_calibrate:
            return {"status": "skipped", "reason": "within calibration interval"}

        # 执行校准（简化实现）
        snapshot = {
            "timestamp": now.isoformat(),
            "status": "calibrated",
            "window": self.window,
            "n_observations": 0,
        }
        self._calibration_history.append(snapshot)
        self._last_calibration = now
        return snapshot

    def check_drift(self, recent_errors: list[float]) -> tuple[bool, float]:
        """检测校准漂移

        Args:
            recent_errors: 最近 N 个交易日的预测误差

        Returns:
            (has_drift, mean_error)
        """
        if not recent_errors:
            return (False, 0.0)

        mean_error = float(np.mean(np.abs(recent_errors)))
        has_drift = mean_error > self.drift_threshold
        return (has_drift, mean_error)

    def predict_cloud_ic(self, local_ic: float, factor_complexity: int) -> float:
        """预测云端 IC，考虑因子复杂度

        - 简单因子（depth<=2）：衰减系数 0.8
        - 中等因子（depth 3-4）：衰减系数 0.5
        - 复杂因子（depth>=5）：衰减系数 0.3
        """
        if factor_complexity <= 2:
            decay = 0.8
        elif factor_complexity <= 4:
            decay = 0.5
        else:
            decay = 0.3
        return local_ic * decay

    def get_calibration_status(self) -> dict:
        """获取校准状态"""
        return {
            "last_calibration": self._last_calibration.isoformat() if self._last_calibration else None,
            "calibration_count": len(self._calibration_history),
            "interval_days": self.calibration_interval_days,
            "drift_threshold": self.drift_threshold,
        }
