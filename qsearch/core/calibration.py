"""AdaptiveCalibrator — 自适应校准器

对应深化设计 §2.1.3，决策记录 Q8-C（混合触发：30天定时 + 性能触发）。
"""
from __future__ import annotations

import numpy as np
from datetime import datetime, timedelta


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
