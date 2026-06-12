"""DecayAlert — 因子衰减告警

对应深化设计 §4.5，决策记录 Q5（EWMA 平滑）。
"""
from __future__ import annotations

import numpy as np

from qsearch.monitor._models import FactorHealthReport
from qsearch.core.config.monitor import MonitorConfig


class DecayAlert:
    """因子衰减告警 — 检测因子 IC 衰减并触发告警或自动退役"""

    def __init__(self, config: MonitorConfig | None = None):
        self.config = config or MonitorConfig()
        self._ewma_cache: dict[str, float] = {}  # factor_expr:pool -> smoothed_velocity

    def check_factor(
        self,
        factor_expr: str,
        pool: str,
        ic_history: list[float],
        velocity_history: list[float],
        conviction_history: list[float],
    ) -> FactorHealthReport:
        """检查单个因子的健康状态

        Args:
            factor_expr: 因子表达式
            pool: 股票池
            ic_history: 历史 IC 序列（最近 N 天）
            velocity_history: 历史 IC velocity 序列
            conviction_history: 历史 conviction score 序列

        Returns:
            FactorHealthReport
        """
        if not ic_history:
            return FactorHealthReport(factor_expr=factor_expr, pool=pool)

        ic_arr = np.array(ic_history)
        vel_arr = np.array(velocity_history)
        conv_arr = np.array(conviction_history)

        # EWMA 平滑 velocity（决策 Q5-A）
        cache_key = f"{factor_expr}:{pool}"
        alpha = 2.0 / (10 + 1)  # N=10, 半衰期约 7 天
        if cache_key in self._ewma_cache:
            smoothed_vel = alpha * vel_arr[-1] + (1 - alpha) * self._ewma_cache[cache_key]
        else:
            smoothed_vel = vel_arr[-1] if len(vel_arr) > 0 else 0.0
        self._ewma_cache[cache_key] = smoothed_vel

        # 计算衰减指标
        ic_20d = float(ic_arr[-1]) if len(ic_arr) > 0 else 0.0
        ic_velocity = float(vel_arr[-1]) if len(vel_arr) > 0 else 0.0
        conviction = float(conv_arr[-1]) if len(conv_arr) > 0 else 0.0

        # 判断是否衰减
        is_decaying = smoothed_vel < self.config.decay_velocity_threshold

        # 判断是否应退役
        should_retire = False
        alert_msg = ""
        if len(ic_arr) >= self.config.decay_alert_days:
            # 检查持续衰减
            recent_ic = ic_arr[-self.config.decay_alert_days:]
            ic_per_month = (recent_ic[-1] - recent_ic[0]) / (len(recent_ic) / 22)
            if ic_per_month < self.config.decay_retire_threshold:
                should_retire = True
                alert_msg = f"IC decay {ic_per_month:.4f}/month, below retire threshold {self.config.decay_retire_threshold}"

        return FactorHealthReport(
            factor_expr=factor_expr,
            pool=pool,
            ic_20d=ic_20d,
            ic_velocity=ic_velocity,
            ic_velocity_ewma=smoothed_vel,
            decay_slope=ic_per_month if len(ic_arr) >= self.config.decay_alert_days else 0.0,
            conviction_score=conviction,
            is_decaying=is_decaying,
            should_retire=should_retire,
            alert_message=alert_msg,
        )

    def auto_retire(
        self,
        factor_reports: list[FactorHealthReport],
        threshold: float | None = None,
    ) -> list[str]:
        """自动退役衰减因子

        Returns:
            应退役的因子表达式列表
        """
        threshold = threshold or self.config.decay_retire_threshold
        retired = []
        for report in factor_reports:
            if report.should_retire:
                retired.append(report.factor_expr)
        return retired
