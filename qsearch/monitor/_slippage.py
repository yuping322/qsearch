"""SlippageMonitor — 滑点监控

对应深化设计 §4.4。
"""
from __future__ import annotations

import numpy as np

from qsearch.monitor._models import ExecutionRecord, SlippageStats
from qsearch.core.config.monitor import MonitorConfig


class SlippageMonitor:
    """滑点监控 — 跟踪实际滑点与预期滑点的偏差"""

    def __init__(self, config: MonitorConfig | None = None):
        self.config = config or MonitorConfig()
        self._records: dict[str, list[ExecutionRecord]] = {}  # pool -> records

    def record_execution(self, record: ExecutionRecord):
        """记录一次执行"""
        pool = record.pool
        if pool not in self._records:
            self._records[pool] = []
        self._records[pool].append(record)

    def get_slippage_stats(self, pool: str) -> SlippageStats:
        """获取滑点统计"""
        records = self._records.get(pool, [])
        if not records:
            return SlippageStats(pool=pool)

        slippages = np.array([r.actual_slippage for r in records])
        expected = np.array([r.expected_slippage for r in records])

        # 计算趋势：最近 10 个 vs 之前 10 个
        trend = "stable"
        if len(slippages) >= 20:
            recent = slippages[-10:].mean()
            earlier = slippages[-20:-10].mean()
            if recent > earlier * 1.2:
                trend = "rising"
            elif recent < earlier * 0.8:
                trend = "falling"

        # 告警级别
        alert_level = "none"
        if slippages[-1] > self.config.slippage_critical_threshold:
            alert_level = "critical"
        elif slippages[-1] > self.config.slippage_warn_threshold:
            alert_level = "warn"

        return SlippageStats(
            pool=pool,
            mean_slippage=float(slippages.mean()),
            std_slippage=float(slippages.std()),
            max_slippage=float(slippages.max()),
            slippage_p95=float(np.percentile(slippages, 95)),
            trend=trend,
            n_observations=len(slippages),
            alert_level=alert_level,
        )
