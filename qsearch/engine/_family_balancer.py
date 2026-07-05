"""
FamilyBalancer — 算子家族均衡器 (百分比动态上限版)

跟踪 F_zoo 中各算子家族饱和度，当某家族超过阈值时
引导 MCTS 维度选择转向未饱和家族，维持因子多样性。

动态上限 = max(静态下限, total_zoo * 占比):
  - 静态下限: 各家族的最低硬上限
  - 百分比弹性: FAMILY_PCT_CAP 控制各家族占总 zoo 的比例上限
  - 示例: total_zoo=1464, ts_corr 占比上限 20% → 动态上限 = max(30, 292) = 292
"""

from __future__ import annotations

from typing import Optional
import logging

logger = logging.getLogger(__name__)


class FamilyBalancer:
    """
    算子家族饱和检测与维度转向。

    检测家族:
        ts_corr, ts_decay_linear, ts_av_diff, ts_rank,
        ts_delta, ts_volatility, cross_sectional,
        technical, arithmetic
    """

    FAMILIES = [
        "ts_corr", "ts_decay_linear", "ts_av_diff", "ts_rank",
        "ts_delta", "ts_volatility", "cross_sectional",
        "technical", "arithmetic",
    ]

    DEFAULT_FAMILY_LIMITS = {
        "ts_corr": 30,
        "ts_decay_linear": 80,
        "cross_sectional": 120,
        "ts_delta": 60,
        "ts_volatility": 50,
        "ts_rank": 30,
        "ts_av_diff": 30,
        "technical": 30,
        "arithmetic": 30,
    }

    # 各家族占 zoo 总量的比例上限（超过此比例视为饱和）
    FAMILY_PCT_CAP = {
        "ts_corr": 0.20,
        "ts_decay_linear": 0.35,
        "cross_sectional": 0.35,
        "ts_delta": 0.12,
        "ts_volatility": 0.10,
        "ts_rank": 0.06,
        "ts_av_diff": 0.06,
        "technical": 0.06,
        "arithmetic": 0.06,
    }

    def __init__(self, max_per_family: int = 30, family_limits: dict = None):
        self.max_per_family = max_per_family
        self.family_limits = family_limits or self.DEFAULT_FAMILY_LIMITS.copy()

    def _get_limit(self, family: str, zoo=None) -> int:
        """
        获取某家族的动态上限: max(静态下限, total_zoo * 占比).
        传入 zoo 时启用百分比弹性；否则返回纯静态下限。
        """
        static = self.family_limits.get(family, self.max_per_family)
        if zoo is None:
            return static
        total = len(zoo)
        pct = self.FAMILY_PCT_CAP.get(family, 0.08)
        dynamic = max(static, int(total * pct))
        return dynamic

    def is_allowed(self, zoo, family: str) -> bool:
        """检查某家族是否还能继续加入新因子"""
        count = zoo.get_family_active_count(family)
        limit = self._get_limit(family, zoo)
        return count < limit

    def get_allowed_families(self, zoo) -> list[str]:
        """获取所有未饱和的家族"""
        return [f for f in self.FAMILIES if self.is_allowed(zoo, f)]

    def get_saturated_families(self, zoo) -> list[str]:
        """获取已饱和的家族"""
        return [f for f in self.FAMILIES if not self.is_allowed(zoo, f)]

    def get_saturation_ratio(self, zoo) -> float:
        """
        返回整体饱和率 (0~1): 各家族饱和度的平均值。
        用于 CoverageTracker 的潜力估算。
        """
        ratios = []
        for f in self.FAMILIES:
            count = zoo.get_family_active_count(f)
            limit = self._get_limit(f, zoo)
            ratios.append(min(1.0, count / max(1, limit)))
        return sum(ratios) / len(ratios) if ratios else 0.0

    def recommend_dimension(self, zoo, current_family: str) -> Optional[str]:
        """
        基于家族平衡推荐维度。

        如果当前家族的家族已饱和，推荐 "diversity" 维度
        迫使 LLM 生成不同结构的新因子。
        """
        if not self.is_allowed(zoo, current_family):
            return "diversity"
        return None

    def get_under_explored_family(self, zoo) -> str:
        """返回最未开发的家族"""
        counts = [(f, self._get_limit(f, zoo) - zoo.get_family_active_count(f))
                  for f in self.FAMILIES]
        counts.sort(key=lambda x: x[1], reverse=True)
        return counts[0][0]

    def stats(self, zoo) -> dict:
        """返回各家族的当前数量"""
        info = {}
        for f in self.FAMILIES:
            count = zoo.get_family_active_count(f)
            limit = self._get_limit(f, zoo)
            info[f] = {"count": count, "limit": limit, "saturation": min(1.0, count / max(1, limit))}
        return info

    def summary(self, zoo) -> str:
        """简洁摘要"""
        parts = []
        for f in self.FAMILIES:
            c = zoo.get_family_active_count(f)
            limit = self._get_limit(f, zoo)
            flag = "!" if c >= limit else "."
            parts.append(f"{f}({c}/{limit}{flag})")
        return " ".join(parts)

    def evict_worst(self, zoo, family: str, cooldown_seconds: int = 60) -> tuple | None:
        """Fix 2: 按 IC 淘汰最弱的家族成员.

        扫描 zoo 中 `operator_family == family` 的所有活跃条目, 按
        `abs(rank_ic)` 升序排序, 跳过 created_at 在最近 cooldown_seconds
        秒内的新条目 (避免 churn), 返回最弱的 `(entry_id, weak_ic)`,
        没有则返回 None。

        Args:
            zoo: AlphaZoo 实例, 需有 `_entries: dict[id, AlphaEntry]`
                接口和 `get_family_active_count(family)` 方法.
            family: 目标家族名.
            cooldown_seconds: 跳过最近 N 秒内加入的条目.

        Returns:
            (entry_id, weak_abs_ic) 或 None.
        """
        import time as _time
        from datetime import datetime
        now = _time.time()
        entries = getattr(zoo, "_entries", None)
        if not entries:
            return None

        candidates = []
        for eid, entry in entries.items():
            if getattr(entry, "operator_family", None) != family:
                continue
            ms = getattr(entry, "metrics", {}) or {}
            if ms.get("active", True) is False:
                continue
            created = getattr(entry, "created_at", 0) or 0
            if created:
                if isinstance(created, str):
                    created_dt = datetime.fromisoformat(created)
                    created_ts = created_dt.timestamp()
                else:
                    created_ts = float(created)
                if (now - created_ts) < cooldown_seconds:
                    continue  # skip fresh entries
            ic = abs(float(ms.get("rank_ic", ms.get("ic_mean", 0)) or 0))
            candidates.append((ic, eid, entry))

        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])  # weakest first
        weak_ic, weak_id, _ = candidates[0]
        return (weak_id, weak_ic)
