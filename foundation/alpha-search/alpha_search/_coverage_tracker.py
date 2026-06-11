"""CoverageTracker — 实时估算搜索进度和剩余潜力"""

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .alpha_zoo import AlphaZoo


class CoverageTracker:
    """基于多维度估算搜索空间覆盖率和剩余潜力

    核心逻辑:
        P = (1 - family_saturation) × novelty_rate × depth_room × (1 + ic_velocity)
    """

    THEORETICAL_SPACE = {
        "depth_1": 500,
        "depth_2": 5000,
        "depth_3": 50000,
        "depth_4_plus": 100000,
    }

    def __init__(self, zoo: 'AlphaZoo'):
        self.zoo = zoo

    def compute_potential(self) -> dict:
        from alpha_engine.engine._family_balancer import FamilyBalancer

        balancer = FamilyBalancer()

        family_sat = {}
        for fam in balancer.FAMILIES:
            count = self.zoo.get_family_active_count(fam)
            limit = balancer._get_limit(fam, self.zoo)
            family_sat[fam] = {"count": count, "limit": limit, "saturation": min(1.0, count / max(1, limit))}

        overall_family_sat = balancer.get_saturation_ratio(self.zoo)

        recent_entries = sorted(
            self.zoo._entries.values(),
            key=lambda e: e.created_at, reverse=True
        )[:30]

        total_hashes_in_recent = 0
        new_hashes_in_recent = 0
        for entry in recent_entries:
            if not entry.subtree_hashes:
                continue
            total_hashes_in_recent += len(entry.subtree_hashes)
            for h in entry.subtree_hashes:
                appeared_before = False
                for older in self.zoo._entries.values():
                    if (older.created_at < entry.created_at
                        and older.subtree_hashes
                        and h in older.subtree_hashes):
                        appeared_before = True
                        break
                if not appeared_before:
                    new_hashes_in_recent += 1

        novelty_rate = new_hashes_in_recent / max(1, total_hashes_in_recent)

        depth_counts = {}
        for e in self.zoo._entries.values():
            d = e.nesting_depth or 0
            depth_counts[d] = depth_counts.get(d, 0) + 1

        shallow_count = sum(v for d, v in depth_counts.items() if d <= 3)
        total_count = sum(depth_counts.values()) if depth_counts else 1

        recent_ics = [e.metrics.get("rank_ic", 0) for e in recent_entries if e.metrics]
        if len(recent_ics) >= 5:
            ic_velocity = (max(recent_ics[:5]) - max(recent_ics[-5:])) / 5
        else:
            ic_velocity = 0

        P = ((1 - overall_family_sat)
             * max(0.1, novelty_rate)
             * max(0.1, (1 - min(1.0, shallow_count / 5000)))
             * (1 + max(0, ic_velocity)))
        P = min(1.0, max(0.0, P))

        return {
            "potential_score": P,
            "family_saturation": overall_family_sat,
            "family_detail": family_sat,
            "novelty_rate": novelty_rate,
            "depth_distribution": depth_counts,
            "ic_velocity": ic_velocity,
            "zoo_count": len(self.zoo._entries),
            "effective_count": sum(1 for e in self.zoo._entries.values()
                               if abs(e.metrics.get("rank_ic", 0) or 0) > 0.01),
            "assessment": self._assess(P),
        }

    @staticmethod
    def _assess(P: float) -> str:
        if P > 0.5:
            return "HIGH_POTENTIAL — 大量未探索空间"
        elif P > 0.2:
            return "MEDIUM_POTENTIAL — 部分空间待探索, 优先基本面和交叉族"
        elif P > 0.05:
            return "LOW_POTENTIAL — 主力空间接近饱和, 考虑换池/换周期"
        else:
            return "DEPLETED — 当前配置下搜索空间基本耗尽"
