"""
CrossSeedPrior — 跨种子先验知识提取与注入

从 AlphaZoo 中提取所有已完成种子搜索的集体智慧，
并作为先验知识注入新 MCTS 树的 portrait 生成、维度选择、
和 few-shot 检索，消除跨种子的重复探索。

设计原则:
  - 只从 Zoo 提取（不修改 Zoo），MCTS 树保持独立
  - 先验是可选的（Zoo 为空时不注入）
  - 先验随 Zoo 更新而刷新（每 N 个种子完成时重新生成）
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FamilyPrior:
    """单算子家族的跨种子先验知识。"""

    family: str
    success_rate: float = 0.0        # rank_ic > L0_IC_MIN 的比例 (0~1)
    avg_rank_ic: float = 0.0
    avg_ic_ir: float = 0.0
    avg_depth: float = 0.0
    best_depth_min: int = 1
    best_depth_max: int = 3
    common_fields: list[tuple[str, float]] = field(default_factory=list)  # (field, freq%)
    common_operators: list[tuple[str, float]] = field(default_factory=list)  # (op, freq%)
    saturation_ratio: float = 0.0     # current_count / family_limit
    recommended_budget: int = 3       # 对该族建议的搜索预算

    def to_context_str(self) -> str:
        """生成用于 LLM 上下文的一行摘要。"""
        lines = []
        lines.append(f"  - {self.family}: "
                     f"成功率={self.success_rate:.0%}, "
                     f"avg_IC={self.avg_rank_ic:.3f}, "
                     f"avg_IR={self.avg_ic_ir:.1f}, "
                     f"深度={self.best_depth_min}-{self.best_depth_max}, "
                     f"饱和度={self.saturation_ratio:.0%}")
        if self.common_fields:
            top_fields = ", ".join(f"{f}({p:.0%})" for f, p in self.common_fields[:5])
            lines.append(f"    常用变量: {top_fields}")
        if self.common_operators:
            top_ops = ", ".join(f"{o}({p:.0%})" for o, p in self.common_operators[:5])
            lines.append(f"    常用算子: {top_ops}")
        return "\n".join(lines)


@dataclass
class CrossSeedPrior:
    """跨种子先验知识，从 AlphaZoo 中提取。"""

    family_priors: dict[str, FamilyPrior] = field(default_factory=dict)
    top_templates: list[str] = field(default_factory=list)
    dead_end_hashes: set[str] = field(default_factory=set)
    field_cooccurrence: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    global_avg_depth: float = 2.0
    global_avg_window: float = 20.0
    generated_at: str = ""
    num_entries_analyzed: int = 0
    zoo_size_at_generation: int = 0

    @classmethod
    def from_zoo(cls, zoo, family_balancer=None) -> 'CrossSeedPrior | None':
        """从 AlphaZoo 提取跨种子先验知识。Zoo 为空时返回 None。"""
        entries = list(zoo)
        if len(entries) < 3:
            logger.info("[Prior] Zoo < 3 条目, 不足以生成有意义的先验")
            return None

        prior = cls()
        prior.num_entries_analyzed = len(entries)
        prior.zoo_size_at_generation = len(entries)
        prior.generated_at = datetime.now().isoformat()

        # ── 1. 按算子家族分组统计 ──
        IC_THRESHOLD = 0.02
        families = defaultdict(list)
        for e in entries:
            f = e.operator_family or "unknown"
            families[f].append(e)

        # 收集所有字段出现频率
        all_fields = Counter()
        all_operators = Counter()
        depth_vals = []
        window_vals = []

        for family, family_entries in families.items():
            ranks_ic = [e.metrics.get("rank_ic", 0) or 0 for e in family_entries]
            ic_irs = [e.metrics.get("ic_ir", 0) or 0 for e in family_entries]
            depths = [e.nesting_depth for e in family_entries if e.nesting_depth > 0]
            success_count = sum(1 for ic in ranks_ic if abs(ic) > IC_THRESHOLD)

            # 字段频率
            field_counter = Counter()
            op_counter = Counter()
            for e in family_entries:
                for fld in e.fields:
                    field_counter[fld] += 1
                    all_fields[fld] += 1
                for op in e.operators:
                    op_counter[op] += 1
                    all_operators[op] += 1

            n = len(family_entries)
            top_fields = [(f, c / n) for f, c in field_counter.most_common(8)]
            top_ops = [(o, c / n) for o, c in op_counter.most_common(8)]

            # 最佳深度范围 (取中间 60%)
            if len(depths) >= 3:
                sorted_depths = sorted(depths)
                lo = sorted_depths[int(len(sorted_depths) * 0.2)]
                hi = sorted_depths[int(len(sorted_depths) * 0.8)]
                best_depth_min, best_depth_max = max(1, lo), max(lo + 1, hi)
            else:
                best_depth_min, best_depth_max = 1, 3

            depth_vals.extend(depths)

            # 饱和度 (通过 family_balancer 或默认)
            saturation_ratio = 0.0
            recommended_budget = 3
            if family_balancer:
                limit = family_balancer.family_limits.get(family, family_balancer.max_per_family)
                saturation_ratio = min(1.0, n / limit) if limit > 0 else 0.0
                # 未饱和 + 成功率高 → 更多预算
                if saturation_ratio < 0.5 and success_count / max(n, 1) > 0.3:
                    recommended_budget = 5
                elif saturation_ratio > 0.8:
                    recommended_budget = 2
            else:
                saturation_ratio = min(1.0, n / 30)

            # 窗口值提取
            for e in family_entries:
                expr = e.expression
                import re
                # 提取窗口参数 (如 ts_mean(x, 20) 中的 20)
                windows = re.findall(r',\s*(\d+)\s*\)', expr)
                for w in windows:
                    try:
                        wv = int(w)
                        if 2 <= wv <= 500:
                            window_vals.append(wv)
                    except (ValueError, TypeError):
                        pass

            prior.family_priors[family] = FamilyPrior(
                family=family,
                success_rate=success_count / n if n > 0 else 0.0,
                avg_rank_ic=np.mean(ranks_ic) if ranks_ic else 0.0,
                avg_ic_ir=np.mean(ic_irs) if ic_irs else 0.0,
                avg_depth=np.mean(depths) if depths else 2.0,
                best_depth_min=best_depth_min,
                best_depth_max=best_depth_max,
                common_fields=top_fields,
                common_operators=top_ops,
                saturation_ratio=saturation_ratio,
                recommended_budget=recommended_budget,
            )

        # ── 2. Top 模板 (最成功的 K 个因子的表达式) ──
        sorted_entries = sorted(entries,
                                key=lambda e: e.metrics.get("rank_ic", 0) or 0,
                                reverse=True)
        prior.top_templates = [e.expression for e in sorted_entries[:10]
                               if abs(e.metrics.get("rank_ic", 0) or 0) > IC_THRESHOLD]

        # ── 3. 死角模式 (出现在 >= 2 个失败因子中但不出现在成功因子中的子树哈希) ──
        success_hashes = set()
        failure_hashes = Counter()
        for e in entries:
            if abs(e.metrics.get("rank_ic", 0) or 0) > IC_THRESHOLD:
                for h in e.subtree_hashes:
                    success_hashes.add(h)
            else:
                for h in e.subtree_hashes:
                    failure_hashes[h] += 1

        prior.dead_end_hashes = {h for h, c in failure_hashes.items()
                                  if c >= 2 and h not in success_hashes}
        if prior.dead_end_hashes:
            logger.info(f"[Prior] 发现 {len(prior.dead_end_hashes)} 个死角子树模式")

        # ── 4. 字段共现 ──
        field_cooc = defaultdict(Counter)
        for e in entries:
            for i, f1 in enumerate(e.fields):
                for f2 in e.fields[i + 1:]:
                    field_cooc[f1][f2] += 1
        for f, coocs in field_cooc.items():
            total = sum(coocs.values())
            prior.field_cooccurrence[f] = [
                (c, n / total) for c, n in coocs.most_common(5)
            ]

        # ── 5. 全局统计 ──
        prior.global_avg_depth = np.mean(depth_vals) if depth_vals else 2.0
        prior.global_avg_window = int(np.median(window_vals)) if window_vals else 20

        logger.info(f"[Prior] 生成完成: {len(prior.family_priors)} 家族, "
                     f"{len(prior.top_templates)} 模板, "
                     f"{len(prior.dead_end_hashes)} 死角, "
                     f"avg_depth={prior.global_avg_depth:.1f}, "
                     f"avg_window={prior.global_avg_window}")

        # ── AlphaGraph v3.0: 同步 GER 区域统计 + 对比对（最小胶水）──
        try:
            from qsearch.engine._global_experience import get_ger
            from qsearch.engine._global_experience import ContrastivePairBuilder
            _ger = get_ger(getattr(zoo, 'db_path', 'alpha_zoo.db') if zoo else 'alpha_zoo.db')
            _ger.refresh_region_stats()
            ContrastivePairBuilder().build(_ger, pool='default', max_per_region=5)
        except Exception:
            pass  # GER 缺失时不阻断主流程

        return prior

    def to_context_dict(self) -> dict:
        """生成用于 LLM portrait 生成的上下文字典。"""
        families_str = "\n".join(
            fp.to_context_str()
            for fp in sorted(self.family_priors.values(),
                             key=lambda fp: -fp.success_rate)
        )

        templates_str = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(self.top_templates[:8]))

        context = {
            "cross_seed_family_stats": families_str or "暂无",
            "cross_seed_templates": templates_str or "暂无",
            "cross_seed_avg_depth": f"{self.global_avg_depth:.1f}",
            "cross_seed_avg_window": str(self.global_avg_window),
            "cross_seed_num_entries": str(self.num_entries_analyzed),
        }

        if self.dead_end_hashes:
            context["cross_seed_dead_ends"] = (
                f"避免以下子树模式 (已知死角): "
                f"{len(self.dead_end_hashes)} 种"
            )

        return context

    def get_related_families(self, family: str, top_k: int = 3) -> list[str]:
        """获取与指定家族相关的其他家族 (按成功率排序)。"""
        if family not in self.family_priors:
            # 返回全局成功率最高的 K 个家族
            sorted_fps = sorted(self.family_priors.values(),
                                 key=lambda fp: -fp.success_rate)
            return [fp.family for fp in sorted_fps[:top_k]]

        fp = self.family_priors[family]
        # 找到字段重叠最多的家族
        target_fields = {f for f, _ in fp.common_fields[:5]}
        overlaps = []
        for other_f, other_fp in self.family_priors.items():
            if other_f == family:
                continue
            other_fields = {f for f, _ in other_fp.common_fields[:5]}
            overlap = len(target_fields & other_fields)
            overlaps.append((other_f, overlap, other_fp.success_rate))
        overlaps.sort(key=lambda x: (-x[1], -x[2]))
        return [o[0] for o in overlaps[:top_k]]

    def get_family_prior(self, family: str) -> FamilyPrior | None:
        """获取指定家族的先验。"""
        return self.family_priors.get(family)

    def get_field_suggestions(self, field: str, top_k: int = 3) -> list[tuple[str, float]]:
        """获取与指定字段经常共现的字段。"""
        return self.field_cooccurrence.get(field, [])[:top_k]

    def is_dead_end(self, subtree_hash: str) -> bool:
        """检查子树哈希是否为已知死角。"""
        return subtree_hash in self.dead_end_hashes

    def dump_meta(self) -> dict:
        return {
            "generated_at": self.generated_at,
            "num_entries_analyzed": self.num_entries_analyzed,
            "zoo_size": self.zoo_size_at_generation,
            "num_families": len(self.family_priors),
            "num_templates": len(self.top_templates),
            "num_dead_ends": len(self.dead_end_hashes),
        }
