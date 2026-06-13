"""FactorTier — 因子三层分类查询引擎。

读取 factors_tier.yaml（由 run_factor_classify.py 生成），
提供 L1/L2/L3/PENDING 批量查询和元数据。

用法:
    from qsearch.strategy._tier import FactorTier

    ft = FactorTier()
    ft.summary()               # 打印三层分类总览
    ft.l1()                    # L1 列表
    ft.l2()                    # L2 列表
    ft.by_style("value")       # 按风格查层级
    ft.upgrade_candidates()    # 可升级的 L2 (高 sharpe 低风险)
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import yaml


@dataclass
class TierEntry:
    name: str
    tier: str
    reason: str = ""
    avg_sharpe: float = 0.0
    min_sharpe: float = 0.0
    n_configs: int = 0
    n_pools: int = 0
    avg_ic: float = 0.0
    style: str = ""
    group: str = ""

    @property
    def is_upgradeable(self) -> bool:
        """L2 → L1 候补：avg_sharpe >= 0.3 且只在小配置上负值"""
        if self.tier != "L2":
            return False
        return self.avg_sharpe >= 0.3 and self.min_sharpe >= -0.3


@dataclass
class TierReport:
    generated_at: str = ""
    counts: dict[str, int] = field(default_factory=dict)
    l1_factors: list[TierEntry] = field(default_factory=list)
    l2_factors: list[TierEntry] = field(default_factory=list)
    l3_factors: list[TierEntry] = field(default_factory=list)
    pending_factors: list[TierEntry] = field(default_factory=list)
    upgradeable: list[TierEntry] = field(default_factory=list)
    style_coverage: dict[str, dict] = field(default_factory=dict)


class FactorTier:
    """因子三层分类查询引擎。"""

    def __init__(self, tier_yaml: str = "output/factors_tier.yaml",
                 master_yaml: str = "strategies/factors_master.yaml"):
        self.repo_root = os.getcwd()
        self.tier_yaml = os.path.join(self.repo_root, tier_yaml)
        self.master_yaml = os.path.join(self.repo_root, master_yaml)
        self.factors: dict[str, TierEntry] = {}
        self.by_tier: dict[str, list[TierEntry]] = defaultdict(list)
        self._loaded = False

    def load(self) -> FactorTier:
        """加载分类数据。"""
        if not os.path.exists(self.tier_yaml):
            print(f"  [Tier] 分类 YAML 不存在: {self.tier_yaml}")
            print(f"  [Tier] 请先运行: python strategies/run_factor_classify.py --yaml")
            return self

        with open(self.tier_yaml) as f:
            data = yaml.safe_load(f)

        # Build style map from master yaml
        style_map = {}
        if os.path.exists(self.master_yaml):
            with open(self.master_yaml) as f:
                master = yaml.safe_load(f)
            for g in master.get("groups", []):
                for ff in g.get("factors", []):
                    style_map[ff["name"]] = {
                        "style": g.get("style", ""),
                        "group": g.get("name", ""),
                    }

        for group in data.get("groups", []):
            tier = group.get("tier", "PENDING")
            for f in group.get("factors", []):
                meta = style_map.get(f["name"], {})
                entry = TierEntry(
                    name=f["name"],
                    tier=tier,
                    reason=f.get("reason", ""),
                    avg_sharpe=f.get("avg_sharpe", 0.0),
                    min_sharpe=f.get("min_sharpe", 0.0),
                    n_configs=f.get("n_configs", 0),
                    n_pools=f.get("n_pools", 0),
                    avg_ic=f.get("avg_ic", 0.0),
                    style=meta.get("style", ""),
                    group=meta.get("group", ""),
                )
                self.factors[entry.name] = entry
                self.by_tier[tier].append(entry)

        self._loaded = True
        return self

    def summary(self) -> None:
        """打印三层分类总览。"""
        if not self._loaded:
            self.load()

        sep = "=" * 72
        print(f"\n{sep}")
        print(f"  🏷️  FactorTier — 因子三层分类总览")
        print(f"{sep}")
        total = sum(len(v) for v in self.by_tier.values())
        print(f"  总因子: {total}")

        for tier in ["L1", "L2", "L3", "PENDING"]:
            factors = self.by_tier.get(tier, [])
            pct = len(factors) / max(total, 1) * 100
            bar = "█" * max(1, len(factors) // 10)
            labels = {"L1": "✅ 线上", "L2": "👀 观察", "L3": "🗑️ 淘汰", "PENDING": "📦 待评估"}
            print(f"  {labels.get(tier, tier):<10}: {len(factors):>4} ({pct:5.1f}%) {bar}")

        # Upgrade candidates
        up = self.upgrade_candidates()
        if up:
            print(f"\n  ⬆️  L2→L1 升级候补 ({len(up)}):")
            for e in up[:10]:
                print(f"    {e.name:<30s} avg={e.avg_sharpe:+.3f} min={e.min_sharpe:+.3f}")

        # Style coverage
        print(f"\n  📊 风格覆盖率:")
        for style in ["value", "momentum", "quality", "lowvol", "size", "growth", "tech", "crossasset"]:
            names = self.by_style(style)
            evaluated = [n for n in names if n.tier != "PENDING"]
            pending = [n for n in names if n.tier == "PENDING"]
            total_s = len(names)
            pct = len(evaluated) / max(total_s, 1) * 100
            bar_len = max(1, int(pct // 5))
            bar = "█" * bar_len
            print(f"    {style:<15}: {len(evaluated):>3}/{total_s} ({pct:5.1f}%) {bar}")

        print(sep)

    def l1(self) -> list[TierEntry]:
        return sorted(self.by_tier.get("L1", []),
                      key=lambda e: -e.avg_sharpe)

    def l2(self) -> list[TierEntry]:
        return sorted(self.by_tier.get("L2", []),
                      key=lambda e: -e.avg_sharpe)

    def l3(self) -> list[TierEntry]:
        return sorted(self.by_tier.get("L3", []),
                      key=lambda e: e.avg_sharpe)

    def pending(self) -> list[TierEntry]:
        return sorted(self.by_tier.get("PENDING", []),
                      key=lambda e: e.name)

    def by_style(self, style: str) -> list[TierEntry]:
        """按风格查询所有同风格因子的层级。"""
        return [e for e in self.factors.values() if e.style == style]

    def upgrade_candidates(self) -> list[TierEntry]:
        """L2 → L1 升级候选。"""
        return sorted(
            [e for e in self.by_tier.get("L2", []) if e.is_upgradeable],
            key=lambda e: -e.avg_sharpe,
        )

    def need_full_eval(self) -> list[str]:
        """需要补 full eval 的因子。"""
        result = []
        for e in self.by_tier.get("L2", []):
            if e.reason and "MOCK" in e.reason:
                result.append(e.name)
        return result

    def report(self) -> TierReport:
        """构建统一报告。"""
        return TierReport(
            generated_at=datetime.now().isoformat(),
            counts={t: len(v) for t, v in self.by_tier.items()},
            l1_factors=self.l1(),
            l2_factors=self.l2(),
            l3_factors=self.l3(),
            pending_factors=self.pending(),
            upgradeable=self.upgrade_candidates(),
            style_coverage={},
        )


# ── DB-backed Tier Query (替代 YAML 模式) ──

class DBTierQuery:
    """从 governor.db 读取分层数据的查询引擎。

    替代 FactorTier（基于 YAML），直接从 factor_definitions + factor_tier 表查询。
    """

    def __init__(self, db_path: str = "governor.db"):
        from qsearch.governor.governor_db import GovernorDB
        self.db = GovernorDB(db_path)
        self.db.init_schema()

    def get_factors(self, tier: str | None = None, style: str | None = None,
                    limit: int = 200) -> list[dict]:
        """查询因子，支持按层级和风格过滤。"""
        where = []
        params = []
        if tier:
            where.append("ft.tier = ?")
            params.append(tier)
        if style:
            where.append("fd.style = ?")
            params.append(style)

        where_sql = " AND ".join(where) if where else "1=1"
        with self.db._get_conn() as conn:
            rows = conn.execute(
                f"""SELECT fd.id, fd.name, fd.expression, fd.style, fd.family,
                           fd.operators, fd.fields, fd.source_file, fd.source_group,
                           ft.tier, ft.reason, ft.best_sharpe, ft.best_ic,
                           ft.cross_pool_sharpe_mean, ft.cross_pool_sharpe_std,
                           ft.avg_turnover, ft.ic_half_life, ft.n_pools_evaluated,
                           ft.promoted_at, ft.demoted_at, ft.last_evaluated_at
                    FROM factor_definitions fd
                    JOIN factor_tier ft ON ft.factor_id = fd.id
                    WHERE {where_sql}
                    ORDER BY
                        CASE ft.tier
                            WHEN 'L1' THEN 1
                            WHEN 'L2' THEN 2
                            WHEN 'L3' THEN 3
                            WHEN 'L4' THEN 4
                            ELSE 5
                        END,
                        ft.best_sharpe DESC
                    LIMIT ?""",
                (*params, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def summary(self) -> dict:
        """分层统计摘要。"""
        with self.db._get_conn() as conn:
            rows = conn.execute(
                "SELECT tier, COUNT(*) as cnt FROM factor_tier GROUP BY tier"
            ).fetchall()
        tiers = {r["tier"]: r["cnt"] for r in rows}
        tiers["total"] = sum(tiers.values())
        return tiers

    def by_style(self, style: str) -> list[dict]:
        """按风格查询。"""
        return self.get_factors(style=style)

    def upgrade_candidates(self, min_sharpe: float = 0.3) -> list[dict]:
        """L2→L1 升级候选。"""
        with self.db._get_conn() as conn:
            rows = conn.execute(
                """SELECT fd.*, ft.*
                   FROM factor_definitions fd
                   JOIN factor_tier ft ON ft.factor_id = fd.id
                   WHERE ft.tier = 'L2'
                     AND ft.best_sharpe >= ?
                   ORDER BY ft.best_sharpe DESC""",
                (min_sharpe,),
            ).fetchall()
        return [dict(r) for r in rows]

    def close(self):
        self.db.close()
