"""FactorRegistry — 增量运行的 JSON 注册表。（已废弃 — 使用 qsearch.engine.zoo）

WARNING: 此模块已废弃, 与 qsearch/engine/zoo (AlphaZoo) 重复。
新代码应该使用 qsearch.engine.zoo 中的对应功能。
此 shim 将在未来版本中删除。（AGENTS.md 2026-06-14 审计确认）
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any


@dataclass
class RegistryEntry:
    name: str
    expr: str
    pool: str
    horizon: int
    group: str
    last_run: str
    grade: str
    rank_ic: float = 0.0
    sharpe: float = 0.0
    turnover: float = 0.0
    metric_path: str = "mock"
    ic_half_life: float = 0.0
    ic_stability: float = 0.0

class FactorRegistry:
    """轻量级 JSON 注册表，记录每个因子在所有 (pool, horizon) 下的评估结果。"""

    def __init__(self, path: str = "output/factor_registry.json"):
        self.path = path
        self._entries: dict[str, list[RegistryEntry]] = {}
        self._load()

    @staticmethod
    def _key(name: str, pool: str, horizon: int) -> str:
        return f"{name}@{pool}h{horizon}"

    def has(self, name: str, pool: str, horizon: int) -> bool:
        return self._key(name, pool, horizon) in self._entries

    def pending(self, factors: list, pool: str, horizon: int) -> list:
        """返回注册表中尚未评估的因子列表 (按 name, pool, horizon 匹配)。"""
        return [f for f in factors if not self.has(f.name, pool, horizon)]

    def update(self, result, pool: str, horizon: int, group: str = ""):
        """将一条因子结果写入注册表。"""
        k = self._key(result.name, pool, horizon)
        entry = RegistryEntry(
            name=result.name,
            expr=result.expression,
            pool=pool,
            horizon=horizon,
            group=group,
            last_run=datetime.now().strftime("%Y-%m-%d %H:%M"),
            grade=result.grade,
            rank_ic=result.rank_ic,
            sharpe=result.sharpe,
            turnover=result.turnover,
            metric_path=result.metric_path,
            ic_half_life=result.ic_half_life,
            ic_stability=result.ic_stability,
        )
        if k not in self._entries:
            self._entries[k] = []
        self._entries[k].append(entry)
        self._save()

    def summary(self) -> dict[str, Any]:
        """注册表概览。"""
        grade_counts: dict[str, int] = {}
        pool_counts: dict[str, int] = {}
        group_counts: dict[str, int] = {}
        for k, entries in self._entries.items():
            if entries:
                e = entries[-1]
                g = e.grade.split()[0]
                grade_counts[g] = grade_counts.get(g, 0) + 1
                pool_counts[e.pool] = pool_counts.get(e.pool, 0) + 1
                if e.group:
                    group_counts[e.group] = group_counts.get(e.group, 0) + 1
        return {
            "total_entries": len(self._entries),
            "grade_counts": dict(sorted(grade_counts.items())),
            "pool_counts": dict(sorted(pool_counts.items())),
            "group_counts": dict(sorted(group_counts.items())),
        }

    def history(self, name: str) -> list[RegistryEntry]:
        """查询某个因子在所有 (pool, horizon) 下的历史评估。"""
        results = []
        for k, entries in self._entries.items():
            if k.startswith(f"{name}@"):
                results.extend(entries)
        return sorted(results, key=lambda e: e.last_run, reverse=True)

    def coverage(self) -> list[dict]:
        """返回所有因子的最新评估概览。"""
        latest = {}
        for k, entries in self._entries.items():
            if entries:
                latest[k] = entries[-1]
        return [
            {"name": k.split("@")[0], "config": k.split("@")[1].replace("h", " h="),
             "grade": e.grade, "rank_ic": e.rank_ic, "sharpe": e.sharpe, "last_run": e.last_run}
            for k, e in sorted(latest.items())
        ]

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    data: dict = json.load(f)
                for k, entries in data.items():
                    self._entries[k] = [RegistryEntry(**e) for e in entries]
            except (json.JSONDecodeError, TypeError) as e:
                print(f"  [Registry] 加载失败: {e} (新文件)")

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        data = {k: [asdict(e) for e in entries] for k, entries in self._entries.items()}
        with open(self.path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
