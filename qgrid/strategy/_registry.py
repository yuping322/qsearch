"""FactorRegistry — 增量运行的 JSON 注册表（带版本号 + 衰减日志）。

跟踪每个因子在各 (pool, horizon) 配置下的历次评估结果，记录状态变更和衰减历史。
v2: 增加 version, status, decay_log 追踪字段。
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
    version: int = 2
    prev_status: str = ""
    status: str = "pending"
    decay_log: list[dict] | None = None


class FactorRegistry:
    """轻量级 JSON 注册表，记录每个因子在所有 (pool, horizon) 下的评估结果。

    v2 新增:
      - version 字段追踪注册表 schema 版本
      - decay_log 记录每次 status 变更的时间戳和原因
      - prev_status/status 追踪因子状态变化历史
    """

    SCHEMA_VERSION = 2

    def __init__(self, path: str = "output/factor_registry.json",
                 decay_log_path: str = "output/decay_history.json"):
        self.path = path
        self.decay_log_path = decay_log_path
        self._entries: dict[str, list[RegistryEntry]] = {}
        self._decay_log: list[dict] = []
        self._load()
        self._load_decay_log()

    def _load_decay_log(self):
        if os.path.exists(self.decay_log_path):
            try:
                with open(self.decay_log_path) as f:
                    self._decay_log = json.load(f)
            except (json.JSONDecodeError, TypeError):
                self._decay_log = []

    def _save_decay_log(self):
        os.makedirs(os.path.dirname(self.decay_log_path) or ".", exist_ok=True)
        with open(self.decay_log_path, "w") as f:
            json.dump(self._decay_log, f, indent=2, ensure_ascii=False, default=str)

    @staticmethod
    def _key(name: str, pool: str, horizon: int) -> str:
        return f"{name}@{pool}h{horizon}"

    def has(self, name: str, pool: str, horizon: int) -> bool:
        return self._key(name, pool, horizon) in self._entries

    def _detect_status(self, entry) -> str:
        """自动推断因子当前状态。"""
        metric_path = getattr(entry, 'metric_path', 'mock')
        sharpe = getattr(entry, 'sharpe', 0.0)
        if metric_path != "full":
            return "pending"
        if sharpe <= -0.3:
            return "harmful"
        if sharpe < 0:
            return "decaying"
        if sharpe < 0.3:
            return "weak"
        if sharpe >= 0.3:
            return "active"
        return "unknown"

    def pending(self, factors: list, pool: str, horizon: int) -> list:
        """返回注册表中尚未评估的因子列表。"""
        return [f for f in factors if not self.has(f.name, pool, horizon)]

    def log_status_change(self, name: str, config_key: str,
                          old_status: str, new_status: str, reason: str):
        """记录因子状态变更事件。"""
        event = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "factor": name,
            "config": config_key,
            "old_status": old_status,
            "new_status": new_status,
            "reason": reason,
            "version": self.SCHEMA_VERSION,
        }
        self._decay_log.append(event)
        self._save_decay_log()
        return event

    def update(self, result, pool: str, horizon: int, group: str = ""):
        """将一条因子结果写入注册表。"""
        k = self._key(result.name, pool, horizon)
        prev_entries = self._entries.get(k, [])
        prev_status = prev_entries[-1].status if prev_entries else "pending"

        # Create a mock entry-like object for status detection
        class EvalProxy:
            def __init__(self, r):
                self.metric_path = getattr(r, 'metric_path', 'mock')
                self.sharpe = getattr(r, 'sharpe', 0.0)
                self.rank_ic = getattr(r, 'rank_ic', 0.0)
                self.grade = getattr(r, 'grade', '')

        inferred_status = self._detect_status(EvalProxy(result))

        decay_log_entry = None
        if prev_status != inferred_status and prev_status != "pending":
            decay_log_entry = [{
                "from": prev_status, "to": inferred_status,
                "sharpe": getattr(result, 'sharpe', 0.0),
                "date": datetime.now().strftime("%Y-%m-%d"),
            }]

        entry = RegistryEntry(
            name=result.name,
            expr=getattr(result, 'expression', ''),
            pool=pool,
            horizon=horizon,
            group=group,
            last_run=datetime.now().strftime("%Y-%m-%d %H:%M"),
            grade=getattr(result, 'grade', ''),
            rank_ic=getattr(result, 'rank_ic', 0.0),
            sharpe=getattr(result, 'sharpe', 0.0),
            turnover=getattr(result, 'turnover', 0.0),
            metric_path=getattr(result, 'metric_path', 'mock'),
            ic_half_life=getattr(result, 'ic_half_life', 0.0),
            ic_stability=getattr(result, 'ic_stability', 0.0),
            version=self.SCHEMA_VERSION,
            prev_status=prev_status,
            status=inferred_status,
            decay_log=decay_log_entry,
        )
        if k not in self._entries:
            self._entries[k] = []
        self._entries[k].append(entry)

        if prev_status != inferred_status and prev_status != "pending":
            self.log_status_change(
                result.name, k, prev_status, inferred_status,
                f"Sharpe={getattr(result, 'sharpe', 0.0):+.3f}, "
                f"IC={getattr(result, 'rank_ic', 0.0):+.5f}"
            )

        self._save()

    def summary(self) -> dict[str, Any]:
        """注册表概览。"""
        grade_counts: dict[str, int] = {}
        pool_counts: dict[str, int] = {}
        group_counts: dict[str, int] = {}
        status_counts: dict[str, int] = {}
        for k, entries in self._entries.items():
            if entries:
                e = entries[-1]
                g = e.grade.split()[0] if e.grade else "?"
                grade_counts[g] = grade_counts.get(g, 0) + 1
                pool_counts[e.pool] = pool_counts.get(e.pool, 0) + 1
                if e.group:
                    group_counts[e.group] = group_counts.get(e.group, 0) + 1
                if e.status:
                    status_counts[e.status] = status_counts.get(e.status, 0) + 1
        return {
            "schema_version": self.SCHEMA_VERSION,
            "total_entries": len(self._entries),
            "grade_counts": dict(sorted(grade_counts.items())),
            "pool_counts": dict(sorted(pool_counts.items())),
            "group_counts": dict(sorted(group_counts.items())),
            "status_counts": dict(sorted(status_counts.items())),
            "decay_events": len(self._decay_log),
        }

    def history(self, name: str) -> list[RegistryEntry]:
        """查询某个因子在所有 (pool, horizon) 下的历史评估。"""
        results = []
        for k, entries in self._entries.items():
            if k.startswith(f"{name}@"):
                results.extend(entries)
        return sorted(results, key=lambda e: e.last_run, reverse=True)

    def get_decay_log(self, since: str | None = None) -> list[dict]:
        """获取衰减日志，可选时间过滤。"""
        if since is None:
            return self._decay_log
        return [e for e in self._decay_log if e.get("timestamp", "") >= since]

    def coverage(self) -> list[dict]:
        """返回所有因子的最新评估概览。"""
        latest = {}
        for k, entries in self._entries.items():
            if entries:
                latest[k] = entries[-1]
        return [
            {"name": k.split("@")[0], "config": k.split("@")[1],
             "grade": e.grade, "rank_ic": e.rank_ic, "sharpe": e.sharpe,
             "status": e.status, "last_run": e.last_run}
            for k, e in sorted(latest.items())
        ]

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    data: dict = json.load(f)
                for k, entries in data.items():
                    if k.startswith("_"):
                        continue
                    self._entries[k] = [RegistryEntry(**e) for e in entries]
            except (json.JSONDecodeError, TypeError) as e:
                print(f"  [Registry] 加载失败: {e} (新文件)")

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        data = {k: [asdict(e) for e in entries] for k, entries in self._entries.items()}
        data["_meta"] = {
            "version": self.SCHEMA_VERSION,
            "updated": datetime.now().isoformat(),
        }
        with open(self.path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
