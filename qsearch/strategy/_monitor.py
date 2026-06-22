"""FactorMonitor — 因子衰减持续监控。（已废弃 — 使用 qsearch.monitor）

WARNING: 此模块已废弃, 与 qsearch/monitor/ 重复。
新代码应该使用 qsearch.monitor 中的对应模块。
此 shim 将在未来版本中删除。（AGENTS.md 2026-06-14 审计确认）

用法 (已废弃):
    from qsearch.strategy._monitor import FactorMonitor  # 不要使用
    from qsearch.monitor import FactorMonitor            # 使用这个
"""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class FactorHealth:
    """单个因子的健康状态。"""
    name: str
    expr: str
    status: str = "unknown"       # active / decaying / flipped / stale / unknown
    grade: str = ""
    sharpe: float = 0.0
    rank_ic: float = 0.0
    ic_half_life: float = 0.0
    ic_stability: float = 0.0
    turnover: float = 1.0
    metric_path: str = "mock"
    last_eval: str = ""
    pool: str = ""
    horizon: int = 5
    ic_ir: float = 0.0
    annual_return: float = 0.0
    max_drawdown: float = 0.0
    warnings: list[str] = field(default_factory=list)
    confidence: float = 0.0  # 0-1

    @classmethod
    def from_registry_entry(cls, entry) -> FactorHealth:
        return cls(
            name=entry.name, expr=entry.expr,
            grade=entry.grade, sharpe=entry.sharpe,
            rank_ic=entry.rank_ic, turnover=entry.turnover,
            metric_path=entry.metric_path,
            ic_half_life=entry.ic_half_life, ic_stability=entry.ic_stability,
            last_eval=entry.last_run,
            pool=entry.pool, horizon=entry.horizon,
        )

    def check(self) -> FactorHealth:
        """执行健康检查。"""
        warnings = []
        # 1. 检查 metric_path
        if self.metric_path != "full":
            self.status = "stale"
            warnings.append("仅有 mock 评估，需要 full 评估")
            self.confidence = 0.1
            self.warnings = warnings
            return self

        # 2. 检查 IC 翻转
        if self.rank_ic < 0 and self.sharpe < -0.3:
            self.status = "flipped"
            warnings.append(f"IC 方向为负 (ic={self.rank_ic:+.5f})，可能需要取反")
            self.confidence = 0.3
        elif self.rank_ic < 0 and self.sharpe > 0:
            self.status = "decaying"
            warnings.append(f"Sharpe 为正但 IC 为负 (ic={self.rank_ic:+.5f}, sharpe={self.sharpe:+.3f})，衰减迹象")
            self.confidence = 0.4

        # 3. 检查 IC half-life
        if self.ic_half_life > 0:
            if self.ic_half_life < 5:
                self.status = "decaying"
                warnings.append(f"IC half-life 过短 ({self.ic_half_life:.1f}天)，信号快速衰减")
                self.confidence = min(self.confidence or 0.5, 0.4)
            elif self.ic_half_life > 60:
                warnings.append(f"IC half-life 偏长 ({self.ic_half_life:.1f}天)，可能需要更长周期验证")

        # 4. 检查 Sharpe 足够
        if self.sharpe < 0.3:
            self.status = "decaying" if self.status == "unknown" else self.status
            warnings.append(f"Sharpe 偏低 ({self.sharpe:+.3f})")
            self.confidence = min(self.confidence or 0.5, 0.3)
        elif self.sharpe >= 1.0:
            self.status = "active"
            self.confidence = max(self.confidence, 0.7)
        elif self.sharpe >= 0.3:
            self.status = "active" if self.status == "unknown" else self.status
            self.confidence = max(self.confidence, 0.5)

        # 5. IC stability
        if self.ic_stability < 0.1 and self.ic_stability > 0:
            self.status = "decaying"
            warnings.append(f"IC 稳定性偏低 ({self.ic_stability:.4f})")
            self.confidence = min(self.confidence, 0.3)

        # 6. 太久没评估
        if self.last_eval:
            try:
                eval_dt = datetime.strptime(self.last_eval, "%Y-%m-%d %H:%M")
                days_since = (datetime.now() - eval_dt).days
                if days_since > 90:
                    warnings.append(f"已 {days_since} 天未重新评估，建议刷新")
                    self.confidence = max(0.1, self.confidence - 0.2)
                elif days_since > 30:
                    warnings.append(f"已 {days_since} 天未评估")
            except ValueError:
                pass

        if self.status == "unknown":
            self.status = "active" if self.confidence >= 0.5 else "stale"

        self.warnings = warnings
        return self


@dataclass
class MonitorReport:
    """监控总报告。"""
    generated_at: str = ""
    total_entries: int = 0
    healthy: int = 0
    decaying: int = 0
    flipped: int = 0
    stale: int = 0
    unknown: int = 0
    need_attention: list[FactorHealth] = field(default_factory=list)


class FactorMonitor:
    """因子衰减监控器。"""

    def __init__(self, registry_path: str = "output/factor_registry.json"):
        self.registry_path = Path(registry_path) if not os.path.isabs(registry_path) else Path(registry_path)
        self._health_cache: dict[str, list[FactorHealth]] = {}

    def check_all(self) -> MonitorReport:
        """检查注册表中所有因子最新评估的健康状态。"""
        if not self.registry_path.exists():
            logger.warning(f"Registry not found: {self.registry_path}")
            return MonitorReport()

        try:
            with open(self.registry_path) as f:
                data: dict = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            logger.warning(f"Cannot load registry: {e}")
            return MonitorReport()

        from qsearch.strategy._registry import RegistryEntry
        health_list: list[FactorHealth] = []
        name_latest: dict[str, FactorHealth] = {}

        for k, entries in data.items():
            if not entries:
                continue
            try:
                latest = RegistryEntry(**entries[-1])
                health = FactorHealth.from_registry_entry(latest)
                health.check()
                health_list.append(health)
                # 按 name 保留最新评估
                if health.name not in name_latest:
                    name_latest[health.name] = health
                else:
                    existing = name_latest[health.name]
                    if existing.last_eval < health.last_eval:
                        name_latest[health.name] = health
            except Exception:
                continue

        self._health_cache = defaultdict(list)
        for h in health_list:
            self._health_cache[h.name].append(h)

        # 按 name 汇总
        healthy = sum(1 for h in name_latest.values() if h.status == "active")
        decaying = sum(1 for h in name_latest.values() if h.status == "decaying")
        flipped = sum(1 for h in name_latest.values() if h.status == "flipped")
        stale = sum(1 for h in name_latest.values() if h.status == "stale")
        unknown = sum(1 for h in name_latest.values() if h.status == "unknown")

        need_attention = [h for h in name_latest.values()
                          if h.status in ("decaying", "flipped", "stale")]
        need_attention.sort(key=lambda h: -h.sharpe)

        return MonitorReport(
            generated_at=datetime.now().isoformat(),
            total_entries=len(health_list),
            healthy=healthy, decaying=decaying, flipped=flipped,
            stale=stale, unknown=unknown,
            need_attention=need_attention[:50],
        )

    def check_factor(self, name: str) -> list[FactorHealth]:
        """检查某因子的所有历史健康状态。"""
        return self._health_cache.get(name, [])

    @staticmethod
    def report(report: MonitorReport) -> None:
        """打印健康报告。"""
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"  Factor Monitor · 因子健康报告")
        print(f"  Generated: {report.generated_at}")
        print(f"{sep}")
        print(f"  总评估记录: {report.total_entries}")
        print(f"\n  ▸ 健康分布:")
        total_checked = report.healthy + report.decaying + report.flipped + report.stale + report.unknown
        if total_checked == 0:
            print("    (暂无数据)")
            print(sep)
            return

        print(f"    ✅ 健康 (active):   {report.healthy:>4} ({report.healthy/total_checked*100:.1f}%)")
        print(f"    ⚠️  衰减 (decaying): {report.decaying:>4} ({report.decaying/total_checked*100:.1f}%)")
        print(f"    🔄 翻转 (flipped):  {report.flipped:>4} ({report.flipped/total_checked*100:.1f}%)")
        print(f"    📦 过时 (stale):    {report.stale:>4} ({report.stale/total_checked*100:.1f}%)")
        print(f"    ❓ 未知 (unknown):  {report.unknown:>4}")

        if report.need_attention:
            print(f"\n  ▸ 需关注因子 Top {len(report.need_attention)}:")
            print(f"    {'Name':<30} {'Status':<10} {'Sharpe':>8} {'IC':>10} {'Turnover':>9} {'Last Eval'}")
            print(f"    {'-'*30} {'-'*10} {'-'*8} {'-'*10} {'-'*9} {'-'*16}")
            for h in report.need_attention:
                print(f"    {h.name:<30} {h.status:<10} {h.sharpe:>+8.3f} {h.rank_ic:>+10.5f} {h.turnover:>9.3f} {h.last_eval[:16]}")
                for w in h.warnings[:2]:
                    print(f"      └ {w}")
        print(sep)

    def save_report(self, output_path: str = "output/monitor_report.json") -> str:
        """保存健康报告到 JSON。"""
        from qsearch.strategy._reporting import save_json
        need_attention_dicts = []
        for h in self._health_cache:
            entries = self._health_cache[h]
            if entries:
                latest = entries[-1]
                need_attention_dicts.append({
                    "name": latest.name, "status": latest.status,
                    "sharpe": round(latest.sharpe, 4),
                    "rank_ic": round(latest.rank_ic, 6),
                    "turnover": round(latest.turnover, 4),
                    "last_eval": latest.last_eval,
                    "warnings": latest.warnings,
                })

        return save_json(need_attention_dicts, output_path, metadata={
            "generated_at": datetime.now().isoformat(),
            "total_unique_factors": len(self._health_cache),
            "need_attention_count": len(need_attention_dicts),
        })


# ── 扩展：自动降级监控（集成 TierPipeline）──

@dataclass
class DemotionAlert:
    """降级告警。"""
    factor_name: str
    from_tier: str
    to_tier: str
    reason: str
    conviction: float = 0.0
    sharpe: float = 0.0

    def to_dict(self) -> dict:
        return {
            "factor_name": self.factor_name,
            "from_tier": self.from_tier,
            "to_tier": self.to_tier,
            "reason": self.reason,
            "conviction": self.conviction,
            "sharpe": self.sharpe,
        }


class TieredMonitor(FactorMonitor):
    """扩展监控器：集成四层分层的衰减监控与自动降级。

    在 FactorMonitor 基础上增加:
      - check_tier_decay(): 检查 L1/L2 因子衰减，触发降级
      - check_deprecated(): 检查有害因子，标记 DEPRECATED
      - daily_tier_routine(): 每日分层巡检
    """

    def __init__(self, registry_path: str = "output/factor_registry.json",
                 db_path: str = "governor.db"):
        super().__init__(registry_path)
        from qsearch.strategy._tier_pipeline import TierPipeline
        self.tier_pipeline = TierPipeline(db_path)

    def check_tier_decay(self, pool: str = "hs300") -> list[DemotionAlert]:
        """检查 L1/L2 因子衰减，返回降级告警列表。"""
        alerts = []
        now = datetime.now().isoformat()

        # 检查 L1 因子
        l1_factors = self.tier_pipeline.get_factors_by_tier("L1")
        for factor in l1_factors:
            expr = factor["expression"]
            # 从 momentum_entries 获取近期 conviction 趋势
            with self.tier_pipeline.db._get_conn() as conn:
                rows = conn.execute(
                    """SELECT trade_date, conviction_score, ic_20d, ic_velocity
                       FROM momentum_entries
                       WHERE factor_expression = ? AND pool = ?
                       ORDER BY trade_date DESC LIMIT 30""",
                    (expr, pool),
                ).fetchall()

            if len(rows) < 10:
                continue

            convictions = [r["conviction_score"] or 0.0 for r in rows]
            recent_conviction = convictions[0] if convictions else 0.0
            decay_days = sum(1 for i in range(1, len(convictions))
                           if convictions[i] < convictions[i-1])

            # 触发条件：连续 20 天衰减 或 conviction < 0.3
            if decay_days >= 20 or recent_conviction < 0.3:
                alert = DemotionAlert(
                    factor_name=factor["name"],
                    from_tier="L1",
                    to_tier="L2",
                    reason=f"IC decay: {decay_days}/{len(rows)} days declining, conviction={recent_conviction:.3f}",
                    conviction=recent_conviction,
                    sharpe=factor.get("best_sharpe", 0) or 0,
                )
                alerts.append(alert)

        # 检查 L2 因子 → L3
        l2_factors = self.tier_pipeline.get_factors_by_tier("L2")
        for factor in l2_factors:
            mean_sharpe = factor.get("cross_pool_sharpe_mean", 0) or 0
            avg_to = factor.get("avg_turnover", 1) or 1

            if mean_sharpe < 0.3 or avg_to > 0.7:
                alert = DemotionAlert(
                    factor_name=factor["name"],
                    from_tier="L2",
                    to_tier="L3",
                    reason=f"Sharpe={mean_sharpe:.3f} < 0.3 or TO={avg_to:.3f} > 0.7",
                    sharpe=mean_sharpe,
                )
                alerts.append(alert)

        return alerts

    def check_deprecated(self) -> list[DemotionAlert]:
        """检查所有层级中有害因子，标记 DEPRECATED。"""
        alerts = []
        for tier in ["L3", "L4"]:
            factors = self.tier_pipeline.get_factors_by_tier(tier)
            for factor in factors:
                sharpe = factor.get("best_sharpe", 0) or 0
                if sharpe < -0.3:
                    alerts.append(DemotionAlert(
                        factor_name=factor["name"],
                        from_tier=tier,
                        to_tier="DEPRECATED",
                        reason=f"Sharpe={sharpe:.3f} < -0.3",
                        sharpe=sharpe,
                    ))
        return alerts

    def daily_tier_routine(self, pool: str = "hs300") -> dict:
        """每日分层巡检：检查衰减 + 标记废弃。"""
        decay_alerts = self.check_tier_decay(pool)
        deprecated_alerts = self.check_deprecated()

        # 执行降级
        demotion_result = self.tier_pipeline.check_decay_and_demote(pool)

        return {
            "decay_alerts": [a.to_dict() for a in decay_alerts],
            "deprecated_alerts": [a.to_dict() for a in deprecated_alerts],
            "demotion_result": demotion_result,
            "tier_summary": self.tier_pipeline.get_tier_summary(),
        }

    def close(self):
        self.tier_pipeline.close()
