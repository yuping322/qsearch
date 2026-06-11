"""FactorMonitor — 因子衰减持续监控（v2 + 衰减持久化）。

核心职责：
  1. 跟踪因子跨期 IC 衰减（IC half-life 趋势）
  2. 检测 IC 翻转（sign flip）和 Sharpe 衰退
  3. 标记需要重新评估的因子
  4. 产出定期健康报告
  5. 持久化衰减日志到 JSON 文件

v2 增强:
  - save_decay_timeline() 保存详细衰减时间线
  - trend_analysis() 分析 sharpe/IC 趋势
  - config 驱动的阈值设置
  - 与 FactorRegistry v2 的 decay_log 集成

用法:
    monitor = FactorMonitor()
    health = monitor.check_all()
    monitor.report(health)
"""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ── Default thresholds ──
DEFAULT_THRESHOLDS = {
    "sharpe_drop": 0.3,        # Sharpe 下降超过此值需关注
    "ic_flip_threshold": -0.3, # IC 低于此值视为翻转
    "ic_half_life_min": 5,     # IC half-life 低于此值视为衰减
    "sharpe_online_min": 0.3,  # 上线最小 sharpe
    "sharpe_harmful_max": -0.3,# 淘汰最大 sharpe
    "days_since_eval_warn": 90,# 距离上次评估超过此天数报警
    "days_since_eval_stale": 180, # 距离上次评估超过此天数视为过时
}


@dataclass
class FactorHealth:
    """单个因子的健康状态。"""
    name: str
    expr: str
    status: str = "unknown"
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
    confidence: float = 0.0
    prev_status: str = ""
    trend: str = "stable"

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
            prev_status=getattr(entry, 'prev_status', ''),
        )

    def check(self, thresholds: dict | None = None) -> FactorHealth:
        """执行健康检查。"""
        # Mock-only 条目跳过所有健康检查
        if self.metric_path != "full":
            self.status = "pending"
            self.warnings = ["仅有 mock 评估，需要 full 评估"]
            self.confidence = 0.0
            self.trend = "pending"
            return self

        t = thresholds or DEFAULT_THRESHOLDS
        warnings = []
        trend_signals = []

        # 2. 检查 IC 翻转
        if self.rank_ic < 0 and self.sharpe < t["sharpe_harmful_max"]:
            self.status = "flipped"
            warnings.append(f"IC 方向为负 (ic={self.rank_ic:+.5f})，可能需要取反")
            self.confidence = 0.3
            self.trend = "flipped"
        elif self.rank_ic < 0 and self.sharpe > 0:
            self.status = "decaying"
            warnings.append(f"Sharpe 为正但 IC 为负 (ic={self.rank_ic:+.5f}, sharpe={self.sharpe:+.3f})，衰减迹象")
            self.confidence = 0.4
            self.trend = "decaying"

        # 3. 检查 IC half-life
        if self.ic_half_life > 0:
            if self.ic_half_life < t["ic_half_life_min"]:
                if self.status == "unknown":
                    self.status = "decaying"
                warnings.append(f"IC half-life 过短 ({self.ic_half_life:.1f}天)，信号快速衰减")
                self.confidence = min(self.confidence or 0.5, 0.4)
                self.trend = "decaying"
            elif self.ic_half_life > 60:
                warnings.append(f"IC half-life 偏长 ({self.ic_half_life:.1f}天)，可能需要更长周期验证")

        # 4. 检查 Sharpe
        if self.sharpe < t["sharpe_online_min"]:
            if self.sharpe <= t["sharpe_harmful_max"]:
                self.status = "harmful"
                warnings.append(f"Sharpe 过低 ({self.sharpe:+.3f})，建议淘汰")
                self.confidence = 0.1
                self.trend = "harmful"
            elif self.sharpe < 0:
                if self.status == "unknown":
                    self.status = "decaying"
                warnings.append(f"Sharpe 为负 ({self.sharpe:+.3f})")
                self.trend = "decaying"
                self.confidence = min(self.confidence or 0.5, 0.3)
            else:
                warnings.append(f"Sharpe 偏低 ({self.sharpe:+.3f})")
                self.confidence = min(self.confidence or 0.5, 0.3)
        elif self.sharpe >= 1.0:
            if self.status == "unknown":
                self.status = "active"
            self.confidence = max(self.confidence, 0.7)
            self.trend = "strong"
        elif self.sharpe >= t["sharpe_online_min"]:
            if self.status == "unknown":
                self.status = "active"
            self.confidence = max(self.confidence, 0.5)
            self.trend = "stable"

        # 5. IC stability
        if self.ic_stability < 0.1 and self.ic_stability > 0:
            if self.status == "unknown":
                self.status = "decaying"
            warnings.append(f"IC 稳定性偏低 ({self.ic_stability:.4f})")
            self.confidence = min(self.confidence, 0.3)
            self.trend = "unstable"

        # 6. 太久没评估
        if self.last_eval:
            try:
                eval_dt = datetime.strptime(self.last_eval, "%Y-%m-%d %H:%M")
                days_since = (datetime.now() - eval_dt).days
                if days_since > t["days_since_eval_stale"]:
                    warnings.append(f"已 {days_since} 天未重新评估，标记为 stale")
                    self.status = "stale"
                    self.confidence = max(0.05, self.confidence - 0.3)
                elif days_since > t["days_since_eval_warn"]:
                    warnings.append(f"已 {days_since} 天未评估，建议刷新")
                    self.confidence = max(0.1, self.confidence - 0.2)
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
    harmful: int = 0
    unknown: int = 0
    need_attention: list[FactorHealth] = field(default_factory=list)
    thresholds: dict = field(default_factory=lambda: DEFAULT_THRESHOLDS.copy())


class FactorMonitor:
    """因子衰减监控器（v2 + 持久化）。"""

    def __init__(self, registry_path: str = "output/factor_registry.json",
                 decay_output: str = "output/decay_timeline.json",
                 thresholds: dict | None = None):
        self.registry_path = Path(registry_path) if not os.path.isabs(registry_path) else Path(registry_path)
        self.decay_output = Path(decay_output) if not os.path.isabs(decay_output) else Path(decay_output)
        self.thresholds = thresholds or DEFAULT_THRESHOLDS.copy()
        self._health_cache: dict[str, list[FactorHealth]] = {}
        self._timeline: list[dict] = []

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

        from qgrid.strategy._registry import RegistryEntry
        health_list: list[FactorHealth] = []
        name_latest: dict[str, FactorHealth] = {}
        decay_events: list[dict] = []

        for k, entries in data.items():
            if k.startswith("_"):
                continue
            if not entries:
                continue
            try:
                latest = RegistryEntry(**entries[-1])
                health = FactorHealth.from_registry_entry(latest)
                health.check(self.thresholds)
                health_list.append(health)

                # Track decay events from registry decay_log
                if latest.decay_log:
                    for dl in latest.decay_log:
                        decay_events.append({
                            "factor": health.name,
                            "config": k,
                            **dl,
                        })

                # 按 name 保留最新评估
                if health.name not in name_latest:
                    name_latest[health.name] = health
                else:
                    existing = name_latest[health.name]
                    if existing.last_eval and health.last_eval:
                        if existing.last_eval < health.last_eval:
                            name_latest[health.name] = health
            except Exception as e:
                logger.debug(f"Skipping {k}: {e}")
                continue

        self._health_cache = defaultdict(list)
        for h in health_list:
            self._health_cache[h.name].append(h)

        self._timeline = decay_events
        self._save_decay_timeline(decay_events)

        # 按 name 汇总
        healthy = sum(1 for h in name_latest.values() if h.status == "active")
        decaying = sum(1 for h in name_latest.values() if h.status == "decaying")
        flipped = sum(1 for h in name_latest.values() if h.status == "flipped")
        stale = sum(1 for h in name_latest.values() if h.status == "stale" or h.metric_path != "full")
        harmful = sum(1 for h in name_latest.values() if h.status == "harmful")
        unknown = sum(1 for h in name_latest.values() if h.status == "unknown")

        need_attention = [h for h in name_latest.values()
                          if h.status in ("decaying", "flipped", "stale", "harmful")]
        need_attention.sort(key=lambda h: -abs(h.sharpe) if h.sharpe < 0 else -h.sharpe)

        return MonitorReport(
            generated_at=datetime.now().isoformat(),
            total_entries=len(health_list),
            healthy=healthy, decaying=decaying, flipped=flipped,
            stale=stale, harmful=harmful, unknown=unknown,
            need_attention=need_attention[:50],
            thresholds=self.thresholds,
        )

    def _save_decay_timeline(self, events: list[dict]):
        """保存衰减时间线到 JSON。"""
        if not events:
            return
        try:
            os.makedirs(os.path.dirname(str(self.decay_output)) or ".", exist_ok=True)
            # Load existing timeline
            existing = []
            if self.decay_output.exists():
                try:
                    with open(self.decay_output) as f:
                        existing = json.load(f)
                except (json.JSONDecodeError, TypeError):
                    existing = []
            # Merge (dedup by factor+config+date)
            seen = {(e.get("factor", ""), e.get("config", ""), e.get("date", ""))
                    for e in existing}
            new_events = [e for e in events
                          if (e.get("factor", ""), e.get("config", ""), e.get("date", ""))
                          not in seen]
            existing.extend(new_events)
            with open(self.decay_output, "w") as f:
                json.dump(existing, f, indent=2, ensure_ascii=False, default=str)
            logger.info(f"Decay timeline saved: {self.decay_output} ({len(new_events)} new)")
        except Exception as e:
            logger.warning(f"Cannot save decay timeline: {e}")

    def check_factor(self, name: str) -> list[FactorHealth]:
        """检查某因子的所有历史健康状态。"""
        return self._health_cache.get(name, [])

    def trend_analysis(self) -> dict[str, Any]:
        """分析因子 sharpe/IC 趋势变化。"""
        trends: dict[str, dict] = {}
        for name, healths in self._health_cache.items():
            if len(healths) < 2:
                trends[name] = {"status": "insufficient_data"}
                continue
            sorted_h = sorted(healths, key=lambda h: h.last_eval or "")
            sharpe_trend = [h.sharpe for h in sorted_h]
            ic_trend = [h.rank_ic for h in sorted_h]
            sharpe_delta = sharpe_trend[-1] - sharpe_trend[0] if len(sharpe_trend) >= 2 else 0
            ic_delta = ic_trend[-1] - ic_trend[0] if len(ic_trend) >= 2 else 0

            trends[name] = {
                "samples": len(sorted_h),
                "sharpe_start": round(sharpe_trend[0], 4),
                "sharpe_end": round(sharpe_trend[-1], 4),
                "sharpe_delta": round(sharpe_delta, 4),
                "ic_start": round(ic_trend[0], 6),
                "ic_end": round(ic_trend[-1], 6),
                "ic_delta": round(ic_delta, 6),
                "sharpe_declining": sharpe_delta < -self.thresholds["sharpe_drop"],
                "needs_attention": (sharpe_delta < -self.thresholds["sharpe_drop"]
                                    or ic_delta < -0.1),
            }
        return trends

    @staticmethod
    def report(report: MonitorReport) -> None:
        """打印健康报告。"""
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"  Factor Monitor · 因子健康报告 (v2)")
        print(f"  Generated: {report.generated_at}")
        print(f"{sep}")
        print(f"  总评估记录: {report.total_entries}")
        print(f"\n  ▸ 健康分布:")
        total_checked = (report.healthy + report.decaying + report.flipped
                         + report.stale + report.harmful + report.unknown)
        if total_checked == 0:
            print("    (暂无数据)")
            print(sep)
            return

        def _pct(v):
            return v / total_checked * 100 if total_checked > 0 else 0

        print(f"    ✅ 健康 (active):   {report.healthy:>4} ({_pct(report.healthy):5.1f}%)")
        print(f"    ⚠️  衰减 (decaying): {report.decaying:>4} ({_pct(report.decaying):5.1f}%)")
        print(f"    🔄 翻转 (flipped):  {report.flipped:>4} ({_pct(report.flipped):5.1f}%)")
        print(f"    ⛔ 有害 (harmful):  {report.harmful:>4} ({_pct(report.harmful):5.1f}%)")
        print(f"    📦 过时 (stale):    {report.stale:>4} ({_pct(report.stale):5.1f}%)")
        print(f"    ❓ 未知 (unknown):  {report.unknown:>4}")

        if report.need_attention:
            print(f"\n  ▸ 需关注因子 Top {len(report.need_attention)}:")
            header = f"    {'Name':<30} {'Status':<10} {'Sharpe':>8} {'IC':>10} {'Trend':>8}"
            print(header)
            print(f"    {'-'*30} {'-'*10} {'-'*8} {'-'*10} {'-'*8}")
            for h in report.need_attention[:20]:
                trend_char = {"stable": "→", "decaying": "↓", "flipped": "↕",
                              "harmful": "✗", "stale": "!", "strong": "↑",
                              "unstable": "~"}.get(h.trend, "?")
                print(f"    {h.name:<30} {h.status:<10} {h.sharpe:>+8.3f} {h.rank_ic:>+10.5f} {trend_char:>8}")
                for w in h.warnings[:2]:
                    print(f"      └ {w}")
        print(sep)

    def save_report(self, output_path: str = "output/monitor_report.json") -> str:
        """保存健康报告到 JSON。"""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        if not self._health_cache:
            return output_path
        need_attention_dicts = []
        for name, entries in self._health_cache.items():
            if not entries:
                continue
            latest = entries[-1]
            if latest.status in ("decaying", "flipped", "stale", "harmful"):
                need_attention_dicts.append({
                    "name": latest.name, "status": latest.status,
                    "sharpe": round(latest.sharpe, 4),
                    "rank_ic": round(latest.rank_ic, 6),
                    "turnover": round(latest.turnover, 4),
                    "trend": latest.trend,
                    "last_eval": latest.last_eval,
                    "warnings": latest.warnings,
                })
        payload = {
            "generated_at": datetime.now().isoformat(),
            "total_unique_factors": len(self._health_cache),
            "need_attention_count": len(need_attention_dicts),
            "thresholds": self.thresholds,
            "need_attention": need_attention_dicts,
        }
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        return output_path
