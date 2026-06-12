"""FactorUniverse — 统一因子大全，聚合全生命周期数据。

将所有数据源 (YAML 目录 + 评估注册表 + 管线报告 + 监控健康 + 缺口分析)
合并为一个可查询、可输出的统一数据模型。

用法:
    from qsearch.strategy._universe import FactorUniverse

    u = FactorUniverse()
    u.build()                     # 聚合所有数据
    u.summary()                   # 打印总览
    u.stable_factors(min_sharpe=0.3)      # 查询因子
    u.export_html("factor_universe.html") # 导出 HTML 报告
"""

from __future__ import annotations

import json
import logging
import os
import statistics
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


@dataclass
class FactorEvalSummary:
    """单个因子在多个 pool×horizon 下的汇总。"""
    name: str
    expr: str
    group: str = ""
    style: str = ""
    status: str = ""
    n_configs: int = 0
    n_pools: int = 0
    avg_sharpe: float = 0.0
    min_sharpe: float = 0.0
    max_sharpe: float = 0.0
    sharpe_std: float = 0.0
    avg_ic: float = 0.0
    min_ic: float = 0.0
    stability: float = 0.0
    avg_turnover: float = 0.0
    ic_half_life: float = 0.0
    ic_stability: float = 0.0
    best_grade: str = ""
    has_negative_sharpe: bool = False
    has_full_eval: bool = False
    is_always_positive: bool = False
    last_eval: str = ""
    configs: dict[str, dict] = field(default_factory=dict)
    operators: list[str] = field(default_factory=list)
    fields: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        """可用: 全正 + avg_sharpe >= 0.3 + full eval。"""
        return self.is_always_positive and self.avg_sharpe >= 0.3 and self.has_full_eval

    @property
    def watchlist(self) -> bool:
        """关注: avg_sharpe >= 0.3 但 not always_positive。"""
        return self.avg_sharpe >= 0.3 and not self.is_always_positive


@dataclass
class UniverseReport:
    """因子大全聚合报告。"""
    generated_at: str = ""
    total_factors: int = 0
    total_registry_entries: int = 0
    status_counts: dict[str, int] = field(default_factory=dict)
    style_counts: dict[str, int] = field(default_factory=dict)
    stable_all_positive: list[FactorEvalSummary] = field(default_factory=list)
    usable_factors: list[FactorEvalSummary] = field(default_factory=list)
    watchlist_factors: list[FactorEvalSummary] = field(default_factory=list)
    decaying_factors: list[FactorEvalSummary] = field(default_factory=list)
    harmful_factors: list[FactorEvalSummary] = field(default_factory=list)
    pending_factors_count: int = 0
    configs_covered: list[str] = field(default_factory=list)
    gap_analysis: dict[str, Any] = field(default_factory=dict)
    new_directions: list[dict] = field(default_factory=list)
    monitor_summary: dict[str, int] = field(default_factory=dict)


class FactorUniverse:
    """统一因子大全 — 聚合 catalog + registry + pipeline + monitor + gap。"""

    def __init__(self, repo_root: str = ".",
                 registry_path: str = "output/factor_registry.json",
                 master_yaml: str = "strategies/factors_master.yaml"):
        self.repo_root = Path(repo_root).resolve()
        self.registry_path = self.repo_root / registry_path if not os.path.isabs(registry_path) else Path(registry_path)
        self.master_yaml = self.repo_root / master_yaml if not os.path.isabs(master_yaml) else Path(master_yaml)
        self.catalog = None
        self.registry = None
        self.eval_summaries: dict[str, FactorEvalSummary] = {}
        self.all_configs: set[str] = set()
        self.report: UniverseReport = UniverseReport()

    def build(self) -> FactorUniverse:
        """聚合所有数据源构建因子大全。"""
        from qsearch.strategy._master import FactorCatalog
        self.catalog = FactorCatalog(registry_path=str(self.registry_path))
        self.catalog.discover(yaml_paths=[str(self.repo_root / 'strategies' / 'factors_master.yaml')]).classify_all()
        catalog_stats = self.catalog.statistics()

        from qsearch.strategy._registry import FactorRegistry
        self.registry = FactorRegistry(path=str(self.registry_path))

        self._build_eval_summaries()

        from qsearch.strategy._monitor import FactorMonitor
        self.monitor = FactorMonitor(registry_path=str(self.registry_path))
        self.monitor_report = self.monitor.check_all()

        self.gap = self.catalog.gap_analysis()
        self.new_directions = self.catalog.new_direction_analysis(self.gap)

        self._build_report(catalog_stats)
        return self

    def _build_eval_summaries(self):
        by_name: dict[str, dict[str, dict]] = defaultdict(dict)
        for k, entries in self.registry._entries.items():
            if not entries:
                continue
            e = entries[-1]
            config_key = f"{e.pool}h{e.horizon}"
            self.all_configs.add(config_key)

            now = datetime.now()
            try:
                eval_dt = datetime.strptime(e.last_run, "%Y-%m-%d %H:%M")
                days_old = (now - eval_dt).days
            except (ValueError, TypeError):
                days_old = 999

            by_name[e.name][config_key] = {
                "sharpe": e.sharpe, "rank_ic": e.rank_ic,
                "grade": e.grade, "pool": e.pool,
                "horizon": e.horizon, "turnover": e.turnover,
                "ic_half_life": e.ic_half_life,
                "ic_stability": e.ic_stability,
                "last_run": e.last_run,
                "metric_path": e.metric_path or "mock",
                "days_old": days_old,
            }

        for name, configs in by_name.items():
            sharpes = [c["sharpe"] for c in configs.values()]
            rank_ics = [c["rank_ic"] for c in configs.values()]
            turnovers = [c["turnover"] for c in configs.values()]
            grades = [c["grade"] for c in configs.values()]
            metric_paths = set(c["metric_path"] for c in configs.values())
            pools = set(c["pool"] for c in configs.values())
            last_evals = [c["last_run"] for c in configs.values() if c.get("last_run")]

            avg_s = statistics.mean(sharpes) if sharpes else 0.0
            min_s = min(sharpes) if sharpes else 0.0
            max_s = max(sharpes) if sharpes else 0.0
            avg_ic = statistics.mean(rank_ics) if rank_ics else 0.0
            min_ic = min(rank_ics) if rank_ics else 0.0
            avg_to = statistics.mean(turnovers) if turnovers else 1.0
            std_s = statistics.stdev(sharpes) if len(sharpes) >= 2 else 0.0
            stability = 1.0 / (1.0 + std_s) if std_s > 0 else 10.0
            grade_order = {"A+": 0, "A": 1, "B": 2, "C": 3, "D": 4}
            best_grade = max(set(grades), key=lambda g: grade_order.get(g.split()[0], 9))

            fd = self.catalog.factors.get(name)

            self.eval_summaries[name] = FactorEvalSummary(
                name=name,
                expr=configs[next(iter(configs))].get("expr", fd.expr if fd else ""),
                group=fd.group if fd else "",
                style=fd.style.value if fd and fd.style else "",
                status=fd.status.value if fd and fd.status else "",
                n_configs=len(configs),
                n_pools=len(pools),
                avg_sharpe=round(avg_s, 4),
                min_sharpe=round(min_s, 4),
                max_sharpe=round(max_s, 4),
                sharpe_std=round(std_s, 4),
                avg_ic=round(avg_ic, 6),
                min_ic=round(min_ic, 6),
                stability=round(stability, 4),
                avg_turnover=round(avg_to, 4),
                ic_half_life=0.0,
                ic_stability=0.0,
                best_grade=best_grade,
                has_negative_sharpe=min_s < 0,
                has_full_eval="full" in metric_paths,
                is_always_positive=min_s >= 0,
                last_eval=max(last_evals) if last_evals else "",
                configs=configs,
                operators=fd.operators if fd else [],
                fields=fd.fields if fd else [],
            )

    def _build_report(self, catalog_stats: dict):
        evals = self.eval_summaries

        all_positive = sorted(
            [e for e in evals.values() if e.is_always_positive and e.n_configs >= 2],
            key=lambda e: -e.avg_sharpe,
        )
        usable = [e for e in evals.values() if e.usable and e.n_configs >= 2]
        usable.sort(key=lambda e: -e.avg_sharpe)
        watchlist = [e for e in evals.values() if e.watchlist and e.n_configs >= 2]
        watchlist.sort(key=lambda e: -e.avg_sharpe)
        decaying = sorted(
            [e for e in evals.values() if -0.3 < e.avg_sharpe < 0.3 and e.has_full_eval],
            key=lambda e: e.avg_sharpe,
        )
        harmful = sorted(
            [e for e in evals.values() if e.avg_sharpe <= -0.3],
            key=lambda e: e.avg_sharpe,
        )

        self.report = UniverseReport(
            generated_at=datetime.now().isoformat(),
            total_factors=catalog_stats.get("total_factors", 0),
            total_registry_entries=len(self.registry._entries) if self.registry else 0,
            status_counts=catalog_stats.get("by_status", {}),
            style_counts=catalog_stats.get("by_style", {}),
            stable_all_positive=all_positive[:50],
            usable_factors=usable[:50],
            watchlist_factors=watchlist[:50],
            decaying_factors=decaying[:30],
            harmful_factors=harmful[:30],
            pending_factors_count=catalog_stats.get("pending", 0),
            configs_covered=sorted(self.all_configs),
            gap_analysis=self.gap,
            new_directions=self.new_directions[:30],
            monitor_summary={
                "healthy": self.monitor_report.healthy,
                "decaying": self.monitor_report.decaying,
                "flipped": self.monitor_report.flipped,
                "stale": self.monitor_report.stale,
                "unknown": self.monitor_report.unknown,
            } if hasattr(self, "monitor_report") else {},
        )

    # ── 查询 ──

    def stable_factors(self, min_sharpe: float = 0.0, always_positive: bool = False) -> list[FactorEvalSummary]:
        results = [e for e in self.eval_summaries.values()
                   if e.avg_sharpe >= min_sharpe and e.n_configs >= 2]
        if always_positive:
            results = [e for e in results if e.is_always_positive]
        results.sort(key=lambda e: -e.avg_sharpe)
        return results

    def by_style(self, style: str) -> list[FactorEvalSummary]:
        return [e for e in self.eval_summaries.values() if e.style == style]

    def by_group(self, group: str) -> list[FactorEvalSummary]:
        return [e for e in self.eval_summaries.values() if e.group == group]

    def top_usable(self, k: int = 20) -> list[FactorEvalSummary]:
        return self.report.usable_factors[:k]

    # ── 输出 ──

    def summary(self) -> None:
        r = self.report
        sep = "=" * 72
        print(f"\n{sep}")
        print(f"  因子大全 · FactorUniverse   @ {r.generated_at[:19]}")
        print(f"{sep}")
        print(f"  总因子数:   {r.total_factors}")
        print(f"  已评估:     {r.total_registry_entries} entries ({len(self.eval_summaries)} unique)")
        print(f"  待评估:     {r.pending_factors_count}")
        print(f"  Configs:    {len(r.configs_covered)} ({', '.join(r.configs_covered[:6])})")

        print(f"\n  ▸ 状态分布:")
        for status, count in sorted(r.status_counts.items()):
            pct = count / max(r.total_factors, 1) * 100
            print(f"    {status:<12}: {count:>4} ({pct:5.1f}%)")

        print(f"\n  ▸ 风格分布:")
        for style, count in sorted(r.style_counts.items()):
            bar = "█" * max(1, count // 5)
            print(f"    {style:<15}: {count:>4}  {bar}")

        print(f"\n  ▸ 监控健康:")
        if r.monitor_summary:
            total = sum(r.monitor_summary.values())
            if total > 0:
                print(f"    健康(active): {r.monitor_summary.get('healthy',0):>3}  "
                      f"衰减(decaying): {r.monitor_summary.get('decaying',0):>3}  "
                      f"翻转(flipped): {r.monitor_summary.get('flipped',0):>3}  "
                      f"过时(stale): {r.monitor_summary.get('stale',0):>3}")

        if r.stable_all_positive:
            print(f"\n  ▸ 全正 Sharpe 稳定因子 ({len(r.stable_all_positive)}):")
            print(f"    {'Name':<30s} {'Avg Shar':>8} {'Min Shar':>8} {'Std':>6} {'Stab':>6} {'Configs':>7}")
            print(f"    {'-'*30} {'-'*8} {'-'*8} {'-'*6} {'-'*6} {'-'*7}")
            for e in r.stable_all_positive[:15]:
                print(f"    {e.name:<30s} {e.avg_sharpe:>+8.3f} {e.min_sharpe:>+8.3f} {e.sharpe_std:>6.3f} {e.stability:>6.2f} {e.n_configs:>7}")

        if r.usable_factors:
            print(f"\n  ▸ 可用因子 Top {len(r.usable_factors)} (全正+avg>=0.3+full):")
            for i, e in enumerate(r.usable_factors[:10], 1):
                print(f"    {i:>2}. {e.name:<28s} avg={e.avg_sharpe:+.3f} min={e.min_sharpe:+.3f} "
                      f"ic={e.avg_ic:+.5f} to={e.avg_turnover:.3f} style={e.style}")

        if r.new_directions:
            print(f"\n  ▸ 新方向建议 ({len(r.new_directions)}):")
            for i, d in enumerate(r.new_directions[:10], 1):
                marker = " ***" if d["priority"] == "high" else ""
                print(f"    {i:>2}. [{d['priority'].upper()}] {d['reason']}{marker}")

        print(sep)

    def print_table(self, factors: list[FactorEvalSummary], title: str = "") -> None:
        if title:
            print(f"\n  {title}")
        sep = f"    {'Name':<30s} {'AvgShar':>8} {'MinShar':>8} {'Std':>6} {'Stab':>6} {'IC':>8} {'TOP':>5} {'Cnfg':>5}"
        print(sep)
        print(f"    {'-'*30} {'-'*8} {'-'*8} {'-'*6} {'-'*6} {'-'*8} {'-'*5} {'-'*5}")
        for e in factors[:20]:
            print(f"    {e.name:<30s} {e.avg_sharpe:>+8.3f} {e.min_sharpe:>+8.3f} {e.sharpe_std:>6.3f} "
                  f"{e.stability:>6.2f} {e.avg_ic:>+8.5f} {e.avg_turnover:>5.3f} {e.n_configs:>5}")
        if len(factors) > 20:
            print(f"    ... 还有 {len(factors) - 20} 个")

    def export_json(self, output_path: str = "output/factor_universe.json") -> str:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        payload = {
            "generated_at": self.report.generated_at,
            "total_factors": self.report.total_factors,
            "eval_summaries": [asdict(e) for e in self.eval_summaries.values()],
            "configs_covered": self.report.configs_covered,
            "status_counts": self.report.status_counts,
            "style_counts": self.report.style_counts,
            "gap_analysis": self.report.gap_analysis,
            "new_directions": self.report.new_directions,
            "monitor_summary": self.report.monitor_summary,
        }
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"Factor universe exported: {output_path}")
        return output_path

    def export_html(self, output_path: str = "output/factor_universe.html") -> str:
        r = self.report
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        def _row(e: FactorEvalSummary, marker: str = "") -> str:
            return (
                f"<tr>"
                f"<td>{e.name}</td>"
                f"<td>{e.style}</td>"
                f"<td>{e.status}</td>"
                f"<td class=\"{'pos' if e.avg_sharpe>=0 else 'neg'}\">{e.avg_sharpe:+.3f}</td>"
                f"<td class=\"{'pos' if e.min_sharpe>=0 else 'neg'}\">{e.min_sharpe:+.3f}</td>"
                f"<td>{e.sharpe_std:.3f}</td>"
                f"<td>{e.stability:.2f}</td>"
                f"<td class=\"{'pos' if e.avg_ic>=0 else 'neg'}\">{e.avg_ic:+.5f}</td>"
                f"<td>{e.avg_turnover:.3f}</td>"
                f"<td>{e.n_configs}</td>"
                f"<td>{e.n_pools}</td>"
                f"<td>{e.best_grade}</td>"
                f"<td>{e.last_eval[:10]}</td>"
                f"<td>{marker}</td>"
                f"</tr>"
            )

        def _section(title: str, factors: list[FactorEvalSummary], marker: str = "") -> str:
            if not factors:
                return f"<h3>{title}</h3><p>(none)</p>"
            rows = [_row(e, marker) for e in factors]
            return (
                f"<h3>{title} ({len(factors)})</h3>"
                f"<table><tr><th>Name</th><th>Style</th><th>Status</th><th>AvgShar</th>"
                f"<th>MinShar</th><th>Std</th><th>Stab</th><th>AvgIC</th><th>TOP</th>"
                f"<th>Cfg</th><th>Pool</th><th>Grade</th><th>Last</th><th></th></tr>"
                f"{''.join(rows)}</table>"
            )

        html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>FactorUniverse · 因子大全</title>
<style>
  body {{ font-family: -apple-system, 'Segoe UI', sans-serif; margin: 20px; background: #f5f5f5; }}
  h1 {{ color: #333; }}
  h2 {{ color: #555; margin-top: 30px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0; background: white; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
  th, td {{ padding: 6px 10px; text-align: left; border-bottom: 1px solid #eee; font-size: 13px; }}
  th {{ background: #f0f0f0; font-weight: 600; }}
  tr:hover {{ background: #fafafa; }}
  .pos {{ color: #d00; }}
  .neg {{ color: #090; }}
  .summary {{ background: white; padding: 20px; border-radius: 8px; margin: 20px 0; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(200px,1fr)); gap: 10px; }}
  .card {{ background: white; padding: 15px; border-radius: 8px; text-align: center; }}
  .card .num {{ font-size: 28px; font-weight: bold; }}
  .card .label {{ font-size: 12px; color: #888; }}
</style></head><body>
<h1>📊 FactorUniverse · 因子大全</h1>
<p>生成: {r.generated_at[:19]} | 总因子: {r.total_factors} | 已评估: {len(self.eval_summaries)} | 待评估: {r.pending_factors_count}</p>
<div class="summary"><div class="grid">
  <div class="card"><div class="num">{len(r.stable_all_positive)}</div><div class="label">全正稳定</div></div>
  <div class="card"><div class="num">{len(r.usable_factors)}</div><div class="label">可用因子</div></div>
  <div class="card"><div class="num">{len(r.watchlist_factors)}</div><div class="label">关注列表</div></div>
  <div class="card"><div class="num">{len(r.decaying_factors)}</div><div class="label">衰减因子</div></div>
  <div class="card"><div class="num">{len(r.harmful_factors)}</div><div class="label">有害因子</div></div>
  <div class="card"><div class="num">{len(r.new_directions)}</div><div class="label">新方向</div></div>
</div></div>
{_section('✅ 全正 Sharpe 稳定因子', r.stable_all_positive, '✓')}
{_section('🎯 可用因子 (全正+avg>=0.3)', r.usable_factors, '★')}
{_section('👀 关注列表 (avg>=0.3但有负值)', r.watchlist_factors, '!')}
{_section('⚠️ 衰减因子', r.decaying_factors, '↓')}
{_section('🗑️ 有害因子 (avg<=-0.3)', r.harmful_factors, '✗')}
<h2>🔬 新方向建议</h2><table><tr><th>#</th><th>优先级</th><th>类型</th><th>建议</th><th>示例</th></tr>
{"".join(f"<tr><td>{i+1}</td><td>{d['priority'].upper()}</td><td>{d['type']}</td><td>{d['reason']}</td><td>{d.get('example_template','')}</td></tr>" for i,d in enumerate(r.new_directions[:30]))}</table>
<h2>📋 状态分布</h2><table>{"".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k,v in sorted(r.status_counts.items()))}</table>
<h2>🎨 风格分布</h2><table>{"".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k,v in sorted(r.style_counts.items()))}</table>
</body></html>"""

        with open(output_path, "w") as f:
            f.write(html)
        logger.info(f"HTML report exported: {output_path}")
        print(f"\n  HTML 报告已生成: {output_path}")
        return output_path


# ── CLI 入口 ──

def run_universe_cli():
    import argparse
    parser = argparse.ArgumentParser(description="因子大全 CLI")
    parser.add_argument("--summary", action="store_true", help="打印总览")
    parser.add_argument("--export-json", type=str, nargs="?", const="output/factor_universe.json",
                        metavar="PATH", help="导出 JSON")
    parser.add_argument("--export-html", type=str, nargs="?", const="output/factor_universe.html",
                        metavar="PATH", help="导出 HTML 报告")
    args = parser.parse_args()

    u = FactorUniverse()
    u.build()

    if args.summary or not any([args.export_json, args.export_html]):
        u.summary()
    if args.export_json:
        u.export_json(args.export_json)
    if args.export_html:
        u.export_html(args.export_html)


if __name__ == "__main__":
    run_universe_cli()
