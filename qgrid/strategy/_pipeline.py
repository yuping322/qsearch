"""MultiPoolPipeline — 多池子 × 多周期批量评测管线。

核心职责：
  1. 定义标准的评测矩阵 (pools × horizons)
  2. 自动发现每个配置下未评估的因子
  3. 批量串行/并行评估，支持断点续跑
  4. 输出跨池稳定性报表

用法:
    from qgrid.strategy._pipeline import MultiPoolPipeline

    pipeline = MultiPoolPipeline()
    results = pipeline.discover().run()
    pipeline.report()
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from qgrid.strategy._config import MiningConfig, FactorSpec, normalize_factors
from qgrid.strategy._registry import FactorRegistry
from qgrid.strategy._runner import run_mining, MiningResult

logger = logging.getLogger(__name__)


@dataclass
class EvalConfig:
    """一条评测轴。"""
    pool: str
    horizon: int
    label: str = ""  # 如 "短期" / "中期" / "长期"

    @property
    def key(self) -> str:
        return f"{self.pool}h{self.horizon}"

    def __post_init__(self):
        if not self.label:
            if self.horizon <= 5:
                self.label = "短期"
            elif self.horizon <= 20:
                self.label = "中期"
            else:
                self.label = "长期"


# 标准评测矩阵
DEFAULT_EVAL_MATRIX: list[EvalConfig] = [
    # CSI500 — 中证500 (中小盘)
    EvalConfig("csi500", 5, "短期"),
    EvalConfig("csi500", 20, "中期"),
    EvalConfig("csi500", 60, "长期"),
    # HS300 — 沪深300 (大盘)
    EvalConfig("hs300", 5, "短期"),
    EvalConfig("hs300", 20, "中期"),
    EvalConfig("hs300", 60, "长期"),
    # CSI1000 — 中证1000 (小盘)
    EvalConfig("csi1000", 5, "短期"),
    EvalConfig("csi1000", 20, "中期"),
    EvalConfig("csi1000", 60, "长期"),
    # SZ50 — 上证50 (超大盘)
    EvalConfig("sz50", 5, "短期"),
    EvalConfig("sz50", 20, "中期"),
    EvalConfig("sz50", 60, "长期"),
]


@dataclass
class MultiPoolResult:
    """某因子在所有评测轴上的综合结果。"""
    name: str
    expr: str
    group: str = ""
    style: str = ""
    status: str = ""
    results: dict[str, MiningResult] = field(default_factory=dict)
    cross_pool_sharpe: list[float] = field(default_factory=list)
    cross_pool_ic: list[float] = field(default_factory=list)
    cross_pool_sharpe_mean: float = 0.0
    cross_pool_sharpe_std: float = 0.0
    cross_pool_ic_mean: float = 0.0
    cross_pool_ic_stability: float = 0.0
    avg_turnover: float = 0.0
    has_full_eval: bool = False

    def update_stats(self) -> None:
        full_results = [r for r in self.results.values() if r.metric_path == "full"]
        if not full_results:
            return
        self.cross_pool_sharpe = [r.sharpe for r in full_results]
        self.cross_pool_ic = [r.rank_ic for r in full_results]
        self.has_full_eval = True

        import statistics
        self.cross_pool_sharpe_mean = statistics.mean(self.cross_pool_sharpe)
        self.cross_pool_ic_mean = statistics.mean(self.cross_pool_ic)
        self.avg_turnover = statistics.mean([r.turnover for r in full_results])
        if len(self.cross_pool_sharpe) >= 2:
            self.cross_pool_sharpe_std = statistics.stdev(self.cross_pool_sharpe)
            self.cross_pool_ic_stability = 1.0 / max(self.cross_pool_sharpe_std, 0.001)

    @property
    def stability(self) -> float:
        """跨池稳定性评分 (0-10)，越高越稳定。"""
        if not self.has_full_eval or len(self.cross_pool_sharpe) < 2:
            return 0.0
        if self.cross_pool_sharpe_std < 0.01:
            return 10.0
        return min(10.0, abs(self.cross_pool_sharpe_mean) / self.cross_pool_sharpe_std)

    @property
    def is_stable_active(self) -> bool:
        """判别：跨池稳定的活跃因子。"""
        return self.cross_pool_sharpe_mean >= 0.3 and self.stability >= 1.0 and self.has_full_eval


@dataclass
class PipelineReport:
    """管线评估报告。"""
    generated_at: str = ""
    total_factors: int = 0
    eval_count: int = 0
    config_matrix: list[dict] = field(default_factory=list)
    factoids_evaluated: int = 0  # factors × configs
    stable_active: int = 0
    best_factors: list[dict] = field(default_factory=list)


class MultiPoolPipeline:
    """多池子 × 多周期批量评测管线。"""

    def __init__(self, registry_path: str = "output/factor_registry.json",
                 repo_root: str = "."):
        self.repo_root = Path(repo_root).resolve()
        self.registry = FactorRegistry(path=registry_path)
        self.eval_matrix: list[EvalConfig] = []
        self.factors: list[FactorSpec] = []
        self.pending_map: dict[str, list[FactorSpec]] = {}
        self.all_results: dict[str, MultiPoolResult] = {}
        self._report_data: PipelineReport = PipelineReport()

    def configure(self, eval_configs: list[EvalConfig] | None = None) -> MultiPoolPipeline:
        """设置评测矩阵。"""
        self.eval_matrix = eval_configs or DEFAULT_EVAL_MATRIX.copy()
        return self

    def discover(self, yaml_path: str = "strategies/factors.yaml",
                 group: str | None = None) -> MultiPoolPipeline:
        """发现所有待评估的因子。"""
        if not self.eval_matrix:
            self.configure()

        from qgrid.strategy._loader import load_yaml
        self.factors = load_yaml(yaml_path, group=group)

        # 对每个 eval config 找出 pending 因子
        for ec in self.eval_matrix:
            pending = self.registry.pending(self.factors, ec.pool, ec.horizon)
            self.pending_map[ec.key] = pending

        total_pending = sum(len(p) for p in self.pending_map.values())
        logger.info(f"Pipeline discover: {len(self.factors)} factors, "
                    f"{len(self.eval_matrix)} configs, {total_pending} pending evaluations")
        return self

    def run(self, fast_mode: bool = False, force_oos: bool = True,
            write_to_zoo: bool = True, verbose: bool = True) -> MultiPoolPipeline:
        """批量运行所有 pending 评估。"""
        if not self.eval_matrix:
            self.configure()
        if not self.factors:
            self.discover()

        self.all_results = {}
        ec_reports = []

        for ec in self.eval_matrix:
            pending = self.pending_map.get(ec.key, [])
            if not pending:
                print(f"  [{ec.key}] 已全部评估 ({len([f for f in self.factors])} factors)")
                ec_reports.append({"config": ec.key, "total": len(self.factors), "evaluated": 0, "pending": 0})
                continue

            print(f"\n{'='*70}")
            print(f"  [{ec.key}] {ec.label} — pool={ec.pool}, horizon={ec.horizon}")
            print(f"  Pending: {len(pending)}/{len(self.factors)} factors")
            print(f"{'='*70}")

            config = MiningConfig(
                name=f"pipeline_{ec.key}",
                pool=ec.pool, horizon=ec.horizon,
                fast_mode=fast_mode, force_oos=force_oos,
                write_to_zoo=write_to_zoo, verbose=verbose,
            )
            results = run_mining(pending, config=config)

            # 写入注册表
            for r in results:
                self.registry.update(r, ec.pool, ec.horizon)

            ec_reports.append({
                "config": ec.key, "pool": ec.pool, "horizon": ec.horizon,
                "total": len(self.factors), "evaluated": len(results), "pending": len(pending) - len(results),
            })

            # 聚合到 all_results
            for r in results:
                if r.error:
                    continue
                if r.name not in self.all_results:
                    # 从 old factor 拿 group
                    group = ""
                    for f in self.factors:
                        if f.name == r.name:
                            group = f.family
                            break
                    self.all_results[r.name] = MultiPoolResult(
                        name=r.name, expr=r.expression, group=group,
                    )
                self.all_results[r.name].results[ec.key] = r

        # 更新统计
        for mp in self.all_results.values():
            mp.update_stats()

        # 构建报告
        stable_active = [mp for mp in self.all_results.values() if mp.is_stable_active]
        stable_active.sort(key=lambda mp: -mp.cross_pool_sharpe_mean)

        total_eval = sum(er["evaluated"] for er in ec_reports)
        self._report_data = PipelineReport(
            generated_at=datetime.now().isoformat(),
            total_factors=len(self.factors),
            eval_count=len(self.all_results),
            config_matrix=[{"key": ec.key, "pool": ec.pool, "horizon": ec.horizon, "label": ec.label}
                           for ec in self.eval_matrix],
            factoids_evaluated=total_eval,
            stable_active=len(stable_active),
            best_factors=[{
                "name": mp.name, "expr": mp.expr, "group": mp.group,
                "sharpe_mean": round(mp.cross_pool_sharpe_mean, 4),
                "sharpe_std": round(mp.cross_pool_sharpe_std, 4),
                "ic_mean": round(mp.cross_pool_ic_mean, 6),
                "stability": round(mp.stability, 4),
                "avg_turnover": round(mp.avg_turnover, 4),
                "configs_available": len(mp.results),
            } for mp in stable_active[:30]],
        )

        return self

    def report(self) -> PipelineReport:
        """打印并返回评估报告。"""
        r = self._report_data
        sep = "=" * 70

        print(f"\n{sep}")
        print(f"  管线评估报告")
        print(f"  Generated: {r.generated_at}")
        print(f"{sep}")
        print(f"  评测矩阵: {len(self.eval_matrix)} configs")
        for ec in self.eval_matrix:
            print(f"    {ec.key:<15} {ec.label:<6} pool={ec.pool:<10} h={ec.horizon}")
        print(f"\n  总因子数: {r.total_factors}")
        print(f"  本次评估: {r.factoids_evaluated} (factors × configs)")
        print(f"  累计有数据: {r.eval_count} factors")
        print(f"  稳定的活跃因子: {r.stable_active}")

        if r.best_factors:
            print(f"\n  ▸ 稳定活跃因子 Top 30:")
            print(f"    {'#':>3} {'Name':<28} {'Sharpe Mean':>12} {'Std':>8} {'Stab':>6} {'IC Mean':>10} {'TO':>6}")
            print(f"    {'-'*3} {'-'*28} {'-'*12} {'-'*8} {'-'*6} {'-'*10} {'-'*6}")
            for i, bf in enumerate(r.best_factors[:30], 1):
                marker = " <<<" if bf["stability"] >= 2.0 else ""
                print(f"    {i:>3} {bf['name']:<28} {bf['sharpe_mean']:>+12.4f} {bf['sharpe_std']:>8.4f} {bf['stability']:>6.2f} {bf['ic_mean']:>+10.5f} {bf['avg_turnover']:>6.3f}{marker}")

        print(sep)
        return r

    def save_report(self, output_path: str = "output/pipeline_report.json") -> str:
        """保存报告到 JSON。"""
        from qgrid.strategy._reporting import save_json
        return save_json(self._report_data.best_factors, output_path, metadata={
            "generated_at": self._report_data.generated_at,
            "total_factors": self._report_data.total_factors,
            "factoids_evaluated": self._report_data.factoids_evaluated,
            "stable_active": self._report_data.stable_active,
            "config_matrix": self._report_data.config_matrix,
        })

    def export_master_yaml(self, output_path: str = "strategies/factors_master.yaml") -> str:
        """从管线结果导出精选 master YAML。

        只包含跨池稳定的活跃因子，按 style 分组。
        """
        if not self.all_results:
            logger.warning("No pipeline results to export")
            return ""

        # 尝试用 FactorCatalog 来做分类
        try:
            from qgrid.strategy._master import FactorCatalog
            catalog = FactorCatalog()
            catalog.discover()

            # 注入管线结果
            for mp in self.all_results.values():
                if mp.name in catalog.factors:
                    fd = catalog.factors[mp.name]
                    fd.best_sharpe = mp.cross_pool_sharpe_mean
                    fd.best_ic = mp.cross_pool_ic_mean

            catalog.classify_all()
            return catalog.export_master(output_path, include_all=True)
        except ImportError:
            pass

        # Fallback: 直接导出
        stable = [mp for mp in self.all_results.values() if mp.is_stable_active]
        stable.sort(key=lambda mp: -mp.cross_pool_sharpe_mean)

        groups = {
            "style_active": {
                "name": "style_active", "style": "active",
                "description": "跨池稳定的活跃因子",
                "count": len(stable),
                "factors": [{
                    "name": mp.name, "expr": mp.expr,
                    "best_sharpe": round(mp.cross_pool_sharpe_mean, 4),
                    "best_ic": round(mp.cross_pool_ic_mean, 6),
                    "stability": round(mp.stability, 4),
                } for mp in stable],
            }
        }

        payload = {
            "generated_at": datetime.now().isoformat(),
            "total_factors": len(stable),
            "groups": [groups["style_active"]],
        }

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w") as f:
            yaml.dump(payload, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        logger.info(f"Pipeline master YAML exported: {output_path} ({len(stable)} factors)")
        return output_path
