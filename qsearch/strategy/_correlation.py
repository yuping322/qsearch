"""FactorCorrelation — 因子相关性分析与组合推荐。

核心职责：
  1. 计算因子间 pairwise 相关性（跨 pool×horizon）
  2. 识别高度相关的因子簇
  3. 推荐低相关组合用于对冲/分散
  4. 产出相关性矩阵报告

用法:
    from qsearch.strategy._correlation import FactorCorrelation

    fc = FactorCorrelation()
    fc.build()
    fc.report()
    fc.recommend_combinations(k=5)  # 推荐 5 个低相关因子
"""

from __future__ import annotations

import json
import logging
import os
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class CorrelationPair:
    factor_a: str
    factor_b: str
    sharpe_a: float = 0.0
    sharpe_b: float = 0.0
    correlation: float = 0.0
    style_a: str = ""
    style_b: str = ""
    config_common: str = ""
    grade_a: str = ""
    grade_b: str = ""


@dataclass
class CorrelationReport:
    generated_at: str = ""
    n_factors: int = 0
    high_corr_items: list[CorrelationPair] = field(default_factory=list)
    low_corr_items: list[CorrelationPair] = field(default_factory=list)
    factor_clusters: list[list[str]] = field(default_factory=list)
    recommend_combos: list[list[str]] = field(default_factory=list)


class FactorCorrelation:
    """因子相关性分析器。"""

    def __init__(self, registry_path: str = "output/factor_registry.json",
                 master_yaml: str = "strategies/factors_master.yaml"):
        self.registry_path = registry_path if os.path.isabs(registry_path) else os.path.join(os.getcwd(), registry_path)
        self.master_yaml = master_yaml if os.path.isabs(master_yaml) else os.path.join(os.getcwd(), master_yaml)
        self.factors: dict[str, dict] = {}
        self.style_map: dict[str, str] = {}
        self.pairs: list[CorrelationPair] = []
        self.corr_report: CorrelationReport = CorrelationReport()

    def build(self) -> FactorCorrelation:
        """加载因子评估数据，计算相关性。"""
        import yaml
        self._load_registry()
        self._load_styles()
        self._compute_correlations()
        self._build_report()
        return self

    def _load_registry(self):
        """加载注册表数据。"""
        if not os.path.exists(self.registry_path):
            logger.warning(f"Registry not found: {self.registry_path}")
            return
        with open(self.registry_path) as f:
            data = json.load(f)

        # Group by factor name across all configs
        by_name: dict[str, dict[str, float]] = defaultdict(dict)
        for k, entries in data.items():
            if k.startswith("_"):
                continue
            if not entries:
                continue
            e = entries[-1]
            by_name[e["name"]][e["pool"] + "h" + str(e["horizon"])] = e.get("sharpe", 0.0)

        self.factors = dict(by_name)

    def _load_styles(self):
        """从 YAML 加载因子风格映射。"""
        import yaml
        if not os.path.exists(self.master_yaml):
            return
        with open(self.master_yaml) as f:
            data = yaml.safe_load(f)
        for g in data.get("groups", []):
            for f in g.get("factors", []):
                self.style_map[f["name"]] = g.get("style", "")

    def _compute_correlations(self):
        """计算因子间 pairwise 相关性。"""
        factor_names = list(self.factors.keys())
        self.pairs = []

        for i in range(len(factor_names)):
            for j in range(i + 1, len(factor_names)):
                n1 = factor_names[i]
                n2 = factor_names[j]
                cfgs1 = self.factors[n1]
                cfgs2 = self.factors[n2]

                # 找共同 config
                common = set(cfgs1.keys()) & set(cfgs2.keys())
                if len(common) < 3:
                    continue

                sharpe1_list = [cfgs1[c] for c in common]
                sharpe2_list = [cfgs2[c] for c in common]

                if len(sharpe1_list) <= 2:
                    continue

                try:
                    corr = self._pearson(sharpe1_list, sharpe2_list)
                except (ZeroDivisionError, statistics.StatisticsError):
                    continue

                pair = CorrelationPair(
                    factor_a=n1, factor_b=n2,
                    sharpe_a=statistics.mean(sharpe1_list),
                    sharpe_b=statistics.mean(sharpe2_list),
                    correlation=round(corr, 4),
                    style_a=self.style_map.get(n1, ""),
                    style_b=self.style_map.get(n2, ""),
                    config_common=f"{len(common)} configs",
                    grade_a=self._infer_grade(sharpe1_list),
                    grade_b=self._infer_grade(sharpe2_list),
                )
                self.pairs.append(pair)

        self.pairs.sort(key=lambda p: -abs(p.correlation))

    @staticmethod
    def _pearson(x: list[float], y: list[float]) -> float:
        """计算 Pearson 相关系数。"""
        n = len(x)
        mean_x = sum(x) / n
        mean_y = sum(y) / n
        cov = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
        var_x = sum((xi - mean_x) ** 2 for xi in x)
        var_y = sum((yi - mean_y) ** 2 for yi in y)
        if var_x == 0 or var_y == 0:
            return 0.0
        return cov / (var_x ** 0.5 * var_y ** 0.5)

    @staticmethod
    def _infer_grade(sharpes: list[float]) -> str:
        avg = statistics.mean(sharpes) if sharpes else 0
        if avg >= 1.0:
            return "A"
        elif avg >= 0.5:
            return "B"
        elif avg >= 0.3:
            return "C"
        elif avg >= 0:
            return "D"
        return "F"

    def _build_report(self):
        """构建相关性报告。"""
        high_corr = [p for p in self.pairs if abs(p.correlation) >= 0.5]
        low_corr = [p for p in self.pairs if abs(p.correlation) <= 0.2 and p.sharpe_a > 0 and p.sharpe_b > 0]

        # Cluster detection (simple: factors highly correlated with each other)
        clusters = []
        processed = set()
        for p in high_corr:
            if p.factor_a in processed and p.factor_b in processed:
                continue
            if p.factor_a not in processed and p.factor_b not in processed:
                cluster = [p.factor_a, p.factor_b]
                # Grow cluster
                for p2 in high_corr:
                    if p2.factor_a in cluster and p2.factor_b not in cluster:
                        cluster.append(p2.factor_b)
                    elif p2.factor_b in cluster and p2.factor_a not in cluster:
                        cluster.append(p2.factor_a)
                if len(cluster) >= 3:
                    clusters.append(cluster)
                    processed.update(cluster)

        # Recommend combinations (low-corr sharpe-positive factors)
        recommend = []
        positive_factors = [p.factor_a for p in low_corr if p.sharpe_a > 0.3]
        positive_factors = list(set(positive_factors))[:20]
        if len(positive_factors) >= 3:
            recommend.append(positive_factors[:3])
        if len(positive_factors) >= 5:
            recommend.append(positive_factors[:5])

        self.corr_report = CorrelationReport(
            generated_at=datetime.now().isoformat(),
            n_factors=len(self.factors),
            high_corr_items=high_corr[:30],
            low_corr_items=low_corr[:30],
            factor_clusters=clusters,
            recommend_combos=recommend,
        )

    def show_report(self, top_n: int = 20) -> None:
        """打印相关性报告。"""
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"  FactorCorrelation · 因子相关性分析")
        print(f"  Generated: {self.corr_report.generated_at}")
        print(f"{sep}")
        print(f"  因子数: {self.corr_report.n_factors}")
        print(f"  总对: {len(self.pairs)}")

        if self.corr_report.high_corr_items:
            print(f"\n  ▸ 高相关对 Top {min(top_n, len(self.corr_report.high_corr_items))} (|ρ|>=0.5):")
            print(f"    {'A':<28s} {'B':<28s} {'ρ':>8} {'StyleA':<10} {'StyleB':<10}")
            print(f"    {'-'*28} {'-'*28} {'-'*8} {'-'*10} {'-'*10}")
            for p in self.corr_report.high_corr_items[:top_n]:
                print(f"    {p.factor_a:<28s} {p.factor_b:<28s} {p.correlation:>+8.4f} {p.style_a:<10} {p.style_b:<10}")

        if self.corr_report.factor_clusters:
            print(f"\n  ▸ 聚类 ({len(self.corr_report.factor_clusters)}):")
            for i, cluster in enumerate(self.corr_report.factor_clusters[:5]):
                styles = [self.style_map.get(f, "?") for f in cluster]
                print(f"    Cluster {i+1}: {', '.join(cluster[:5])}...")
                print(f"               styles: {', '.join(styles[:5])}...")

        if self.corr_report.low_corr_items:
            print(f"\n  ▸ 低相关/正Sharpe对 Top {min(top_n, len(self.corr_report.low_corr_items))} (|ρ|<=0.2, sharpe>0):")
            print(f"    {'A':<28s} {'B':<28s} {'ρ':>8} {'SharA':>6} {'SharB':>6}")
            print(f"    {'-'*28} {'-'*28} {'-'*8} {'-'*6} {'-'*6}")
            for p in self.corr_report.low_corr_items[:top_n]:
                print(f"    {p.factor_a:<28s} {p.factor_b:<28s} {p.correlation:>+8.4f} {p.sharpe_a:>+6.3f} {p.sharpe_b:>+6.3f}")

        if self.corr_report.recommend_combos:
            print(f"\n  ▸ 推荐组合 ({len(self.corr_report.recommend_combos)}):")
            for i, combo in enumerate(self.corr_report.recommend_combos):
                print(f"    Combo {i+1}: {', '.join(combo)}")

        print(sep)

    def save_report(self, output_path: str = "output/correlation_report.json") -> str:
        """保存相关性报告到 JSON。"""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        payload = {
            "generated_at": self.corr_report.generated_at,
            "n_factors": self.corr_report.n_factors,
            "total_pairs": len(self.pairs),
            "high_corr_pairs": [
                {"a": p.factor_a, "b": p.factor_b, "corr": p.correlation,
                 "style_a": p.style_a, "style_b": p.style_b}
                for p in self.corr_report.high_corr_items
            ],
            "low_corr_pairs": [
                {"a": p.factor_a, "b": p.factor_b, "corr": p.correlation,
                 "sharpe_a": p.sharpe_a, "sharpe_b": p.sharpe_b}
                for p in self.corr_report.low_corr_items
            ],
            "factor_clusters": self.corr_report.factor_clusters,
            "recommend_combos": self.corr_report.recommend_combos,
        }
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"Correlation report saved: {output_path}")
        return output_path
