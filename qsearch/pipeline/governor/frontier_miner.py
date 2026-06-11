"""
frontier_miner.py — Phase 3: 新数据维度扩展 (Data Frontier Mining)

回答：还有哪些可预测的 alpha 维度没有被现有因子覆盖？

核心模块：
  - CoverageAnalyzer: 覆盖盲区分析
  - MCICalculator: 边际 IC 贡献计算
  - DataDimensionProposer: 新数据维度建议
  - ComplementarityRanker: 互补性排序
"""

import logging
from dataclasses import dataclass, field

import numpy as np

from qsearch.pipeline.governor.config import GovernorConfig

logger = logging.getLogger(__name__)


@dataclass
class CoverageGap:
    gap_type: str
    description: str
    severity: float
    affected_pools: list = field(default_factory=list)
    suggested_dimension: str = ""


@dataclass
class MarginalICResult:
    factor_expression: str
    pool: str
    portfolio_ic: float = 0.0
    portfolio_with_new_ic: float = 0.0
    marginal_ic: float = 0.0
    is_positive_contribution: bool = False
    correlation_with_existing: float = 0.0


@dataclass
class DataDimensionProposal:
    dimension_name: str
    priority: str
    expected_ic_ir_gain: float
    difficulty: str
    targeted_gaps: list = field(default_factory=list)


@dataclass
class CorrelationReport:
    new_factor: str
    pool: str
    top_correlations: list = field(default_factory=list)
    max_correlation: float = 0.0
    redundant: bool = False


DATA_DIMENSIONS = {
    "northbound_flow": {
        "name": "北向资金/融资融券",
        "priority": "P0",
        "expected_ic_ir_gain": 0.15,
        "difficulty": "low",
        "description": "北向资金净流入、融资余额变化、融券余量",
    },
    "index_futures_basis": {
        "name": "股指期货基差（IF/IC/IH）",
        "priority": "P0",
        "expected_ic_ir_gain": 0.10,
        "difficulty": "low",
        "description": "股指期货基差、期现价差",
    },
    "money_flow_bbd": {
        "name": "股票资金流向（BBD/net flow）",
        "priority": "P1",
        "expected_ic_ir_gain": 0.18,
        "difficulty": "medium",
        "description": "大单净流入、机构资金流向",
    },
    "option_implied_vol": {
        "name": "期权隐含波动率（50ETF/300ETF）",
        "priority": "P1",
        "expected_ic_ir_gain": 0.08,
        "difficulty": "medium",
        "description": "隐含波动率偏斜、期限结构",
    },
    "news_sentiment": {
        "name": "新闻情绪/舆情",
        "priority": "P2",
        "expected_ic_ir_gain": 0.10,
        "difficulty": "high",
        "description": "新闻情感分析、研报评级变化、社交舆情",
    },
    "analyst_consensus": {
        "name": "分析师一致预期",
        "priority": "P2",
        "expected_ic_ir_gain": 0.15,
        "difficulty": "medium",
        "description": "一致预期 EPS/营收 及修正",
    },
    "order_book_l2": {
        "name": "L2 订单簿（tick 级别）",
        "priority": "P3",
        "expected_ic_ir_gain": 0.22,
        "difficulty": "very_high",
        "description": "买卖盘口、订单流不平衡、tick 级微观结构",
    },
}

REGIME_DIMENSIONS = {
    0: "方向",
    1: "波动率",
    2: "流动性",
    3: "风格",
    4: "规模",
    5: "离散度",
}


class CoverageAnalyzer:
    def __init__(self, db, config: GovernorConfig | None = None):
        self.db = db
        self.config = config or GovernorConfig()

    def find_coverage_gaps(self) -> list[CoverageGap]:
        gaps = []
        gaps.extend(self._find_regime_gaps())
        gaps.extend(self._find_pool_gaps())
        gaps.extend(self._find_operator_gaps())
        return gaps

    def _find_regime_gaps(self) -> list[CoverageGap]:
        gaps = []
        for pool in self.config.pools:
            for cluster in range(self.config.k_regimes):
                rows = self.db.get_atlas_for_regime(cluster, pool, min_ic_ir=0.02)
                if len(rows) < 3:
                    gaps.append(CoverageGap(
                        gap_type="regime",
                        description=f"Pool {pool} regime cluster {cluster} 缺少有效因子 (仅 {len(rows)} 个)",
                        severity=1.0 - len(rows) / 10.0,
                        affected_pools=[pool],
                        suggested_dimension=self._suggest_dimension_for_regime(cluster),
                    ))
        return gaps

    def _find_pool_gaps(self) -> list[CoverageGap]:
        gaps = []
        for pool in self.config.pools:
            total_entries = 0
            for cluster in range(self.config.k_regimes):
                cluster_rows = self.db.get_atlas_for_regime(cluster, pool)
                total_entries += len(cluster_rows)

            if total_entries < 10:
                gaps.append(CoverageGap(
                    gap_type="pool",
                    description=f"Pool {pool} 整体因子覆盖不足 (仅 {total_entries} 条记录)",
                    severity=1.0 - total_entries / 50.0,
                    affected_pools=[pool],
                    suggested_dimension="northbound_flow",
                ))
        return gaps

    def _find_operator_gaps(self) -> list[CoverageGap]:
        return []

    def _suggest_dimension_for_regime(self, regime_cluster: int) -> str:
        suggestions = {
            0: "northbound_flow",
            1: "option_implied_vol",
            2: "money_flow_bbd",
            3: "news_sentiment",
            4: "analyst_consensus",
            5: "order_book_l2",
        }
        return suggestions.get(regime_cluster % 6, "northbound_flow")


class MCICalculator:
    def __init__(self, db, config: GovernorConfig | None = None):
        self.db = db
        self.config = config or GovernorConfig()

    def marginal_ic_contribution(
        self, new_factor: str, existing_factors: list[str], pool: str
    ) -> MarginalICResult:
        portfolio_ic = self._compute_portfolio_ic(existing_factors, pool)
        portfolio_with_new_ic = self._compute_portfolio_ic(
            existing_factors + [new_factor], pool
        )
        marginal_ic = portfolio_with_new_ic - portfolio_ic

        max_corr = 0.0
        for factor in existing_factors:
            corr = self._factor_pair_correlation(new_factor, factor, pool)
            max_corr = max(max_corr, abs(corr))

        return MarginalICResult(
            factor_expression=new_factor,
            pool=pool,
            portfolio_ic=portfolio_ic,
            portfolio_with_new_ic=portfolio_with_new_ic,
            marginal_ic=marginal_ic,
            is_positive_contribution=marginal_ic > 0,
            correlation_with_existing=max_corr,
        )

    def _compute_portfolio_ic(self, factors: list[str], pool: str) -> float:
        if not factors:
            return 0.0
        ics = []
        for f in factors:
            rows = self.db.get_atlas_for_factor(f, pool)
            if rows:
                # BUG-AUDIT (2026-06-08, BUG-R20-NONE-COALESCE):
                # coalesce stored ``None`` to 0.0 so a NULL ``ic_mean``
                # column doesn't poison ``np.mean`` with TypeError.
                ics.append(np.mean([r.get("ic_mean", 0.0) or 0.0 for r in rows]))
        return float(np.mean(ics)) if ics else 0.0

    def _factor_pair_correlation(self, f1: str, f2: str, pool: str) -> float:
        rows1 = self.db.get_atlas_for_factor(f1, pool)
        rows2 = self.db.get_atlas_for_factor(f2, pool)
        if not rows1 or not rows2:
            return 0.0

        # BUG-AUDIT (2026-06-08, BUG-R20-NONE-COALESCE): mirror the
        # pattern above so a NULL ``ic_mean`` becomes 0.0 instead of
        # crashing the np.std check below.
        ic1 = {r["regime_cluster"]: r.get("ic_mean", 0.0) or 0.0 for r in rows1}
        ic2 = {r["regime_cluster"]: r.get("ic_mean", 0.0) or 0.0 for r in rows2}

        common = set(ic1.keys()) & set(ic2.keys())
        if len(common) < 2:
            return 0.0

        vals1 = [ic1[c] for c in sorted(common)]
        vals2 = [ic2[c] for c in sorted(common)]
        if np.std(vals1) == 0 or np.std(vals2) == 0:
            return 0.0

        return float(np.corrcoef(vals1, vals2)[0, 1])

    def correlation_matrix_with_zoo(
        self, new_factor: str, pool: str, top_k: int = 50
    ) -> CorrelationReport:
        all_factors = []
        for cluster in range(self.config.k_regimes):
            rows = self.db.get_atlas_for_regime(cluster, pool)
            for r in rows:
                if r["factor_expression"] not in all_factors:
                    all_factors.append(r["factor_expression"])

        all_factors = all_factors[:top_k]
        correlations = []
        max_corr = 0.0
        for factor in all_factors:
            if factor == new_factor:
                continue
            corr = self._factor_pair_correlation(new_factor, factor, pool)
            correlations.append({"factor": factor, "correlation": abs(corr)})
            max_corr = max(max_corr, abs(corr))

        correlations.sort(key=lambda x: x["correlation"], reverse=True)

        return CorrelationReport(
            new_factor=new_factor,
            pool=pool,
            top_correlations=correlations[:10],
            max_correlation=max_corr,
            redundant=max_corr > 0.7,
        )


class DataDimensionProposer:
    def __init__(self, db, config: GovernorConfig | None = None):
        self.db = db
        self.config = config or GovernorConfig()
        self.coverage_analyzer = CoverageAnalyzer(db, config)

    def propose_new_dimensions(self, gaps: list[CoverageGap] = None) -> list[DataDimensionProposal]:
        if gaps is None:
            gaps = self.coverage_analyzer.find_coverage_gaps()

        proposals = []
        targeted = set()
        for gap in gaps:
            targeted.add(gap.suggested_dimension)

        for dim_key, dim_data in DATA_DIMENSIONS.items():
            if dim_key in targeted:
                proposals.append(DataDimensionProposal(
                    dimension_name=dim_data["name"],
                    priority=dim_data["priority"],
                    expected_ic_ir_gain=dim_data["expected_ic_ir_gain"],
                    difficulty=dim_data["difficulty"],
                    targeted_gaps=[g.description for g in gaps if g.suggested_dimension == dim_key],
                ))

        proposals.sort(key=lambda p: ["P0", "P1", "P2", "P3"].index(p.priority))
        return proposals

    def rank_dimensions_by_roi(self) -> list[dict]:
        rankings = []
        for dim_key, dim_data in DATA_DIMENSIONS.items():
            difficulty_weights = {"low": 3, "medium": 2, "high": 1, "very_high": 0.5}
            roi = dim_data["expected_ic_ir_gain"] * difficulty_weights.get(dim_data["difficulty"], 1)
            rankings.append({
                "dimension": dim_data["name"],
                "priority": dim_data["priority"],
                "expected_ic_ir_gain": dim_data["expected_ic_ir_gain"],
                "difficulty": dim_data["difficulty"],
                "roi_score": roi,
            })
        rankings.sort(key=lambda x: x["roi_score"], reverse=True)
        return rankings


class ComplementarityRanker:
    def __init__(self, db, config: GovernorConfig | None = None):
        self.db = db
        self.config = config or GovernorConfig()
        self.mci_calculator = MCICalculator(db, config)

    def rank_by_complementarity(
        self, candidates: list[str], existing_portfolio: list[str], pool: str
    ) -> list[MarginalICResult]:
        results = []
        for candidate in candidates:
            result = self.mci_calculator.marginal_ic_contribution(
                candidate, existing_portfolio, pool
            )
            results.append(result)
        results.sort(key=lambda r: r.marginal_ic, reverse=True)
        return results

    def select_uncorrelated_set(
        self, factors: list[str], pool: str, max_corr: float = 0.3, n_select: int = 5
    ) -> list[str]:
        selected = []
        for factor in factors:
            if len(selected) >= n_select:
                break
            max_corr_with_selected = 0.0
            for sf in selected:
                corr = self.mci_calculator._factor_pair_correlation(factor, sf, pool)
                max_corr_with_selected = max(max_corr_with_selected, abs(corr))
            if max_corr_with_selected <= max_corr:
                selected.append(factor)
        return selected
