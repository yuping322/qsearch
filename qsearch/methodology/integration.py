"""Methodology integration — bridges the methodology package with the pipeline.

Provides:
- `MethodologyRouter`: maps hypothesis → search strategy → engine config
- `MethodologyGate`: applies evaluation protocol stages to factor candidates
- `PortfolioAdvisor`: recommends portfolio construction based on evidence

Usage::

    from qsearch.methodology.integration import MethodologyRouter

    router = MethodologyRouter()
    strategy = router.select_strategy(
        hypothesis="VWAP回归产生Alpha",
        evidence_level=5,
        category="vwap",
    )
    # strategy.engine_type, strategy.budget, strategy.operators, ...
"""

from __future__ import annotations

import logging
from typing import Any

from qsearch.methodology.taxonomy import FactorTaxonomy, FactorCategory
from qsearch.methodology.search_strategy import (
    SearchStrategy, SearchStrategyDecisionTree, SearchEngineType,
)
from qsearch.methodology.evaluation_protocol import (
    EvaluationProtocol, EvaluationStage, StageThreshold,
)
from qsearch.methodology.portfolio_methodology import (
    PortfolioMethodology, PortfolioMethodologyBuilder, AllocationMethod,
)

logger = logging.getLogger(__name__)


class MethodologyRouter:
    """Maps research directions to concrete search configurations.

    Uses the taxonomy + search strategy decision tree to produce
    strategy objects that the pipeline can use directly.
    """

    def __init__(self, taxonomy: FactorTaxonomy | None = None) -> None:
        self.taxonomy = taxonomy or FactorTaxonomy.create_default()

    def select_strategy(
        self,
        hypothesis: str = "",
        evidence_level: int = 3,
        category: str = "",
        pool: str = "csi500",
        horizon: int = 5,
    ) -> SearchStrategy:
        """Select the optimal search strategy for a hypothesis.

        Uses the decision tree, with category-specific overrides.
        """
        return SearchStrategyDecisionTree.for_evidence_level(evidence_level)

    def to_search_config(
        self,
        strategy: SearchStrategy,
        pool: str = "csi500",
        horizon: int = 5,
        seed_templates: list[str] | None = None,
        operators: list[str] | None = None,
        required_fields: list[str] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Convert a SearchStrategy to a config dict for pipeline phases.

        Returns a dict compatible with PipelineConfig override semantics:
        - ``search_type`` → maps to engine type
        - ``budget`` → maps to iteration budget
        - ``pool``, ``horizon`` → data scope
        """
        return {
            "search_type": strategy.engine_type.value,
            "pool": pool,
            "horizon": horizon,
            "budget": strategy.budget,
            "max_runtime_seconds": strategy.max_runtime_seconds,
            "seed_templates": seed_templates or strategy.seed_strategy,
            "operators": operators or strategy.operators,
            "required_fields": required_fields or strategy.required_fields,
            "extra": {**strategy.extra, **extra},
        }

    def get_engine_priority(self, category: str, evidence_level: int) -> list[SearchStrategy]:
        """Get ordered list of search strategies for a category."""
        return SearchStrategyDecisionTree.for_category(category, evidence_level)

    def should_use_llm(self, category: str, evidence_level: int) -> bool:
        return SearchStrategyDecisionTree.should_use_llm(evidence_level, category)

    def should_use_regime_adaptive(self, category: str) -> bool:
        return SearchStrategyDecisionTree.should_use_regime_adaptive(category)

    def get_orthogonal_capacity(self, category: str) -> int:
        """Return max orthogonal factors for a category."""
        try:
            cat = FactorCategory(category)
            return self.taxonomy.max_orthogonal_factors(cat)
        except (ValueError, KeyError):
            return 1

    def total_orthogonal_capacity(self) -> int:
        return self.taxonomy.total_orthogonal_capacity()


class MethodologyGate:
    """Applies the evaluation protocol to factor candidates.

    Wraps the EvaluationProtocol with pipeline-friendly methods.
    """

    def __init__(self) -> None:
        self.protocol = EvaluationProtocol()

    def get_required_stages(self, evidence_level: int) -> list[EvaluationStage]:
        return self.protocol.get_required_stages(evidence_level)

    def check_stage(
        self,
        stage: EvaluationStage,
        metrics: dict[str, Any],
        n_stocks: int | None = None,
    ) -> tuple[bool, str]:
        """Check if metrics pass a given evaluation stage.

        Returns (passed, reason).
        """
        thresholds = self.protocol.get_thresholds(stage)

        # Apply pool-size adaptive thresholds for L0
        if stage == EvaluationStage.L0_QUICK and n_stocks is not None:
            from qsearch.core.thresholds import adjusted_ir_threshold
            effective_ir = adjusted_ir_threshold(n_stocks, thresholds.ic_ir_min)
            thresholds = StageThreshold(
                ic_min=thresholds.ic_min,
                ic_ir_min=effective_ir,
                sharpe_min=thresholds.sharpe_min,
                turnover_max=thresholds.turnover_max,
                min_data_days=thresholds.min_data_days,
            )

        return self.protocol.interpret_stage_result(stage, metrics, thresholds)

    def should_skip_stage(
        self,
        stage: EvaluationStage,
        evidence_level: int,
        category: str,
    ) -> bool:
        return self.protocol.should_skip_stage(stage, evidence_level, category)

    def rank_candidates(
        self,
        candidates: list[dict[str, Any]],
        stage: EvaluationStage = EvaluationStage.L1_FULL_IS,
    ) -> list[dict[str, Any]]:
        """Rank factor candidates by composite score for a given stage."""
        thresholds = self.protocol.get_thresholds(stage)

        def score(c: dict) -> float:
            ic = abs(c.get("rank_ic", 0) or 0)
            ir = abs(c.get("ic_ir", 0) or 0)
            sharpe = c.get("sharpe", 0) or 0
            turnover = c.get("turnover", 0) or 1.0

            # Composite: weighted sum of normalized metrics
            ic_score = min(1.0, ic / thresholds.ic_min) if thresholds.ic_min > 0 else 0
            ir_score = min(1.0, ir / thresholds.ic_ir_min) if thresholds.ic_ir_min > 0 else 0
            sharpe_score = min(1.0, sharpe / max(0.1, thresholds.sharpe_min))
            turnover_penalty = max(0, 1.0 - turnover / max(0.01, thresholds.turnover_max))

            return ic_score * 0.3 + ir_score * 0.3 + sharpe_score * 0.2 + turnover_penalty * 0.2

        return sorted(candidates, key=score, reverse=True)


class PortfolioAdvisor:
    """Recommends portfolio construction parameters based on research evidence."""

    def __init__(self) -> None:
        self.builder = PortfolioMethodologyBuilder()

    def for_evidence_level(self, level: int) -> PortfolioMethodology:
        return self.builder.for_evidence_level(level)

    def for_strategy_type(self, strategy: str) -> PortfolioMethodology:
        """Return methodology for a named strategy type."""
        mapping = {
            "low_vol": self.builder.low_vol_methodology,
            "momentum": self.builder.momentum_methodology,
            "regime_adaptive": self.builder.regime_adaptive_methodology,
        }
        builder_fn = mapping.get(strategy)
        if builder_fn:
            return builder_fn()
        return self.builder.for_evidence_level(3)

    def suggest_allocation(
        self,
        pools: list[str],
        method: AllocationMethod = AllocationMethod.VOL_PARITY,
    ) -> dict[str, float]:
        """Suggest allocation weights across pools."""
        n = len(pools)
        if n == 0:
            return {}
        if method == AllocationMethod.EQUAL_WEIGHT:
            weight = 1.0 / n
            return {p: weight for p in pools}
        # Default: use methodology's built-in allocation
        pm = PortfolioMethodology(allocation_method=method)
        return dict(pm.pool_allocation)
