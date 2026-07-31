"""Search strategy decision tree — formalizes which search engine to use when.

Based on the research methodology derived from 40+ directions, this module
provides a decision tree that maps hypothesis characteristics to the optimal
search strategy (MCTS, GA, Diff, QuickEval, or Smart).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SearchEngineType(Enum):
    QUICK_EVAL = "quick"
    MCTS = "mcts"
    GA = "ga"
    DIFF = "diff"
    SMART = "smart"


@dataclass
class SearchStrategy:
    """A complete search strategy specification.

    Encodes not just which engine to use, but how to configure it
    based on the hypothesis type and evidence level.
    """
    engine_type: SearchEngineType
    priority: int = 0  # higher = try first
    budget: int = 200
    max_runtime_seconds: float = 0
    seed_strategy: str = "default"  # default | from_hypothesis | from_previous
    operators: list[str] = field(default_factory=list)
    required_fields: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def quick_eval(cls, **kwargs: Any) -> SearchStrategy:
        return cls(engine_type=SearchEngineType.QUICK_EVAL, priority=0, **kwargs)

    @classmethod
    def mcts(cls, budget: int = 200, **kwargs: Any) -> SearchStrategy:
        return cls(engine_type=SearchEngineType.MCTS, priority=1, budget=budget, **kwargs)

    @classmethod
    def ga(cls, budget: int = 200, **kwargs: Any) -> SearchStrategy:
        return cls(engine_type=SearchEngineType.GA, priority=2, budget=budget, **kwargs)

    @classmethod
    def diff(cls, budget: int = 200, **kwargs: Any) -> SearchStrategy:
        return cls(engine_type=SearchEngineType.DIFF, priority=3, budget=budget, **kwargs)

    @classmethod
    def smart(cls, budget: int = 400, **kwargs: Any) -> SearchStrategy:
        return cls(engine_type=SearchEngineType.SMART, priority=0, budget=budget, **kwargs)


class SearchStrategyDecisionTree:
    """Decision tree for selecting search strategy based on hypothesis characteristics.

    Rules:
    - Evidence level 5 (proven): QuickEval on known seeds → MCTS refinement
    - Evidence level 4 (strong): Smart pipeline (all engines, chained)
    - Evidence level 3 (moderate): MCTS + GA (skip diff for speed)
    - Evidence level 2 (weak): MCTS only, conservative budget
    - Evidence level 1 (speculative): QuickEval only, minimal budget
    - Calendar/event hypotheses: QuickEval only (no search needed)
    - Fundamental hypotheses: GA preferred (better at combining fields)
    - Regime-conditioned: MCTS with regime-aware config
    """

    @staticmethod
    def for_evidence_level(level: int) -> SearchStrategy:
        """Return the default strategy for a given evidence level (1-5)."""
        if level >= 5:
            return SearchStrategy.smart(budget=400)
        elif level == 4:
            return SearchStrategy.smart(budget=300)
        elif level == 3:
            return SearchStrategy.mcts(budget=200)
        elif level == 2:
            return SearchStrategy.mcts(budget=100)
        else:
            return SearchStrategy.quick_eval()

    @staticmethod
    def for_category(category_name: str, evidence_level: int = 3) -> list[SearchStrategy]:
        """Return ordered list of strategies for a factor category.

        Returns multiple strategies in priority order. The caller should
        try each in sequence until one produces acceptable results.
        """
        strategies: list[SearchStrategy] = []

        # Calendar and event-driven: no search needed, just evaluate
        if category_name in ("calendar", "event_driven"):
            strategies.append(SearchStrategy.quick_eval(budget=50))
            return strategies

        # Fundamental: GA excels at combining fundamental fields
        if category_name == "fundamental":
            strategies.append(SearchStrategy.ga(budget=300))
            if evidence_level >= 4:
                strategies.append(SearchStrategy.mcts(budget=200))
            return strategies

        # Capital flow: similar to fundamental
        if category_name == "capital_flow":
            strategies.append(SearchStrategy.ga(budget=200))
            strategies.append(SearchStrategy.mcts(budget=200))
            return strategies

        # Volatility: MCTS works well for volatility expressions
        if category_name == "volatility":
            strategies.append(SearchStrategy.mcts(budget=300))
            if evidence_level >= 4:
                strategies.append(SearchStrategy.diff(budget=200))
            return strategies

        # Momentum/reversal: MCTS + Diff
        if category_name in ("price_momentum", "price_reversal"):
            strategies.append(SearchStrategy.mcts(budget=200))
            if evidence_level >= 4:
                strategies.append(SearchStrategy.diff(budget=200))
            return strategies

        # VWAP: QuickEval + MCTS
        if category_name == "vwap":
            strategies.append(SearchStrategy.quick_eval())
            strategies.append(SearchStrategy.mcts(budget=150))
            return strategies

        # Default: smart pipeline
        strategies.append(SearchStrategy.smart(budget=200))
        return strategies

    @staticmethod
    def should_use_llm(evidence_level: int, category_name: str) -> bool:
        """Whether to use LLM-based hypothesis translation for this direction."""
        # Always use LLM for low-evidence directions to explore broadly
        if evidence_level <= 2:
            return True
        # Use LLM for complex categories that benefit from semantic understanding
        if category_name in ("fundamental", "capital_flow", "composite", "regime_conditioned"):
            return True
        # For proven directions, use keyword matching (faster, deterministic)
        return False

    @staticmethod
    def should_use_regime_adaptive(category_name: str) -> bool:
        """Whether to apply regime-adaptive evaluation for this category."""
        return category_name in (
            "price_momentum",  # Momentum works in bull, fails in bear
            "price_reversal",  # Reversal works in bear, fails in bull
            "volatility",      # Low vol works in bear, underperforms in bull
            "regime_conditioned",
        )
