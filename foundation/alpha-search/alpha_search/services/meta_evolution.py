"""Meta-evolution strategy selector — adaptive strategy based on trajectory.

Ported from XTQuant QuantaAlpha: orchestration/src/ai_runtime/agent/meta_evolution.py

W2 update: select_strategy now accepts an optional `insights` argument
(list of dicts from MinerKB.insights table). Insights from the data-driven
KB bias the decision tree before the heuristic-only branches run.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from alpha_search.services.trajectory import TrajectoryMetrics

logger = logging.getLogger(__name__)


class EvolutionStrategy(Enum):
    EXPLOIT = "exploit"        # Refine current best via targeted mutation
    EXPLORE = "explore"        # Try completely different approach
    RECOMBINE = "recombine"    # Crossover from historical high-scorers
    SIMPLIFY = "simplify"      # Reduce complexity


INSIGHT_CONFIDENCE_THRESHOLD = 0.7
INSIGHT_MIN_EVIDENCE = 3


@dataclass
class InsightSignal:
    """A condensed view of an `insights` row used by select_strategy."""

    insight_type: str
    key: str
    confidence: float
    evidence_count: int = 1
    value: str = ""

    @classmethod
    def from_row(cls, row: dict) -> "InsightSignal":
        return cls(
            insight_type=row.get("insight_type", ""),
            key=row.get("key", ""),
            confidence=float(row.get("confidence", 0.0) or 0.0),
            evidence_count=int(row.get("evidence_count", 1) or 1),
            value=str(row.get("value", "")),
        )

    def is_strong(self, min_confidence: float = INSIGHT_CONFIDENCE_THRESHOLD,
                  min_evidence: int = INSIGHT_MIN_EVIDENCE) -> bool:
        return self.confidence >= min_confidence and self.evidence_count >= min_evidence


def _strong_by_type(insights: list[InsightSignal], insight_type: str) -> list[InsightSignal]:
    return [i for i in insights if i.insight_type == insight_type and i.is_strong()]


def _insight_buckets(insights: list[InsightSignal]) -> dict[str, list[InsightSignal]]:
    """Group strong insights by type for fast lookup."""
    return {
        "top": _strong_by_type(insights, "top_operator"),
        "weak": _strong_by_type(insights, "weak_operator"),
        "anti": _strong_by_type(insights, "anti_pattern"),
        "effective": _strong_by_type(insights, "effective_pattern"),
        "source": _strong_by_type(insights, "source_effectiveness"),
    }


def select_strategy(
    metrics: TrajectoryMetrics,
    current_score: float,
    nesting_depth: int = 0,
    insights: Optional[list[dict | InsightSignal]] = None,
) -> EvolutionStrategy:
    """Select evolution strategy based on trajectory + KB insights.

    Decision tree (ordered by priority):
       Insight-driven overrides (run before heuristics):
       I1. Anti-pattern with high confidence → force EXPLORE (avoid the trap)
       I2. Weak-operator high confidence + best_score < 50 → force EXPLORE
           (current best is in a known-weak family, pivot)
       I3. Top-operator high confidence + medium score → bias EXPLOIT
           (continue mining the strong family)
       I4. Strong effective_pattern → bias EXPLOIT in stable regime

       Heuristic fallback (unchanged):
       1.  Complexity too high → SIMPLIFY
       2.  High score + low diversity → EXPLOIT
       3.  Plateaued → RECOMBINE
       4.  Low score + early → EXPLORE
       5.  High diversity + not converging → EXPLORE
       6.  Medium score + stable → EXPLOIT
       7.  Score gap → RECOMBINE
       8.  Default → EXPLOIT
    """
    n = metrics.num_iterations
    diversity = metrics.exploration_diversity
    convergence = metrics.convergence_rate
    stability = metrics.stability_score
    declines = metrics.consecutive_declines

    # 0. Hard constraint: complexity too high → SIMPLIFY (always wins)
    if nesting_depth > 8:
        logger.info(f"[meta_evolution] strategy=SIMPLIFY (nesting={nesting_depth})")
        return EvolutionStrategy.SIMPLIFY

    # ── Insight layer ──────────────────────────────────────────────
    if insights:
        if isinstance(insights[0], dict):
            signals = [InsightSignal.from_row(i) for i in insights]
        else:
            signals = list(insights)
        buckets = _insight_buckets(signals)

        # I1. Anti-pattern (e.g. single_signal_no_nonlinear) → force EXPLORE
        if buckets["anti"] and current_score < 60:
            keys = ",".join(i.key for i in buckets["anti"][:3])
            logger.info(
                f"[meta_evolution] strategy=EXPLORE (insight:anti_pattern {keys})"
            )
            return EvolutionStrategy.EXPLORE

        # I2. Weak operator + low best_score → force EXPLORE (pivot away)
        if buckets["weak"] and metrics.best_score < 50:
            keys = ",".join(i.key for i in buckets["weak"][:3])
            logger.info(
                f"[meta_evolution] strategy=EXPLORE (insight:weak_op {keys}, best={metrics.best_score})"
            )
            return EvolutionStrategy.EXPLORE

        # I3/I4. Top operator OR effective_pattern + medium score → EXPLOIT
        if (buckets["top"] or buckets["effective"]) and 30 <= current_score < 60:
            label = "top_op" if buckets["top"] else "effective_pattern"
            keys = ",".join(
                (i.key for i in (buckets["top"] or buckets["effective"])[:3])
            )
            logger.info(
                f"[meta_evolution] strategy=EXPLOIT (insight:{label} {keys}, score={current_score})"
            )
            return EvolutionStrategy.EXPLOIT

    # 2. High score + converging → refine
    if current_score >= 60 and diversity < 0.3:
        logger.info(f"[meta_evolution] strategy=EXPLOIT (score={current_score}, diversity={diversity})")
        return EvolutionStrategy.EXPLOIT

    # 3. Plateaued → recombine from history
    if declines >= 2 and n >= 3:
        logger.info(f"[meta_evolution] strategy=RECOMBINE (declines={declines}, n={n})")
        return EvolutionStrategy.RECOMBINE

    # 4. Low score + early → explore new directions
    if current_score < 30 and n <= 3:
        logger.info(f"[meta_evolution] strategy=EXPLORE (score={current_score}, n={n})")
        return EvolutionStrategy.EXPLORE

    # 5. High diversity + not converging → explore
    if diversity > 0.6 and convergence < 0.4:
        logger.info(f"[meta_evolution] strategy=EXPLORE (diversity={diversity}, convergence={convergence})")
        return EvolutionStrategy.EXPLORE

    # 6. Medium score + stable → exploit
    if 30 <= current_score < 60 and stability > 0.6:
        logger.info(f"[meta_evolution] strategy=EXPLOIT (score={current_score}, stability={stability})")
        return EvolutionStrategy.EXPLOIT

    # 7. Score gap between current and best → recombine
    if metrics.best_score - current_score > 20 and n >= 2:
        logger.info(f"[meta_evolution] strategy=RECOMBINE (gap={metrics.best_score - current_score})")
        return EvolutionStrategy.RECOMBINE

    # Default
    logger.info("[meta_evolution] strategy=EXPLOIT (default)")
    return EvolutionStrategy.EXPLOIT


def get_insights_for_decision(miner_kb, top_n: int = 10) -> list[dict]:
    """Fetch insights rows for use with select_strategy.

    Accepts either a MinerKB instance (has ._conn attr) or a raw
    sqlite3.Connection. Returns rows ordered by confidence DESC.

    Caller should pass directly:
        select_strategy(metrics, score, nesting, insights=get_insights_for_decision(kb))
    """
    if miner_kb is None:
        return []
    try:
        conn = getattr(miner_kb, "_conn", miner_kb)
        rows = conn.execute(
            "SELECT insight_type, key, value, confidence, evidence_count "
            "FROM insights ORDER BY confidence DESC LIMIT ?",
            (top_n,),
        ).fetchall()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.warning(f"[meta_evolution] failed to fetch insights: {e}")
        return []
