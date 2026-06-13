"""Meta-evolution strategy selector — adaptive strategy based on trajectory.

Ported from XTQuant QuantaAlpha: orchestration/src/ai_runtime/agent/meta_evolution.py

Re-exports pure types and functions from qsearch.lib._evolution.
The get_insights_for_decision function (DB-dependent) remains here.
"""

import logging

from qsearch.lib._evolution import (
    EvolutionStrategy,
    InsightSignal,
    INSIGHT_CONFIDENCE_THRESHOLD,
    INSIGHT_MIN_EVIDENCE,
    select_strategy,
)

logger = logging.getLogger(__name__)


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
