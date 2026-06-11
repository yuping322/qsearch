"""SmartSearchEngine — adapter wrapping SmartPipeline into ResearchLoop's duck-typed interface.

The :class:`ResearchLoop` expects a search engine exposing ``run(config: dict) -> dict``
with keys ``factor_ids``, ``best_factor_id``, ``best_metrics``, ``results``. This module
bridges that contract to the full ``SmartPipeline`` (themed MCTS + GA + DiffSearch).

Usage::

    from qsearch.pipeline.context import PipelineContext, PipelineConfig
    cfg = PipelineConfig(mode="research", ...)
    ctx = PipelineContext(cfg)
    engine = SmartSearchEngine(ctx)
    output = engine.run({
        "search_type": "mcts",
        "pool": "csi500",
        "horizon": 20,
        "operators": ["rank", "ts_mean", ...],
    })
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class SmartSearchEngine:
    """Wraps SmartPipeline for use inside :class:`ResearchLoop`.

    On first ``.run()`` call, executes the full SmartPipeline (P0–P6) and
    caches results.  Subsequent calls (e.g. for different hypotheses within
    the same session) reuse the cached results.

    P6 (LLM Gate + Validation Gate + KB Writeback) runs as normal inside the
    pipeline — it is non-destructive (writes KB files) and does not interfere
    with ResearchLoop's own evaluation/persistence layer (HypothesisEvaluator,
    KnowledgeGraph).
    """

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self._pipeline: Any = None

    def run(self, config: dict) -> dict:
        pool = str(config.get("pool", ""))
        horizon = int(config.get("horizon", 5))
        operators = list(config.get("operators", []))
        iterations = int(config.get("iterations", 200))

        logger.info(
            "  SmartSearchEngine: pool=%s horizon=%d iters=%d ops=%d",
            pool, horizon, iterations, len(operators),
        )

        if self._pipeline is None:
            from qsearch.pipeline.smart_pipeline import SmartPipeline

            sp = SmartPipeline(self.ctx)
            sp.run()
            self._pipeline = sp

        return self._extract_results()

    def _extract_results(self) -> dict:
        sp = self._pipeline
        if not sp or not sp.theme_results:
            logger.warning("SmartSearchEngine: no theme results available")
            return self._empty_result()

        all_entries: list[Any] = []
        for entries in sp.theme_results.values():
            all_entries.extend(entries)

        all_entries.sort(
            key=lambda e: abs((getattr(e, "metrics", None) or {}).get("rank_ic", 0)),
            reverse=True,
        )

        factor_ids: list[str] = []
        results: list[dict[str, Any]] = []
        for e in all_entries:
            fid = getattr(e, "expression", None) or getattr(e, "entry_id", "") or str(getattr(e, "id", ""))
            if not fid:
                continue
            factor_ids.append(fid)
            metrics = dict(getattr(e, "metrics", None) or {})
            results.append({
                "factor_id": fid,
                **metrics,
            })

        if not results:
            return self._empty_result()

        return {
            "factor_ids": factor_ids,
            "best_factor_id": factor_ids[0],
            "best_metrics": results[0],
            "results": results,
        }

    @staticmethod
    def _empty_result() -> dict:
        return {
            "factor_ids": [],
            "best_factor_id": None,
            "best_metrics": {},
            "results": [],
        }
