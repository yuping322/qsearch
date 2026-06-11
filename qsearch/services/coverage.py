"""Operator coverage map — data-driven view of which (op_a, op_b) pairs
have been tried and how well they worked.

Replaces the hardcoded 'untried operator pairs' list in
`MinerKB.build_kb_context` (services/miner.py:683-696). The map is computed
on demand from the `factors.operator_set` JSON column in miner_kb.db.

Public API:
    OperatorCoverageMap(kb_conn).get_cold_pairs(min_attempts=0)
    OperatorCoverageMap(kb_conn).get_hot_pairs(top_n=10)
    OperatorCoverageMap(kb_conn).suggest_explore_pairs(n=5)

The class is read-only by design — it does not mutate the underlying DB.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from itertools import combinations

from qsearch.pipeline.knowledge_loader import FAMILY_TO_OPERATORS

logger = logging.getLogger(__name__)


_KNOWN_OPERATORS: set[str] = set()
for _ops in FAMILY_TO_OPERATORS.values():
    _KNOWN_OPERATORS.update(_ops)


@dataclass
class PairStats:
    """Aggregate stats for a (op_a, op_b) pair across all factors."""

    a: str
    b: str
    attempts: int
    avg_score: float
    avg_ic: float
    avg_ir: float

    @property
    def key(self) -> tuple[str, str]:
        a, b = self.a, self.b
        return (a, b) if a <= b else (b, a)

    def __str__(self) -> str:
        return f"({self.a}, {self.b}) attempts={self.attempts} avg_score={self.avg_score:.2f} avg_ic={self.avg_ic:+.4f}"


class OperatorCoverageMap:
    """Derive (operator pair) → stats from the miner_kb `factors` table.

    The map is computed on each call to keep the implementation simple.
    With 1k-10k factors this is microseconds; if it ever shows up in
    a profile, cache the result in `__init__` and add `invalidate()`.
    """

    def __init__(self, kb_conn: sqlite3.Connection):
        self._conn = kb_conn

    # ── raw aggregation ────────────────────────────────────────────

    def _all_pair_stats(self) -> dict[tuple[str, str], PairStats]:
        """Return (op_a, op_b) → PairStats for every pair that has been tried."""
        rows = self._conn.execute(
            "SELECT operator_set, score, ic_mean, ic_ir "
            "FROM factors "
            "WHERE operator_set IS NOT NULL "
            "AND operator_set != '[]'"
        ).fetchall()
        agg: dict[tuple[str, str], dict] = {}
        for r in rows:
            try:
                ops = json.loads(r["operator_set"] or "[]")
            except (json.JSONDecodeError, TypeError):
                continue
            if len(ops) < 2:
                continue
            score = r["score"] if r["score"] is not None else 0.0
            ic = r["ic_mean"] if r["ic_mean"] is not None else 0.0
            ir = r["ic_ir"] if r["ic_ir"] is not None else 0.0
            for a, b in combinations(ops, 2):
                key = tuple(sorted([a, b]))
                bucket = agg.setdefault(
                    key, {"attempts": 0, "score_sum": 0.0, "ic_sum": 0.0, "ir_sum": 0.0}
                )
                bucket["attempts"] += 1
                bucket["score_sum"] += score
                bucket["ic_sum"] += ic
                bucket["ir_sum"] += ir
        return {
            k: PairStats(
                a=k[0],
                b=k[1],
                attempts=v["attempts"],
                avg_score=v["score_sum"] / v["attempts"],
                avg_ic=v["ic_sum"] / v["attempts"],
                avg_ir=v["ir_sum"] / v["attempts"],
            )
            for k, v in agg.items()
        }

    def _tried_pairs(self) -> set[tuple[str, str]]:
        return set(self._all_pair_stats().keys())

    def _candidate_universe(self) -> set[str]:
        """Set of operators that COULD be paired. Default: known operators
        unioned with anything actually tried. Keeps the cold-pair search
        bounded while still flagging novel operators in new factor writes.
        """
        return _KNOWN_OPERATORS | {op for pair in self._tried_pairs() for op in pair}

    # ── public read API ────────────────────────────────────────────

    def get_cold_pairs(
        self, min_attempts: int = 0, limit: int | None = None
    ) -> list[tuple[str, str]]:
        """Return (op_a, op_b) pairs tried at most `min_attempts` times.

        `min_attempts=0` (default) returns pairs that have NEVER been tried.
        `min_attempts=2` returns under-explored pairs.
        """
        tried = self._all_pair_stats()
        tried_count: dict[tuple[str, str], int] = {k: v.attempts for k, v in tried.items()}
        universe = self._candidate_universe()
        cold: list[tuple[str, str]] = []
        for a, b in combinations(sorted(universe), 2):
            if tried_count.get((a, b), 0) <= min_attempts:
                cold.append((a, b))
        if limit is not None:
            cold = cold[:limit]
        return cold

    def get_hot_pairs(self, top_n: int = 10) -> list[PairStats]:
        """Return top-N pairs by avg_score, breaking ties by attempts."""
        stats = list(self._all_pair_stats().values())
        stats.sort(key=lambda s: (s.avg_score, s.attempts), reverse=True)
        return stats[:top_n]

    def suggest_explore_pairs(
        self, n: int = 5, min_attempts_threshold: int = 2
    ) -> list[tuple[str, str]]:
        """Return N pairs to try next, prioritizing cold-but-promising.

        Strategy:
          1. Take pairs tried < min_attempts_threshold times (cold).
          2. For each cold pair, compute a "neighborhood score": the avg
             score of pairs that share at least one operator with it.
          3. Sort cold pairs by neighborhood score DESC, return top-N.
        """
        all_stats = self._all_pair_stats()
        cold = self.get_cold_pairs(min_attempts=min_attempts_threshold, limit=None)
        if not cold:
            return []

        # Build neighbor-score lookup once
        neighbor_avg: dict[str, list[float]] = {}
        for ps in all_stats.values():
            neighbor_avg.setdefault(ps.a, []).append(ps.avg_score)
            neighbor_avg.setdefault(ps.b, []).append(ps.avg_score)

        def neighborhood_score(pair: tuple[str, str]) -> float:
            a_scores = neighbor_avg.get(pair[0], [])
            b_scores = neighbor_avg.get(pair[1], [])
            all_scores = a_scores + b_scores
            return sum(all_scores) / len(all_scores) if all_scores else 0.0

        cold.sort(key=neighborhood_score, reverse=True)
        return cold[:n]
