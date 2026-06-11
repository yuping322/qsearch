"""Family-level failure counter — aggregates per-(operator_family, universe)
attempt counts and emits blacklists when an exhaust threshold is hit.

A family is "blacklisted" when it accumulates `min_attempts`+ failed
attempts without crossing the success threshold. The LLM uses the
blacklist to pivot away from exhausted directions before wasting compute.

Two data sources are merged:
  1. MinerKB.factors where status indicates failure (or is_dead_branch=1)
  2. docs/knowledge/failures/*.md (markdown KB) — the human/agent-written
     layer captured by KBFailureWriter

This dual aggregation is the W3 follow-through of W1's
`KnowledgeLoader.get_blacklisted_families`: it lifts the same logic
from markdown-only to markdown + production DB.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass

from qsearch.pipeline.knowledge_loader import (
    FAMILY_TO_OPERATORS,
    KnowledgeLoader,
    extract_operator_family,
)

logger = logging.getLogger(__name__)


_OPERATOR_TO_FAMILIES: dict[str, list[str]] = {}
for _fam, _ops in FAMILY_TO_OPERATORS.items():
    for _op in _ops:
        _OPERATOR_TO_FAMILIES.setdefault(_op, []).append(_fam)


@dataclass
class FamilyFailureSummary:
    family: str
    universe: str
    attempts: int
    successes: int
    is_blacklisted: bool


class FamilyFailureCounter:
    """Aggregate family-level failure counts from MinerKB + markdown KB."""

    FAILED_STATUSES = ("score_error", "scored_below_threshold", "batch_failed")
    SUCCESS_STATUSES = ("backtested",)
    DEFAULT_MIN_ATTEMPTS = 5
    DEFAULT_MIN_SUCCESS_RATE = 0.10  # 10% — below this counts as exhausted

    def __init__(
        self,
        miner_conn: sqlite3.Connection | None = None,
        kb_loader: KnowledgeLoader | None = None,
        min_attempts: int = DEFAULT_MIN_ATTEMPTS,
    ):
        self._miner_conn = miner_conn
        self._kb_loader = kb_loader or KnowledgeLoader()
        self._min_attempts = min_attempts

    # ── MinerKB aggregation ────────────────────────────────────────

    def _aggregate_from_miner(self) -> dict[tuple[str, str], dict]:
        """Return {(family, universe): {"attempts": n, "successes": n}} from MinerKB."""
        if self._miner_conn is None:
            return {}
        agg: dict[tuple[str, str], dict] = {}
        placeholders_failed = ",".join("?" * len(self.FAILED_STATUSES))
        placeholders_ok = ",".join("?" * len(self.SUCCESS_STATUSES))

        failed_rows = self._miner_conn.execute(
            f"SELECT operator_set, universe FROM factors "
            f"WHERE status IN ({placeholders_failed}) "
            f"AND operator_set IS NOT NULL AND operator_set != '[]'",
            self.FAILED_STATUSES,
        ).fetchall()
        for r in failed_rows:
            try:
                ops = json.loads(r["operator_set"] or "[]")
            except (json.JSONDecodeError, TypeError):
                continue
            fams = self._ops_to_families(ops)
            universe = r["universe"] or "csi500"
            for fam in fams:
                key = (fam, universe)
                bucket = agg.setdefault(key, {"attempts": 0, "successes": 0})
                bucket["attempts"] += 1

        success_rows = self._miner_conn.execute(
            f"SELECT operator_set, universe FROM factors "
            f"WHERE status IN ({placeholders_ok}) "
            f"AND operator_set IS NOT NULL AND operator_set != '[]'",
            self.SUCCESS_STATUSES,
        ).fetchall()
        for r in success_rows:
            try:
                ops = json.loads(r["operator_set"] or "[]")
            except (json.JSONDecodeError, TypeError):
                continue
            fams = self._ops_to_families(ops)
            universe = r["universe"] or "csi500"
            for fam in fams:
                key = (fam, universe)
                bucket = agg.setdefault(key, {"attempts": 0, "successes": 0})
                bucket["successes"] += 1

        return agg

    # ── markdown KB aggregation (W1) ────────────────────────────────

    def _aggregate_from_markdown(self) -> dict[tuple[str, str], dict]:
        """Return {(family, universe): {"attempts": n, "successes": 0}} from KBFailure files.

        Markdown KB only records failures (no successes) — that asymmetry
        is intentional: KBFailure entries ARE the failure record.
        """
        agg: dict[tuple[str, str], dict] = {}
        kb = self._kb_loader.load_all()
        for fl in kb.failures:
            for fam in fl.operator_family or []:
                key = (fam, fl.universe or "csi500")
                bucket = agg.setdefault(key, {"attempts": 0, "successes": 0})
                bucket["attempts"] += max(1, fl.attempts)
        return agg

    # ── public read API ────────────────────────────────────────────

    def get_summaries(self) -> list[FamilyFailureSummary]:
        """Return per-(family, universe) summary, sorted by attempts DESC."""
        merged: dict[tuple[str, str], dict] = {}
        for src in (self._aggregate_from_miner(), self._aggregate_from_markdown()):
            for k, v in src.items():
                bucket = merged.setdefault(k, {"attempts": 0, "successes": 0})
                bucket["attempts"] += v["attempts"]
                bucket["successes"] += v["successes"]

        out: list[FamilyFailureSummary] = []
        for (fam, univ), v in merged.items():
            attempts = v["attempts"]
            successes = v["successes"]
            is_blacklisted = (
                attempts >= self._min_attempts
                and (successes / max(attempts, 1)) < self.DEFAULT_MIN_SUCCESS_RATE
            )
            out.append(
                FamilyFailureSummary(
                    family=fam,
                    universe=univ,
                    attempts=attempts,
                    successes=successes,
                    is_blacklisted=is_blacklisted,
                )
            )
        out.sort(key=lambda s: s.attempts, reverse=True)
        return out

    def get_blacklist(self) -> set[tuple[str, str]]:
        """Return set of (family, universe) tuples currently blacklisted."""
        return {
            (s.family, s.universe) for s in self.get_summaries() if s.is_blacklisted
        }

    def is_blacklisted(self, family: str, universe: str = "csi500") -> bool:
        return (family, universe) in self.get_blacklist()

    def get_recent_failures(
        self, family: str, universe: str = "csi500", limit: int = 5
    ) -> list[str]:
        """Return up to `limit` most recent expressions that failed in this family.

        Reads from markdown KB only (MinerKB doesn't store full expression
        history in a query-friendly way for "recent failed expressions").
        """
        return [
            fl.content
            for fl in self._kb_loader.get_failures_for_family(family, top_n=limit)
            if (fl.universe or "csi500") == universe
        ]

    # ── helpers ────────────────────────────────────────────────────

    @staticmethod
    def _ops_to_families(ops: list[str]) -> list[str]:
        families: list[str] = []
        seen: set[str] = set()
        for op in ops:
            for fam in _OPERATOR_TO_FAMILIES.get(op, []):
                if fam not in seen:
                    families.append(fam)
                    seen.add(fam)
        return families

    @staticmethod
    def families_for_expression(expression: str) -> list[str]:
        """Public re-export of `extract_operator_family` for callers that
        only need the family list (used by exploration prompt builders)."""
        return extract_operator_family(expression)
