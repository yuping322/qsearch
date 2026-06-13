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

Architecture note: This module reads markdown KB files directly instead of
depending on pipeline.knowledge_loader.KnowledgeLoader, because
services/offline/ is below pipeline/ in the layered architecture and must
not import from it.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
from dataclasses import dataclass

from qsearch.core.operators import FAMILY_TO_OPERATORS, extract_operator_family
from qsearch.core._kb_types import KBFailure

logger = logging.getLogger(__name__)


_OPERATOR_TO_FAMILIES: dict[str, list[str]] = {}
for _fam, _ops in FAMILY_TO_OPERATORS.items():
    for _op in _ops:
        _OPERATOR_TO_FAMILIES.setdefault(_op, []).append(_fam)


# ── KB directory ────────────────────────────────────────────────

_KB_DIR = os.environ.get(
    "QUANTGPT_KB_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "docs", "knowledge",
    ),
)


# ── Inline markdown KB reader (no KnowledgeLoader dependency) ────

def _parse_frontmatter(content: str) -> dict:
    """Extract YAML-like frontmatter from a markdown file."""
    meta = {}
    lines = content.split("\n")
    if lines and lines[0].strip() == "---":
        for line in lines[1:]:
            if line.strip() == "---":
                break
            if ":" in line:
                k, _, v = line.partition(":")
                meta[k.strip()] = v.strip()
    return meta


def _strip_frontmatter(content: str) -> str:
    """Extract body content after frontmatter (strip YAML block)."""
    lines = content.split("\n")
    if lines and lines[0].strip() == "---":
        for i, line in enumerate(lines[1:], 1):
            if line.strip() == "---":
                body = "\n".join(lines[i + 1:]).strip()
                return body if body else content
    return content.strip()


def _parse_failure(meta: dict) -> KBFailure:
    """Build a KBFailure from frontmatter, auto-filling operator_family from expression."""
    op_fam_raw = meta.get("operator_family", "")
    if op_fam_raw:
        operator_family = [s.strip() for s in op_fam_raw.split(",") if s.strip()]
    else:
        operator_family = []

    if not operator_family and meta.get("expression"):
        operator_family = extract_operator_family(meta["expression"])

    neutralization = meta.get("neutralization") or None
    if neutralization in ("", "none", "None"):
        neutralization = None

    ic_raw = meta.get("ic_observed", "")
    ic_observed: float | None
    try:
        ic_observed = float(ic_raw) if ic_raw not in ("", None) else None
    except (ValueError, TypeError):
        ic_observed = None

    attempts_raw = meta.get("attempts", "1")
    try:
        attempts = int(attempts_raw)
    except (ValueError, TypeError):
        attempts = 1

    window_raw = meta.get("failure_window", "")
    failure_window: tuple[str, str] | None = None
    if window_raw and ".." in window_raw:
        parts = window_raw.split("..", 1)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            failure_window = (parts[0].strip(), parts[1].strip())

    severity = meta.get("severity", "parametric")
    if severity not in ("structural", "parametric"):
        severity = "parametric"

    return KBFailure(
        name=meta.get("name", ""),
        content=meta.get("content", ""),
        reason=meta.get("reason", ""),
        date=meta.get("date", ""),
        operator_family=operator_family,
        neutralization=neutralization,
        universe=meta.get("universe", "csi500") or "csi500",
        attempts=attempts,
        ic_observed=ic_observed,
        failure_window=failure_window,
        severity=severity,
    )


def _load_failures_from_markdown(kb_dir: str | None = None) -> list[KBFailure]:
    """Read all failure markdown files from ``kb_dir/failures/``.

    Mirrors the relevant subset of ``KnowledgeLoader._load_markdown_files``
    + ``KnowledgeLoader.load_all`` failure parsing, without pulling in the
    full KnowledgeLoader dependency.
    """
    failures_dir = os.path.join(kb_dir or _KB_DIR, "failures")
    if not os.path.isdir(failures_dir):
        return []

    failures: list[KBFailure] = []
    pattern = os.path.join(failures_dir, "**", "*.md")
    for fp in sorted(glob.glob(pattern, recursive=True)):
        try:
            with open(fp, "r") as f:
                content = f.read()
            name = os.path.splitext(os.path.basename(fp))[0]
            meta = _parse_frontmatter(content)
            meta["name"] = name
            meta["content"] = _strip_frontmatter(content)
            failures.append(_parse_failure(meta))
        except Exception as e:
            logger.warning(f"Failed to load KB failure file {fp}: {e}")
    return failures


def _get_failures_for_family(
    family: str, top_n: int = 5, kb_dir: str | None = None,
) -> list[KBFailure]:
    """Return recent failures whose operator_family contains ``family``."""
    failures = _load_failures_from_markdown(kb_dir)
    matches = [f for f in failures if family in (f.operator_family or [])]
    matches.sort(key=lambda f: f.date, reverse=True)
    return matches[:top_n]


# ── FamilyFailureCounter ────────────────────────────────────────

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
        kb_dir: str | None = None,
        min_attempts: int = DEFAULT_MIN_ATTEMPTS,
    ):
        self._miner_conn = miner_conn
        self._kb_dir = kb_dir or _KB_DIR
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
        failures = _load_failures_from_markdown(self._kb_dir)
        for fl in failures:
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
            for fl in _get_failures_for_family(family, top_n=limit, kb_dir=self._kb_dir)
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
