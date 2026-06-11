"""Hypothesis + Experiment dataclasses and HypothesisZoo (Research Loop side).

This module owns a dedicated SQLite database (`hypothesis_zoo.db`) that is
logically separate from `alpha_zoo.db` and `ger.db`. It implements the
hypothesis-driven research loop's "long-term memory" for investment hypotheses
and the experiments designed to test them.

Lifecycle for a Hypothesis:
    draft → approved → testing → confirmed | refuted | inconclusive
                                           (or "inconclusive" via timeout
                                            rollback if no experiment completed)

State-machine guarantees
------------------------
* ``update_status('confirmed' | 'refuted' | 'inconclusive', likelihood=...)``
  applies a Bayesian log-odds confidence update atomically with the
  status change, so a terminal row always carries a posterior confidence
  consistent with the verdict (no more "confidence=0.5" on confirmed
  rows).
* ``add()`` dedupes by statement similarity (threshold 0.95) so repeated
  AUTO: / LLM-spawned hypotheses collapse to a single row instead of
  accumulating 9× / 17× duplicates.
* Rollback on exception transitions to ``inconclusive`` (a terminal
  state) rather than ``approved`` (a non-terminal state), so a crashed
  experiment can't leave a row stuck in ``testing`` forever.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


# Threading helpers
#
# ``HypothesisZoo`` opens its SQLite connection with the default
# ``check_same_thread=True`` semantics, so concurrent writers from
# different threads will raise ``sqlite3.ProgrammingError: SQLite
# objects created in a thread can only be used in that same thread``
# without serialization. We guard every public mutator and the
# read methods with an instance-level RLock so that re-entrant
# helpers (e.g. ``add`` calling ``find_similar``) don't deadlock.
# The flag is an RLock rather than a plain Lock so nested calls
# (which are common: ``add`` → ``find_similar`` → ``list``) are
# safe.


# ── Dataclasses ────────────────────────────────────────────────

@dataclass
class Hypothesis:
    """A testable investment hypothesis.

    Attributes:
        id: Stable identifier (e.g. ``h_001``). Auto-generated when empty.
        statement: Natural-language claim, e.g. "低波动率在震荡市表现更优".
        prediction: What we expect to observe, e.g. "RankIC > 0.02, IC_IR > 0.3".
        test_conditions: Search context: ``{universe, horizon, regime, operators}``.
        expected_metrics: Hard success criteria, e.g. ``{rank_ic_min: 0.02}``.
        status: ``draft | approved | testing | confirmed | refuted | inconclusive | deprecated``.
        confidence: Belief score in ``[0, 1]``. Default 0.5. L6: this is a
            log-odds-updated Bayesian posterior over time, *not* a raw
            p-value. Each experiment with a real search engine contributes
            a multiplicative likelihood ratio (see
            :func:`qsearch.engine._hypothesis_evaluator._log_odds_update`):
            ``confirmed`` → ×3.0, ``refuted`` → ×0.25, ``inconclusive`` → ×1.0.
            Mock-engine runs do not update confidence.
        parent_id: The hypothesis this one derives from (``None`` for root).
        rationale: Investment logic, in free text.
        hypothesis_type: ``factor | regime_rule | selection_rule | meta_rule``.
        type_config: Type-specific configuration dict.
        created_at: ISO-8601 timestamp.
        updated_at: ISO-8601 timestamp.
    """

    id: str = ""
    statement: str = ""
    prediction: str = ""
    test_conditions: dict = field(default_factory=dict)
    expected_metrics: dict = field(default_factory=dict)
    status: str = "draft"
    confidence: float = 0.5
    parent_id: str | None = None
    rationale: str = ""
    hypothesis_type: str = "factor"
    type_config: dict = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    # L3: minimum-content rule. Enforced at the CLI layer
    # (``qsearch/pipeline/runner.py``); see ``is_valid_statement``.
    # We deliberately do NOT enforce this in ``__post_init__`` because
    # the test suite intentionally instantiates tiny hypotheses to
    # exercise similarity/summary edge cases.
    MIN_STATEMENT_LEN = 10

    @classmethod
    def is_valid_statement(cls, statement: str) -> bool:
        """True if ``statement`` is long enough and contains at least one letter."""
        s = (statement or "").strip()
        return len(s) >= cls.MIN_STATEMENT_LEN and any(c.isalpha() for c in s)


@dataclass
class Experiment:
    """A single factor-search experiment that tests a Hypothesis.

    Attributes:
        id: Stable identifier (e.g. ``e_001``). Auto-generated when empty.
        hypothesis_id: FK to :class:`Hypothesis`.
        search_type: ``mcts | ga | llm_agent | diff``.
        config_snapshot: Frozen copy of the search config used.
        factor_ids: List of AlphaZoo factor IDs produced by the search.
        best_factor_id: Top factor from this run.
        best_metrics: Aggregate metrics of the top factor.
        verdict: ``confirmed | refuted | inconclusive`` (or ``None`` until run).
        verdict_reasoning: Why this verdict was assigned (often LLM-generated).
        insights: Free-form list of takeaways for downstream consumers.
        created_at: ISO-8601 timestamp.
        completed_at: ISO-8601 timestamp (or ``None`` if still running).
    """

    id: str = ""
    hypothesis_id: str = ""
    search_type: str = "mcts"
    config_snapshot: dict = field(default_factory=dict)
    factor_ids: list[str] = field(default_factory=list)
    best_factor_id: str | None = None
    best_metrics: dict = field(default_factory=dict)
    verdict: str | None = None
    verdict_reasoning: str = ""
    insights: list[str] = field(default_factory=list)
    created_at: str = ""
    completed_at: str | None = None


# ── HypothesisZoo ──────────────────────────────────────────────


def _now_iso() -> str:
    """Return current time as ISO-8601 string with explicit UTC offset.

    ``datetime.utcnow()`` is deprecated in Python 3.12+; use the
    timezone-aware variant so persisted rows carry a clear tz.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _gen_id(prefix: str) -> str:
    """Generate a short id like ``h_3f9a2b1c``."""
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _next_sequential_id(conn: sqlite3.Connection, table: str, prefix: str) -> str:
    """Fallback id generator using ``max(id) + 1`` for human-readable ids."""
    cur = conn.execute(f"SELECT id FROM {table}")  # noqa: S608
    max_n = 0
    for row in cur.fetchall():
        try:
            n = int(row[0].split("_")[-1], 16) if "_" in row[0] else int(row[0])
        except ValueError:
            continue
        max_n = max(max_n, n)
    return f"{prefix}_{max_n + 1:04x}"


class HypothesisZoo:
    """Persistence layer for ``Hypothesis`` and ``Experiment`` records.

    Uses an independent SQLite database (default ``hypothesis_zoo.db``) with
    WAL journaling so that readers never block writers. All write operations
    are wrapped in try/except — failures are logged and re-raised so callers
    can decide whether to abort.
    """

    def __init__(self, db_path: str = "hypothesis_zoo.db") -> None:
        self.db_path = db_path
        # R21-BUG-01: serialize cross-thread access. SQLite is not
        # safe for concurrent execute() calls on a single connection
        # (writes interleave, cursor state collides). We also pass
        # ``check_same_thread=False`` so that the same connection can
        # be acquired from worker threads, then guard every public
        # method with an RLock so the execute() calls themselves are
        # serialized. We use an RLock (not a plain Lock) because
        # re-entrant calls — e.g. ``add`` → ``find_similar`` → ``list``
        # — are common and must not deadlock.
        self._lock = threading.RLock()
        # R21-BUG-02: explicit close flag so callers can detect
        # use-after-close. ``close()`` is also now idempotent (see
        # ``close()``). Mirrors the pattern in ``KnowledgeGraph``.
        self._closed: bool = False
        self._conn = sqlite3.connect(
            db_path,
            isolation_level=None,
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()
        logger.info("HypothesisZoo opened at %s", db_path)

    def _check_open(self) -> None:
        """Raise ``RuntimeError`` if the zoo has been closed.

        Defensive use-after-close guard. Mirrors ``KnowledgeGraph``.
        """
        if self._closed:
            raise RuntimeError(
                f"HypothesisZoo({self.db_path}) is closed; cannot perform "
                "operations on a closed SQLite connection."
            )

    # ── Schema ────────────────────────────────────────────────

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS hypotheses (
                id TEXT PRIMARY KEY,
                statement TEXT NOT NULL,
                prediction TEXT,
                test_conditions TEXT DEFAULT '{}',
                expected_metrics TEXT DEFAULT '{}',
                status TEXT DEFAULT 'draft',
                confidence REAL DEFAULT 0.5,
                parent_id TEXT,
                rationale TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                hypothesis_id TEXT NOT NULL REFERENCES hypotheses(id),
                search_type TEXT NOT NULL,
                config_snapshot TEXT DEFAULT '{}',
                factor_ids TEXT DEFAULT '[]',
                best_factor_id TEXT,
                best_metrics TEXT DEFAULT '{}',
                verdict TEXT,
                verdict_reasoning TEXT,
                insights TEXT DEFAULT '[]',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                completed_at TIMESTAMP
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_hyp_status ON hypotheses(status)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_exp_hyp ON experiments(hypothesis_id)"
        )
        self._migrate_schema()
        logger.debug("HypothesisZoo schema ensured")

    def _migrate_schema(self) -> None:
        """Idempotent migration adding multi-type hypothesis columns."""
        migrations = [
            ("hypothesis_type", "TEXT DEFAULT 'factor'"),
            ("type_config", "TEXT DEFAULT '{}'"),
        ]
        for col, col_type in migrations:
            try:
                self._conn.execute(
                    f"ALTER TABLE hypotheses ADD COLUMN {col} {col_type}"
                )
                logger.info("Migrated hypotheses: added column %s", col)
            except sqlite3.OperationalError:
                pass  # Column already exists

    # ── Hypothesis CRUD ───────────────────────────────────────

    # Default dedup threshold. ``add()`` rejects new rows whose
    # statement is more than this similar to an existing row.
    # The data showed AUTO: hypotheses being inserted 9× identical
    # and 17× for "volume-price divergence predicts reversal", so
    # anything >= 0.95 Jaccard (i.e. essentially identical) is treated
    # as the same hypothesis. Lower-similarity near-matches still pass
    # through and surface via ``find_similar()`` as advisory warnings.
    DEFAULT_DEDUP_THRESHOLD = 0.95

    def add(
        self,
        hyp: Hypothesis,
        dedup: bool = True,
        dedup_threshold: float | None = None,
    ) -> str:
        """Insert a new hypothesis. Generates ``id`` and timestamps if empty.

        Dedup behavior
        --------------
        If ``dedup=True`` (default) and a hypothesis with a sufficiently
        similar statement already exists, the existing row's id is
        returned and *no* new row is created. ``dedup_threshold`` defaults
        to :attr:`DEFAULT_DEDUP_THRESHOLD` (= 0.95), which catches
        exact/near-exact duplicates without rejecting legitimate variants
        (e.g. "低波动率在震荡市表现优于高波动率" vs "低波动率在震荡市表现更优").

        Callers can pass ``dedup=False`` for cases where intentional
        duplicates are wanted (e.g. tests that exercise the insert path).
        """
        self._check_open()
        if not hyp.id:
            hyp.id = _gen_id("h")
        now = _now_iso()
        if not hyp.created_at:
            hyp.created_at = now
        hyp.updated_at = now

        # ── Dedup check ──
        # R24-BUG-01 (2026-06-09): wrap the dedup check AND the INSERT
        # in a single critical section. The previous code acquired
        # ``self._lock`` only for the INSERT — the ``find_similar``
        # call above ran outside the lock, so two threads adding the
        # same statement concurrently could both pass the dedup
        # check and both insert (TOCTOU). The visible symptom is
        # duplicate rows for one logical hypothesis. RLock is
        # reentrant, so ``find_similar`` → ``list`` (which also
        # acquires ``self._lock``) is safe to call from inside this
        # ``with`` block.
        try:
            with self._lock:
                if dedup and hyp.statement and hyp.statement.strip():
                    threshold = (
                        dedup_threshold
                        if dedup_threshold is not None
                        else self.DEFAULT_DEDUP_THRESHOLD
                    )
                    similar = self.find_similar(
                        hyp.statement, threshold=threshold, ngram_n=2
                    )
                    if similar:
                        existing_id = similar[0]["hypothesis"].id
                        logger.info(
                            "Hypothesis dedup hit: %s (sim=%.2f) → returning %s",
                            hyp.statement[:60], similar[0]["similarity"], existing_id,
                        )
                        return existing_id

                self._conn.execute(
                    """
                    INSERT INTO hypotheses (
                        id, statement, prediction, test_conditions, expected_metrics,
                        status, confidence, parent_id, rationale,
                        hypothesis_type, type_config, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        hyp.id,
                        hyp.statement,
                        hyp.prediction,
                        json.dumps(hyp.test_conditions, ensure_ascii=False),
                        json.dumps(hyp.expected_metrics, ensure_ascii=False),
                        hyp.status,
                        float(hyp.confidence),
                        hyp.parent_id,
                        hyp.rationale,
                        hyp.hypothesis_type,
                        json.dumps(hyp.type_config, ensure_ascii=False),
                        hyp.created_at,
                        hyp.updated_at,
                    ),
                )
                logger.info("Hypothesis added: %s (type=%s)", hyp.id, hyp.hypothesis_type)
            return hyp.id
        except sqlite3.Error as e:
            logger.exception("Failed to insert hypothesis %s: %s", hyp.id, e)
            raise

    def update(self, hyp: Hypothesis) -> None:
        """Overwrite all mutable fields of an existing hypothesis."""
        self._check_open()
        hyp.updated_at = _now_iso()
        try:
            with self._lock:
                self._conn.execute(
                    """
                    UPDATE hypotheses SET
                        statement=?, prediction=?, test_conditions=?, expected_metrics=?,
                        status=?, confidence=?, parent_id=?, rationale=?,
                        hypothesis_type=?, type_config=?, updated_at=?
                    WHERE id=?
                    """,
                    (
                        hyp.statement,
                        hyp.prediction,
                        json.dumps(hyp.test_conditions, ensure_ascii=False),
                        json.dumps(hyp.expected_metrics, ensure_ascii=False),
                        hyp.status,
                        float(hyp.confidence),
                        hyp.parent_id,
                        hyp.rationale,
                        hyp.hypothesis_type,
                        json.dumps(hyp.type_config, ensure_ascii=False),
                        hyp.updated_at,
                        hyp.id,
                    ),
                )
        except sqlite3.Error as e:
            logger.exception("Failed to update hypothesis %s: %s", hyp.id, e)
            raise

    def get(self, hyp_id: str) -> Hypothesis | None:
        """Return one hypothesis or ``None`` if missing."""
        self._check_open()
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM hypotheses WHERE id=?", (hyp_id,)
            )
            row = cur.fetchone()
        return _row_to_hypothesis(row) if row else None

    def list(self, status: str | None = None,
             hypothesis_type: str | None = None) -> list[Hypothesis]:
        """List all hypotheses, optionally filtered by ``status`` and/or ``hypothesis_type``."""
        self._check_open()
        conditions: list[str] = []
        params: list[str] = []
        if status is not None:
            conditions.append("status=?")
            params.append(status)
        if hypothesis_type is not None:
            conditions.append("hypothesis_type=?")
            params.append(hypothesis_type)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        with self._lock:
            cur = self._conn.execute(
                f"SELECT * FROM hypotheses {where} ORDER BY created_at",
                params,
            )
            rows = cur.fetchall()
        return [_row_to_hypothesis(r) for r in rows]

    def update_confidence(self, hyp_id: str, new_confidence: float) -> None:
        """Bayesian-style confidence update. ``new_confidence`` is clamped to [0, 1]."""
        self._check_open()
        clamped = max(0.0, min(1.0, float(new_confidence)))
        try:
            with self._lock:
                self._conn.execute(
                    "UPDATE hypotheses SET confidence=?, updated_at=? WHERE id=?",
                    (clamped, _now_iso(), hyp_id),
                )
            logger.info("Hypothesis %s confidence → %.3f", hyp_id, clamped)
        except sqlite3.Error as e:
            logger.exception("Failed to update confidence for %s: %s", hyp_id, e)
            raise

    def update_status(
        self,
        hyp_id: str,
        status: str,
        likelihood: float | None = None,
    ) -> None:
        """Transition a hypothesis to a new status.

        Allowed values (M5: ``deprecated`` added):
            ``draft | approved | testing | confirmed | refuted | inconclusive | deprecated``

        Optional Bayesian confidence update
        ------------------------------------
        If ``likelihood`` is provided AND the target status is a terminal
        verdict (``confirmed`` / ``refuted`` / ``inconclusive``), the row's
        confidence is updated via :func:`_log_odds_update` *in the same
        transaction* as the status change. This guarantees that we never
        land in a state where status is terminal but confidence still
        reflects the prior (a real bug we observed: 31 testing rows
        with stale confidence=0.5).
        """
        self._check_open()
        allowed = {"draft", "approved", "testing", "confirmed", "refuted", "inconclusive", "deprecated"}
        if status not in allowed:
            raise ValueError(
                f"Invalid hypothesis status {status!r}; must be one of {sorted(allowed)}"
            )
        try:
            now = _now_iso()
            if likelihood is not None and status in (
                "confirmed", "refuted", "inconclusive"
            ):
                # Bayesian log-odds update keeps confidence consistent
                # with the verdict. Done in Python (not SQL) to keep the
                # math in one place (``_log_odds_update`` lives in the
                # evaluator module to avoid a circular import).
                try:
                    from qsearch.engine._hypothesis_evaluator import (
                        _log_odds_update,
                    )
                    with self._lock:
                        row = self._conn.execute(
                            "SELECT confidence FROM hypotheses WHERE id=?",
                            (hyp_id,),
                        ).fetchone()
                        if row is not None:
                            prior = float(row["confidence"] or 0.5)
                            new_conf = _log_odds_update(prior, float(likelihood))
                            self._conn.execute(
                                "UPDATE hypotheses SET status=?, confidence=?, updated_at=? WHERE id=?",
                                (status, new_conf, now, hyp_id),
                            )
                            logger.info(
                                "Hypothesis %s → %s (conf %.3f → %.3f, L=%.2f)",
                                hyp_id, status, prior, new_conf, float(likelihood),
                            )
                            return
                except ImportError:
                    # Evaluator module unavailable (e.g. in lightweight
                    # tests). Fall through to plain status update.
                    pass
            with self._lock:
                self._conn.execute(
                    "UPDATE hypotheses SET status=?, updated_at=? WHERE id=?",
                    (status, now, hyp_id),
                )
        except sqlite3.Error as e:
            logger.exception("Failed to update status for %s: %s", hyp_id, e)
            raise

    def deprecate(self, hyp_id: str, superseded_by: str | None = None, reason: str = "") -> None:
        """Mark a hypothesis as deprecated, optionally linking to its successor.

        M5: lets us reverse a wrong "confirmed/refuted" call without orphaning
        KG edges. The KG layer also gets a ``supersedes`` edge (see
        :meth:`KnowledgeGraph.add_edge`).
        """
        self._check_open()
        self.update_status(hyp_id, "deprecated")
        # Store the metadata in the rationale field so it survives even if
        # the caller forgets to add the KG edge.
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT rationale FROM hypotheses WHERE id=?", (hyp_id,)
                ).fetchone()
                if row is not None:
                    suffix = (
                        f"\n[deprecated at {_now_iso()}] "
                        f"superseded_by={superseded_by or 'n/a'} reason={reason or 'n/a'}"
                    )
                    self._conn.execute(
                        "UPDATE hypotheses SET rationale=?, updated_at=? WHERE id=?",
                        ((row["rationale"] or "") + suffix, _now_iso(), hyp_id),
                    )
        except sqlite3.Error as e:
            logger.exception("Failed to write deprecation metadata for %s: %s", hyp_id, e)

    # ── Experiment CRUD ───────────────────────────────────────

    def add_experiment(self, exp: Experiment) -> str:
        """Insert a new experiment. Generates ``id`` and timestamp if empty."""
        self._check_open()
        if not exp.id:
            exp.id = _gen_id("e")
        if not exp.created_at:
            exp.created_at = _now_iso()
        try:
            with self._lock:
                self._conn.execute(
                    """
                    INSERT INTO experiments (
                        id, hypothesis_id, search_type, config_snapshot, factor_ids,
                        best_factor_id, best_metrics, verdict, verdict_reasoning,
                        insights, created_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        exp.id,
                        exp.hypothesis_id,
                        exp.search_type,
                        json.dumps(exp.config_snapshot, ensure_ascii=False),
                        json.dumps(exp.factor_ids, ensure_ascii=False),
                        exp.best_factor_id,
                        json.dumps(exp.best_metrics, ensure_ascii=False),
                        exp.verdict,
                        exp.verdict_reasoning,
                        json.dumps(exp.insights, ensure_ascii=False),
                        exp.created_at,
                        exp.completed_at,
                    ),
                )
            logger.info("Experiment added: %s (hyp=%s)", exp.id, exp.hypothesis_id)
            return exp.id
        except sqlite3.Error as e:
            logger.exception("Failed to insert experiment %s: %s", exp.id, e)
            raise

    def update_experiment(self, exp: Experiment) -> None:
        """Overwrite mutable fields of an existing experiment."""
        self._check_open()
        try:
            with self._lock:
                self._conn.execute(
                    """
                    UPDATE experiments SET
                        config_snapshot=?, factor_ids=?, best_factor_id=?, best_metrics=?,
                        verdict=?, verdict_reasoning=?, insights=?, completed_at=?
                    WHERE id=?
                    """,
                    (
                        json.dumps(exp.config_snapshot, ensure_ascii=False),
                        json.dumps(exp.factor_ids, ensure_ascii=False),
                        exp.best_factor_id,
                        json.dumps(exp.best_metrics, ensure_ascii=False),
                        exp.verdict,
                        exp.verdict_reasoning,
                        json.dumps(exp.insights, ensure_ascii=False),
                        exp.completed_at,
                        exp.id,
                    ),
                )
        except sqlite3.Error as e:
            logger.exception("Failed to update experiment %s: %s", exp.id, e)
            raise

    def get_experiments(self, hyp_id: str) -> list[Experiment]:
        """Return all experiments tied to a hypothesis, newest first."""
        self._check_open()
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM experiments WHERE hypothesis_id=? "
                "ORDER BY created_at DESC",
                (hyp_id,),
            )
            rows = cur.fetchall()
        return [_row_to_experiment(r) for r in rows]

    def get_experiment(self, exp_id: str) -> Experiment | None:
        """Return one experiment by id, or ``None``."""
        self._check_open()
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM experiments WHERE id=?", (exp_id,)
            )
            row = cur.fetchone()
        return _row_to_experiment(row) if row else None

    @staticmethod
    def _text_ngrams(text: str, n: int = 2) -> set[str]:
        """Character n-grams for similarity (handles CJK without tokenizer).

        R21-BUG-03: previously returned ``{text}`` (e.g. ``{""}`` for empty
        input) when ``len(text) < n``, which made Jaccard similarity
        ``|∅| / |∅| = 0/0`` undefined for the empty-text case. Returning
        an empty set lets the Jaccard math fall through cleanly to
        ``max(|∪|, 1) = 1`` and the find_similar caller skips rows with
        no tokens via the existing ``if not old_tokens: continue``
        guard.
        """
        if not text:
            return set()
        n = max(1, n)
        return {text[i:i+n] for i in range(len(text) - n + 1)}

    def find_similar(self, statement: str, threshold: float = 0.4, ngram_n: int = 2) -> list[dict]:
        """Search existing hypotheses for similar statements (ngram Jaccard).

        Uses character n-grams (default bigrams) to handle CJK text without a
        tokenizer. Returns top-5 ``{hypothesis, similarity}`` sorted by desc.
        """
        self._check_open()
        if not statement or not statement.strip():
            return []
        new_tokens = self._text_ngrams(statement.strip().lower(), ngram_n)
        all_hyps = self.list()
        results: list[dict] = []
        for h in all_hyps:
            old_tokens = self._text_ngrams(h.statement.lower(), ngram_n)
            if not old_tokens:
                continue
            sim = len(new_tokens & old_tokens) / max(len(new_tokens | old_tokens), 1)
            if sim >= threshold:
                results.append({"hypothesis": h, "similarity": round(sim, 3)})
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:5]

    def get_summary(self) -> dict:
        """Return aggregate counts of hypotheses grouped by status."""
        self._check_open()
        with self._lock:
            cur = self._conn.execute(
                "SELECT status, COUNT(*) as cnt FROM hypotheses GROUP BY status"
            )
            status_counts = dict(cur.fetchall())
            cur = self._conn.execute("SELECT COUNT(*) FROM experiments")
            total_exps = cur.fetchone()[0]
        return {
            "total_hypotheses": sum(status_counts.values()),
            "status_counts": status_counts,
            "total_experiments": total_exps,
        }

    def close(self) -> None:
        """Close the underlying SQLite connection.

        R21-BUG-04: idempotent — repeated calls are a no-op. The previous
        implementation called ``self._conn.close()`` unconditionally, so a
        second ``close()`` would raise ``sqlite3.ProgrammingError: Cannot
        operate on a closed database``. The new behavior is consistent
        with Python's file-object idiom (``f.close()`` is safe to repeat)
        and with the pattern in ``KnowledgeGraph.close()``.
        """
        if self._closed:
            return
        try:
            with self._lock:
                if self._closed:
                    return  # re-check under lock
                self._conn.close()
                self._closed = True
            logger.debug("HypothesisZoo closed")
        except sqlite3.Error as e:
            logger.warning("Error closing HypothesisZoo: %s", e)


# ── Row → dataclass mappers ──────────────────────────────────


def _row_to_hypothesis(row: sqlite3.Row) -> Hypothesis:
    """Convert a SQLite row to :class:`Hypothesis` (safe JSON decoding)."""
    return Hypothesis(
        id=row["id"],
        statement=row["statement"],
        prediction=row["prediction"] or "",
        test_conditions=_safe_json(row["test_conditions"]),
        expected_metrics=_safe_json(row["expected_metrics"]),
        status=row["status"] or "draft",
        confidence=float(row["confidence"]) if row["confidence"] is not None else 0.5,
        parent_id=row["parent_id"],
        rationale=row["rationale"] or "",
        hypothesis_type=row["hypothesis_type"] if row["hypothesis_type"] else "factor",
        type_config=_safe_json(row["type_config"]) if "type_config" in row.keys() else {},
        created_at=row["created_at"] or "",
        updated_at=row["updated_at"] or "",
    )


def _row_to_experiment(row: sqlite3.Row) -> Experiment:
    """Convert a SQLite row to :class:`Experiment` (safe JSON decoding)."""
    return Experiment(
        id=row["id"],
        hypothesis_id=row["hypothesis_id"],
        search_type=row["search_type"],
        config_snapshot=_safe_json(row["config_snapshot"]),
        factor_ids=_safe_json(row["factor_ids"]),
        best_factor_id=row["best_factor_id"],
        best_metrics=_safe_json(row["best_metrics"]),
        verdict=row["verdict"],
        verdict_reasoning=row["verdict_reasoning"] or "",
        insights=_safe_json(row["insights"]),
        created_at=row["created_at"] or "",
        completed_at=row["completed_at"],
    )


def _safe_json(value: Any) -> Any:
    """Decode a JSON column; return raw value on corruption (never crash)."""
    if not value:
        return {} if value in (None, "", "{}", "[]") else value
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        logger.warning("Corrupt JSON column value, returning raw: %r", value)
        return value
