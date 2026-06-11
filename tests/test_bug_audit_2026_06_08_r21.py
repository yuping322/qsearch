"""tests/test_bug_audit_2026_06_08_r21.py — 2026-06-08 round-21 Bug 审计回归测试。

This file pins the round-21 bug-audit fixes. Each test fails on the
unfixed code and passes on the fixed code. Pattern matches
``test_bug_audit_2026_06_07_round2.py``.

Bugs identified in the 2026-06-08 round-21 audit pass
(file:line — severity):

  BUG-R21-01 quantgpt/core/hypothesis.py:171          [HIGH]
            ``HypothesisZoo.__init__`` opened a sqlite3
            connection without a lock. The class is documented as
            long-term memory for the hypothesis-driven research
            loop and is read from both the pipeline thread and the
            evaluation/result-writer threads. Without an explicit
            lock (and ``check_same_thread=False``) concurrent
            ``execute()`` calls raise
            ``ProgrammingError: SQLite objects created in a thread
            can only be used in that same thread``.

  BUG-R21-02 quantgpt/core/hypothesis.py:171          [MEDIUM]
            ``HypothesisZoo.__init__`` did not set a
            ``_closed`` flag. Public methods therefore
            accepted calls after ``close()`` and produced a
            confusing ``sqlite3.ProgrammingError`` from the dead
            connection. Mirrors the pattern in
            ``KnowledgeGraph`` (knowledge_graph.py:65).

  BUG-R21-03 quantgpt/core/hypothesis.py:573-576     [MEDIUM]
            ``_text_ngrams`` returned ``{""}`` for an empty
            string. Jaccard similarity ``|∅| / |∅| = 0/0`` is
            undefined; the caller in ``find_similar`` already
            short-circuits empty tokens but only AFTER the ngram
            generator produced a sentinel. Returning ``set()``
            makes the math well-defined and lets the existing
            short-circuit kick in cleanly.

  BUG-R21-04 quantgpt/core/hypothesis.py:613-619     [LOW]
            ``HypothesisZoo.close()`` was not idempotent —
            calling it twice raised
            ``sqlite3.ProgrammingError: Cannot operate on a
            closed database``. File objects and the existing
            ``KnowledgeGraph.close()`` both treat repeated close
            as a no-op. The fix is to gate ``close()`` on the
            new ``_closed`` flag.

The fixes are minimal and live in
``quantgpt/core/hypothesis.py``. No public protocol or
serialized-on-disk format changes — a fresh in-memory
``HypothesisZoo(:memory:)`` is sufficient to exercise all
four regressions.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HYPOTHESIS = ROOT / "qgrid" / "core" / "hypothesis.py"

# Sanity guard: make sure we are running against the file we think we are.
# This catches "the test passed but the source is wrong" footguns.
assert HYPOTHESIS.exists(), f"hypothesis.py not found at {HYPOTHESIS}"
from qsearch.core.hypothesis import Hypothesis, HypothesisZoo


# ── Helpers ────────────────────────────────────────────────────────


def _make_zoo():
    """Return a fresh in-memory HypothesisZoo."""
    from qsearch.core.hypothesis import HypothesisZoo
    return HypothesisZoo(":memory:")


def _make_hyp(statement: str = "测试文本必须有足够长度才能通过验证"):
    """Build a hypothesis with the minimum 10-char statement."""
    from qsearch.core.hypothesis import Hypothesis
    return Hypothesis(statement=statement, prediction="rank_ic > 0.02")


# ── BUG-R21-01: thread lock on HypothesisZoo ─────────────────────


def test_r21_01_hypothesis_zoo_has_thread_lock():
    """HypothesisZoo must expose a thread lock so concurrent writers
    do not interleave execute() calls on the shared connection.

    Regression: prior to the fix, ``__init__`` opened
    ``sqlite3.connect(db_path, ...)`` with the default
    ``check_same_thread=True`` and without any lock. A second
    thread racing on the same instance raised
    ``ProgrammingError: SQLite objects created in a thread
    can only be used in that same thread``.
    """
    zoo = _make_zoo()
    try:
        assert hasattr(zoo, "_lock"), (
            "HypothesisZoo missing _lock — concurrent writers are "
            "unprotected (BUG-R21-01)"
        )
        # RLock so re-entrant add() → find_similar() → list() does
        # not deadlock.
        assert isinstance(zoo._lock, type(threading.RLock())), (
            "HypothesisZoo._lock should be an RLock, not a plain Lock"
        )
    finally:
        zoo.close()


def test_r21_01_concurrent_writers_do_not_crash():
    """Functional check: 4 threads × 20 inserts each must all succeed
    with no ``ProgrammingError`` and no missing rows.

    Without ``check_same_thread=False`` + the lock, this would
    raise ``ProgrammingError`` on every cross-thread call.
    """
    zoo = _make_zoo()
    try:
        errors: list[BaseException] = []

        def writer(tid: int) -> None:
            try:
                for i in range(20):
                    h = _make_hyp(
                        f"线程 {tid} 的第 {i} 条假设 — 用于并发写入测试"
                    )
                    zoo.add(h, dedup=False)
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == [], (
            f"Concurrent writers raised {len(errors)} errors, "
            f"first: {errors[0]!r}"
        )
        assert len(zoo.list()) == 80, (
            f"Expected 80 hypotheses, got {len(zoo.list())} "
            "(BUG-R21-01: rows lost to thread-affinity error)"
        )
    finally:
        zoo.close()


# ── BUG-R21-02: _closed flag for use-after-close detection ──────


def test_r21_02_hypothesis_zoo_has_closed_flag():
    """HypothesisZoo must expose a ``_closed`` flag, mirroring
    ``KnowledgeGraph._closed`` (knowledge_graph.py:65)."""
    zoo = _make_zoo()
    try:
        assert hasattr(zoo, "_closed"), (
            "HypothesisZoo missing _closed — use-after-close cannot "
            "be detected cleanly (BUG-R21-02)"
        )
        assert zoo._closed is False, "_closed should start False"
    finally:
        zoo.close()


def test_r21_02_use_after_close_raises_runtime_error():
    """After close(), public methods must raise ``RuntimeError``,
    not a confusing ``sqlite3.ProgrammingError`` from the dead
    connection.

    Tests the use-after-close guard on ``list()`` and ``add()``.
    """
    zoo = _make_zoo()
    zoo.close()
    assert zoo._closed is True
    with pytest.raises(RuntimeError, match="closed"):
        zoo.list()
    with pytest.raises(RuntimeError, match="closed"):
        zoo.add(_make_hyp())


# ── BUG-R21-03: _text_ngrams returns set() for empty input ──────


def test_r21_03_text_ngrams_empty_returns_empty_set():
    """``_text_ngrams("")`` must return an empty set, not
    ``{""}``. The previous implementation returned
    ``{text}`` when ``len(text) < n``, which produced
    ``{""}`` for empty input and made the Jaccard denominator
    ``|∅| / max(|∪|, 1) = 0 / 1 = 0`` (false negative) instead
    of cleanly short-circuiting.
    """
    assert HypothesisZoo._text_ngrams("") == set(), (
        "_text_ngrams('') should return set(), not {''} "
        "(BUG-R21-03)"
    )
    # The short string case (n=2 by default) should also return
    # an empty set under the new implementation:
    assert HypothesisZoo._text_ngrams("a") == set()
    # 2-char input is the boundary: should return a 1-gram.
    assert HypothesisZoo._text_ngrams("ab") == {"ab"}
    # Standard 3-char bigram.
    assert HypothesisZoo._text_ngrams("abc") == {"ab", "bc"}


def test_r21_03_find_similar_handles_empty_text_in_db():
    """End-to-end: a hypothesis with ``statement=""`` already in the
    zoo must not break ``find_similar`` for new statements.

    Before the fix, ``_text_ngrams("")`` returned ``{""}`` and the
    similarity computation silently produced ``0`` for that row.
    After the fix, ``_text_ngrams("")`` returns ``set()`` and the
    existing ``if not old_tokens: continue`` short-circuit kicks
    in cleanly.
    """
    zoo = _make_zoo()
    try:
        # Bypass the dedup path so we can stash an empty-statement
        # row. Direct INSERT is fine here.
        import json
        import uuid
        h_id = f"h_{uuid.uuid4().hex[:8]}"
        with zoo._lock:
            zoo._conn.execute(
                """
                INSERT INTO hypotheses (
                    id, statement, prediction, test_conditions,
                    expected_metrics, status, confidence, parent_id,
                    rationale, hypothesis_type, type_config,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    h_id, "", "", json.dumps({}), json.dumps({}),
                    "draft", 0.5, None, "", "factor", json.dumps({}),
                    "2026-06-08T00:00:00+00:00", "2026-06-08T00:00:00+00:00",
                ),
            )

        # find_similar on a normal statement should not raise, and
        # the empty-statement row should not appear in results.
        results = zoo.find_similar("另一条完全不同的中文假设", threshold=0.1)
        for r in results:
            assert r["hypothesis"].id != h_id, (
                "Empty-statement row should be skipped by "
                "find_similar after the fix"
            )
    finally:
        zoo.close()


# ── BUG-R21-04: close() is idempotent ───────────────────────────


def test_r21_04_close_is_idempotent():
    """Calling ``close()`` twice must be a no-op the second time.

    Before the fix, the second ``close()`` raised
    ``sqlite3.ProgrammingError: Cannot operate on a closed
    database`` because ``self._conn.close()`` was called
    unconditionally. Mirrors the file-object idiom and the
    behavior of ``KnowledgeGraph.close()``.
    """
    zoo = _make_zoo()
    zoo.close()
    assert zoo._closed is True
    # Second close() must not raise.
    zoo.close()
    assert zoo._closed is True


def test_r21_04_close_then_close_does_not_raise_programming_error():
    """The specific ``ProgrammingError`` that the unfixed code
    raised on the second close() must NOT propagate.
    """
    import sqlite3
    zoo = _make_zoo()
    zoo.close()
    try:
        zoo.close()
    except sqlite3.ProgrammingError as e:
        pytest.fail(
            f"close() raised sqlite3.ProgrammingError on the "
            f"second call (BUG-R21-04): {e}"
        )
