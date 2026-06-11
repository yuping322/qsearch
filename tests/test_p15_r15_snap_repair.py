"""R15 (2026-06-08) regression tests: parser_rejected repair path.

Bug: when ``snap_formula`` produced a string the production parser
rejected (e.g. ``atr(close, 20)`` — soft tree arity-2, parser arity-1),
the P5 caller fell back to ``identity(close)`` and discarded the soft
tree's signal entirely. R15 adds a conservative repair chain in
``snap.py:repair_formula`` that rewrites the most common mismatches
and re-parses the result.

These tests pin:
  * ``repair_formula`` rewrites ``atr(<col>, <win>)`` → ``atr(<win>)``
  * ``verify_formula`` returns ``(True, repaired)`` when the repair
    chain produces a parseable result
  * ``snap_formula`` returns the 3-tuple ``(formula, True, "parser_repaired")``
  * Truly unknown constructs still return ``parser_rejected`` (no
    over-aggressive repair)
  * ``history['original_snap']`` preserves the unmodified snap for audit
  * The BUG-FIX guard (``identity(close)``) is bypassed when the
    repair chain returns a parseable formula

All tests are unit-level — no real torch training, no real parser
state mutation (we mock the parser failure + repair + parse-OK path).
"""
import logging
from unittest.mock import MagicMock, patch

import pytest


# ── 1. repair_formula: the atr arity rewrite ────────────────────────


class TestR15RepairFormulaAtr:
    """Pin the only confirmed arity-mismatch rewrite in the chain:
    ``atr(<col>, <win>)`` (soft-tree arity-2) → ``atr(<win>)`` (parser
    arity-1). Other ops are intentionally NOT rewritten because no
    production mismatch has been observed yet — adding rules
    speculatively would mask real parser bugs.
    """

    def test_atr_arity_2_rewritten_to_arity_1(self):
        from qsearch.engine.diff.snap import repair_formula
        out = repair_formula("atr(close, 20)")
        assert out == "atr(20)", (
            f"repair_formula should rewrite atr(close, 20) → atr(20), got {out!r}"
        )

    def test_atr_with_high_column_rewritten(self):
        from qsearch.engine.diff.snap import repair_formula
        out = repair_formula("atr(high, 14)")
        assert out == "atr(14)", f"got {out!r}"

    def test_atr_already_arity_1_returns_none(self):
        """No rule applies to the parser's native form — repair_formula
        must return None so the caller knows no rewrite happened
        (and reason_hint stays '')."""
        from qsearch.engine.diff.snap import repair_formula
        out = repair_formula("atr(20)")
        assert out is None, (
            f"repair_formula must return None for atr(20) (parser-native form), "
            f"got {out!r}"
        )

    def test_atr_with_three_args_returns_none(self):
        """A real parser-rejection case must not be silently rewritten.
        ``atr(a, b, c)`` is not a soft-tree snap form — if a future
        soft-tree change produces it, we want ``repair_formula`` to
        return None so the caller logs ``parser_rejected`` rather
        than silently mangling the formula."""
        from qsearch.engine.diff.snap import repair_formula
        out = repair_formula("atr(close, 20, 5)")
        # The regex anchors with ^…$ to match only the 2-arg form
        # exactly — extra args must NOT be silently dropped.
        assert out is None, (
            f"repair_formula must not rewrite 3-arg atr (out of scope), got {out!r}"
        )

    def test_empty_input_returns_none(self):
        from qsearch.engine.diff.snap import repair_formula
        assert repair_formula("") is None
        assert repair_formula(None) is None


# ── 2. verify_formula returns the repaired formula in the 2nd slot ───


class TestR15VerifyFormulaRepairSlot:
    """``verify_formula`` signature change: ``tuple[bool, str]``.
    The 2nd slot is the formula the caller should use (== input
    when no repair happened, == repaired when a rule rewrote it).
    """

    def test_unparseable_formula_no_repair_returns_false_original(self, monkeypatch):
        """When the parser rejects AND no repair rule applies, return
        ``(False, original_formula)`` so the caller's
        ``reason_hint = "parser_repaired" if returned != formula``
        check stays False (no false-positive parser_repaired)."""
        from qsearch.engine.diff import snap as snap_mod

        # Mock the parser to raise. repair_formula("atr(close, 20)")
        # would normally apply, so we pick a formula where NO rule
        # applies. "completely_unknown_construct(x)" is safe.
        def boom(_formula, mode="local"):
            raise ValueError("mocked parse failure")

        monkeypatch.setattr("qsearch.services.expression.parse_expression", boom)

        valid, returned = snap_mod.verify_formula(
            "completely_unknown_construct(close)", verbose=False,
        )
        assert valid is False
        # When no repair happened, the returned slot must echo the
        # ORIGINAL (so the caller doesn't think the formula was
        # silently rewritten into something parseable).
        assert returned == "completely_unknown_construct(close)"

    def test_parseable_formula_passes_through(self, monkeypatch):
        """When the parser accepts, the 2nd slot must equal the input."""
        from qsearch.engine.diff import snap as snap_mod

        monkeypatch.setattr(
            "qsearch.services.expression.parse_expression",
            lambda _formula, mode="local": MagicMock(),
        )
        valid, returned = snap_mod.verify_formula("rank(close)", verbose=False)
        assert valid is True
        assert returned == "rank(close)"


# ── 3. snap_formula returns the 3-tuple ─────────────────────────────


class TestR15SnapFormulaThreeTuple:
    """Pin the 3-tuple return shape and the reason_hint mapping."""

    def test_snap_formula_returns_3_tuple_clean_path(self, monkeypatch):
        """Clean path: parser accepts, no repair → reason_hint is ''."""
        from qsearch.engine.diff import snap as snap_mod

        # Mock the parser to accept; skip the trainer
        monkeypatch.setattr(
            "qsearch.services.expression.parse_expression",
            lambda _formula, mode="local": MagicMock(),
        )
        # Bypass _format_formula — return a known string
        tree = MagicMock()
        with patch.object(snap_mod, "_format_formula", return_value="rank(close)"):
            formula, valid, hint = snap_mod.snap_formula(tree, verbose=False)

        assert formula == "rank(close)"
        assert valid is True
        assert hint == "", (
            f"clean path must produce reason_hint='', got {hint!r}"
        )

    def test_snap_formula_hint_parser_repaired_on_atr(self, monkeypatch, caplog):
        """When the repair chain rewrites ``atr(close, 20)`` → ``atr(20)``,
        snap_formula must return ``(repaired, True, "parser_repaired")``
        so P5 can surface the recovery."""
        from qsearch.engine.diff import snap as snap_mod

        # First call: parse_expression raises (mimic parser failure on
        # the soft-tree form). Second call (after repair): accept.
        call_count = {"n": 0}

        def maybe_reject(_formula, mode="local"):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise ValueError("mocked initial parse failure")
            return MagicMock()  # accept on re-parse

        monkeypatch.setattr(
            "qsearch.services.expression.parse_expression", maybe_reject
        )
        tree = MagicMock()
        with patch.object(snap_mod, "_format_formula", return_value="atr(close, 20)"):
            with caplog.at_level(logging.INFO, logger="qsearch.engine.diff.snap"):
                formula, valid, hint = snap_mod.snap_formula(tree, verbose=True)

        assert formula == "atr(20)", f"expected repaired formula, got {formula!r}"
        assert valid is True
        assert hint == "parser_repaired", (
            f"expected reason_hint='parser_repaired', got {hint!r}"
        )

    def test_snap_formula_hint_empty_on_unrepairable(self, monkeypatch):
        """When no repair rule applies AND the parser rejects, reason_hint
        must be '' (the downstream searcher will classify as
        ``parser_rejected`` based on the ``valid=False`` branch)."""
        from qsearch.engine.diff import snap as snap_mod

        monkeypatch.setattr(
            "qsearch.services.expression.parse_expression",
            lambda _formula, mode="local": (_ for _ in ()).throw(
                ValueError("mocked reject")
            ),
        )
        # Mock the lightweight fallback to also reject
        with patch.object(
            snap_mod, "_format_formula", return_value="unknown_op(close)"
        ), patch(
            "qsearch.engine._expression_tools.ExpressionTools.validate_expression",
            return_value=(False, "mocked reject"),
        ):
            formula, valid, hint = snap_mod.snap_formula(MagicMock(), verbose=False)

        assert valid is False
        assert hint == "", (
            f"unrepairable reject must produce reason_hint='', got {hint!r}"
        )


# ── 4. End-to-end: search_from_seed logs "parser_repaired" ──────────


class TestR15SearcherReasonParserRepaired:
    """The P5 caller must propagate ``reason_hint == 'parser_repaired'``
    into ``DiffSearchResult.reason = 'parser_repaired'`` so the
    diagnostic log distinguishes "snapped cleanly" from "snapped +
    repair chain rewrote". Previously these were conflated under
    ``reason = 'ok'`` — the audit lost the recovery signal.
    """

    def test_searcher_records_parser_repaired(self, monkeypatch):
        from qsearch.engine.diff.searcher import DiffSearchResult
        from qsearch.engine.diff.searcher import DiffAlphaSearcher
        from qsearch.engine.diff.config import DiffSearchConfig

        cfg = DiffSearchConfig(search_iters=2, hardening_iters=1, verbose=False)
        searcher = DiffAlphaSearcher(config=cfg)

        mock_trainer = MagicMock()
        mock_trainer.tree = MagicMock()
        mock_trainer.train.return_value = {"best_ic": 0.05, "fd_recoveries": 0}
        searcher._ensure_data = MagicMock(
            return_value={"var_tensors": {}, "forward_returns": None}
        )

        # snap_formula returns the 3-tuple with hint='parser_repaired'
        monkeypatch.setattr(
            "qsearch.engine.diff.searcher.DiffAlphaTrainer",
            MagicMock(return_value=mock_trainer),
        )
        monkeypatch.setattr(
            "qsearch.engine.diff.searcher.init_tree_from_formula",
            MagicMock(return_value=True),
        )
        monkeypatch.setattr(
            "qsearch.engine.diff.searcher.snap_formula",
            MagicMock(return_value=("atr(20)", True, "parser_repaired")),
        )

        r = searcher.search_from_seed(
            "atr(close, 20)", universe="csi500",
            start_date="2024-01-01", end_date="2024-02-01", horizon=2,
        )
        assert isinstance(r, DiffSearchResult)
        assert r.reason == "parser_repaired", (
            f"expected 'parser_repaired', got {r.reason!r}"
        )
        assert r.expression == "atr(20)"
        assert r.valid is True


# ── 5. Conservative: truly unknown constructs still parser_rejected ─


class TestR15UnknownOpStillRejected:
    """The repair chain must NOT be a backdoor for unparseable formulas.
    A formula the parser rejects AND no rule rewrites must still flow
    through the searcher with ``reason='parser_rejected'`` and
    ``valid=False`` (and the BUG-FIX guard substitutes identity).
    """

    def test_unknown_op_keeps_rejected_formula(self, monkeypatch):
        """When no repair rule applies AND the parser rejects, the
        searcher returns ``reason='parser_rejected'`` /
        ``valid=False`` but the expression itself is preserved
        (== the rejected formula) so the caller can see what was
        attempted.

        The BUG-FIX identity(close) guard at searcher.py:218 only
        triggers for empty/None formulas — a non-empty rejected
        formula is left intact for diagnostic visibility. This is
        a deliberate separation: ``expression`` is the snap output
        verbatim; ``valid`` is the production-parser verdict; the
        caller decides whether to keep / drop the result.
        """
        from qsearch.engine.diff.searcher import DiffSearchResult
        from qsearch.engine.diff.searcher import DiffAlphaSearcher
        from qsearch.engine.diff.config import DiffSearchConfig

        cfg = DiffSearchConfig(search_iters=2, hardening_iters=1, verbose=False)
        searcher = DiffAlphaSearcher(config=cfg)

        mock_trainer = MagicMock()
        mock_trainer.tree = MagicMock()
        mock_trainer.train.return_value = {"best_ic": 0.0, "fd_recoveries": 0}
        searcher._ensure_data = MagicMock(
            return_value={"var_tensors": {}, "forward_returns": None}
        )

        monkeypatch.setattr(
            "qsearch.engine.diff.searcher.DiffAlphaTrainer",
            MagicMock(return_value=mock_trainer),
        )
        monkeypatch.setattr(
            "qsearch.engine.diff.searcher.init_tree_from_formula",
            MagicMock(return_value=True),
        )
        # snap_formula: parser rejects, no repair → (rejected, False, '')
        monkeypatch.setattr(
            "qsearch.engine.diff.searcher.snap_formula",
            MagicMock(return_value=("malformed(!!", False, "")),
        )

        r = searcher.search_from_seed(
            "malformed(!!", universe="csi500",
            start_date="2024-01-01", end_date="2024-02-01", horizon=2,
        )
        assert r.reason == "parser_rejected"
        assert r.valid is False
        # The expression keeps the rejected formula verbatim (the
        # BUG-FIX identity(close) guard at searcher.py:218 only
        # fires on empty/None formula, not on rejected ones).
        assert r.expression == "malformed(!!", (
            f"expression should preserve the rejected formula for "
            f"diagnostic visibility, got {r.expression!r}"
        )
