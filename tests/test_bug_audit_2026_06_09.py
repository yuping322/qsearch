"""tests/test_bug_audit_2026_06_09.py — 2026-06-09 bug-audit regression tests.

This test file pins the 2 NEW bugs found and fixed in the
2026-06-09 audit pass over ``quantgpt/services/miner.py``. Each
test verifies both the source-level invariant (regex pattern
present) and a runtime behaviour (returns the expected value).

The file is written using only the stdlib ``unittest`` framework
so it runs in the sandbox even when ``pytest`` is not installed.
Run with::

    /usr/bin/python3.10 -m unittest \
        tests/test_bug_audit_2026_06_09.py -v

Bugs identified in the 2026-06-09 audit pass
(file:line — severity):

  BUG-MULTISIG-NARROW-VARS  quantgpt/services/miner.py:44      [MEDIUM]
                  The legacy ``_VAR_RE`` only matched the 9
                  price / return columns (close, open, high, low,
                  volume, vwap, adv\d*, returns, cap), so any
                  factor that referenced two distinct fundamental
                  / money-flow columns (e.g.
                  ``rank(roe) * ts_mean(pe, 20)``) was rejected
                  as single-signal because ``vars_set`` was
                  empty. ``signal_count`` similarly returned 0 for
                  fundamental-only factors. Fix: union with an
                  ``_EXTRA_VAR_RE`` built from
                  ``qsearch.core.field_registry.ALL_FIELDS`` —
                  fundamental factors are now correctly classified
                  and counted.

  BUG-EXTRACT-INNER-EXPR    quantgpt/services/miner.py:1050-1088 [MEDIUM]
                  ``_extract_expression`` iterated
                  ``reversed(matches)`` and returned the FIRST
                  scanned expression. For an LLM output like
                  ``"rank(close) + ts_mean(volume, 20)"`` the
                  scanner reaches the INNER ``ts_mean(...)`` first
                  when run in reverse — so the OUTER ``rank(...)``
                  and the ``+`` term were silently dropped, and
                  ``_ds_call`` would save only the inner expression
                  as the factor. Fix: iterate forward. The
                  scanner's ``valid_end`` already updates every
                  time ``depth`` returns to 0, so the trailing
                  ``+ ts_mean(...)`` after the first expression is
                  also captured.
"""

import os
import re
import unittest


# ─────────────────────────────────────────────────────────────
# Test infrastructure: load the source as text for AST / regex
# assertions (so the test file works even when the miner module
# isn't fully importable on the test host).
# ─────────────────────────────────────────────────────────────

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _read(rel_path: str) -> str:
    with open(os.path.join(REPO_ROOT, rel_path), "r", encoding="utf-8") as f:
        return f.read()


def _read_code(rel_path: str) -> str:
    """Read the file and strip Python comments so substring
    assertions don't trip on documentation references in
    # BUG-AUDIT comment blocks."""
    src = _read(rel_path)
    out_lines = []
    for line in src.splitlines():
        if line.lstrip().startswith("#"):
            out_lines.append("")
            continue
        idx = line.find(" #")
        if idx > 0:
            prefix = line[:idx]
            if prefix.count('"') % 2 == 0 and prefix.count("'") % 2 == 0:
                out_lines.append(prefix.rstrip())
                continue
        out_lines.append(line)
    return "\n".join(out_lines)


# Stdlib-only substitute for ``pytest.skip`` — use ``unittest.SkipTest``
# so unittest's runner reports the test as skipped instead of failed.
_skip = unittest.SkipTest


def _try_import_miner():
    try:
        from qsearch.services import miner as _miner  # noqa: F401
        return _miner
    except Exception as e:
        raise _skip(f"miner module not importable: {e}")


# ─────────────────────────────────────────────────────────────
# BUG-MULTISIG-NARROW-VARS: is_multi_signal / signal_count must
# accept factors that reference two distinct fundamental fields.
# ─────────────────────────────────────────────────────────────

class TestBugMultisigNarrowVars(unittest.TestCase):
    """Pin the BUG-MULTISIG-NARROW-VARS fix:

    ``is_multi_signal`` and ``signal_count`` must accept factors
    whose distinct column references come from the canonical
    ``qsearch.core.field_registry`` set (FUNDAMENTAL_FIELDS,
    MONEY_FLOW_FIELDS, etc.), not only the 9 legacy price / return
    columns.
    """

    SRC = "quantgpt/services/miner.py"

    def test_extra_var_re_constant_present(self):
        """An ``_EXTRA_VAR_RE`` module-level cache constant must
        exist (initialised lazily)."""
        code = _read_code(self.SRC)
        m = re.search(r"_EXTRA_VAR_RE\s*:\s*re\.Pattern\s*\|\s*None\s*=\s*None", code)
        self.assertIsNotNone(
            m,
            "BUG-MULTISIG-NARROW-VARS: the miner module must "
            "declare an ``_EXTRA_VAR_RE: re.Pattern | None = None`` "
            "cache constant so fundamental-field matches can be "
            "merged into the is_multi_signal / signal_count "
            "regex set.",
        )

    def test_extra_var_re_factory_present(self):
        """A factory ``_extra_var_re()`` must exist that builds
        the regex from ``field_registry.ALL_FIELDS``."""
        code = _read_code(self.SRC)
        m = re.search(
            r"def\s+_extra_var_re\s*\(\s*\)\s*->\s*re\.Pattern",
            code,
        )
        self.assertIsNotNone(
            m,
            "BUG-MULTISIG-NARROW-VARS: a factory function "
            "``_extra_var_re() -> re.Pattern`` must exist to "
            "lazily build the fundamental-field regex from "
            "field_registry.ALL_FIELDS.",
        )

    def test_extra_var_re_uses_field_registry(self):
        """The factory must read from ``field_registry.ALL_FIELDS``."""
        code = _read_code(self.SRC)
        m = re.search(
            r"from\s+quantgpt\.core\.field_registry\s+import\s+ALL_FIELDS",
            code,
        )
        self.assertIsNotNone(
            m,
            "BUG-MULTISIG-NARROW-VARS: the factory must "
            "import ALL_FIELDS from "
            "qsearch.core.field_registry so the union set "
            "stays in sync with the SSOT.",
        )

    def test_price_like_fields_constant_present(self):
        """The ``_PRICE_LIKE_FIELDS`` exclusion set must be
        declared so the union doesn't duplicate the 9 columns
        already in ``_VAR_RE``."""
        code = _read_code(self.SRC)
        m = re.search(
            r"_PRICE_LIKE_FIELDS\s*:\s*frozenset\[str\]\s*=\s*frozenset\(",
            code,
        )
        self.assertIsNotNone(
            m,
            "BUG-MULTISIG-NARROW-VARS: ``_PRICE_LIKE_FIELDS`` "
            "must be declared so the EXTRA regex excludes "
            "columns already covered by the legacy ``_VAR_RE``.",
        )

    def test_signal_count_unions_two_regexes(self):
        """``signal_count`` must call BOTH ``_VAR_RE.findall`` and
        ``_extra_var_re().findall`` and return the union size —
        not just the legacy regex."""
        code = _read_code(self.SRC)
        fn_match = re.search(
            r"def\s+signal_count\s*\([^)]*\)\s*->\s*int\s*:.*?(?=\n(?:def|class)\s|\Z)",
            code,
            re.DOTALL,
        )
        self.assertIsNotNone(fn_match, "signal_count not found")
        body = fn_match.group(0)
        self.assertIn(
            "_VAR_RE.findall", body,
            "BUG-MULTISIG-NARROW-VARS: signal_count must still "
            "match the legacy _VAR_RE price columns.",
        )
        self.assertIn(
            "_extra_var_re()", body,
            "BUG-MULTISIG-NARROW-VARS: signal_count must also "
            "call _extra_var_re().findall so fundamental "
            "columns are counted.",
        )
        self.assertIn(
            " | ", body,
            "BUG-MULTISIG-NARROW-VARS: signal_count must take "
            "the union of the two regex match sets.",
        )

    def test_is_multi_signal_unions_two_regexes(self):
        """``is_multi_signal`` must call BOTH ``_VAR_RE.findall``
        and ``_extra_var_re().findall`` and require at least 2
        distinct values in the union."""
        code = _read_code(self.SRC)
        fn_match = re.search(
            r"def\s+is_multi_signal\s*\([^)]*\)\s*->\s*bool\s*:.*?(?=\n(?:def|class)\s|\Z)",
            code,
            re.DOTALL,
        )
        self.assertIsNotNone(fn_match, "is_multi_signal not found")
        body = fn_match.group(0)
        self.assertIn(
            "_VAR_RE.findall", body,
            "BUG-MULTISIG-NARROW-VARS: is_multi_signal must "
            "still match the legacy _VAR_RE price columns.",
        )
        self.assertIn(
            "_extra_var_re()", body,
            "BUG-MULTISIG-NARROW-VARS: is_multi_signal must "
            "also call _extra_var_re().findall so fundamental "
            "factors (e.g. rank(roe) * ts_mean(pe, 20)) are "
            "not mis-classified as single-signal.",
        )
        self.assertIn(
            " | ", body,
            "BUG-MULTISIG-NARROW-VARS: is_multi_signal must "
            "take the union of the two regex match sets.",
        )

    def test_runtime_fundamental_factor_is_multi_signal(self):
        """End-to-end: ``is_multi_signal("rank(roe) * ts_mean(pe, 20)")``
        must now return True (was False before the fix because
        vars_set was empty)."""
        miner = _try_import_miner()
        # roe and pe are both in FUNDAMENTAL_FIELDS. The pre-fix
        # code's _VAR_RE didn't match either, so vars_set was
        # empty and is_multi_signal returned False.
        result = miner.is_multi_signal("rank(roe) * ts_mean(pe, 20)")
        self.assertIs(
            result, True,
            "BUG-MULTISIG-NARROW-VARS: is_multi_signal must "
            "return True for a factor that references two "
            "distinct fundamental columns. Pre-fix: False "
            "because _VAR_RE didn't match roe / pe.",
        )

    def test_runtime_signal_count_counts_fundamentals(self):
        """End-to-end: ``signal_count("rank(roe) + rank(pe)")``
        must return 2 (was 0 before the fix)."""
        miner = _try_import_miner()
        result = miner.signal_count("rank(roe) + rank(pe)")
        self.assertEqual(
            result, 2,
            f"BUG-MULTISIG-NARROW-VARS: signal_count must "
            f"return 2 for 'rank(roe) + rank(pe)' (pre-fix: 0). "
            f"Got {result}.",
        )

    def test_runtime_price_factor_still_multi_signal(self):
        """Sanity: pre-existing price-column factors must STILL
        be classified as multi-signal (regression guard)."""
        miner = _try_import_miner()
        # close + volume — both in _VAR_RE. The fix must not
        # have regressed this path.
        result = miner.is_multi_signal("rank(close) * ts_mean(volume, 20)")
        self.assertIs(
            result, True,
            "BUG-MULTISIG-NARROW-VARS: the fix must not "
            "regress pre-existing price-column factors. "
            "is_multi_signal('rank(close) * ts_mean(volume, 20)') "
            "should still be True.",
        )


# ─────────────────────────────────────────────────────────────
# BUG-EXTRACT-INNER-EXPR: _extract_expression must return the
# OUTERMOST expression, not the inner one.
# ─────────────────────────────────────────────────────────────

class TestBugExtractInnerExpr(unittest.TestCase):
    """Pin the BUG-EXTRACT-INNER-EXPR fix:

    ``_extract_expression`` must iterate the operator matches
    forward (not reversed) so the outermost operator at the
    start of the LLM response is tried first. The scanner's
    ``valid_end`` is updated each time depth returns to 0, so
    a trailing ``+ ts_mean(...)`` after the first scanned
    expression is naturally captured.
    """

    SRC = "quantgpt/services/miner.py"

    @staticmethod
    def _extract_body(code: str) -> str:
        m = re.search(
            r"def\s+_extract_expression\s*\([^)]*\)[^:]*:.*?(?=\n    (?:def|@|async\s+def|class)\s|\Z)",
            code,
            re.DOTALL,
        )
        return m.group(0) if m else ""

    def test_no_reversed_matches_call(self):
        """The implementation must NOT iterate ``reversed(matches)``
        — that path returned the inner expression first.

        Match the actual usage pattern ``for ... in reversed(matches):``
        rather than the literal substring (the BUG-AUDIT docstring
        itself mentions ``reversed(matches)`` in its rationale, but
        not as an executable call)."""
        code = _read_code(self.SRC)
        body = self._extract_body(code)
        # The actual buggy code was ``for m in reversed(matches):``.
        # The docstring mentions ``reversed(matches)`` but never as
        # a ``for ... in`` iteration target.
        m = re.search(r"for\s+\w+\s+in\s+reversed\s*\(\s*matches\s*\)\s*:", body)
        self.assertIsNone(
            m,
            "BUG-EXTRACT-INNER-EXPR: _extract_expression must "
            "NOT contain ``for m in reversed(matches):``. The "
            "reverse iteration returned the INNER expression first "
            "for input like 'rank(close) + ts_mean(volume, 20)' "
            "and silently dropped the outer rank(...) wrapper.",
        )

    def test_forward_iteration_pattern(self):
        """The implementation must iterate the matches list forward."""
        code = _read_code(self.SRC)
        body = self._extract_body(code)
        self.assertRegex(
            body, r"for\s+m\s+in\s+matches\s*:",
            "BUG-EXTRACT-INNER-EXPR: _extract_expression must "
            "iterate forward (``for m in matches:``). The "
            "scanner's valid_end is updated every time depth "
            "returns to 0, so a trailing ``+ ts_mean(...)`` is "
            "captured by the first iteration.",
        )

    def test_runtime_returns_full_expression(self):
        """End-to-end: ``_extract_expression("rank(close) + ts_mean(volume, 20)")``
        must return the full string, not just the inner ts_mean
        expression."""
        miner = _try_import_miner()
        text = "rank(close) + ts_mean(volume, 20)"
        result = miner.ExpressionGenerator._extract_expression(text)
        self.assertIsNotNone(
            result,
            "BUG-EXTRACT-INNER-EXPR: _extract_expression must "
            "not return None for valid input.",
        )
        self.assertIn(
            "rank", result,
            "BUG-EXTRACT-INNER-EXPR: outer 'rank' wrapper must "
            "be present in result.",
        )
        self.assertIn(
            "ts_mean", result,
            "BUG-EXTRACT-INNER-EXPR: 'ts_mean' term must be "
            "present in result (full expression, not just the "
            "outer operator).",
        )
        # Strict equality — the outer wrapper and the + term
        # must both be present.
        self.assertEqual(
            result.strip(), "rank(close) + ts_mean(volume, 20)",
            f"BUG-EXTRACT-INNER-EXPR: expected the full "
            f"expression, got {result!r}. The outer rank(...) "
            f"wrapper must not be silently dropped.",
        )

    def test_runtime_handles_chinese_text(self):
        """Real LLM responses include Chinese explanation before
        the expression. The extractor must skip the Chinese
        explanation and still return the full outer expression."""
        miner = _try_import_miner()
        text = (
            "好的，这是一个因子表达式：\n"
            "rank(close) + ts_mean(volume, 20)\n"
            "希望对您有帮助。"
        )
        result = miner.ExpressionGenerator._extract_expression(text)
        self.assertIsNotNone(
            result,
            "BUG-EXTRACT-INNER-EXPR: must handle Chinese "
            "explanation + trailing text.",
        )
        self.assertEqual(
            result.strip(), "rank(close) + ts_mean(volume, 20)",
            f"BUG-EXTRACT-INNER-EXPR: expected full expression "
            f"after Chinese prefix, got {result!r}",
        )

    def test_runtime_returns_none_for_no_operator(self):
        """Regression guard: text with no recognised operator
        must still return None."""
        miner = _try_import_miner()
        # No operator — only Chinese explanation.
        text = "这是一个没有任何算子的纯中文段落。"
        result = miner.ExpressionGenerator._extract_expression(text)
        self.assertIsNone(
            result,
            f"BUG-EXTRACT-INNER-EXPR: must still return None "
            f"for text with no recognised operator (got {result!r}).",
        )

    def test_runtime_returns_single_operator_expression(self):
        """Sanity: a single-operator expression must still be
        extracted correctly (regression guard for the simpler
        case)."""
        miner = _try_import_miner()
        text = "rank(close)"
        result = miner.ExpressionGenerator._extract_expression(text)
        self.assertIsNotNone(
            result,
            "BUG-EXTRACT-INNER-EXPR: single-operator extraction "
            "regression.",
        )
        self.assertEqual(
            result.strip(), "rank(close)",
            f"BUG-EXTRACT-INNER-EXPR: single-operator extract "
            f"mismatch — got {result!r}",
        )


# ─────────────────────────────────────────────────────────────
# Cross-cutting sanity: both fixes do not break each other.
# ─────────────────────────────────────────────────────────────

class TestBugAuditCrossSanity(unittest.TestCase):
    """Sanity tests verifying that the two fixes do not
    interfere with each other."""

    def test_bug_audit_comments_present(self):
        """Both BUG-AUDIT comment blocks must be present so
        future audits can find them."""
        code = _read_code("quantgpt/services/miner.py")
        self.assertIn(
            "BUG-MULTISIG-NARROW-VARS", code,
            "BUG-AUDIT-2026-06-09: the BUG-MULTISIG-NARROW-VARS "
            "comment block is missing from miner.py — the "
            "fix documentation must be preserved so future "
            "audits can trace the rationale.",
        )
        self.assertIn(
            "BUG-EXTRACT-INNER-EXPR", code,
            "BUG-AUDIT-2026-06-09: the BUG-EXTRACT-INNER-EXPR "
            "comment block is missing from miner.py.",
        )

    def test_bug_audit_date_present(self):
        """The 2026-06-09 audit date must appear in the comment
        blocks."""
        # (Read raw source, not stripped — comments are preserved here.)
        src = _read("quantgpt/services/miner.py")
        self.assertIn(
            "2026-06-09", src,
            "BUG-AUDIT-2026-06-09: the audit date must be "
            "preserved in the BUG-AUDIT comments so future "
            "audits can date the fix.",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)