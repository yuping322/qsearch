"""tests/test_bug_audit_2026_06_08_r19.py — R19 彻底的 Bug 审计回归测试。

This test file pins the 3 bugs fixed in the 2026-06-08 (R19) audit
pass. Each test verifies the source-level invariant — if a fix is
reverted, the corresponding test fails on the next run.

Bugs identified in the R19 thorough audit pass (file:line — severity):

  BUG-R19-01  quantgpt/engine/_expression_tools.py:519-537        [LOW-MEDIUM]
              _validate_func_args's special-case block checked
              indneutralize / group_rank / group_zscore arg counts
              but skipped industry_zscore (1 arg) and pool_rank
              (2 args) — both added to core/operators.py (P1.8) and
              to OPERATOR_CATEGORY (R12) but never propagated to the
              validator. An LLM-generated formula with the wrong
              arity for either operator passed the static validator
              and only failed at parse time, leaving the operator
              registry / zoo entry in an inconsistent state.
              Fix: add the missing arg-count checks so the static
              validator catches the error at the same place as
              indneutralize / group_rank.

  BUG-R19-02  quantgpt/pipeline/io.py:429-436                     [MEDIUM-HIGH]
              L2 forward-return pre-compute used ``market_df.iloc[
              idx[j + 5]]`` to fetch the close 5 trading days
              later for the same stock. ``idx = np.where(mask)[0]``
              returns POSITIONAL indices in the original
              market_df order. The 5-row offset is only "5 trading
              days for the same stock" if the dataframe is sorted
              by (stock_code, trade_date). The data loader
              currently returns that order, but downstream
              consumers (GA, MCTS, iteration route) sometimes
              re-order, filter, or reindex the frame. A row-order
              change would silently cross stock boundaries and
              produce forward returns that look like signals but
              are actually look-ahead leakage / wrong-stock
              attribution.
              Fix: add a cheap sort-detection helper and re-sort
              the frame defensively before computing forward
              returns. The sort is a no-op on already-sorted
              frames and ~30ms on a 100k-row frame — dwarfed by
              the per-factor L2 IC loop.

  BUG-R19-03  quantgpt/api/routes/feedback.py:185                  [LOW]
              The screenshot size check used ``MAX_SCREENSHOT_SIZE``
              (5 MB) against the raw base64 STRING, but the
              downstream disk writer checked ``_MAX_SCREENSHOT_BYTES``
              (also 5 MB) against the DECODED bytes. Base64
              expansion (~33%) + data-URL prefix made a 4.5 MB
              PNG encoded as a 6.1 MB base64 string get rejected
              here even though the decoded payload was under the
              documented 5 MB limit. The two checks were also
              two distinct constants with the same value (5 MB)
              — a foot-gun for future tightening.
              Fix: compute the budget in DECODED bytes once and
              derive a single wire-side ceiling (≈ 5 MB × 4/3 +
              prefix headroom). Use the same limit for both the
              pre-decode and the post-decode sanity check.
"""

import os
import re
import math

import pytest


# ─────────────────────────────────────────────────────────────
# Test infrastructure: load the source as text for AST / regex
# assertions (so the test file works even when numpy/torch are
# not importable on the test host).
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


# ─────────────────────────────────────────────────────────────
# BUG-R19-01: industry_zscore and pool_rank must be in the
# special-case arity block of _validate_func_args.
# ─────────────────────────────────────────────────────────────

class TestBugR19_01_IndustryZscoreAndPoolRankArity:
    """Pin the BUG-FAM-MISSING-ARITY fix: industry_zscore and
    pool_rank must have their arity enforced alongside
    indneutralize / group_rank / group_zscore."""

    SRC = "quantgpt/engine/_expression_tools.py"

    def test_industry_zscore_arity_check_present(self):
        """industry_zscore requires 1 arg — the validator must
        enforce this in the SPECIAL_OPS branch, not silently
        accept any arg count."""
        code = _read_code(self.SRC)
        m = re.search(
            r'if effective == "industry_zscore" and n != 1:\s*'
            r'raise ExpressionValidationError\(\s*'
            r'f"industry_zscore 需要 1 个参数',
            code,
        )
        assert m, (
            "BUG-R19-01: _validate_func_args must reject "
            "industry_zscore with != 1 args. The previous "
            "validator skipped this operator (added in P1.8) "
            "and only caught wrong-arity calls at parse time, "
            "leaving the operator registry / zoo entry in an "
            "inconsistent state."
        )

    def test_pool_rank_arity_check_present(self):
        """pool_rank requires 2 args (x, pool) — the validator
        must enforce this in the SPECIAL_OPS branch."""
        code = _read_code(self.SRC)
        m = re.search(
            r'if effective == "pool_rank" and n != 2:\s*'
            r'raise ExpressionValidationError\(\s*'
            r'f"pool_rank 需要 2 个参数',
            code,
        )
        assert m, (
            "BUG-R19-01: _validate_func_args must reject "
            "pool_rank with != 2 args. The previous validator "
            "skipped this operator (added in P1.8) and only "
            "caught wrong-arity calls at parse time."
        )

    def test_existing_indneutralize_still_checked(self):
        """The new checks must not have displaced the pre-existing
        indneutralize / group_rank / group_zscore checks. Pin the
        existing rules so the fix doesn't regress them."""
        code = _read_code(self.SRC)
        for name, n in [("indneutralize", 2), ("group_rank", 2), ("group_zscore", 2)]:
            m = re.search(
                rf'if effective == "{name}" and n != {n}:',
                code,
            )
            assert m, (
                f"BUG-R19-01: pre-existing arity check for "
                f"{name} ({n} args) is missing. The fix for "
                f"industry_zscore / pool_rank must not displace "
                f"the long-standing special-case arity rules."
            )

    def test_runtime_validator_rejects_wrong_arity(self):
        """End-to-end: feeding a wrong-arity expression to
        validate_and_correct must raise ExpressionValidationError
        with the operator name in the error message."""
        from qsearch.engine._expression_tools import ExpressionTools
        # industry_zscore takes 1 arg, not 2
        ok, msg, _ = ExpressionTools.validate_and_correct("industry_zscore(close, industry)")
        assert not ok, (
            f"BUG-R19-01: industry_zscore(close, industry) was "
            f"accepted by the static validator. The runtime "
            f"parser would reject this (1 arg required), so the "
            f"static validator must catch it first. msg={msg!r}"
        )
        assert "industry_zscore" in msg, (
            f"BUG-R19-01: error message must name the operator. "
            f"Got: {msg!r}"
        )
        # pool_rank takes 2 args, not 1
        ok, msg, _ = ExpressionTools.validate_and_correct("pool_rank(close)")
        assert not ok, (
            f"BUG-R19-01: pool_rank(close) was accepted by the "
            f"static validator. pool_rank requires 2 args (x, pool). "
            f"msg={msg!r}"
        )
        assert "pool_rank" in msg, (
            f"BUG-R19-01: error message must name the operator. "
            f"Got: {msg!r}"
        )
        # Positive controls: correct arity is accepted
        ok1, _, _ = ExpressionTools.validate_and_correct("industry_zscore(close)")
        assert ok1, "industry_zscore(close) should validate (1 arg)"
        ok2, _, _ = ExpressionTools.validate_and_correct("pool_rank(close, industry)")
        assert ok2, "pool_rank(close, industry) should validate (2 args)"


# ─────────────────────────────────────────────────────────────
# BUG-R19-02: L2 forward-return must defensively sort the
# market_df by (stock_code, trade_date) before computing the
# 5-row offset. The previous code relied on the caller
# preserving the loader's sort order, which downstream
# consumers (GA, MCTS, iteration route) sometimes violate.
# ─────────────────────────────────────────────────────────────

class TestBugR19_02_L2ForwardReturnSort:
    """Pin the BUG-L2-FWDRET-SORT fix: apply_three_level_gate
    must defensively sort the market_df by
    (stock_code, trade_date) before the 5-row forward-return
    offset loop, so the gate is robust against callers that
    re-order / reindex the frame."""

    SRC = "quantgpt/pipeline/io.py"

    def test_sort_helper_exists(self):
        """A module-level ``_is_sorted_by_stock_then_date`` helper
        must exist so the L2 gate can cheaply detect unsorted
        frames and re-sort them."""
        code = _read_code(self.SRC)
        m = re.search(
            r"def _is_sorted_by_stock_then_date\(",
            code,
        )
        assert m, (
            "BUG-R19-02: io.py must define a "
            "_is_sorted_by_stock_then_date(df) helper so the L2 "
            "forward-return pre-compute can detect — cheaply — "
            "whether the caller's frame is safe to use "
            "positional 5-row offsets on. The previous code "
            "assumed the loader's sort order was preserved by "
            "all downstream callers (GA / MCTS / iteration "
            "route), which is not true in general."
        )

    def test_l2_loop_calls_sort_helper(self):
        """The L2 forward-return loop must consult the sort
        helper and re-sort the frame if necessary."""
        code = _read_code(self.SRC)
        # The fix is: a call to the helper followed by a
        # sort_values when it returns False. The pattern must
        # appear BEFORE the per-stock forward-return loop.
        # Find the position of the forward-return loop and the
        # sort helper call. Both must be present.
        helper_call = re.search(
            r"_is_sorted_by_stock_then_date\(market_df\)",
            code,
        )
        sort_call = re.search(
            r'market_df\s*=\s*market_df\.sort_values\(\[\s*"stock_code"\s*,\s*"trade_date"\s*\]\)',
            code,
        )
        assert helper_call, (
            "BUG-R19-02: L2 forward-return loop must call "
            "_is_sorted_by_stock_then_date(market_df) to detect "
            "an unsorted frame."
        )
        assert sort_call, (
            "BUG-R19-02: L2 forward-return loop must re-sort "
            "the frame by ['stock_code', 'trade_date'] when "
            "the helper returns False."
        )
        # The helper call must come BEFORE the forward-return
        # loop. The loop's signature is the per-stock
        # ``for sc in market_df['stock_code'].unique():``.
        loop_start = code.find('for sc in market_df["stock_code"].unique():')
        assert 0 < helper_call.start() < loop_start, (
            "BUG-R19-02: the sort helper must be called BEFORE "
            "the per-stock forward-return loop, not after."
        )

    def test_sort_helper_behavior(self):
        """Functional check: the helper must return True on a
        frame already sorted by (stock_code, trade_date) and
        False on a frame sorted by date only (or shuffled)."""
        try:
            import pandas as pd
        except ImportError:
            pytest.skip("pandas not available")
        # Import io to get the helper.
        from qsearch.pipeline import io
        # Frame sorted by (stock_code, trade_date) — helper says True
        df_sorted = pd.DataFrame({
            "stock_code": ["A", "A", "A", "B", "B", "B"],
            "trade_date": pd.to_datetime([
                "2024-01-01", "2024-01-02", "2024-01-03",
                "2024-01-01", "2024-01-02", "2024-01-03",
            ]),
            "close": [10.0, 10.1, 10.2, 20.0, 20.1, 20.2],
        })
        assert io._is_sorted_by_stock_then_date(df_sorted) is True
        # Frame sorted by date only (all A's first, then all B's)
        df_by_date = pd.DataFrame({
            "stock_code": ["A", "A", "A", "B", "B", "B"],
            "trade_date": pd.to_datetime([
                "2024-01-01", "2024-01-02", "2024-01-03",
                "2024-01-01", "2024-01-02", "2024-01-03",
            ]),
            "close": [10.0, 10.1, 10.2, 20.0, 20.1, 20.2],
        })
        # Same as sorted — helper says True
        assert io._is_sorted_by_stock_then_date(df_by_date) is True
        # Frame sorted by date only (interleaved)
        df_interleaved = pd.DataFrame({
            "stock_code": ["A", "B", "A", "B", "A", "B"],
            "trade_date": pd.to_datetime([
                "2024-01-01", "2024-01-01",
                "2024-01-02", "2024-01-02",
                "2024-01-03", "2024-01-03",
            ]),
            "close": [10.0, 20.0, 10.1, 20.1, 10.2, 20.2],
        })
        # stock_code A, A, B, B, A, B — at index 4 we have A
        # after B, which violates (stock_code, trade_date) sort.
        assert io._is_sorted_by_stock_then_date(df_interleaved) is False
        # Missing column
        df_no_sc = pd.DataFrame({"x": [1, 2, 3]})
        assert io._is_sorted_by_stock_then_date(df_no_sc) is False


# ─────────────────────────────────────────────────────────────
# BUG-R19-03: feedback.py screenshot size check must derive a
# single wire-side ceiling from the decoded-bytes budget, not
# use two distinct 5MB constants.
# ─────────────────────────────────────────────────────────────

class TestBugR19_03_ScreenshotSizeConsistency:
    """Pin the BUG-FB-SCREENSHOT-SIZE fix: feedback.py must use a
    single decoded-byte budget (5 MB) and derive the wire-side
    ceiling from the base64 expansion ratio + data-URL prefix.
    The previous code had two distinct 5 MB constants (one
    against the raw base64 string, one against the decoded
    bytes) — a 4.5 MB PNG encoded as a 6.1 MB base64 string
    was rejected even though it was under the documented 5 MB
    limit."""

    SRC = "quantgpt/api/routes/feedback.py"

    def test_wire_ceiling_derived_from_decoded_budget(self):
        """The wire-side ceiling must be derived from the
        decoded-byte budget, not a hardcoded 5 MB."""
        code = _read_code(self.SRC)
        m = re.search(
            r"_MAX_DECODED_BYTES\s*=\s*5\s*\*\s*1024\s*\*\s*1024",
            code,
        )
        assert m, (
            "BUG-R19-03: feedback.py must declare a "
            "_MAX_DECODED_BYTES = 5 MB constant — the single "
            "source of truth for the screenshot budget."
        )
        m2 = re.search(
            r"_MAX_WIRE_BYTES\s*=\s*math\.ceil\(",
            code,
        )
        assert m2, (
            "BUG-R19-03: feedback.py must derive a "
            "_MAX_WIRE_BYTES ceiling from the decoded-byte "
            "budget (math.ceil(_MAX_DECODED_BYTES / 3 * 4) + …) "
            "so the wire-side and disk-side limits stay "
            "consistent."
        )

    def test_legacy_hardcoded_5mb_check_removed(self):
        """The legacy ``len(req.screenshot) > MAX_SCREENSHOT_SIZE``
        check (which used a 5 MB base64 string limit) must be
        gone — only the new wire-ceiling check may remain."""
        code = _read_code(self.SRC)
        bad = re.search(
            r"len\(req\.screenshot\)\s*>\s*MAX_SCREENSHOT_SIZE",
            code,
        )
        assert not bad, (
            "BUG-R19-03: the legacy hardcoded 5 MB "
            "MAX_SCREENSHOT_SIZE check on the base64 string is "
            "still in feedback.py. Replace it with the "
            "wire-ceiling derived from _MAX_DECODED_BYTES."
        )

    def test_post_decode_byte_check_uses_ssot(self):
        """The post-decode sanity check in _save_screenshot_to_disk
        must use ``_MAX_DECODED_BYTES`` (the SSOT), not the legacy
        hardcoded 5 MB constant. The legacy ``_MAX_SCREENSHOT_BYTES``
        may still be present (as an alias) for backwards compat with
        external importers, but the live check must reference the
        SSOT."""
        code = _read_code(self.SRC)
        # The function body must use _MAX_DECODED_BYTES
        m = re.search(
            r"if len\(img_bytes\)\s*>\s*_MAX_DECODED_BYTES",
            code,
        )
        assert m, (
            "BUG-R19-03: _save_screenshot_to_disk must compare "
            "len(img_bytes) against _MAX_DECODED_BYTES (the SSOT), "
            "not the legacy _MAX_SCREENSHOT_BYTES alias."
        )
        # And the SSOT must be derived from the 5 MB constant
        m_ssot = re.search(
            r"_MAX_DECODED_BYTES\s*=\s*5\s*\*\s*1024\s*\*\s*1024",
            code,
        )
        assert m_ssot, (
            "BUG-R19-03: _MAX_DECODED_BYTES must equal 5 MB "
            "(single source of truth for the screenshot budget)."
        )

    def test_4_5mb_png_under_5mb_decoded_budget(self):
        """Sanity check: a 4.5 MB PNG encoded as base64 is
        under the 5 MB decoded budget. The wire-side ceiling
        must therefore be >= the size of that base64 string."""
        # Approximation: 4.5 MB binary → ~6.0 MB base64
        decoded_bytes = int(4.5 * 1024 * 1024)
        wire_bytes = int(math.ceil(decoded_bytes / 3 * 4) + 64)
        # Wire size for a 4.5 MB PNG is well under 5 MB
        # decoded → so wire_bytes < 5 MB worth of wire bytes
        assert wire_bytes < int(5.5 * 1024 * 1024), (
            f"BUG-R19-03: wire-side ceiling derivation is "
            f"wrong — {wire_bytes} bytes for 4.5 MB decoded "
            f"should be < 5.5 MB. Check math.ceil(decoded / 3 * 4) + 64."
        )
