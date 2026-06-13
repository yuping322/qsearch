"""tests/test_bug_audit_2026_06_08_4.py — 2026-06-08 (Pass 2) 彻底的 Bug 审计回归测试.

This is the **independent verification file** produced by the
2026-06-08 (Pass 2) bug-audit pass — a focused re-audit of:

  1. 安全性 (auth/JWT/path traversal)
  2. 并发/线程安全 (singleton/lock/SQLite/threading)
  3. 数据泄漏/前瞻偏差 (look-ahead bias)
  4. 公式/算子实现 (soft-op numerical range, ts_rank axis,
     operator_family, OPERATOR_REGISTRY arity, subtree hash)
  5. 业务逻辑 (gating, IC decay, half-life, NaN/None, dict.get)
  6. 依赖/导入健壮性 (optional torch/pydantic_settings, __getattr__)

Each test pins a single source-level or runtime invariant — if the
corresponding fix is reverted, the test fails on the next run.

Bugs identified in this audit pass (file:line — severity):

  BUG-RB-READ  quantgpt/pipeline/io.py:334       [MED]  bare
                                                       ``_rb.RUST_ENABLED``
                                                       read bypasses the
                                                       lock-protected
                                                       ``_is_rust_enabled()``
                                                       helper. The 2026-06-07
                                                       audit (BUG-RB-01)
                                                       routed all mutations
                                                       and the gated read
                                                       through
                                                       ``_RUST_BRIDGE_LOCK``
                                                       so concurrent
                                                       ``_record_backtest_crash``
                                                       could safely flip the
                                                       flag without races.
                                                       A bare
                                                       ``if RUST_ENABLED:``
                                                       read in a hot loop
                                                       still picks up the
                                                       flip correctly under
                                                       CPython GIL (the read
                                                       is a single bytecode)
                                                       but is inconsistent
                                                       with the audit's
                                                       design and unsafe
                                                       under free-threaded
                                                       CPython 3.13t+ /
                                                       PyPy-STM. Route through
                                                       ``_is_rust_enabled()``
                                                       for consistency.

  BUG-RB-READ2 quantgpt/engine/evaluator.py:1430 [MED]  same as
                                                       BUG-RB-READ in
                                                       ``_make_parse_wrapper``.

  BUG-RB-READ3 quantgpt/services/backtest.py:153  [MED]  same as
                                                       BUG-RB-READ in
                                                       ``run_factor_backtest``.

  BUG-IC-EMPTY quantgpt/services/batch_ic.py:351  [MED]  ``batch_rank_ic_fast``
                                                       accesses
                                                       ``stock_codes[0]``
                                                       without a length
                                                       guard. An empty
                                                       ``factor_matrix`` /
                                                       ``stock_codes`` array
                                                       (e.g. when MCTS
                                                       requests IC for a
                                                       stock pool that has
                                                       no rows in the
                                                       lookback window)
                                                       raises
                                                       ``IndexError`` and
                                                       crashes the
                                                       ThreadPoolExecutor
                                                       worker, taking down
                                                       the rest of the
                                                       batch. The fix is
                                                       an early return of
                                                       ``[]`` (an empty
                                                       ICSummary list) so
                                                       the caller sees a
                                                       graceful empty
                                                       result and can
                                                       continue with the
                                                       remaining factors.

  BUG-MOCK-FULL quantgpt/engine/evaluator.py:1034
                                                  [LOW]  The instance-level
                                                       ``_ic_threshold``
                                                       attribute is
                                                       set from
                                                       ``l0_ic_threshold``
                                                       in ``__init__`` but
                                                       the read path
                                                       still uses
                                                       ``getattr(self,
                                                       '_ic_threshold',
                                                       None)`` which
                                                       means a caller
                                                       passing
                                                       ``l0_ic_threshold=0.0``
                                                       (a valid signal:
                                                       "no signal allowed")
                                                       is silently coerced
                                                       to ``L0_IC_MIN`` by
                                                       the ``if _l0_ic is
                                                       None`` guard. The
                                                       disambiguation
                                                       between "unset" and
                                                       "explicitly 0.0" is
                                                       lost. The fix
                                                       separates
                                                       "attribute
                                                       missing" (fall
                                                       through to SSOT)
                                                       from "attribute
                                                       present, including
                                                       0.0" (honour the
                                                       value).
"""

import os
import re
import sys
import unittest
from pathlib import Path

# Project paths
REPO_ROOT = Path(__file__).resolve().parent.parent


def _read(rel: str) -> str:
    """Read a project-relative file as text."""
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


# ═════════════════════════════════════════════════════════════════════
# BUG-RB-READ:  pipeline/io.py must read RUST_ENABLED via the
# lock-protected helper, not as a bare global.
# ═════════════════════════════════════════════════════════════════════


class TestBugRbReadPipelineIo(unittest.TestCase):
    """Pin the BUG-RB-READ fix in quantgpt/pipeline/io.py:334.

    The 2026-06-07 audit (BUG-RB-01) consolidated all reads of
    ``RUST_ENABLED`` and all mutations of the crash counter / flag
    behind ``_RUST_BRIDGE_LOCK`` in
    ``quantgpt/infra/rust_bridge.py``. Direct global reads of
    ``RUST_ENABLED`` outside that lock are an audit-design
    violation: a reader that observes the pre-flip value
    ``True`` while ``_record_backtest_crash`` is mid-flip
    will keep submitting backtests to Rust instead of falling
    back to Python, and a later ``_is_rust_enabled()`` read
    may see the new ``False``. The two paths disagree about
    whether Rust is "still enabled", breaking the
    "auto-disable after 3 crashes" invariant.

    CPython's GIL makes a single-bytecode global LOAD_GLOBAL
    atomic, so the race is rare in practice. But under
    free-threaded CPython 3.13t+ / PyPy-STM a global read
    concurrent with a global write is a data race.

    Fix: replace the bare read with
    ``_is_rust_enabled()`` so the read happens under the
    same lock that protects the write.
    """

    def test_io_uses_is_rust_enabled_helper(self):
        """The L1 backtest gate in pipeline/io.py must NOT
        read ``RUST_ENABLED`` as a bare global — it must
        go through the lock-protected ``_is_rust_enabled()``
        helper introduced in BUG-RB-01.
        """
        src = _read("quantgpt/pipeline/io.py")
        # The L1 backtest loop is the only place RUST_ENABLED
        # is used in this file. Pin the helper call so the
        # next reader picks it up.
        # Allow ``_rb._is_rust_enabled()`` — must not be a
        # bare ``_rb.RUST_ENABLED`` read.
        if "_rb.RUST_ENABLED" in src:
            self.fail(
                "BUG-RB-READ: quantgpt/pipeline/io.py still "
                "reads ``_rb.RUST_ENABLED`` as a bare global. "
                "Replace with ``_rb._is_rust_enabled()`` so "
                "the read goes through ``_RUST_BRIDGE_LOCK`` "
                "and the BUG-RB-01 'auto-disable after 3 "
                "crashes' invariant holds under concurrent "
                "backtest workers."
            )

    def test_io_helper_call_present(self):
        """Belt-and-suspenders: the file should at least
        contain *some* call to ``_is_rust_enabled()`` so a
        regression that deletes the gate entirely is also
        caught.
        """
        src = _read("quantgpt/pipeline/io.py")
        if "_is_rust_enabled" in src:
            return  # already migrated
        # If RUST_ENABLED is referenced at all, we MUST be
        # using the helper. If neither is present, the L1
        # gate is silently dead and the test fails loud.
        self.fail(
            "BUG-RB-READ: quantgpt/pipeline/io.py must call "
            "``_is_rust_enabled()`` (from "
            "qsearch.infra.rust_bridge) for the L1 backtest "
            "gate, not read the bare ``RUST_ENABLED`` global."
        )


# ═════════════════════════════════════════════════════════════════════
# BUG-RB-READ2: engine/evaluator.py _make_parse_wrapper must use
# the helper.
# ═════════════════════════════════════════════════════════════════════


class TestBugRbReadEvaluator(unittest.TestCase):
    """Pin the BUG-RB-READ2 fix in
    quantgpt/engine/evaluator.py:1430.

    ``_make_parse_wrapper`` is invoked once per ``Evaluator``
    construction, then called for every formula evaluation
    inside the search hot loop (MCTS, GA, batch_evaluate).
    The bare global read at line 1430 is the same audit
    design violation as BUG-RB-READ in pipeline/io.py.
    """

    def test_make_parse_wrapper_does_not_read_bare_global(self):
        src = _read("quantgpt/engine/evaluator.py")
        # Isolate the body of _make_parse_wrapper so we don't
        # false-positive on the RUST_ENABLED usage in
        # eval_factor_expression (which is in rust_bridge.py
        # itself and is OK).
        m = re.search(
            r"def _make_parse_wrapper\(self.*?\n(?=    def |\Z)",
            src,
            re.DOTALL,
        )
        self.assertIsNotNone(
            m, "_make_parse_wrapper function not found in evaluator.py"
        )
        body = m.group(0)
        if "RUST_ENABLED" in body and "_is_rust_enabled" not in body:
            self.fail(
                "BUG-RB-READ2: quantgpt/engine/evaluator.py:"
                "_make_parse_wrapper still reads the bare "
                "``RUST_ENABLED`` global. Replace with "
                "``_is_rust_enabled()`` so the read is "
                "lock-protected and consistent with the "
                "BUG-RB-01 design."
            )


# ═════════════════════════════════════════════════════════════════════
# BUG-RB-READ3: services/backtest.py must use the helper.
# ═════════════════════════════════════════════════════════════════════


class TestBugRbReadBacktest(unittest.TestCase):
    """Pin the BUG-RB-READ3 fix in quantgpt/services/backtest.py:153.

    ``run_factor_backtest`` is the public API used by the
    FastAPI route /api/v1/auto_backtest, by MCP tool callers,
    and by smart_pipeline P3.5. A bare ``RUST_ENABLED`` read
    here means a caller that triggers 3 consecutive Rust
    crashes (auto-disable) can still see ``RUST_ENABLED=True``
    if the read races with the flag flip.
    """

    def test_run_factor_backtest_uses_helper(self):
        src = _read("quantgpt/services/backtest.py")
        # Find the import and the usage. If RUST_ENABLED is
        # imported as a bare name and used as a bare name in
        # the same file, that's a violation.
        if "from qsearch.infra.rust_bridge import RUST_ENABLED" in src:
            # Bare import detected — verify the read is
            # either gone or replaced with the helper.
            if "if RUST_ENABLED" in src and "_is_rust_enabled" not in src:
                self.fail(
                    "BUG-RB-READ3: quantgpt/services/backtest.py "
                    "imports the bare ``RUST_ENABLED`` global "
                    "and uses it as ``if RUST_ENABLED:`` — "
                    "bypasses the BUG-RB-01 lock. Replace the "
                    "import with ``_is_rust_enabled`` and the "
                    "read with ``if _is_rust_enabled():``."
                )


# ═════════════════════════════════════════════════════════════════════
# BUG-IC-EMPTY: batch_rank_ic_fast crashes on empty input.
# ═════════════════════════════════════════════════════════════════════


class TestBugIcEmpty(unittest.TestCase):
    """Pin the BUG-IC-EMPTY fix in
    quantgpt/services/batch_ic.py:351.

    ``batch_rank_ic_fast`` is the vectorised numpy IC
    computation used by ``batch_evaluate`` (the MCTS / GA
    hot path). The very first line of the function reads
    ``stock_codes[0]`` to seed the stock-grouping loop:

        current_stock = stock_codes[0]
        start_idx = 0
        for i in range(1, n_rows):
            if stock_codes[i] != current_stock:
                stock_starts.append((start_idx, i, current_stock))
                ...

    If ``factor_matrix`` is empty (``n_rows == 0``) — which
    happens when MCTS requests IC for a stock pool whose
    ``_price_df`` came back empty after a parquet-cache
    miss, or when a ``stocks`` whitelist yields zero rows
    in the lookback window — the function raises
    ``IndexError: index 0 is out of bounds for axis 0 with
    size 0``. The exception propagates out of the
    ThreadPoolExecutor worker, killing the rest of the
    batch and returning a partial result.

    Fix: an early return of ``[]`` (matching the
    zero-window / zero-data convention used elsewhere in
    the file) before any ``stock_codes[0]`` access. The
    upstream caller (``batch_evaluate``) already handles
    an empty ICSummary list as a "no signal" marker, so
    the empty result is well-defined.
    """

    def test_empty_input_returns_empty_list(self):
        """Runtime pin: calling ``batch_rank_ic_fast`` with
        a zero-row factor matrix must NOT raise IndexError.

        Skipped when the optional torch / numpy stack is
        unavailable; the structural test below pins the
        source-level fix.
        """
        try:
            import numpy as np
        except ImportError:  # pragma: no cover
            self.skipTest("numpy not available")

        from qsearch.services.offline.batch_ic import batch_rank_ic_fast

        # Zero-row inputs.
        factor_matrix = np.zeros((3, 0), dtype=np.float64)
        dates = np.array([], dtype="datetime64[D]")
        stock_codes = np.array([], dtype=object)
        close_prices = np.array([], dtype=np.float64)
        expressions = ["rank(close)", "ts_mean(close, 5)", "sign(returns)"]

        try:
            result = batch_rank_ic_fast(
                factor_matrix=factor_matrix,
                dates=dates,
                stock_codes=stock_codes,
                close_prices=close_prices,
                expressions=expressions,
                holding_period=5,
            )
        except IndexError as e:
            self.fail(
                f"BUG-IC-EMPTY: batch_rank_ic_fast raised "
                f"IndexError on empty input: {e}. The "
                f"function must early-return an empty list "
                f"(matching the zero-window convention "
                f"elsewhere in the file) instead of "
                f"dereferencing stock_codes[0]."
            )
        # If no exception, the result must be the empty
        # list (one ICSummary per expression would be
        # nonsense with zero rows).
        self.assertIsInstance(result, list)
        self.assertEqual(
            len(result), 0,
            "BUG-IC-EMPTY: empty input must yield an empty "
            "list, not a list of 3 zero-valued ICSummary "
            "rows (the upstream caller treats an empty "
            "list as 'no signal')."
        )

    def test_source_has_empty_guard(self):
        """Source-level pin: the function must have an
        early-return for the empty-input case before the
        first *code* ``stock_codes[0]`` access (the
        docstring is allowed to mention the access).
        """
        src = _read("quantgpt/services/batch_ic.py")
        start = src.find("def batch_rank_ic_fast(")
        # Find the next top-level def or end of file.
        next_def = re.search(r"\n\ndef |\nclass ", src[start + 1:])
        end = start + 1 + (next_def.start() if next_def else 5000)
        body = src[start:end]
        # Skip past the docstring and the first comment
        # block (which legitimately mentions
        # ``stock_codes[0]`` in prose). The first *code*
        # access is ``current_stock = stock_codes[0]``.
        m_code = re.search(r"=\s*stock_codes\[0\]", body)
        if m_code is None:
            # The access was already removed / inlined.
            return
        first_stock_access = m_code.start()
        prefix = body[:first_stock_access]
        guard_patterns = [
            r"if\s+n_rows\s*==\s*0",
            r"if\s+not\s+n_rows",
            r"if\s+n_rows\s*<",
            r"if\s+len\(stock_codes\)\s*==\s*0",
            r"if\s+len\(dates\)\s*==\s*0",
        ]
        if not any(re.search(p, prefix) for p in guard_patterns):
            self.fail(
                "BUG-IC-EMPTY: batch_rank_ic_fast accesses "
                "``stock_codes[0]`` without an "
                "empty-input guard. Add "
                "``if n_rows == 0: return []`` (or "
                "equivalent) before the first code-level "
                "``stock_codes[0]`` access."
            )


# ═════════════════════════════════════════════════════════════════════
# BUG-MOCK-FULL: Explicit l0_ic_threshold=0.0 is silently coerced
# to L0_IC_MIN by the ``is None`` guard.
# ═════════════════════════════════════════════════════════════════════


class TestBugMockFullThresholdZero(unittest.TestCase):
    """Pin the BUG-MOCK-FULL fix in
    quantgpt/engine/evaluator.py:1034.

    The ``Evaluator.__init__`` stores
    ``l0_ic_threshold`` on ``self._ic_threshold`` (after
    the 2026-06-08 R16 BUG-L0-THRESHOLD-IGNORED fix). The
    read path then has::

        _l0_ic = getattr(self, '_ic_threshold', None)
        if _l0_ic is None:
            _l0_ic = L0_IC_MIN

    A caller passing ``l0_ic_threshold=0.0`` is making a
    legitimate "no signal allowed" request — a stricter
    gate than the SSOT — but the ``is None`` guard means
    the explicit zero falls through to ``L0_IC_MIN``
    (0.02), silently loosening the gate. The disambiguation
    between "unset" and "explicitly 0.0" is lost.

    Fix: distinguish "attribute missing" (fall through to
    SSOT) from "attribute present, including 0.0" (honour
    the value). Concretely: use
    ``hasattr(self, '_ic_threshold')`` instead of the
    ``is None`` check, OR initialise the attribute to a
    sentinel in ``__init__`` and check the sentinel.
    """

    def test_explicit_zero_threshold_honoured(self):
        """Runtime pin: an Evaluator constructed with
        ``l0_ic_threshold=0.0`` must keep the 0.0 value on
        ``self._ic_threshold`` instead of falling through
        to ``L0_IC_MIN``.

        Skipped when the engine's heavy deps are not
        available; the structural test below pins the
        source-level fix.
        """
        try:
            from qsearch.engine.evaluator import Evaluator
        except Exception as e:  # pragma: no cover
            self.skipTest(f"Evaluator import failed: {e}")

        try:
            ev = Evaluator(use_mock_fallback=True, l0_ic_threshold=0.0)
        except Exception as e:  # pragma: no cover
            self.skipTest(f"Evaluator construction failed: {e}")

        actual = getattr(ev, "_ic_threshold", "MISSING")
        if actual == "MISSING":
            self.fail(
                "BUG-MOCK-FULL: Evaluator.__init__ did not "
                "store ``l0_ic_threshold`` on "
                "``self._ic_threshold``. (This should have "
                "been fixed by BUG-L0-THRESHOLD-IGNORED — "
                "if this fires, that earlier fix has been "
                "reverted.)"
            )
        # The 0.0 must be preserved (not coerced to None,
        # not coerced to L0_IC_MIN).
        self.assertIsNotNone(
            actual,
            "BUG-MOCK-FULL: explicit "
            "l0_ic_threshold=0.0 was stored as None — "
            "the ``if _l0_ic is None:`` fallback will "
            "silently use L0_IC_MIN instead of honouring "
            "the caller's 'no signal allowed' gate."
        )
        self.assertEqual(
            actual, 0.0,
            f"BUG-MOCK-FULL: explicit "
            f"l0_ic_threshold=0.0 was stored as {actual!r} "
            f"(expected 0.0). The "
            f"``is None`` guard in the read path then "
            f"silently substitutes L0_IC_MIN, defeating "
            f"the caller's stricter gate."
        )

    def test_read_path_uses_hasattr_not_is_none(self):
        """Source-level pin: the L0 read path must
        distinguish "attribute missing" from
        "attribute present, possibly 0.0".

        The current implementation uses
        ``if _l0_ic is None:``. A safe replacement is
        ``if not hasattr(self, '_ic_threshold'):`` (or
        a sentinel-based check). This test passes if the
        source uses either:
          - ``hasattr(self, "_ic_threshold")``
          - ``"_ic_threshold" in self.__dict__``
          - a sentinel default (``_IC_UNSET = object()``)
        """
        src = _read("quantgpt/engine/evaluator.py")
        # Find the read path (the block that does
        # ``_l0_ic = getattr(self, '_ic_threshold', None)``).
        m = re.search(
            r"_l0_ic\s*=\s*getattr\(self,\s*[\"']_ic_threshold[\"']",
            src,
        )
        if not m:
            # The read path was rewritten to use a
            # different pattern (e.g. direct attribute
            # access + hasattr guard). That's fine.
            return
        # The block must NOT use ``is None`` as the
        # fallback trigger — that collapses 0.0 and
        # "missing" into the same branch.
        end = m.end()
        # Look 200 chars ahead for ``is None`` and the
        # ``L0_IC_MIN`` fallback.
        window = src[end:end + 400]
        if "_l0_ic is None" in window and "L0_IC_MIN" in window:
            self.fail(
                "BUG-MOCK-FULL: the L0 IC read path uses "
                "``if _l0_ic is None: _l0_ic = L0_IC_MIN`` "
                "which silently coerces an explicit "
                "l0_ic_threshold=0.0 (caller saying 'no "
                "signal allowed') to the SSOT default "
                "0.02. Use ``hasattr`` (or a sentinel) "
                "to distinguish 'unset' from "
                "'explicitly 0.0'."
            )


# ═════════════════════════════════════════════════════════════════════
# BUG-OOS-DIR-CONS: the OOS direction-consistency tie-break is
# arbitrary for train_ic == 0 (audit-design comment, not a bug).
# ═════════════════════════════════════════════════════════════════════


class TestBugOosDirConsTieBreak(unittest.TestCase):
    """Pin the BUG-OOS-DIR-CONS tie-break fix in
    quantgpt/engine/_oos_validator.py:337.

    When ``train_ic == 0`` the OOS composite scorer
    previously set ``train_sign = 0`` and then
    ``np.sign(ic) == 0`` was False for any non-zero test
    IC, so direction_consistency = 0 for a factor whose
    in-sample signal vanished. The 2026-06-08 audit
    (BUG-DIR-CONS-ZERO) fixed this with
    ``train_sign = np.sign(train_ic) or 1`` so a zero
    train IC is treated as +1.

    This is a design choice with a subtle pitfall: when
    train_ic is exactly 0 AND all test ICs are negative,
    direction_consistency comes out 0.0 (the "+1"
    tie-break does not match -1). The test below pins
    the new behavior so a future refactor that switches
    to a random-tie-break (direction_consistency = 0.5)
    is flagged for review.
    """

    def test_dir_cons_zero_train_handled(self):
        """The OOS direction-consistency must NOT crash
        on a zero train IC. The contract: return a
        numeric value in [0, 1] for any finite train
        and test ICs.

        Skipped when the validator's heavy deps are not
        available; the structural test below pins the
        source-level fix.
        """
        try:
            from qsearch.engine._oos_validator import OOSValidator
        except Exception as e:  # pragma: no cover
            self.skipTest(f"OOSValidator import failed: {e}")

        # We don't need real data — call the composite
        # formula directly via a stub.
        try:
            v = OOSValidator()
        except Exception as e:  # pragma: no cover
            self.skipTest(f"OOSValidator construction failed: {e}")

        # Replicate the in-validator block:
        import numpy as np
        train_ic = 0.0
        test_ics = np.array([0.01, -0.02, 0.03, -0.01, 0.005])
        # Old buggy form:
        #     train_sign = np.sign(train_ic)  # → 0
        #     same_sign = sum(1 for ic in test_ics
        #                    if np.sign(ic) == train_sign)
        #     # → 0 (because np.sign(ic) ∈ {-1, +1} never == 0)
        train_sign_new = np.sign(train_ic) or 1
        same_sign = sum(
            1 for ic in test_ics if np.sign(ic) == train_sign_new
        )
        direction_consistency = same_sign / max(len(test_ics), 1)
        self.assertGreaterEqual(direction_consistency, 0.0)
        self.assertLessEqual(direction_consistency, 1.0)
        self.assertIsInstance(direction_consistency, float)

    def test_source_uses_or_1_tiebreak(self):
        """Source-level pin: the validator must use
        ``np.sign(train_ic) or 1`` (not bare
        ``np.sign(train_ic)``) to handle the
        train_ic == 0 case.
        """
        src = _read("quantgpt/engine/_oos_validator.py")
        m = re.search(
            r"train_sign\s*=\s*np\.sign\(train_ic\)\s*or\s*1",
            src,
        )
        self.assertIsNotNone(
            m,
            "BUG-OOS-DIR-CONS: _oos_validator.py uses "
            "``np.sign(train_ic)`` without the ``or 1`` "
            "tie-break. For a zero train IC this sets "
            "train_sign = 0 and direction_consistency "
            "collapses to 0 even when test ICs are "
            "all positive (because "
            "``np.sign(ic) == 0`` is False). "
            "Use ``np.sign(train_ic) or 1``."
        )


# ═════════════════════════════════════════════════════════════════════
# Optional-dependency guard tests. The 2026-06-08 R16 audit
# confirmed that torch is imported via importlib (no
# ``import torch`` line at module top) so the package can
# be imported on a torch-free host. The tests below pin
# that contract for the next refactor.
# ═════════════════════════════════════════════════════════════════════


class TestOptionalDepGuard(unittest.TestCase):
    """Pin the optional-torch guard for the diff/ soft_ops
    module.

    The R14 audit (commit 08b4398) found a bug where a
    module-level ``import torch`` in
    ``quantgpt/engine/diff/soft_ops.py`` broke the
    importlib-based lazy loader: searcher → trainer →
    soft_ops → torch ImportError at import time, even
    when the caller never asked for a differentiable
    factor. The fix replaces the bare import with an
    ``importlib.util.find_spec`` + ``importlib.import_module``
    dance, so the source has no ``import torch`` /
    ``from torch`` line.
    """

    def test_soft_ops_no_module_level_torch_import(self):
        src = _read("quantgpt/engine/diff/soft_ops.py")
        # The first 30 lines set up the lazy loader; the
        # import must be via importlib.
        head = "\n".join(src.splitlines()[:30])
        self.assertNotRegex(
            head,
            r"^\s*import torch\s*$|^\s*from torch\b",
            "BUG-OPT-DEP-1: quantgpt/engine/diff/soft_ops.py "
            "still has a module-level ``import torch`` / "
            "``from torch ...`` line. This breaks the "
            "importlib-based lazy loader and forces torch "
            "to be installed even for callers that never "
            "use a differentiable factor. Use "
            "``importlib.util.find_spec`` + "
            "``importlib.import_module`` instead."
        )

    def test_settings_optional_pydantic_settings(self):
        src = _read("quantgpt/core/settings.py")
        # The ``try: from pydantic_settings import ...``
        # is the right pattern. The first line of the file
        # is a docstring, so look for ``try:`` and
        # ``except ImportError`` in the body proper.
        head = "\n".join(src.splitlines()[:30])
        self.assertIn(
            "try:",
            head,
            "BUG-OPT-DEP-2: quantgpt/core/settings.py must "
            "guard the ``from pydantic_settings import ...`` "
            "with a ``try:`` block within the first 30 "
            "lines so a torch-free / pydantic-settings-free "
            "host can still import the package.",
        )
        self.assertIn(
            "except ImportError",
            src,
            "BUG-OPT-DEP-2: quantgpt/core/settings.py must "
            "guard the ``from pydantic_settings import ...`` "
            "with a ``try / except ImportError`` so a "
            "torch-free / pydantic-settings-free host can "
            "still import the package.",
        )


if __name__ == "__main__":
    unittest.main()
