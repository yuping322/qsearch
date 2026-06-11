"""tests/test_bug_audit_2026_06_08.py — R15 彻底的 Bug 审计回归测试。

This test file pins the 9 bugs fixed in the 2026-06-08 (R15) audit
pass. Each test verifies the source-level invariant — if a fix is
reverted, the corresponding test fails on the next run.

Bugs identified in the R15 thorough audit pass (file:line — severity):

  BUG-R15-01  quantgpt/engine/evaluator.py:1611        [CRITICAL]
                _compute_mock_metrics returned metric_path="full" for
                *any* self._is_mock=True state, including the incidental
                mock path triggered by load_price_data() failure. Hash-
                based mock factors then silently passed the L0 gate.
                Fix: separate _explicit_mock (set at construction when
                data_provider is None) from _is_mock (also set by the
                load-failure path). mock metrics now report
                metric_path="mock" for the load-failure path, so the
                L0 gate (which requires "full") rejects them.

  BUG-R15-02  quantgpt/engine/evaluator.py:1218+1249  [HIGH]
                _evaluate_on_slice called the parser on
                self._price_df (unsorted) but built fv_idx from
                df_sorted (sorted by stock_code, trade_date). When a
                parser returned a non-MultiIndex flat Series in
                unsorted order, the values were silently paired with
                the wrong (trade_date, stock_code) keys.
                Fix: pass df_sorted to the parser so the parser's
                output order matches the forward-return index order.

  BUG-R15-03  quantgpt/engine/diff/soft_ops.py:589-590  [HIGH]
                _INDUSTRY_LEAF and _POOL_LEAF were module-level globals
                mutated by set_industry_leaf / set_pool_leaf with NO
                lock. Parallel tree init (MCTS, parallel search) could
                race on the leaf tensor and read a partial / stale
                value for the subsequent scatter_/gather ops.
                Fix: introduce _LEAF_LOCK and guard both the writers
                and the runtime readers.

  BUG-R15-04  quantgpt/engine/_oos_validator.py:359,368  [MEDIUM]
                _compute_composite hardcoded 0.05 and 2.0 as the
                full-score normalizers for IC and Sharpe. The IC
                constant contradicted IC_FULL_SCORE = 0.03 (SSOT in
                thresholds.py). No SSOT existed for the Sharpe ceiling.
                Fix: import IC_FULL_SCORE / new OOS_SHARPE_FULL_SCORE
                from qsearch.core.thresholds.

  BUG-R15-05  quantgpt/engine/evaluator.py:1830-1880  [MEDIUM]
                _compute_ic_decay set half_life = _hl_cap (a large
                number like 3650) for the "no significant decay" path
                and saturated the cap for half_life > _hl_cap. Both
                cases silently produced a hardcoded cap value, hiding
                the true (possibly fast-decaying) fit.
                Fix: return None for the "non-decaying" / saturated
                case so downstream gating treats it explicitly as
                "fit unavailable" rather than as a borderline pass.

  BUG-R15-06  quantgpt/infra/auth.py:143-148  [LOW]
                decode_token returned a hardcoded claims dict with
                is_admin=True in dev mode WITHOUT logging. A consumer
                that called decode_token to check admin status (e.g.
                WebSocket auth) silently got admin access in dev mode
                with no audit line.
                Fix: emit a logger.warning(...) mirroring require_admin.

  BUG-R15-07  quantgpt/services/expression.py:843-850  [LOW]
                trade_when silently substituted hold_val=0.0 when the
                3rd arg was a non-literal expression, and logged the
                substitution at DEBUG level (suppressed by default).
                Fix: promote the log to WARNING so the silent fallback
                is visible in production logs.

  BUG-R15-08  quantgpt/engine/evaluator.py:1257-1267  [LOW]
                Stale BUG-AUDIT comment in _evaluate_on_slice cited
                old line numbers (1124, 1156) that no longer matched
                the current file. Misleads the next reader.
                Fix: rewrite the comment to point at the actual fix
                (parser now receives df_sorted).

  BUG-R15-09  quantgpt/engine/_oos_validator.py:323  [LOW]
                direction_consistency = 0 for any factor with
                train_ic == 0, because np.sign(0) == 0 and the
                consistency check was strictly equality-to-zero.
                Fix: treat train_sign=0 as +1 (the most common
                direction in equity data) so the consistency check
                still produces a meaningful number for ambiguous
                factors.
"""

import os
import re
import textwrap
import threading

import pytest


# ─────────────────────────────────────────────────────────────
# Test infrastructure: load the source as text for AST / regex
# assertions (so the test file works even when numpy/torch are
# not importable on the test host — this is the same approach
# the existing tests/test_bug_audit.py uses).
# ─────────────────────────────────────────────────────────────

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _read(rel_path: str) -> str:
    with open(os.path.join(REPO_ROOT, rel_path), "r", encoding="utf-8") as f:
        return f.read()


def _read_code(rel_path: str) -> str:
    """Read the file and strip Python comments so substring assertions
    don't trip on documentation references in # BUG-AUDIT comment blocks.

    The actual code (the line that runs at import-time or function-call
    time) is what matters; the comment is a historical record of what
    used to be there. Stripping the comments means a docstring that
    references the old broken code (e.g. "the previous code did X")
    does not break the test.
    """
    src = _read(rel_path)
    out_lines = []
    for line in src.splitlines():
        # Strip trailing comment if the # is not inside a string. A
        # crude but correct-enough heuristic for our source style: if
        # the line has a # preceded by whitespace and is not inside
        # triple-quotes (out-of-scope heuristic), keep everything up
        # to the #.
        # Special-case: a line starting with # is entirely a comment.
        if line.lstrip().startswith("#"):
            out_lines.append("")
            continue
        idx = line.find(" #")
        # Make sure we don't match '# ' inside a string by checking
        # that the quote-balance before # is even.
        if idx > 0:
            prefix = line[:idx]
            if prefix.count('"') % 2 == 0 and prefix.count("'") % 2 == 0:
                out_lines.append(prefix.rstrip())
                continue
        out_lines.append(line)
    return "\n".join(out_lines)


# ─────────────────────────────────────────────────────────────
# BUG-R15-01: _compute_mock_metrics must NOT report metric_path="full"
# for the incidental mock path (data load failure). Only
# construction-time explicit mock (data_provider is None) should
# produce metric_path="full".
# ─────────────────────────────────────────────────────────────

class TestBugR15_01_MockPathLeakage:
    """Pin the BUG-MOCK-FULL fix: metric_path=="full" must require the
    construction-time ``_explicit_mock`` flag, not the incidental
    ``_is_mock`` flag (which is also set by load_price_data failure).
    """

    def test_compute_mock_metrics_uses_explicit_mock_flag(self):
        src = _read("quantgpt/engine/evaluator.py")
        # The mock-metrics gate must reference _explicit_mock, not _is_mock
        assert "_explicit_mock" in src, (
            "BUG-R15-01: _compute_mock_metrics must use a dedicated "
            "_explicit_mock flag — _is_mock is set both at construction "
            "and by load_price_data() failure, so it cannot distinguish "
            "test-mock from degradation-mock."
        )
        # Use the comment-stripped view for the body assertions so the
        # historical reference inside the BUG-AUDIT comment block does
        # not trip the check.
        code = _read_code("quantgpt/engine/evaluator.py")
        start = code.find("def _compute_mock_metrics(")
        assert start > 0
        end = code.find("\n\n    def ", start)
        body = code[start:end if end > 0 else start + 5000]
        assert "getattr(self, \"_explicit_mock\"" in body or \
               "getattr(self, '_explicit_mock'" in body, (
            "BUG-R15-01: _compute_mock_metrics body must check "
            "_explicit_mock — the previous `_is_mock` check let "
            "load-failure-mock entries slip into the zoo with "
            "metric_path='full'."
        )
        # Old form: ``metric_path = "full" if getattr(self, '_is_mock', False)``
        # must be gone from the actual code.
        assert "if getattr(self, '_is_mock', False)" not in body, (
            "BUG-R15-01: the old _is_mock-based gate is still present "
            "in _compute_mock_metrics — hash-mock factors will still "
            "pass L0 with metric_path='full'."
        )

    def test_explicit_mock_set_in_constructor(self):
        src = _read("quantgpt/engine/evaluator.py")
        # The constructor must initialise _explicit_mock based on
        # whether a real data provider was passed.
        start = src.find("def __init__(")
        assert start > 0
        # Find the body up to the next class-level def or the explicit_mock comment
        end = src.find("self._explicit_mock", start)
        assert end > 0, (
            "BUG-R15-01: Evaluator.__init__ must set _explicit_mock "
            "(True when data_provider is None, False otherwise)."
        )
        # The line containing _explicit_mock must derive it from data_provider is None
        line = src[end:src.find("\n", end)]
        assert "data_provider is None" in line, (
            f"BUG-R15-01: _explicit_mock should be derived from "
            f"data_provider is None so the L0 gate correctly rejects "
            f"load-failure-mock entries. Got: {line.strip()}"
        )


# ─────────────────────────────────────────────────────────────
# BUG-R15-02: _evaluate_on_slice index alignment. The parser must
# receive the *sorted* DataFrame so its output order matches the
# forward-return index order built from df_sorted.
# ─────────────────────────────────────────────────────────────

class TestBugR15_02_OOSIndexAlignment:
    """Pin the BUG-OOS-INDEX-ALIGN fix: parser called on df_sorted."""

    def test_parser_receives_df_sorted(self):
        src = _read("quantgpt/engine/evaluator.py")
        start = src.find("def _evaluate_on_slice(")
        assert start > 0
        end = src.find("\n    def ", start + 1)
        body = src[start:end if end > 0 else start + 8000]
        # The parser call must be on df_sorted, NOT self._price_df.
        # Old form: ``factor_values = parser(formula, self._price_df)``
        parser_call = re.search(
            r"factor_values\s*=\s*parser\([^)]*\)",
            body,
        )
        assert parser_call, "parser() call not found in _evaluate_on_slice"
        assert "df_sorted" in parser_call.group(0), (
            "BUG-R15-02: parser() in _evaluate_on_slice is called on "
            "self._price_df (unsorted). The fv_idx is built from "
            "df_sorted, so a parser that returns a flat Series in "
            "self._price_df order silently pairs values with the "
            "wrong (trade_date, stock_code) keys. Pass df_sorted "
            "instead."
        )
        # df_sorted must be defined BEFORE the parser call
        sort_pos = body.find("df_sorted = self._price_df.sort_values")
        parser_pos = body.find("factor_values = parser(formula, df_sorted)")
        assert sort_pos != -1, "df_sorted assignment not found"
        assert parser_pos != -1, "parser call on df_sorted not found"
        assert sort_pos < parser_pos, (
            "BUG-R15-02: df_sorted must be assigned BEFORE the "
            "parser() call so the parser sees the sorted frame."
        )


# ─────────────────────────────────────────────────────────────
# BUG-R15-03: _INDUSTRY_LEAF / _POOL_LEAF race condition.
# ─────────────────────────────────────────────────────────────

class TestBugR15_03_SoftOpsLeafRace:
    """Pin the BUG-SO-LEAF-RACE fix: setters and readers must hold
    a module-level lock when accessing _INDUSTRY_LEAF / _POOL_LEAF.
    """

    def test_setter_is_locked(self):
        src = _read("quantgpt/engine/diff/soft_ops.py")
        for fn in ("set_industry_leaf", "set_pool_leaf"):
            start = src.find(f"def {fn}(")
            assert start > 0, f"{fn} not found"
            end = src.find("\n\ndef ", start + 1)
            if end == -1:
                end = start + 1000
            body = src[start:end]
            assert "_LEAF_LOCK" in body, (
                f"BUG-R15-03: {fn} does not hold _LEAF_LOCK around the "
                f"global mutation. Concurrent writers (MCTS / parallel "
                f"search) can race and the reader gets a partial / stale "
                f"leaf tensor."
            )

    def test_reader_is_locked(self):
        src = _read("quantgpt/engine/diff/soft_ops.py")
        for fn in ("_soft_industry_zscore", "_soft_pool_rank"):
            start = src.find(f"def {fn}(")
            assert start > 0, f"{fn} not found"
            end = src.find("\n\ndef ", start + 1)
            if end == -1:
                end = start + 2000
            body = src[start:end]
            assert "_LEAF_LOCK" in body, (
                f"BUG-R15-03: {fn} reads a module-level leaf without "
                f"holding _LEAF_LOCK. A concurrent writer can swap the "
                f"global mid-read and the consumer gets a partial "
                f"tensor for the subsequent scatter_/gather op."
            )

    def test_lock_is_real_threading_lock(self):
        src = _read("quantgpt/engine/diff/soft_ops.py")
        m = re.search(
            r"_LEAF_LOCK\s*=\s*_threading\.Lock\(\)|"
            r"_LEAF_LOCK\s*=\s*threading\.Lock\(\)",
            src,
        )
        assert m, (
            "BUG-R15-03: _LEAF_LOCK must be a real threading.Lock "
            "(not None, not a placeholder)."
        )


# ─────────────────────────────────────────────────────────────
# BUG-R15-04: OOS composite scoring uses SSOT constants.
# ─────────────────────────────────────────────────────────────

class TestBugR15_04_OOSSSOT:
    """Pin the BUG-OOS-SSOT fix: IC_FULL_SCORE and OOS_SHARPE_FULL_SCORE
    must be imported from qsearch.core.thresholds."""

    def test_oos_validator_imports_ssot(self):
        # Use the comment-stripped view so the historical reference
        # in the BUG-OOS-SSOT comment block does not trip the check.
        code = _read_code("quantgpt/engine/_oos_validator.py")
        start = code.find("def _compute_composite(")
        assert start > 0
        end = code.find("\n    def ", start + 1)
        if end == -1:
            end = start + 3000
        body = code[start:end]
        assert "IC_FULL_SCORE" in body, (
            "BUG-R15-04: _compute_composite still uses a hardcoded "
            "0.05 as the IC full-score. Import IC_FULL_SCORE from "
            "qsearch.core.thresholds instead so OOS scoring stays "
            "in sync with the L0 SSOT."
        )
        assert "OOS_SHARPE_FULL_SCORE" in body, (
            "BUG-R15-04: _compute_composite still uses a hardcoded "
            "2.0 as the Sharpe full-score. Import OOS_SHARPE_FULL_SCORE "
            "from qsearch.core.thresholds (new SSOT) instead."
        )
        assert "/ 0.05 * 100" not in body, (
            "BUG-R15-04: hardcoded `abs(oos_ic) / 0.05 * 100` is still "
            "present — should use IC_FULL_SCORE."
        )
        assert "/ 2.0 * 100" not in body, (
            "BUG-R15-04: hardcoded `oos_sharpe / 2.0 * 100` is still "
            "present — should use OOS_SHARPE_FULL_SCORE."
        )

    def test_thresholds_defines_oos_sharpe_full_score(self):
        src = _read("quantgpt/core/thresholds.py")
        m = re.search(
            r"^OOS_SHARPE_FULL_SCORE\s*=\s*[\d.]+",
            src,
            re.MULTILINE,
        )
        assert m, (
            "BUG-R15-04: OOS_SHARPE_FULL_SCORE must be defined in "
            "quantgpt/core/thresholds.py as a named SSOT."
        )
        # The value should be a positive float (default 2.0).
        value = float(m.group(0).split("=")[1].strip())
        assert value > 0, (
            f"BUG-R15-04: OOS_SHARPE_FULL_SCORE must be positive, "
            f"got {value}"
        )


# ─────────────────────────────────────────────────────────────
# BUG-R15-05: half_life=None for "non-decaying" / saturated fits.
# ─────────────────────────────────────────────────────────────

class TestBugR15_05_HalfLifeSentinel:
    """Pin the BUG-HL-CAP-MASK fix: half_life must be None (sentinel)
    when the fit is unavailable (b<1e-6 or b>cap), not a hardcoded
    cap value.
    """

    def test_non_decay_branch_returns_none(self):
        # Use the comment-stripped view so the historical reference
        # in the BUG-AUDIT comment block does not trip the check.
        code = _read_code("quantgpt/engine/evaluator.py")
        # Find the inner curve_fit block within _compute_ic_decay.
        # The non-decay branch is the inner if: ``if not np.isfinite(b) ...``
        # and must set half_life = None.
        start = code.find("if not np.isfinite(b)")
        assert start > 0, "non-decay branch not found"
        end = code.find("\n                    else:", start)
        assert end > 0
        body = code[start:end]
        assert "half_life = None" in body, (
            "BUG-R15-05: non-decay branch (abs(b) < 1e-6) still sets "
            "half_life to _hl_cap. Use None as a sentinel so downstream "
            "gating treats 'no measurable decay' explicitly."
        )
        assert "half_life = _hl_cap" not in body, (
            "BUG-R15-05: non-decay branch still assigns half_life = _hl_cap. "
            "This silently masks the true fit value and lets the gate "
            "treat a 365d hardcoded value as a real measurement."
        )

    def test_saturated_fit_branch_returns_none(self):
        code = _read_code("quantgpt/engine/evaluator.py")
        # The saturated-fit branch is ``if half_life > _hl_cap:``
        start = code.find("if half_life > _hl_cap")
        assert start > 0, "saturated-fit branch not found"
        end = code.find("\n", start + 80)  # the line with the assignment
        branch = code[start:end]
        assert "half_life = None" in branch, (
            "BUG-R15-05: saturated-fit branch (half_life > _hl_cap) "
            "should set half_life = None (sentinel) instead of "
            "clamping to _hl_cap."
        )
        assert "half_life = _hl_cap" not in branch, (
            "BUG-R15-05: saturated-fit branch still hard-clamps to "
            "_hl_cap, hiding the true (very large) half_life."
        )


# ─────────────────────────────────────────────────────────────
# BUG-R15-06: decode_token dev-mode admin claims must log a
# WARNING so the dev-mode grant is visible in the log.
# ─────────────────────────────────────────────────────────────

class TestBugR15_06_DevTokenLog:
    """Pin the BUG-DEVTOKEN-SILENT-ADMIN fix: dev-mode decode_token
    must emit a logger.warning (mirroring require_admin)."""

    def test_decode_token_logs_warning(self):
        src = _read("quantgpt/infra/auth.py")
        m = re.search(
            r"def decode_token\(token: str\) -> dict:.*?return\s*\{",
            src,
            re.DOTALL,
        )
        assert m, "decode_token body not found"
        body = m.group(0)
        # The dev-mode branch must contain a logger.warning(...)
        assert "DEV_AUTH_ENABLED" in body
        assert "logger.warning" in body, (
            "BUG-R15-06: decode_token dev-mode branch does not log a "
            "warning. require_admin (line ~110) emits a warning in "
            "the same scenario — decode_token must mirror it so "
            "dev-mode admin claims are visible in the log."
        )
        # And specifically that the dev branch itself logs (not just
        # the prod branch).
        dev_branch = re.search(
            r"if DEV_AUTH_ENABLED:.*?(?=else:|\Z)",
            body,
            re.DOTALL,
        )
        assert dev_branch, "dev branch not found"
        assert "logger.warning" in dev_branch.group(0), (
            "BUG-R15-06: the warning must be inside the "
            "DEV_AUTH_ENABLED branch, not in the prod path."
        )


# ─────────────────────────────────────────────────────────────
# BUG-R15-07: trade_when non-literal hold_val must log at WARNING
# so production log handlers see the silent fallback.
# ─────────────────────────────────────────────────────────────

class TestBugR15_07_TradeWhenLogLevel:
    """Pin the BUG-TRADE-WHEN-SILENT fix: hold_val substitution log
    must be WARNING (not DEBUG)."""

    def test_trade_when_log_is_warning(self):
        src = _read("quantgpt/services/expression.py")
        m = re.search(
            r"if func_name == 'trade_when':.*?return _trade_when",
            src,
            re.DOTALL,
        )
        assert m, "trade_when branch not found"
        body = m.group(0)
        # The fallback log must be logger.warning, not logger.debug.
        log_call = re.search(
            r"logger\.(debug|info|warning|error)\(",
            body,
        )
        assert log_call, "no logger.<level> call found in trade_when"
        assert log_call.group(1) == "warning", (
            f"BUG-R15-07: trade_when hold_val-substitution log is "
            f"logger.{log_call.group(1)}, must be WARNING so the "
            f"silent fallback is visible in production logs."
        )
        # Old DEBUG log is gone
        assert "logger.debug" not in body, (
            "BUG-R15-07: old logger.debug call for trade_when "
            "substitution is still present (suppressed by default)."
        )


# ─────────────────────────────────────────────────────────────
# BUG-R15-08: Stale BUG-AUDIT comment in _evaluate_on_slice must
# reference the actual fix (parser receives df_sorted), not the
# old line numbers 1124 / 1156 which no longer exist.
# ─────────────────────────────────────────────────────────────

class TestBugR15_08_StaleComment:
    """Pin the BUG-STALE-COMMENT fix: the BUG-AUDIT comment in
    _evaluate_on_slice must reference the new fix, not old line
    numbers."""

    def test_no_stale_line_numbers_in_oos_comment(self):
        # The signature ``def _evaluate_on_slice(\n        self,`` puts
        # ``self`` on a new line, so use a more lenient regex to find
        # the function and slice the body.
        src = _read("quantgpt/engine/evaluator.py")
        start = src.find("def _evaluate_on_slice(")
        assert start > 0, "_evaluate_on_slice function not found"
        # Extract the next ~2500 lines (the function is large).
        body = src[start:start + 5000]
        # Old comment cited "line 1124" and "line 1156" — these are
        # not valid references to the current implementation.
        assert "line 1124" not in body, (
            "BUG-R15-08: stale comment in _evaluate_on_slice cites "
            "'line 1124' which no longer exists in the file."
        )
        assert "line 1156" not in body, (
            "BUG-R15-08: stale comment in _evaluate_on_slice cites "
            "'line 1156' which no longer exists in the file."
        )


# ─────────────────────────────────────────────────────────────
# BUG-R15-09: direction_consistency must be a meaningful number
# for ambiguous (train_ic == 0) factors.
# ─────────────────────────────────────────────────────────────

class TestBugR15_09_DirConsZeroTrainIC:
    """Pin the BUG-DIR-CONS-ZERO fix: train_sign = np.sign(train_ic) or 1
    so a zero train IC does not silently produce direction_consistency=0."""

    def test_dir_cons_handles_zero_train_ic(self):
        src = _read("quantgpt/engine/_oos_validator.py")
        m = re.search(
            r"# 方向一致性.*?direction_consistency = same_sign / max",
            src,
            re.DOTALL,
        )
        assert m, "direction_consistency block not found"
        body = m.group(0)
        # The fix: ``np.sign(train_ic) or 1`` (Python truthy fallback
        # treats 0 as 1, the most common direction in equity data).
        assert re.search(
            r"np\.sign\(train_ic\)\s+or\s+\d",
            body,
        ), (
            "BUG-R15-09: train_sign = np.sign(train_ic) — when train_ic "
            "is exactly 0, sign returns 0 and direction_consistency "
            "becomes 0 for an ambiguous (zero-signal) factor. Use "
            "``np.sign(train_ic) or 1`` to treat zero-train as +1."
        )


# ─────────────────────────────────────────────────────────────
# Cross-cutting sanity: the full file set parses as valid Python.
# Catches the most common fix-regression (broken syntax / bad
# import) without needing numpy/torch on the test host.
# ─────────────────────────────────────────────────────────────

class TestAllFilesParse:
    def test_modified_files_parse(self):
        import ast
        for rel in [
            "quantgpt/engine/evaluator.py",
            "quantgpt/engine/_oos_validator.py",
            "quantgpt/engine/diff/soft_ops.py",
            "quantgpt/infra/auth.py",
            "quantgpt/core/thresholds.py",
            "quantgpt/services/expression.py",
        ]:
            src = _read(rel)
            try:
                ast.parse(src)
            except SyntaxError as e:
                pytest.fail(f"BUG-R15: {rel} has a syntax error: {e}")
