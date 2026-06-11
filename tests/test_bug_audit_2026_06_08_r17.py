"""tests/test_bug_audit_2026_06_08_r17.py — R17 彻底的 Bug 审计回归测试。

This test file pins the bugs identified in the 2026-06-08 (R17) audit
pass. Each test verifies either a source-level invariant or a
runtime invariant — if a fix is reverted, the corresponding test
fails on the next run.

Audit angles covered (6):
  1. Security               (auth / SQL injection / path traversal / secrets)
  2. Concurrency            (shared state / TOCTOU / silent exception swallow)
  3. Data leakage           (look-ahead / IS-OOS contamination / auto-flip)
  4. Operator / formula     (soft ops / ts_rank axis / family detect / arity)
  5. Business logic         (gating levels / half-life / NaN-None / dict keys)
  6. Import robustness      (lazy loader / dunder / optional deps)

Bugs identified in the R17 audit (file:line — severity):

  BUG-SESSION-AUDIT-COUNT  quantgpt/api/routes/sessions.py:151
                                                  [LOW]   The
                                                       ``delete_session``
                                                       audit log line
                                                       hard-codes
                                                       ``n_reports=0,
                                                       n_factors=0`` even
                                                       though the deletes
                                                       above
                                                       (lines 137-146)
                                                       actually remove
                                                       the rows. The
                                                       audit log is
                                                       misleading for
                                                       post-mortem
                                                       debugging — it
                                                       looks like no
                                                       cascading deletes
                                                       happened. Fix:
                                                       count the
                                                       ReportModel /
                                                       SavedFactor rows
                                                       for the
                                                       task_ids BEFORE
                                                       issuing the
                                                       delete, then
                                                       log the real
                                                       counts.

This is the only NEW fix introduced in the R17 audit pass; the
remainder of the R17 audit re-validated that the R1-R16 fixes (across
the 5478 lines in tests/test_bug_audit.py) are still in place. The
regression tests below double-check the most fragile invariants so a
silent re-introduction of any of the prior bugs would also be caught.
"""

from __future__ import annotations

import dataclasses
import os
import re
import unittest
from pathlib import Path


# Repo root for path resolution
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_code(rel_path: str) -> str:
    """Read a Python file under the repo root.

    Returns empty string if the file does not exist (test should skip).
    """
    p = _REPO_ROOT / rel_path
    if not p.is_file():
        return ""
    return p.read_text(encoding="utf-8", errors="replace")


# ─────────────────────────────────────────────────────────────
# BUG-SESSION-AUDIT-COUNT: delete_session must log the actual
# counts of cascading deletes (reports, saved_factors) — not
# hard-coded zeros.
# ─────────────────────────────────────────────────────────────

class TestBugSessionAuditCount(unittest.TestCase):
    """Pin the BUG-SESSION-AUDIT-COUNT fix: the audit log line in
    ``delete_session`` must use real counts of the deleted
    ReportModel / SavedFactor rows, not hard-coded 0,0.
    """

    def test_audit_log_uses_counted_values(self):
        """Source-level pin: the audit log line in delete_session
        must reference counted variables (n_reports, n_factors) and
        must NOT use the literal 0,0 placeholder.
        """
        src = _read_code("quantgpt/api/routes/sessions.py")
        assert src, "quantgpt/api/routes/sessions.py missing"
        # Find the function body
        start = src.find("async def delete_session(")
        assert start > 0, "delete_session not found"
        # The audit log line is at the bottom of the function.
        audit_idx = src.find('[Audit] delete_session:')
        assert audit_idx > 0, "audit log line not found"
        end = src.find("\n    return\n", audit_idx)
        if end < 0:
            end = audit_idx + 600
        body = src[audit_idx:end]
        # Must reference n_reports / n_factors variables, not literals
        assert "n_reports=%d" in body, (
            "BUG-SESSION-AUDIT-COUNT: audit log line still uses "
            "a hard-coded value for n_reports — should pass the "
            "counted n_reports variable."
        )
        assert "n_factors=%d" in body, (
            "BUG-SESSION-AUDIT-COUNT: audit log line still uses "
            "a hard-coded value for n_factors — should pass the "
            "counted n_factors variable."
        )
        # Must NOT contain the literal ", 0, 0)" placeholder
        # (with surrounding parens context, to avoid spurious hits).
        assert re.search(r",\s*0\s*,\s*0\s*\)", body) is None, (
            "BUG-SESSION-AUDIT-COUNT: audit log line still ends "
            "with the literal ``, 0, 0)`` placeholder. Replace "
            "with the counted n_reports, n_factors values."
        )

    def test_counts_issued_before_delete(self):
        """The counts must be issued BEFORE the delete, otherwise
        they will all be 0. Pin that the source uses a SELECT
        COUNT(*) before the DELETE statement.
        """
        src = _read_code("quantgpt/api/routes/sessions.py")
        assert src
        start = src.find("async def delete_session(")
        end = src.find("\n    return\n", start)
        body = src[start:end]
        # Find the first delete of ReportModel
        first_delete_idx = body.find(
            "ReportModel.__table__.delete()"
        )
        # Count select before the delete
        counts_above = body.find("func.count(")
        assert counts_above > 0, (
            "BUG-SESSION-AUDIT-COUNT: delete_session does not "
            "use func.count() to compute the number of reports / "
            "saved_factors it is about to delete. The audit log "
            "will always show 0,0."
        )
        assert counts_above < first_delete_idx, (
            "BUG-SESSION-AUDIT-COUNT: the func.count() is issued "
            "AFTER the delete. Counts must be issued BEFORE the "
            "delete so the audit log reflects the real cascade."
        )

    def test_func_imported_in_sessions_module(self):
        """The sessions.py module must import ``func`` from
        sqlalchemy so ``func.count(...)`` is resolvable.
        """
        src = _read_code("quantgpt/api/routes/sessions.py")
        assert src
        assert re.search(r"from sqlalchemy import .*func", src), (
            "BUG-SESSION-AUDIT-COUNT: ``func`` is not imported "
            "from sqlalchemy. ``func.count(...)`` will raise "
            "NameError at delete time."
        )


# ─────────────────────────────────────────────────────────────
# Regression pins for the R1-R16 audit fixes that are the most
# likely to be silently re-introduced in future refactors.
# ─────────────────────────────────────────────────────────────

class TestRegressionPinsR1R16(unittest.TestCase):
    """Re-validate the most fragile invariants from the R1-R16
    audit pass. These are source-level pins that survive refactors
    only if the comments and the structural code path both stay
    intact.
    """

    def test_rust_bridge_has_crash_lock(self):
        """R14 fix: ``_run_backtest_safe`` must mutate the crash
        counter / RUST_ENABLED flag under ``_RUST_BRIDGE_LOCK``.
        """
        src = _read_code("quantgpt/infra/rust_bridge.py")
        assert src
        assert "_RUST_BRIDGE_LOCK" in src, (
            "R14 regression: _RUST_BRIDGE_LOCK removed. The "
            "crash counter / RUST_ENABLED flag is no longer "
            "guarded against thread races."
        )
        assert "_is_rust_enabled" in src, (
            "R14 regression: _is_rust_enabled helper removed. "
            "Readers now race on the bare RUST_ENABLED global."
        )

    def test_sse_ticket_validates_clean_expired(self):
        """R16 fix: validate_sse_ticket must run the same
        opportunistic cleanup as create_sse_ticket.
        """
        src = _read_code("quantgpt/infra/task_store.py")
        assert src
        start = src.find("def validate_sse_ticket(")
        assert start > 0
        # The cleanup pattern: ``v["expires"] < now``
        # Must appear at least twice (once in create_sse_ticket,
        # once in validate_sse_ticket).
        n_expired_checks = src.count('v["expires"] < now')
        assert n_expired_checks >= 2, (
            f"R16 regression: validate_sse_ticket no longer runs "
            f"the opportunistic expiry cleanup. Found "
            f"{n_expired_checks} ``v[expires] < now`` checks "
            f"(expected >= 2: one in create, one in validate)."
        )

    def test_rate_limit_bounded(self):
        """R16 fix: ``check_rate_limit`` must bound the size of
        ``_rate_buckets`` via ``_MAX_RATE_BUCKETS``.
        """
        src = _read_code("quantgpt/infra/task_store.py")
        assert src
        assert "_MAX_RATE_BUCKETS" in src, (
            "R16 regression: _MAX_RATE_BUCKETS cap removed. "
            "The rate-limit dict can grow without bound."
        )

    def test_oos_zero_train_ic_penalty(self):
        """R16 fix: ``_compute_composite`` must apply the 0.5×
        penalty when ``train_ic == 0`` (not just when the
        product is strictly negative).
        """
        src = _read_code("quantgpt/engine/_oos_validator.py")
        assert src
        assert "abs(train_ic) < 1e-9" in src, (
            "R16 regression: _compute_composite no longer treats "
            "abs(train_ic) < 1e-9 as 'no in-sample direction'. "
            "A factor with zero train IC and a lucky OOS IC will "
            "game the gate to a perfect 100."
        )

    def test_oos_sharpe_ssot(self):
        """R16 fix: OOS Sharpe normalizer must use the SSOT
        constant ``OOS_SHARPE_FULL_SCORE`` from
        ``qsearch.core.thresholds``.
        """
        src = _read_code("quantgpt/engine/_oos_validator.py")
        assert src
        assert "OOS_SHARPE_FULL_SCORE" in src, (
            "R16 regression: OOS composite no longer uses the "
            "OOS_SHARPE_FULL_SCORE SSOT. The Sharpe ceiling is "
            "back to being a hardcoded magic number."
        )

    def test_half_life_max_uses_ssot(self):
        """R15 fix: ``_compute_ic_decay`` must use
        ``adjusted_hl_max`` for the cap, not a hardcoded 365.
        """
        src = _read_code("quantgpt/engine/evaluator.py")
        assert src
        assert "adjusted_hl_max(" in src, (
            "R15 regression: _compute_ic_decay no longer uses "
            "adjusted_hl_max SSOT. The half-life cap is back to "
            "being hardcoded, contradicting the validation gate."
        )

    def test_half_life_cap_mask_uses_none(self):
        """R16 fix: a half-life that is too long (b < 1e-6 or
        half_life > cap) must be reported as None, not as the
        cap value. The validation gate treats None distinctly
        from a borderline pass.
        """
        src = _read_code("quantgpt/engine/evaluator.py")
        assert src
        # The fix adds ``half_life = None`` for the saturated branch.
        assert "half_life = None" in src, (
            "R16 regression: half_life no longer uses None for "
            "the saturated / no-decay branches. The validation "
            "gate is back to treating a saturated cap value as "
            "a borderline pass."
        )

    def test_jwt_decode_token_type_guard(self):
        """R13 fix: ``decode_token`` must guard against
        ``None`` / non-string tokens.
        """
        src = _read_code("quantgpt/infra/auth.py")
        assert src
        assert "Token must be a non-empty string" in src, (
            "R13 regression: decode_token no longer rejects "
            "None / non-string inputs. Bad input raises "
            "DecodeError instead of a clear InvalidTokenError."
        )

    def test_require_admin_db_check(self):
        """R13 fix: ``require_admin`` must verify admin status
        against the database (not just JWT claims).
        """
        src = _read_code("quantgpt/infra/auth.py")
        assert src
        assert "user.is_admin" in src, (
            "R13 regression: require_admin no longer checks "
            "user.is_admin. A revoked admin can still hit "
            "admin-only endpoints until the token expires."
        )

    def test_dev_auth_admin_log_warning(self):
        """R14 fix: ``require_admin`` and ``decode_token`` must
        log a WARNING when DEV_AUTH_ENABLED bypasses the
        database check. Without the log, a misconfigured
        production deployment is invisible.
        """
        src = _read_code("quantgpt/infra/auth.py")
        assert src
        # ``require_admin`` warning
        start = src.find("def require_admin(")
        end = src.find("\n\n", start)
        body1 = src[start:end]
        assert "DEV_AUTH_ENABLED=1" in body1, (
            "R14 regression: require_admin no longer logs a "
            "warning when DEV_AUTH_ENABLED bypasses the DB. "
            "Production misconfigurations are now silent."
        )
        # ``decode_token`` warning — its body is preceded by a multi-line
        # docstring, so the first ``\n\n`` after ``def decode_token(`` is
        # still inside the docstring. Read a larger window.
        start = src.find("def decode_token(")
        end = src.find("\n\n\n", start)  # blank line between body blocks
        if end == -1:
            end = start + 2000
        body2 = src[start:end]
        assert "DEV_AUTH_ENABLED=1" in body2, (
            "R14 regression: decode_token no longer logs a "
            "warning when DEV_AUTH_ENABLED returns pre-baked "
            "admin claims. WebSocket / admin-only consumers "
            "are now silently granted admin in dev mode."
        )

    def test_feedback_screenshot_ownership(self):
        """R5 fix: the screenshot endpoint must require
        authentication AND verify ownership.
        """
        src = _read_code("quantgpt/api/routes/feedback.py")
        assert src
        assert "str(fb_row.user_id) != str(user.id)" in src, (
            "R5 regression: feedback screenshot endpoint no "
            "longer checks user ownership. Any authenticated "
            "user can read any other user's feedback screenshots."
        )

    def test_admin_password_placeholder(self):
        """R5 fix: admin login must reject the placeholder
        password shipped in .env.example.
        """
        src = _read_code("quantgpt/api/routes/admin.py")
        assert src
        assert "_INSECURE_DEFAULT_ADMIN_PASSWORD" in src, (
            "R5 regression: admin password placeholder check "
            "removed. A fresh deployment that never overrode "
            "the env var would let the documented placeholder "
            "log in as admin."
        )

    def test_decorator_signflip_default(self):
        """R5 fix: backtest must NOT auto-flip direction.
        """
        src = _read_code("quantgpt/services/backtest.py")
        assert src
        # The flip must be gated by ``flip_direction`` argument
        # and must not be the default behaviour.
        assert "flip_direction" in src, (
            "R5 regression: backtest no longer takes "
            "flip_direction. Direction flipping may have been "
            "silently re-introduced as a default behaviour."
        )
        # The flipped assignment must be guarded by the flag.
        assert "if flip_direction:" in src, (
            "R5 regression: the direction flip is no longer "
            "gated by ``if flip_direction:``. A look-ahead "
            "auto-flip on every backtest is back."
        )

    def test_l0_metric_path_full_only(self):
        """R14 fix: L0 tag must be printed only for the
        ``metric_path == 'full'`` path. Other paths (mock,
        ic_approx, l0_only) must not log ``L0✗``.
        """
        src = _read_code("quantgpt/engine/evaluator.py")
        assert src
        # The L0 log block must check metric_path == 'full' before
        # printing the L0 tag.
        # This is a loose source-level pin — a stricter pin would
        # require runtime mocking, which the other audit files
        # already cover.
        assert "metric_path" in src, (
            "R14 regression: evaluator no longer differentiates "
            "metric_path. The L0 tag may be printing for mock / "
            "l0_only entries, polluting the log."
        )

    def test_validation_gate_oos_zero_handling(self):
        """R11 fix: the validation gate must report OOS IR=0 as
        a warning so an operator notices instead of accepting
        it as a borderline pass.
        """
        src = _read_code("quantgpt/pipeline/_validation_gate.py")
        assert src
        assert "OOS IR=0.0" in src, (
            "R11 regression: validation gate no longer warns on "
            "OOS IR=0.0. Self-cancelling factors (X-X) and "
            "narrow OOS splits silently pass the gate."
        )

    def test_validation_gate_oos_dir_zero_train(self):
        """R11 fix: the validation gate must fail when
        ``is_ic`` is None or zero (direction undefined), not
        pass on OOS IR alone.
        """
        src = _read_code("quantgpt/pipeline/_validation_gate.py")
        assert src
        assert "is_significant" in src, (
            "R11 regression: OOS gate no longer uses "
            "is_significant to require both IS and OOS to be "
            "non-zero for direction. A factor with IS=0 and "
            "lucky OOS=0.05 can pass the gate."
        )

    def test_evaluator_uses_min_stocks_per_date(self):
        """R15 fix: the LS rets loop must use
        ``self.min_stocks_per_date`` instead of the hardcoded
        ``n < 10``. Pool-aware relaxation must apply.
        """
        src = _read_code("quantgpt/engine/evaluator.py")
        assert src
        assert "self.min_stocks_per_date" in src, (
            "R15 regression: evaluator no longer uses "
            "self.min_stocks_per_date for the LS rets loop. "
            "Test pools (small_scale, test) silently fail to "
            "populate ls_rets."
        )

    def test_smart_pipeline_strict_phase_health_default(self):
        """R16 fix: ``smart_strict_phase_health`` must default
        to True (not False). P6 must raise on degraded P3/P4.
        """
        # The default is set in PipelineConfig (the merged view).
        from qsearch.core.config.pipeline import PipelineConfig

        cfg = PipelineConfig()
        assert getattr(cfg, "smart_strict_phase_health", None) is True, (
            "R16 regression: smart_strict_phase_health default "
            "flipped back to False. P6 no longer raises on "
            "degraded P3/P4, defeating the strict-mode invariant."
        )

    def test_oos_validator_oos_data_insufficient(self):
        """P0.2 fix: OOSValidator must set
        ``_data_insufficient=True`` when data is too short
        for the OOS window, instead of silently returning ``[]``.
        """
        try:
            from qsearch.engine._oos_validator import OOSValidator
        except Exception as e:  # pragma: no cover
            self.skipTest(f"OOSValidator not importable: {e}")
        v = OOSValidator(train_years=3, valid_years=1, test_years=1)
        # The validator exposes ``_data_insufficient`` on the instance;
        # ``_oos_data_insufficient`` lives on the ``OOSResult`` dataclass.
        # Both must exist so callers can detect the short-data condition.
        assert hasattr(v, "_data_insufficient"), (
            "P0.2 regression: OOSValidator no longer exposes "
            "_data_insufficient. Callers cannot detect the "
            "short-data condition."
        )
        try:
            from qsearch.engine._oos_validator import OOSResult
        except Exception:  # pragma: no cover
            OOSResult = None
        if OOSResult is not None:
            # OOSResult is a dataclass with required positional args;
            # inspect the class itself rather than instantiating it.
            assert any(
                f.name == "_oos_data_insufficient"
                for f in dataclasses.fields(OOSResult)
            ), (
                "P0.2 regression: OOSResult no longer exposes "
                "_oos_data_insufficient. Consumers of the result "
                "cannot distinguish 'no OOS data' from 'zero OOS IC'."
            )


if __name__ == "__main__":
    unittest.main()
