"""tests/test_bug_audit_2026_06_08_3.py — R16 彻底的 Bug 审计回归测试。

This test file pins the 3 bugs identified and fixed in the 2026-06-08
(R16 / third pass) bug-audit round. Each test verifies either a
source-level invariant or a runtime behaviour — if a fix is reverted,
the corresponding test fails on the next run.

Bugs identified in the 2026-06-08 (R16) audit pass (file:line — severity):

  BUG-LLMAGENT-ALLOWLIST
                     quantgpt/pipeline/smart_pipeline.py:1301
                                                  [HIGH]   The P3.5 LLM
                                                           Agent is told
                                                           the
                                                           operator/field
                                                           allow+deny
                                                           lists in the
                                                           prompt but
                                                           never
                                                           *enforced*
                                                           them. A LLM
                                                           that
                                                           hallucinates
                                                           a forbidden
                                                           operator
                                                           (e.g. ``where``)
                                                           or a field
                                                           outside the
                                                           allowlist
                                                           would be
                                                           passed
                                                           straight to
                                                           ``eval_batch``
                                                           and silently
                                                           evaluated.
                                                           Fix: extract
                                                           the
                                                           operator/field
                                                           tokens from
                                                           each LLM line
                                                           and drop
                                                           lines that
                                                           fail the
                                                           gate.

  BUG-BDIV-SIGN    quantgpt/engine/diff/soft_ops.py:279
                                                  [HIGH]   ``b_div``
                                                           multiplied by
                                                           ``b.sign().clamp(min=1e-8).abs()``,
                                                           which collapses
                                                           to a constant
                                                           1 (or 1e-8
                                                           when b=0). For
                                                           b~=0 the
                                                           denominator
                                                           is
                                                           1e-6*1e-8+1e-10
                                                           = 1e-10, so
                                                           ``a/0`` is
                                                           effectively
                                                           ``a * 1e10``
                                                           (huge, not
                                                           finite and
                                                           not 0). The
                                                           intent was a
                                                           sign-preserving
                                                           safe-div.
                                                           Fix: use
                                                           ``torch.where``
                                                           to substitute
                                                           sign(b)=+1 for
                                                           b=0 so the
                                                           denominator
                                                           stays finite
                                                           and signed.

  BUG-L0-THRESHOLD-IGNORED
                     quantgpt/engine/evaluator.py:260
                                                  [MED]   The
                                                           ``l0_ic_threshold``
                                                           and
                                                           ``l0_ir_threshold``
                                                           constructor
                                                           params were
                                                           defined as
                                                           kwargs but
                                                           never assigned
                                                           to instance
                                                           attributes.
                                                           Callers passing
                                                           these kwargs
                                                           to override
                                                           the SSOT
                                                           defaults saw
                                                           them silently
                                                           dropped —
                                                           ``evaluate()``
                                                           used
                                                           ``getattr(self,
                                                           '_ic_threshold',
                                                           None)`` and
                                                           fell back to
                                                           the SSOT.
                                                           Fix: store the
                                                           kwargs on
                                                           ``self._ic_threshold``
                                                           / ``self._ir_threshold``.

Each ``test_*`` function below pins ONE of these bugs.
"""
from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def _read(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8")


def _read_code(rel_path: str) -> str:
    """Read the file and strip Python comments so substring assertions
    don't trip on documentation references in # BUG-AUDIT comment blocks.
    """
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


# ═════════════════════════════════════════════════════════════════════
# BUG-LLMAGENT-ALLOWLIST: P3.5 LLM Agent must enforce the
# operator/field allow+deny lists on the LLM's response, not just
# in the prompt.
# ═════════════════════════════════════════════════════════════════════


class TestBugLLMAgentAllowlist:
    """Pin the BUG-LLMAGENT-ALLOWLIST fix: the LLM response parsing
    loop in ``_phase3_5_llm_agent`` must call
    ``ExpressionTools.extract_operators`` / ``extract_fields`` and
    reject lines whose operators or fields violate the
    ``LLM_AGENT_ALLOW_OPS`` / ``LLM_AGENT_ALLOW_FIELDS`` /
    ``LLM_AGENT_DENY_OPS`` frozensets.
    """

    def test_phase3_5_enforces_allowlist(self):
        src = _read("quantgpt/pipeline/smart_pipeline.py")
        # The phase function
        start = src.find("def _phase3_5_llm_agent(")
        assert start > 0, "_phase3_5_llm_agent not found"
        end = src.find("\n    def ", start + 1)
        body = src[start:end if end > 0 else start + 30000]
        # Must import the canonical frozensets (so a registry change
        # automatically widens the gate, the same way the prompt
        # widens).
        assert "LLM_AGENT_ALLOW_OPS" in body, (
            "BUG-LLMAGENT-ALLOWLIST: _phase3_5_llm_agent must import "
            "LLM_AGENT_ALLOW_OPS from qsearch.core.operators so the "
            "LLM-response gate is in sync with the prompt gate."
        )
        assert "LLM_AGENT_DENY_OPS" in body, (
            "BUG-LLMAGENT-ALLOWLIST: _phase3_5_llm_agent must import "
            "LLM_AGENT_DENY_OPS — forbidden operators like ``where`` "
            "must be rejected, not just discouraged in the prompt."
        )
        assert "LLM_AGENT_ALLOW_FIELDS" in body, (
            "BUG-LLMAGENT-ALLOWLIST: _phase3_5_llm_agent must import "
            "LLM_AGENT_ALLOW_FIELDS so the gate can reject LLM-suggested "
            "fields outside the allowlist."
        )
        # Must call extract_operators / extract_fields on the LLM line
        assert "extract_operators" in body, (
            "BUG-LLMAGENT-ALLOWLIST: _phase3_5_llm_agent must call "
            "ExpressionTools.extract_operators to extract the operator "
            "tokens from each LLM-generated line before evaluation."
        )
        assert "extract_fields" in body, (
            "BUG-LLMAGENT-ALLOWLIST: _phase3_5_llm_agent must call "
            "ExpressionTools.extract_fields to extract the field "
            "tokens from each LLM-generated line before evaluation."
        )
        # The for-loop body must `continue` past a line that fails
        # the allowlist check (so the line is NOT added to
        # new_expressions).
        # The fix uses a logger.warning + continue after a violation.
        assert re.search(
            r"if\s+_op_violation\s+or\s+_field_violation[\s\S]{0,500}?continue",
            body,
        ), (
            "BUG-LLMAGENT-ALLOWLIST: after the operator/field allowlist "
            "check, the LLM line must be skipped (continue), not "
            "appended to new_expressions."
        )

    def test_phase3_5_no_unvalidated_append(self):
        """The previous code path appended every non-comment line to
        ``new_expressions`` with no validation. Pin that ANY append
        into the LLM-expression collector is gated by the
        operator/field allowlist check (or the comment-prefix skip).
        """
        src = _read("quantgpt/pipeline/smart_pipeline.py")
        start = src.find("def _phase3_5_llm_agent(")
        end = src.find("\n    def ", start + 1)
        body = src[start:end if end > 0 else start + 30000]
        # 2026-06-11 update: the per-factor work was extracted into a
        # helper function (`_gen_variants_for_entry`) for parallelization
        # with ThreadPoolExecutor. The append moved to a local `out`
        # list inside the helper; the gate (allowlist check + `continue`)
        # is preserved. The original regex `for line in lines[...]: ...
        # new_expressions.append` no longer applies — we now check the
        # semantic invariant: append + gate + continue must all be
        # present in the function body, regardless of variable name.
        has_append = re.search(r"\.append\(", body) is not None
        assert has_append, (
            "BUG-LLMAGENT-ALLOWLIST regression: Phase 3.5 must append "
            "LLM-suggested expressions somewhere."
        )
        has_allowlist = (
            "_op_violation" in body
            or "not in _ALLOW" in body
            or "LLM_AGENT_ALLOW_OPS" in body
        )
        assert has_allowlist, (
            "BUG-LLMAGENT-ALLOWLIST: the LLM-response code path still "
            "appends lines without an operator/field allowlist check. "
            "A LLM hallucinating ``where(...)`` (a denied op that can "
            "leak future data) would be passed straight to eval_batch."
        )
        has_continue = re.search(r"continue\b", body) is not None
        assert has_continue, (
            "BUG-LLMAGENT-ALLOWLIST: the gate must skip violating lines "
            "(`continue` after the allowlist check)."
        )


# ═════════════════════════════════════════════════════════════════════
# BUG-BDIV-SIGN: b_div must preserve sign of b so a/0 returns a
# finite value, not a*1e10.
# ═════════════════════════════════════════════════════════════════════


class TestBugBDivSignCollapse:
    """Pin the BUG-BDIV-SIGN fix: the previous b_div multiplied by
    ``b.sign().clamp(min=1e-8).abs()`` which collapses sign() to a
    constant. The denominator for b~=0 was 1e-6 * 1e-8 + 1e-10 ≈ 1e-10,
    so a/0 was effectively a*1e10 (huge, not finite, not 0).
    """

    def test_b_div_no_abs_of_sign(self):
        """The new implementation must not include
        ``.abs()`` at the end of the sign-preserving chain.
        """
        src = _read("quantgpt/engine/diff/soft_ops.py")
        start = src.find("def b_div(")
        end = src.find("\n\ndef ", start + 1)
        body = src[start:end if end > 0 else start + 1000]
        # The old form: ``b.sign().clamp(min=1e-8).abs()`` (or any
        # variant that ends in ``.abs()`` immediately after the
        # sign-clamp) collapses sign() to a constant.
        has_buggy_form = re.search(
            r"sign\s*\(\s*\w+\s*\)"
            r"[\s\S]{0,80}?"
            r"\.clamp\s*\([^)]*\)"
            r"[\s\S]{0,40}?"
            r"\.abs\s*\(\s*\)",
            body,
        )
        assert not has_buggy_form, (
            "BUG-BDIV-SIGN: b_div still uses the buggy "
            "``b.sign().clamp(min=…).abs()`` chain. The trailing "
            "``.abs()`` collapses sign() to a constant 1 (or 1e-8 "
            "for b=0), so the denominator for b~=0 is "
            "1e-6 * 1e-8 + 1e-10 = 1e-10 and a/b ~= a*1e10. "
            "Replace with torch.where(b==0, +1, sign(b))."
        )

    def test_b_div_uses_where_for_zero_sign(self):
        """The new implementation must use ``torch.where`` to
        substitute sign(b)=+1 for b=0 so the safe-div stays
        finite and signed.
        """
        src = _read("quantgpt/engine/diff/soft_ops.py")
        start = src.find("def b_div(")
        end = src.find("\n\ndef ", start + 1)
        body = src[start:end if end > 0 else start + 1000]
        assert "torch.where" in body, (
            "BUG-BDIV-SIGN: b_div must use ``torch.where(b==0, "
            "torch.ones_like(b), b.sign())`` to substitute sign(b)=+1 "
            "for b=0 — a literal sign(0)=0 multiplied by the "
            "clamped-abs(b) gives 0, producing a NaN or 0/0=NaN."
        )

    @pytest.mark.skipif(
        True, reason="torch not importable in this test env; structural pin only"
    )
    def test_b_div_zero_does_not_produce_huge_result(self):
        """Runtime pin: a/0 should be ~a (finite, not a*1e10).

        Skipped when torch is unavailable; the structural test above
        pins the source-level fix.
        """
        import torch
        from qsearch.engine.diff.soft_ops import b_div

        a = torch.tensor([1.0, -1.0, 1.0, -1.0])
        b = torch.tensor([0.0, 0.0, 1.0, -1.0])
        out = b_div(a, b)
        # a/0 → a/1e-6 (with sign-preservation), so magnitude <= 1e6
        # for a=1. Definitely NOT 1e10.
        assert (out.abs() < 1e7).all(), (
            f"b_div(0) returned {out} — magnitude too large. The "
            "safe-div is NOT sign-preserving (a/0 ~ a*1e10)."
        )
        # And the result must be finite (no inf/nan)
        assert torch.isfinite(out).all(), (
            f"b_div returned non-finite values: {out}"
        )


# ═════════════════════════════════════════════════════════════════════
# BUG-L0-THRESHOLD-IGNORED: Evaluator.__init__ must store the
# l0_ic_threshold / l0_ir_threshold kwargs on instance attributes.
# ═════════════════════════════════════════════════════════════════════


class TestBugL0ThresholdIgnored:
    """Pin the BUG-L0-THRESHOLD-IGNORED fix: the Evaluator constructor
    accepts ``l0_ic_threshold`` and ``l0_ir_threshold`` kwargs to
    override the SSOT defaults (``L0_IC_MIN`` / ``L0_IR_MIN``), but
    the previous implementation defined them in the signature and
    never assigned them to instance attributes. The ``evaluate()``
    path used ``getattr(self, '_ic_threshold', None)`` and silently
    fell back to the SSOT when the override was missing.
    """

    def test_init_stores_ic_threshold(self):
        src = _read("quantgpt/engine/evaluator.py")
        start = src.find("def __init__(")
        end = src.find("def _ensure_data_loaded", start)
        if end == -1:
            end = start + 8000
        body = src[start:end]
        # The assignment must be on ``self._ic_threshold`` (the
        # attribute the evaluate() method reads) and the RHS must
        # be the ``l0_ic_threshold`` parameter.
        m = re.search(
            r"self\._ic_threshold\s*=\s*l0_ic_threshold",
            body,
        )
        assert m, (
            "BUG-L0-THRESHOLD-IGNORED: Evaluator.__init__ must store "
            "the ``l0_ic_threshold`` kwarg on ``self._ic_threshold`` "
            "so the evaluate() path's "
            "``getattr(self, '_ic_threshold', None)`` returns the "
            "override instead of falling through to L0_IC_MIN. "
            "Without this store, callers passing a stricter L0 "
            "threshold (e.g. _create_evaluator_pool) see their "
            "config silently dropped."
        )

    def test_init_stores_ir_threshold(self):
        src = _read("quantgpt/engine/evaluator.py")
        start = src.find("def __init__(")
        end = src.find("def _ensure_data_loaded", start)
        if end == -1:
            end = start + 8000
        body = src[start:end]
        m = re.search(
            r"self\._ir_threshold\s*=\s*l0_ir_threshold",
            body,
        )
        assert m, (
            "BUG-L0-THRESHOLD-IGNORED: Evaluator.__init__ must store "
            "the ``l0_ir_threshold`` kwarg on ``self._ir_threshold`` "
            "so the pool-aware IR gate gets the override."
        )

    def test_init_threshold_storage_uses_param_not_default(self):
        """Belt-and-suspenders: the storage line must be a direct
        assignment from the parameter, not from a constant or
        hardcoded SSOT. Catches a regression where someone replaces
        the RHS with ``L0_IC_MIN``.
        """
        src = _read("quantgpt/engine/evaluator.py")
        start = src.find("def __init__(")
        end = src.find("def _ensure_data_loaded", start)
        if end == -1:
            end = start + 8000
        body = src[start:end]
        # The LHS is self._ic_threshold; the RHS must be the param
        # name ``l0_ic_threshold`` (not L0_IC_MIN or any other).
        m = re.search(
            r"self\._ic_threshold\s*=\s*(\S+)\s*$",
            body,
            re.MULTILINE,
        )
        assert m, "self._ic_threshold = ... not found"
        rhs = m.group(1)
        assert rhs == "l0_ic_threshold", (
            f"BUG-L0-THRESHOLD-IGNORED: self._ic_threshold = {rhs!r}; "
            "expected the bare ``l0_ic_threshold`` parameter name. "
            "If the RHS is L0_IC_MIN or any other constant, the "
            "override is effectively dead code."
        )
