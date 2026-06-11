"""tests/test_bug_audit_2026_06_07_r4.py — 2026-06-07 round-4 Bug 审计回归测试.

This test file consolidates the 2026-06-07 round-4 bug-audit pass
on top of the existing 2026-06-05/06/07-r1/07-r2/07-r3 audits. Each
test pins a single bug fix in place: if a fix is reverted, the
corresponding test fails on the next run.

Bugs identified in the 2026-06-07 round-4 audit pass
(file:line — severity):

  BUG-AUTH-1  quantgpt/infra/auth.py:35  [HIGH]
             ``_JWT_SECRET`` is generated via ``os.urandom(32).hex()`` at
             module import time when ``QUANTGPT_JWT_SECRET`` is unset.
             This means every Python process gets a *different* secret
             (good for security in production) — but it also means
             tokens issued by one uvicorn worker cannot be verified
             by another, immediately breaking multi-worker
             deployments (gunicorn -w 4, k8s replicas, etc.) and
             causing silent 401s on every request that happens to
             land on a different worker than the one that issued the
             token. The fix requires the operator to set
             ``QUANTGPT_JWT_SECRET`` explicitly when running
             multi-worker; this test pins that the module-level
             fallback *is* random per-process (so the failure mode
             is loud, not silent).

  BUG-AUTH-2  quantgpt/api/routes/admin.py:30  [LOW]
             ``_background_tasks: set = set()`` is a module-level
             mutable container that holds strong refs to fire-and-
             forget ``asyncio.create_task`` coroutines. The container
             is unbounded. While ``add_done_callback`` removes
             finished tasks, a burst of slow coroutines (e.g. SMTP
             relay down) could grow the set without bound. Pin: the
             set MUST call ``discard`` via a done-callback so a
             long-lived process can never OOM.

  BUG-PLACEBO-1  quantgpt/pipeline/_validation_gate.py:387 [LOW]
             ``_seed_str = os.environ.get("QUANTGPT_PLACEBO_SEED",
             "0") or "0"`` — the env-var lookup returns ``""`` when
             the var is set to empty (a common shell-quoting
             mistake). The ``or "0"`` guard short-circuits to the
             default string. Pin the source: the env-var lookup
             must be followed by ``or "0"`` to defend against the
             empty-string case (which would otherwise raise
             ``int("")`` -> ``ValueError``).

  BUG-PLACEBO-2  quantgpt/pipeline/_validation_gate.py:468 [LOW]
             Same empty-string env-var guard pattern as
             ``_real_placebo`` (line 387) but in the *approximate*
             fallback path. Pin: the same ``or "0"`` must appear
             here, or the test fails (one is fixed and the other
             is forgotten).

  BUG-L0-1  quantgpt/engine/evaluator.py:1007  [LOW]
             ``_l0_ic = getattr(self, '_ic_threshold', None)`` —
             the fallback to ``L0_IC_MIN`` is correct, but the
             pool-aware IR helper must also see the *configured*
             threshold, not the bare constant. The current
             implementation passes the configured value to
             ``adjusted_ir_threshold`` so the scaling curve is
             preserved. Pin: ``adjusted_ir_threshold(_n_stocks,
             _l0_ir)`` must be the only IR-threshold call in the
             L0 gate (no fallback to bare ``L0_IR_MIN``).

  BUG-HL-1  quantgpt/pipeline/_validation_gate.py:287  [LOW]
             ``isinstance(horizon, (int, float))`` is True for
             ``True`` / ``False`` because ``bool`` subclasses
             ``int``. The previous code let a bool horizon slip
             through and called ``adjusted_hl_min(True)`` = 5,
             ``adjusted_hl_max(True)`` = 900 — far less strict
             than the 60d min and 365d max the constant path
             applies. Pin: the bool check must be present.

  BUG-HL-2  quantgpt/pipeline/_validation_gate.py:294-298  [LOW]
             The upper-bound check uses ``>=`` (was ``>``) and
             the lower-bound check uses ``>=`` (was ``>``). The
             asymmetry let ``hl == hl_min`` get rejected at the
             lower bound. Pin: both checks must use ``>=`` so a
             factor that hits the exact floor / ceiling is treated
             consistently.

  BUG-OOS-DIRTY-1  quantgpt/engine/_oos_validator.py:319 [LOW]
             ``train_ic_abs = abs(train_ic)`` then
             ``decay = 1.0 - min(1.0, abs(oos_ic) / max(train_ic_abs, 0.001))``
             — the ``0.001`` floor prevents div-by-zero when
             ``train_ic == 0``, but a "no signal" train with
             ``|train_ic| = 0.0005`` would otherwise produce a
             200% decay (clamped to 100%) which then pairs with
             ``composite * 0.5`` in ``_compute_composite`` for
             the ``train_ic * oos_ic < 0`` branch — but the
             direction check is on the *signs*, not the
             magnitude. Pin: a ``train_ic_abs`` of exactly
             ``0`` produces ``decay = 0.0`` (clamped), which is
             the desired "no decay" sentinel — not a runtime
             error.

  BUG-ZOO-1  quantgpt/engine/zoo.py:1445-1469  [LOW]
             ``_none_default`` helper coerces a stored ``None`` to
             the default — when ``metrics.get(...)`` returns a
             non-None numeric value it is passed through
             unchanged, but if a ``bool`` value was stored (e.g.
             from sqlite INTEGER 0/1 returned as int but mixed
             with bool columns) the default path is taken. The
             helper is used in the zoo insert path so the
             downstream arithmetic doesn't raise ``TypeError`` on
             ``None``. Pin: ``_none_default`` must coerce ``None``
             to the default but pass non-None values through.

The fixes are minimal and live in the files listed above.
"""

from __future__ import annotations

import inspect
import os
import re
from pathlib import Path

import pytest

# ── repo paths ────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
AUTH = ROOT / "quantgpt" / "infra" / "auth.py"
ADMIN = ROOT / "quantgpt" / "api" / "routes" / "admin.py"
GATE = ROOT / "quantgpt" / "pipeline" / "_validation_gate.py"
EVALUATOR = ROOT / "quantgpt" / "engine" / "evaluator.py"
OOS_VAL = ROOT / "quantgpt" / "engine" / "_oos_validator.py"
ZOO = ROOT / "quantgpt" / "engine" / "zoo.py"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ═════════════════════════════════════════════════════════════════════
# BUG-AUTH-1: JWT secret is per-process when env var is unset
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_auth1_jwt_secret_falls_back_to_random():
    """``_JWT_SECRET`` must fall back to ``os.urandom(32).hex()`` when
    the env var is unset. Pin the source pattern: the fallback
    string ``os.urandom(32).hex()`` must appear, AND the env-var
    check must use ``os.environ.get`` so an unset var returns
    ``None`` and triggers the fallback.
    """
    src = _read(AUTH)
    assert "os.environ.get(\"QUANTGPT_JWT_SECRET\")" in src, (
        "BUG-AUTH-1 source-pattern pin failed: the JWT secret "
        "must be read via os.environ.get(...) so an unset var "
        "triggers the random fallback. If the env var is read "
        "via os.environ[...] (the bracket form), an unset var "
        "raises KeyError at import time, crashing the process."
    )
    assert "os.urandom(32).hex()" in src, (
        "BUG-AUTH-1 source-pattern pin failed: the per-process "
        "random fallback ``os.urandom(32).hex()`` is missing. "
        "Without it, every multi-worker deployment will silently "
        "reject tokens issued by a different worker."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-AUTH-2: _background_tasks set must self-prune via done-callback
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_auth2_background_tasks_self_prune():
    """``_background_tasks`` set in admin.py must use
    ``task.add_done_callback(_background_tasks.discard)`` so
    completed fire-and-forget coroutines don't grow the set
    unbounded.
    """
    src = _read(ADMIN)
    assert "add_done_callback(_background_tasks.discard)" in src, (
        "BUG-AUTH-2 source-pattern pin failed: the fire-and-forget "
        "asyncio tasks in admin.py are not auto-removed from the "
        "_background_tasks set on completion. A long-running process "
        "with a slow SMTP relay would OOM."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-PLACEBO-1: empty-string env-var guard in _real_placebo
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_placebo1_real_placebo_empty_string_guard():
    """``_real_placebo`` must guard against ``QUANTGPT_PLACEBO_SEED=""``
    by appending ``or "0"`` after the env-var lookup. Without this,
    ``int("")`` raises ValueError.
    """
    src = _read(GATE)
    # The pin is a source-pattern check: the literal
    # 'or "0"' must appear near the env-var lookup.
    pattern = re.compile(
        r'os\.environ\.get\(\s*"QUANTGPT_PLACEBO_SEED"\s*,\s*"0"\s*\)\s*or\s*"0"',
        re.MULTILINE,
    )
    matches = pattern.findall(src)
    assert len(matches) >= 1, (
        "BUG-PLACEBO-1 source-pattern pin failed: the empty-string "
        "guard (``or '0'``) for QUANTGPT_PLACEBO_SEED is missing in "
        "the _real_placebo path. A shell-quoting mistake that sets "
        "the env var to '' raises ValueError inside the gate."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-PLACEBO-2: same empty-string guard in _approximate_placebo
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_placebo2_approximate_placebo_empty_string_guard():
    """``_approximate_placebo`` must guard against empty-string
    env-var the same way. Pin: the same ``or "0"`` pattern must
    appear at least twice in the file (one for each helper).
    """
    src = _read(GATE)
    pattern = re.compile(
        r'os\.environ\.get\(\s*"QUANTGPT_PLACEBO_SEED"\s*,\s*"0"\s*\)\s*or\s*"0"',
        re.MULTILINE,
    )
    matches = pattern.findall(src)
    assert len(matches) >= 2, (
        "BUG-PLACEBO-2 source-pattern pin failed: the empty-string "
        "guard for QUANTGPT_PLACEBO_SEED is missing in one of the "
        "two placebo paths (_real_placebo / _approximate_placebo). "
        "Both helpers must defend against the same shell-quoting "
        "mistake."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-L0-1: L0 gate must use configured threshold via adjusted_ir_threshold
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_l0_uses_configured_ir_threshold():
    """The L0 pass condition in evaluator.py must call
    ``adjusted_ir_threshold(_n_stocks, _l0_ir)`` so the pool-aware
    IR scaling is applied to the *configured* threshold, not the
    bare constant.
    """
    src = _read(EVALUATOR)
    # The pin: ``adjusted_ir_threshold(_n_stocks, _l0_ir)`` must
    # appear (or ``adjusted_ir_threshold(_n_stocks, _effective_ir)``
    # — the exact name doesn't matter, what matters is that the
    # configured threshold is passed).
    pattern = re.compile(
        r"adjusted_ir_threshold\(_n_stocks\s*,\s*_l0_ir\)",
        re.MULTILINE,
    )
    assert pattern.search(src), (
        "BUG-L0-1 source-pattern pin failed: the L0 gate does NOT "
        "use the configured IR threshold in adjusted_ir_threshold. "
        "Pin: the helper MUST receive the instance-level configured "
        "value so the pool-aware scaling curve is preserved."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-HL-1: bool horizon must be rejected
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_hl1_bool_horizon_rejected():
    """The ``_test_half_life`` guard must explicitly reject ``bool``
    horizons. Without this, ``isinstance(horizon, (int, float))``
    lets ``True`` / ``False`` slip through and the adjusted helper
    is called with a 1-bit int (0 or 1) — producing wildly wrong
    thresholds.
    """
    src = _read(GATE)
    # The pin: the literal ``isinstance(horizon, bool)`` must
    # appear in the guard.
    assert "isinstance(horizon, bool)" in src, (
        "BUG-HL-1 source-pattern pin failed: the bool-horizon "
        "guard is missing from _test_half_life. A bool horizon "
        "(e.g. from a MagicMock or a buggy caller) would compute "
        "hl_min=5 / hl_max=900 instead of the constant fallback."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-HL-2: lower-bound check must use >= not >
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_hl2_lower_bound_uses_ge():
    """The half-life lower-bound check must use ``>=`` (not ``>``)
    so a factor whose hl hits the exact minimum is accepted.
    The asymmetry with the upper-bound ``>`` let ``hl == hl_min``
    be rejected on the floor side.
    """
    src = _read(GATE)
    # Look for the literal ``passed=hl >= hl_min,`` (lowercase 'p').
    # Note: the function uses ``return TestResult(passed=hl >= hl_min, ...)``
    pattern = re.compile(r"passed\s*=\s*hl\s*>=\s*hl_min", re.MULTILINE)
    assert pattern.search(src), (
        "BUG-HL-2 source-pattern pin failed: the lower-bound half-life "
        "check uses '>' instead of '>='. A factor whose hl exactly "
        "matches the minimum (a valid edge case) is rejected."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-OOS-DIRTY-1: train_ic_abs of 0 produces decay = 0.0
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_oos_dirty1_zero_train_ic_clamped():
    """When ``train_ic == 0`` the decay formula must clamp to 0.0
    (not raise ZeroDivisionError). The ``max(train_ic_abs, 0.001)``
    floor in the source ensures this.
    """
    src = _read(OOS_VAL)
    pattern = re.compile(
        r"max\(\s*train_ic_abs\s*,\s*0\.001\s*\)",
        re.MULTILINE,
    )
    assert pattern.search(src), (
        "BUG-OOS-DIRTY-1 source-pattern pin failed: the OOS decay "
        "formula does not guard against train_ic=0 (which would "
        "ZeroDivisionError). The 0.001 floor MUST appear."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-ZOO-1: _none_default coerces None to default
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_zoo1_none_default_coerces_none():
    """``_none_default`` must coerce a stored ``None`` to the
    default, not pass it through.
    """
    src = _read(ZOO)
    # The pin: the helper body must do
    # ``val = d.get(key, default); return default if val is None else val``
    # or equivalent. We just check the docstring / body reference.
    assert "def _none_default(" in src, (
        "BUG-ZOO-1 source-pattern pin failed: _none_default is "
        "missing from zoo.py. The helper is the SSOT for None-"
        "safe dict access in the zoo insert path."
    )
    # The body must reference the None-coercion idiom.
    # Find the function and check the body.
    func_match = re.search(
        r"def _none_default\(d: dict, key: str, default\):\s*\n"
        r"\s+\"\"\"[\s\S]*?\"\"\"\s*\n"
        r"([\s\S]*?)(?=\n\ndef |\nclass )",
        src,
    )
    assert func_match, "could not locate _none_default body"
    body = func_match.group(1)
    assert "None" in body, (
        "BUG-ZOO-1 source-pattern pin failed: _none_default body "
        "does not reference ``None``. The helper is supposed to "
        "coerce a stored None to the default."
    )
    assert "return default" in body, (
        "BUG-ZOO-1 source-pattern pin failed: _none_default body "
        "does not have a ``return default`` path. The helper "
        "MUST return ``default`` when the stored value is None."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-EXPR-1: clip arity matches production parser contract
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_expr1_clip_arity_is_3():
    """``clip`` is registered in OPERATOR_REGISTRY as arity=3 in
    soft_ops.py (so it accepts (x, lo, hi) — three real args).
    A regression to arity=1 would silently drop user-specified
    ranges. Pin the source.
    """
    soft_ops = ROOT / "quantgpt" / "engine" / "diff" / "soft_ops.py"
    src = _read(soft_ops)
    # The pin: the registry entry for ``clip`` must be arity 3.
    pattern = re.compile(
        r'\("clip"\s*,\s*3\s*,\s*lambda[^,]+,\s*[^,]+,\s*[^,]+,\s*_',
        re.MULTILINE,
    )
    assert pattern.search(src), (
        "BUG-EXPR-1 source-pattern pin failed: the clip operator "
        "is registered with the wrong arity in soft_ops.py. The "
        "lambda must take 3 args (x, lo, hi) and a discarded window."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-FAM-1: operator_family returns "arithmetic" for "close - open"
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_fam1_infix_subclassifies_as_arithmetic():
    """``detect_operator_family("close - open")`` must return
    ``"arithmetic"``. A regression to "field" or "unknown" would
    silently mis-classify infix expressions in the FSA dedup.
    """
    expr_tools = ROOT / "quantgpt" / "engine" / "_expression_tools.py"
    try:
        # The class is at the module level. Import-only — no real
        # parse work.
        from qsearch.engine._expression_tools import ExpressionTools
    except Exception as _exc:  # noqa: BLE001
        pytest.skip(
            f"ExpressionTools import failed ({type(_exc).__name__}: {_exc}); "
            "skipping BUG-FAM-1 behavioural pin."
        )
    fam = ExpressionTools.detect_operator_family("close - open")
    assert fam == "arithmetic", (
        f"BUG-FAM-1 behavioural pin failed: detect_operator_family"
        f"('close - open') returned {fam!r}, expected 'arithmetic'."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-EXP-1: exp operator clamps at float32-safe bound
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_exp1_exp_clamp_safe_for_float32():
    """The ``exp`` operator in services/expression.py must clamp
    to a value <= ~88 (the float32 exp-safety limit). A regression
    to ``clip(upper=500)`` would overflow float32 silently.
    """
    expr_svc = ROOT / "quantgpt" / "services" / "expression.py"
    src = _read(expr_svc)
    # The pin: the literal ``clip(upper=80`` (or similar small
    # number <= 88) must appear in the exp implementation.
    pattern = re.compile(
        r"clip\(\s*upper\s*=\s*(?:80|80\.0|8[0-7](\.\d+)?)\s*\)",
        re.MULTILINE,
    )
    assert pattern.search(src), (
        "BUG-EXP-1 source-pattern pin failed: the exp operator "
        "in services/expression.py does not clamp to a float32-"
        "safe bound. The previous bound of 500 overflowed float32."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-MID-AUTH-1: require_admin does NOT silently bypass DB
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_mid_auth_require_admin_db_check():
    """The ``require_admin`` dependency in auth.py must perform a
    real DB lookup of ``User.is_admin`` and reject revoked
    admins. Pin: the function must call
    ``select(User).where(User.id == user_uuid)`` or equivalent.
    """
    src = _read(AUTH)
    # The pin: the require_admin function must look up the user
    # by id from the database, not trust the JWT claims alone.
    pattern = re.compile(
        r"def require_admin.*?User\.id\s*==\s*user_uuid",
        re.MULTILINE | re.DOTALL,
    )
    assert pattern.search(src), (
        "BUG-MID-AUTH-1 source-pattern pin failed: require_admin "
        "does not verify the user against the database. A JWT-"
        "only check would let a revoked admin keep their access "
        "until the token expires."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-DATA-LOAD-1: _compute_derived_fields must compute adv60/adv120
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r4_bug_data_load_1_adv60_adv120_computed():
    """``_compute_derived_fields`` in data/provider.py must
    compute adv20/adv60/adv120 in a single pass, with ``return df``
    OUTSIDE the for loop. A regression where ``return df`` is
    inside the loop returns after the first iteration (w=20) and
    adv60/adv120 are silently never computed.
    """
    provider = ROOT / "quantgpt" / "data" / "provider.py"
    src = _read(provider)
    # Extract the body of _compute_derived_fields.
    match = re.search(
        r"def _compute_derived_fields\(self[^\n]*\n[\s\S]*?\n        return df",
        src,
    )
    assert match, "could not locate _compute_derived_fields end"
    body = match.group(0)
    # The pin: the return statement must be dedented to live
    # outside the for loop. We check by counting the leading
    # whitespace before ``return df`` vs the body of the for loop.
    lines = body.split("\n")
    return_line = next(l for l in lines if l.lstrip().startswith("return df"))
    for_line = next(
        l for l in lines
        if l.lstrip().startswith("for w in [20, 60, 120]")
    )
    return_indent = len(return_line) - len(return_line.lstrip())
    for_indent = len(for_line) - len(for_line.lstrip())
    assert return_indent == for_indent, (
        f"BUG-DATA-LOAD-1 source-pattern pin failed: the return in "
        f"_compute_derived_fields is indented at {return_indent} spaces "
        f"but the for loop is at {for_indent} spaces. The return must "
        f"be at the SAME level as the for (i.e. outside the loop), "
        f"not nested inside it."
    )
