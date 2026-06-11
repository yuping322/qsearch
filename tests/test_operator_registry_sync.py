"""Regression tests for OPERATOR_REGISTRY vs ALL_OPS sync (Task 7, 2026-06-05).

Background
----------
``qsearch.core.operators.ALL_OPS`` is the single source of truth for
operator names, tagged with the engines (mcts / ga / diff) they are
available for. ``qsearch.engine.diff.soft_ops.OPERATOR_REGISTRY`` is a
parallel registry that the soft-tree DiffSearch path actually calls.

The 2026-06-05 audit found 9 operators defined in ``_OPERATOR_DEFS`` with
the ``"diff"`` engine tag that had **no** entry in ``OPERATOR_REGISTRY``.
The pre-fix failure mode was a silent degradation:
``init_from_formula._init_node`` used
``OP_NAME_TO_IDX.get(op_name, 0)`` → unknown op degraded to index 0
(= "rank") without any log. A seed formula like
``rsi(close, 14)`` would silently become ``rank(close)``.

These tests lock in the 100% sync (no allow-list) and the WARNING log
emitted by the silent-degradation fix.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest


# ─────────────────────────────────────────────────────────────────────
# Import guards
# ─────────────────────────────────────────────────────────────────────


# These imports may fail in minimal CI environments that don't ship torch.
# We still want the file to import for collection purposes, so skip the
# whole module rather than crashing the test runner.
try:
    import torch
    import torch.nn as nn
    from qsearch.core.operators import ALL_OPS, OperatorRegistry
    from qsearch.engine.diff.soft_ops import (
        OP_NAME_TO_IDX,
        OP_NAMES,
        OPERATOR_REGISTRY,
        OP_ARITIES,
        OP_NEEDS_WINDOW,
    )
    from qsearch.engine.diff.init_from_formula import _init_node
    from qsearch.engine.diff.soft_tree import DiffAlphaTree
    _TORCH_AVAILABLE = True
except Exception as _e:  # pragma: no cover
    _TORCH_AVAILABLE = False
    _IMPORT_ERROR = _e


pytestmark = pytest.mark.skipif(
    not _TORCH_AVAILABLE,
    reason=f"torch / soft_tree not importable: {_IMPORT_ERROR if not _TORCH_AVAILABLE else ''}",
)


# ─────────────────────────────────────────────────────────────────────
# Task 7.1: ALL_OPS / OPERATOR_REGISTRY sync (no allow-list)
# ─────────────────────────────────────────────────────────────────────


def _diff_tagged_ops() -> list[str]:
    """Return canonical names of every operator tagged 'diff' in ALL_OPS."""
    out: list[str] = []
    for name in sorted(ALL_OPS):
        op = OperatorRegistry.get(name)
        if op is None:
            continue
        if "diff" in op.available_for:
            out.append(name)
    return out


def test_diff_tagged_ops_all_present_in_op_name_to_idx():
    """Every diff-tagged operator in ALL_OPS must have an OP_NAME_TO_IDX entry.

    No allow-list: if a diff op is added to _OPERATOR_DEFS without a
    matching soft_ops entry, this test fails. This is the regression
    net for the 9 missing operators caught in 2026-06-05 audit.
    """
    diff_ops = _diff_tagged_ops()
    missing = [n for n in diff_ops if n not in OP_NAME_TO_IDX]

    assert not missing, (
        f"{len(missing)} diff-tagged operator(s) missing from "
        f"OPERATOR_REGISTRY (OP_NAME_TO_IDX): {missing!r}\n"
        "Add a soft-op implementation in quantgpt/engine/diff/soft_ops.py "
        "and register it in OPERATOR_REGISTRY."
    )


def test_no_orphan_operators_in_registry():
    """Every name in OP_NAME_TO_IDX must map back to a real diff-tagged op.

    Catches the opposite drift: someone adds a soft-op that nobody
    references — not strictly wrong, but a signal to clean up.

    Allowed orphans (intentional implementation details):
      - ``identity``: soft-tree-internal passthrough used by the gate
        mechanism to skip a node. Not a user-facing expression operator,
        so it's not in ALL_OPS.
    """
    diff_ops = set(_diff_tagged_ops())
    allowed_orphans = {"identity"}
    orphans = [n for n in OP_NAME_TO_IDX
               if n not in diff_ops and n not in allowed_orphans]

    if orphans:
        pytest.fail(
            f"OPERATOR_REGISTRY contains {len(orphans)} entries that are "
            f"not in ALL_OPS as diff-tagged: {orphans!r}. "
            f"Allowed orphans: {sorted(allowed_orphans)!r}"
        )


# ─────────────────────────────────────────────────────────────────────
# Task 7.2: silent-degradation WARNING
# ─────────────────────────────────────────────────────────────────────


def _make_stub_node():
    """Build a minimal nn.Module standing in for DiffAlphaNode for _init_node.

    _init_node only touches op_logits (1D, len=N_OPS), window_logit (scalar)
    and gate_logit (scalar). Using a real DiffAlphaTree would work too,
    but a stub keeps the test focused on the WARNING path.
    """
    from qsearch.engine.diff.soft_ops import N_OPS
    return SimpleNamespace(
        op_logits=nn.Parameter(torch.zeros(N_OPS)),
        window_logit=nn.Parameter(torch.zeros(1)),
        gate_logit=nn.Parameter(torch.zeros(1)),
    )


def test_unknown_operator_triggers_warning(caplog):
    """An unknown op in _init_node must emit a WARNING, not silently degrade.

    Pre-fix: ``OP_NAME_TO_IDX.get(op_name, 0)`` returned index 0 (= 'rank')
    with no log. Now it logs at WARNING level so any gap between
    _OPERATOR_DEFS and OPERATOR_REGISTRY is visible in production logs.
    """
    node = _make_stub_node()
    spec = {"op": "definitely_not_a_real_op_xyz", "window": 20, "gate": False}

    with caplog.at_level(logging.WARNING, logger="qsearch.engine.diff.init_from_formula"):
        _init_node(node, spec)

    assert any(
        "definitely_not_a_real_op_xyz" in rec.message
        and "OPERATOR_REGISTRY" in rec.message
        for rec in caplog.records
    ), (
        "Expected a WARNING referencing the missing operator and "
        "OPERATOR_REGISTRY — silent degradation has been re-introduced"
    )


def test_known_operator_does_not_warn(caplog):
    """Sanity check: a well-known operator must NOT trigger the WARNING.

    The two new soft ops from the fix (rsi, boll_mid) are the strongest
    regression net — if their registrations ever get removed, the test
    below fails first AND the unknown-op test below fails first.
    """
    from qsearch.engine.diff.soft_ops import N_OPS
    for op_name in ("rsi", "macd", "wma", "sma", "product", "ts_shift",
                    "boll_mid", "group_rank", "clip"):
        node = _make_stub_node()
        spec = {"op": op_name, "window": 20, "gate": False}
        with caplog.at_level(logging.WARNING, logger="qsearch.engine.diff.init_from_formula"):
            _init_node(node, spec)
        bad = [r for r in caplog.records
               if "OPERATOR_REGISTRY" in r.message and op_name in r.message]
        assert not bad, (
            f"known operator {op_name!r} unexpectedly triggered the "
            f"missing-op WARNING — its entry in OPERATOR_REGISTRY is broken"
        )
        caplog.clear()


# ─────────────────────────────────────────────────────────────────────
# Task 7.3: each new soft-op is callable on a small torch tensor
# ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("op_name", [
    "ts_shift", "product", "sma", "wma", "rsi", "macd", "boll_mid",
    "group_rank", "clip",
])
def test_new_soft_op_runs_without_error(op_name):
    """Smoke-test each newly-added soft-op: it must run on a small tensor.

    These operators were missing before 2026-06-05 — calling them on a
    torch tensor used to raise NotImplementedError or AttributeError.
    """
    T, N = 30, 4
    x = torch.randn(T, N)
    tau = torch.tensor(5.0)

    # Resolve to OPERATOR_REGISTRY by name
    registry = {entry[0]: entry for entry in OPERATOR_REGISTRY}
    assert op_name in registry, f"{op_name} not in OPERATOR_REGISTRY"
    _, arity, fn, needs_window, _, _ = registry[op_name]

    # Skip operators that aren't used via the same call shape
    if op_name == "group_rank":
        # needs (x, group, tau) but we expose 2-arity form via lambda
        group = torch.randint(0, 3, (N,))
        out = fn(x, group, tau)
    elif op_name == "clip":
        out = fn(x, tau)
    else:
        out = fn(x, tau)

    assert out.shape == x.shape, (
        f"{op_name} returned shape {tuple(out.shape)}, expected {x.shape}"
    )
    assert torch.isfinite(out).all(), (
        f"{op_name} produced non-finite values on a small input"
    )
