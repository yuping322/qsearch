"""Initialize DiffAlphaTree parameters from a seed formula string.

Maps a formula like "rank(ts_mean(close, 20))" to the tree's leaf_logits,
op_logits, window_logit, and gate_logit parameters so the tree starts near
the seed formula instead of from random initialization.

Supported patterns for depth=2 (4 leaves, 3 internal nodes):
  - op1(op2(var, N)) → root=op1, node0=op2, leaves=(var, x, x, x), gates=(off, on, on)
  - op1(var)         → root=op1, node0=identity, leaves=(var, x, x, x), gates=(off, on, on)
  - (a op b)         → root=op, node0=a, node1=b, gates=(off, off, on)
  - op(a, b, N)      → root=op, leaves=(a, b, x, x), gates=(off, on, on)
  - op(a, b)         → root=op, leaves=(a, b, x, x), gates=(off, on, on)  (Pattern 5b)
  - op(expr op expr [op const]) → root=op_outer, node0=op_inner, leaves=(a, b)  (Pattern 6)
  - (op1(var_a, N1) op op2(var_b, N2)) → root=binary, nodes=op1/op2  (Pattern 7)
  - op1(op2(op3(var, N1), N2))  → 3-layer nested (inner collapsed)  (Pattern 8)
  - op1(-op2(var, N)) → negated unary chain  (Pattern 9)
  - op1(op2(var_a, var_b))  → binary inner treated as unary on left  (Pattern 10)

Note: gate=ON means the node passes through its left child (identity bypass).
In the depth=2 tree: node0(leaf0, leaf1), node1(leaf2, leaf3), root(node0, node1).

3+ layer nested expressions (Pattern 8) and negated unary chains (Pattern 9) are
approximated — the inner op / sign is dropped, but the outer structure is
preserved so the tree starts closer to the seed than pure random init.
"""
# BUG-AUDIT fix (Bug 32): PEP 563 deferred annotations. The two helpers
# ``_init_node`` / ``_init_gate`` annotate their first arg as ``nn.Module``;
# the Bug-10 fix below sets ``nn = None`` when torch is missing, which
# would make those annotations raise ``AttributeError: 'NoneType' object
# has no attribute 'Module'`` at *module load* time (annotations are
# evaluated eagerly without this import). The module is otherwise
# torch-safe via the Bug-10 lazy loader, so this is the smallest fix.
from __future__ import annotations

import math
import re
from typing import Optional

# BUG-AUDIT fix (Bug 10): defer torch loading via importlib. See soft_ops.py
# for the full rationale — a module-level `import torch` here defeats the
# lazy __getattr__ loader in quantgpt.engine.diff.__init__.
import importlib as _il

_torch_spec = _il.util.find_spec("torch")
if _torch_spec is not None:
    torch = _il.import_module("torch")
    nn = _il.import_module("torch.nn")
else:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from .config import VAR_NAMES, MIN_WINDOW, MAX_WINDOW
from .soft_ops import OP_NAME_TO_IDX, OP_NAMES, OP_ARITIES, OP_NEEDS_WINDOW, N_OPS
from .soft_tree import DiffAlphaTree

# Module-level dedupe for the "spec key not consumed" warning — see
# _init_node below. Keys are stable per process, so a set suffices.
_WARNED_SPEC_KEYS: set[str] = set()


def init_tree_from_formula(
    tree: DiffAlphaTree,
    formula: str,
    var_names: Optional[list[str]] = None,
) -> bool:
    """Initialize tree parameters from a formula string.

    Returns True if initialization succeeded, False if formula pattern
    was not recognized (tree stays with random init).
    """
    if var_names is None:
        var_names = VAR_NAMES

    parsed = _parse_seed_formula(formula, var_names)
    if parsed is None:
        return False

    var_indices, node_specs, root_spec = parsed

    with torch.no_grad():
        n_vars = len(var_names)

        for leaf_i in range(tree.n_leaves):
            tree.leaf_logits.data[leaf_i] = torch.full((n_vars,), -2.0)
            if leaf_i < len(var_indices) and var_indices[leaf_i] is not None:
                tree.leaf_logits.data[leaf_i, var_indices[leaf_i]] = 5.0

        # Node 0: on leaves (0, 1)
        if len(node_specs) > 0:
            _init_node(tree.internal_nodes[0], node_specs[0])

        # Node 1: on leaves (2, 3), default = identity passthrough
        if len(node_specs) > 1:
            _init_node(tree.internal_nodes[1], node_specs[1])
        else:
            _init_gate(tree.internal_nodes[1], gate_on=True)

        # Node 2 (root): on node0 and node1
        _init_node(tree.internal_nodes[2], root_spec)

    return True


def _parse_seed_formula(
    formula: str, var_names: list[str]
) -> Optional[tuple]:
    """Parse a formula string and return (var_indices, node_specs, root_spec).

    Returns None if pattern is not recognized.
    """
    f = formula.strip()

    # Pattern 1: op1(op2(var, N))  e.g. rank(ts_mean(close, 20))
    m = re.match(r'^(\w+)\((\w+)\((\w+),\s*(\d+)\)\)$', f)
    if m:
        root_name, node0_name, var_name, win_str = m.groups()
        if root_name not in OP_NAME_TO_IDX or node0_name not in OP_NAME_TO_IDX:
            return None
        if var_name not in var_names:
            return None
        var_idx = var_names.index(var_name)
        window = int(win_str)
        return (
            [var_idx, 0, 0, 0],  # leaf0=var, others don't matter
            [
                {"op": node0_name, "window": window, "gate": False},
                {"op": "identity", "gate": True},
            ],
            {"op": root_name, "window": None, "gate": False},
        )

    # Pattern 2: op1(var)  e.g. rank(close)
    m = re.match(r'^(\w+)\((\w+)\)$', f)
    if m:
        op_name, var_name = m.groups()
        if op_name not in OP_NAME_TO_IDX:
            return None
        if var_name not in var_names:
            return None
        var_idx = var_names.index(var_name)
        needs_win = OP_NEEDS_WINDOW[OP_NAME_TO_IDX[op_name]]
        return (
            [var_idx, 0, 0, 0],
            [
                {"op": "identity", "gate": True},
                {"op": "identity", "gate": True},
            ],
            {"op": op_name, "window": 20 if needs_win else None, "gate": False},
        )

    # Pattern 3: (var op var)  e.g. (close - open)
    m = re.match(r'^\((\w+)\s*([+\-*/])\s*(\w+)\)$', f)
    if m:
        var_a, op_sym, var_b = m.groups()
        binary_map = {'+': 'add', '-': 'sub', '*': 'mul', '/': 'div'}
        if op_sym not in binary_map:
            return None
        root_name = binary_map[op_sym]
        if var_a not in var_names or var_b not in var_names:
            return None
        var_a_idx = var_names.index(var_a)
        var_b_idx = var_names.index(var_b)
        return (
            [var_a_idx, 0, var_b_idx, 0],
            [
                {"op": "identity", "gate": True},
                {"op": "identity", "gate": True},
            ],
            {"op": root_name, "window": None, "gate": False},
        )

    # Pattern 4-PRE (P1.8, 2026-06-06): ``op(var, num, num)`` at top level
    # for arity-3 ops whose canonical form takes a column + 2 numeric
    # bounds (e.g. ``clip(close, -2, 2)``). MUST come before Pattern 4
    # (op(var, var, N)) because Pattern 4's third arg ``\w+`` matches
    # digits too — we need to disambiguate the case where both extras
    # are pure numbers (clip) vs. one of them being a var name (ts_corr).
    # The third match group captures both bounds as a 2-tuple of floats.
    m = re.match(
        r'^(\w+)\((\w+),\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)$', f,
    )
    if m:
        op_name, var_a, lo_s, hi_s = m.groups()
        # P2.0 (2026-06-07): ``quantile(var, N, Q)`` is a *specialised*
        # form where the second arg is a window and the third is a
        # quantile value (both numerically typed). Pattern 14 below
        # knows how to keep the Q value in the spec dict; if we let
        # 4-PRE grab it first, the Q is lost (collapsed into the
        # ``window`` tuple). Defer to Pattern 14 for ``quantile``.
        if op_name == "quantile":
            pass  # fall through to Pattern 14
        else:
            if op_name not in OP_NAME_TO_IDX:
                return None
            if var_a not in var_names:
                return None
            var_a_idx = var_names.index(var_a)
            try:
                lo = float(lo_s)
                hi = float(hi_s)
            except ValueError:
                return None
            return (
                [var_a_idx, 0, 0, 0],
                [
                    {"op": "identity", "gate": True},
                    {"op": "identity", "gate": True},
                ],
                # Use lo/hi as a 2-element "window" payload — soft_ops.py's
                # _soft_clip(x, lo, hi) reads them via the arity=3 dispatch.
                {"op": op_name, "window": (lo, hi), "gate": False},
            )

    # Pattern 4: op(var, var, N)  e.g. ts_corr(close, open, 20)
    #   node0 gate=ON → leaf0=var_a, node1 gate=ON → leaf2=var_b, root=op(node0, node1, N)
    m = re.match(r'^(\w+)\((\w+),\s*(\w+),\s*(\d+)\)$', f)
    if m:
        op_name, var_a, var_b, win_str = m.groups()
        if op_name not in OP_NAME_TO_IDX:
            return None
        if var_a not in var_names or var_b not in var_names:
            return None
        var_a_idx = var_names.index(var_a)
        var_b_idx = var_names.index(var_b)
        window = int(win_str)
        return (
            [var_a_idx, 0, var_b_idx, 0],
            [
                {"op": "identity", "gate": True},
                {"op": "identity", "gate": True},
            ],
            {"op": op_name, "window": window, "gate": False},
        )

    # Pattern 5b-PRE (P1.8, 2026-06-06): ``op(var, N)`` at top level
    # for operators whose canonical form takes only a column + window.
    # Covers: ts_shift, ts_argmax, ts_argmin, sma, wma, atr,
    # industry_zscore (with no-window). MUST come before Pattern 5b
    # (op(var, var)) because the regex ``\w+`` matches digits too —
    # ``ts_shift(close, 5)`` would match Pattern 5b first and return
    # None (since ``5`` is not a var name).
    # e.g. ``ts_shift(close, 5)``, ``atr(close, 20)``, ``industry_zscore(close)``
    m = re.match(r'^(\w+)\((\w+)(?:,\s*(\d+))?\)$', f)
    if m:
        op_name, var_name, win_str = m.groups()
        if op_name not in OP_NAME_TO_IDX:
            return None
        if var_name not in var_names:
            return None
        var_idx = var_names.index(var_name)
        window = int(win_str) if win_str else None
        needs_win = OP_NEEDS_WINDOW[OP_NAME_TO_IDX[op_name]]
        # If op needs a window but the user didn't pass one (e.g.
        # ``industry_zscore(close)``), default to 20 to keep the tree
        # well-initialised.
        if needs_win and window is None:
            window = 20
        return (
            [var_idx, 0, 0, 0],
            [
                {"op": "identity", "gate": True},
                {"op": "identity", "gate": True},
            ],
            {"op": op_name, "window": window, "gate": False},
        )

    # Pattern 5b: op(var_a, var_b) e.g. power(close, volume)
    m = re.match(r'^(\w+)\((\w+),\s*(\w+)\)$', f)
    if m:
        op_name, var_a, var_b = m.groups()
        if op_name not in OP_NAME_TO_IDX:
            return None
        if var_a not in var_names or var_b not in var_names:
            return None
        var_a_idx = var_names.index(var_a)
        var_b_idx = var_names.index(var_b)
        return (
            [var_a_idx, 0, var_b_idx, 0],
            [
                {"op": "identity", "gate": True},
                {"op": "identity", "gate": True},
            ],
            {"op": op_name, "window": None, "gate": False},
        )

    # Pattern 6: op(expr op expr [op constant]) e.g. rank(close / open) or rank(close / open - 1)
    # For expressions with trailing constants (like "- 1"), we drop the constant and
    # approximate with the preceding binary op.
    m = re.match(
        r'^(\w+)\((\w+)\s*([+\-*/])\s*(\w+)(?:\s*[+\-*/]\s*\d+)?\)$', f
    )
    if m:
        op_name, left, sym, right = m.groups()
        if op_name not in OP_NAME_TO_IDX:
            return None
        binary_map = {'+': 'add', '-': 'sub', '*': 'mul', '/': 'div'}
        inner_op = binary_map.get(sym)
        if inner_op is None or inner_op not in OP_NAME_TO_IDX:
            return None
        if left not in var_names or right not in var_names:
            return None
        return (
            [var_names.index(left), 0, var_names.index(right), 0],
            [
                {"op": inner_op, "window": None, "gate": False},
                {"op": "identity", "gate": True},
            ],
            {"op": op_name, "window": None, "gate": False},
        )

    # Pattern 7: root(op(node0, node1)) = op1(op2(var_a), op3(var_b))
    # e.g. (ts_mean(close, 20) - ts_mean(open, 20))
    m = re.match(
        r'^\((\w+)\((\w+),\s*(\d+)\)\s*([+\-*/])\s*(\w+)\((\w+),\s*(\d+)\)\)$', f
    )
    if m:
        op_a_name, var_a_name, win_a_str, op_sym, op_b_name, var_b_name, win_b_str = m.groups()
        binary_map = {'+': 'add', '-': 'sub', '*': 'mul', '/': 'div'}
        if op_sym not in binary_map:
            return None
        root_name = binary_map[op_sym]
        if op_a_name not in OP_NAME_TO_IDX or op_b_name not in OP_NAME_TO_IDX:
            return None
        if var_a_name not in var_names or var_b_name not in var_names:
            return None
        var_a_idx = var_names.index(var_a_name)
        var_b_idx = var_names.index(var_b_name)
        return (
            [var_a_idx, 0, var_b_idx, 0],
            [
                {"op": op_a_name, "window": int(win_a_str), "gate": False},
                {"op": op_b_name, "window": int(win_b_str), "gate": False},
            ],
            {"op": root_name, "window": None, "gate": False},
        )

    # Pattern 8: 3-layer nested unary chain: op1(op2(op3(var, N1), N2))
    # e.g. rank(ts_mean(ts_delta(close, 5), 20))  -- collapses to root=op1, node0=op2, leaf=op3(var)
    # We approximate by setting root=op1, node0=op2 with window=N2; the inner op3 is dropped
    # (its contribution is lost but the outer structure is preserved). Better than full failure.
    m = re.match(r'^(\w+)\((\w+)\((\w+)\((\w+),\s*(\d+)\),\s*(\d+)\)\)$', f)
    if m:
        root_name, mid_name, inner_name, var_name, win_inner_str, win_mid_str = m.groups()
        if root_name not in OP_NAME_TO_IDX or mid_name not in OP_NAME_TO_IDX:
            return None
        if inner_name not in OP_NAME_TO_IDX:
            return None
        if var_name not in var_names:
            return None
        var_idx = var_names.index(var_name)
        return (
            [var_idx, 0, 0, 0],
            [
                {"op": mid_name, "window": int(win_mid_str), "gate": False},
                {"op": "identity", "gate": True},
            ],
            {"op": root_name, "window": None, "gate": False},
        )

    # Pattern 9: op1(-op2(var, N))  e.g. rank(-ts_delta(close, 5))
    # Treat as: root=op1, node0=op2 with window=N, with a "negate" pseudo-flag we don't model.
    # Approximate by setting root=op1, node0=op2 — the negative sign is lost in soft init but
    # the structural skeleton is preserved.
    m = re.match(r'^(\w+)\(-(\w+)\((\w+),\s*(\d+)\)\)$', f)
    if m:
        root_name, node0_name, var_name, win_str = m.groups()
        if root_name not in OP_NAME_TO_IDX or node0_name not in OP_NAME_TO_IDX:
            return None
        if var_name not in var_names:
            return None
        var_idx = var_names.index(var_name)
        window = int(win_str)
        return (
            [var_idx, 0, 0, 0],
            [
                {"op": node0_name, "window": window, "gate": False},
                {"op": "identity", "gate": True},
            ],
            {"op": root_name, "window": None, "gate": False},
        )

    # Pattern 10: op1(op2(var_a, var_b))  e.g. rank(ts_corr(close, volume, 10))
    # op2 here is binary (2-arg) without a window — treat as unary on left arg.
    m = re.match(r'^(\w+)\((\w+)\((\w+),\s*(\w+)\)\)$', f)
    if m:
        root_name, mid_name, var_a, var_b = m.groups()
        if root_name not in OP_NAME_TO_IDX or mid_name not in OP_NAME_TO_IDX:
            return None
        if var_a not in var_names:
            return None
        var_idx = var_names.index(var_a)
        return (
            [var_idx, 0, 0, 0],
            [
                {"op": mid_name, "window": None, "gate": False},
                {"op": "identity", "gate": True},
            ],
            {"op": root_name, "window": None, "gate": False},
        )


    # Pattern 11: 4-level unary chain: op1(op2(op3(var, N)))
    # e.g. rank(zscore(ts_mean(close, 20)))
    # Captures top-2 operators; inner op3 collapses into a var leaf.
    m = re.match(r'^(\w+)\((\w+)\((\w+)\((\w+),\s*(\d+)\)\)\)$', f)
    if m:
        root_name, mid_name, inner_name, var_name, win_str = m.groups()
        if root_name not in OP_NAME_TO_IDX or mid_name not in OP_NAME_TO_IDX:
            return None
        if inner_name not in OP_NAME_TO_IDX:
            return None
        if var_name not in var_names:
            return None
        var_idx = var_names.index(var_name)
        window = int(win_str)
        return (
            [var_idx, 0, 0, 0],
            [
                {"op": mid_name, "window": window, "gate": False},
                {"op": "identity", "gate": True},
            ],
            {"op": root_name, "window": None, "gate": False},
        )

    # Pattern 12: 5-level binary inner: op1(op2(op3(ts_a(var, N1), ts_b(var, N2))))
    # e.g. rank(zscore(div(ts_mean(returns,250), ts_std(returns,250))))
    m = re.match(r'^(\w+)\((\w+)\((\w+)\((\w+)\((\w+),\s*(\d+)\),\s*(\w+)\((\w+),\s*(\d+)\)\)\)\)$', f)
    if m:
        root_name, node0_name, bin_name, fn_a_name, var_a_name, win_a_str, fn_b_name, var_b_name, win_b_str = m.groups()
        if root_name not in OP_NAME_TO_IDX or node0_name not in OP_NAME_TO_IDX:
            return None
        if bin_name not in OP_NAME_TO_IDX:
            return None
        if var_a_name not in var_names or var_b_name not in var_names:
            return None
        va_idx = var_names.index(var_a_name)
        vb_idx = var_names.index(var_b_name)
        return (
            [va_idx, 0, vb_idx, 0],
            [
                {"op": node0_name, "window": None, "gate": False},
                {"op": "identity", "gate": True},
            ],
            {"op": root_name, "window": None, "gate": False},
        )

    # Pattern 13 (P1.8, 2026-06-06): the canonical ``op(var, N)`` form
    # is now matched as "Pattern 5b-PRE" above (line ~189) to ensure
    # it is tried before the ``op(var, var)`` regex (since ``\w+``
    # matches digits). Patterns 14, 15, 16 below cover the remaining
    # P1.8 new shapes (quantile, where, pool_rank).

    # Pattern 14 (P1.8, 2026-06-06): ``quantile(var, N, Q)`` at top
    # level — 3-arg with a window and a quantile value in [0, 1].
    # The Q value is recorded in the spec but the soft tree cannot
    # actually consume it (the third leaf is fixed to 0 by apply_op's
    # arity=3 dispatch); the quantile is therefore a *soft hint* and
    # defaults to 0.5 (median) at apply time.
    m = re.match(r'^quantile\((\w+),\s*(\d+),\s*([\d.]+)\)$', f)
    if m:
        var_name, win_str, q_str = m.groups()
        if var_name not in var_names:
            return None
        var_idx = var_names.index(var_name)
        window = int(win_str)
        # The Q value is encoded in the second leaf (a float in [0, 1]).
        # The third arg slot in apply_op is a scalar — we embed q as a
        # 0-d leaf via the spec.
        return (
            [var_idx, 0, 0, 0],
            [
                {"op": "identity", "gate": True},
                {"op": "identity", "gate": True},
            ],
            {"op": "quantile", "window": window, "gate": False, "q": float(q_str)},
        )

    # Pattern 15 (P1.8, 2026-06-06): ``where(cond, t, f)`` at top
    # level — 3-arg conditional. The condition may be ``a>b``, ``a<b``,
    # ``a==b``, or just a var name. We capture the three var names; the
    # op arithmetic (>, <) is recorded in the spec for the soft init to
    # approximate by sign(mid_op(left, right)) on the left arg.
    m = re.match(r'^where\(\s*(\w+)\s*([><=!]=?)\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*\)$', f)
    if m:
        cond_a, cond_op, cond_b, t_name, f_name = m.groups()
        if cond_a not in var_names or cond_b not in var_names:
            return None
        if t_name not in var_names or f_name not in var_names:
            return None
        # Embed the condition as a 3-arg node0: sub(cond_a, cond_b)
        # (soft `>` ≈ sign(sub(a, b))). The where arity=3 dispatch
        # will pick up (cond, t, f) at apply time.
        ca_idx = var_names.index(cond_a)
        cb_idx = var_names.index(cond_b)
        t_idx = var_names.index(t_name)
        f_idx = var_names.index(f_name)
        return (
            [ca_idx, cb_idx, t_idx, f_idx],
            [
                {"op": "sub", "window": None, "gate": False},
                {"op": "identity", "gate": True},
            ],
            {"op": "where", "window": None, "gate": False, "cond_op": cond_op},
        )

    # Pattern 16 (P1.8, 2026-06-06): ``op(var, group_col)`` at top
    # level for special cross-sectional ops that take a group column
    # as the second arg. The group column name does NOT need to be
    # in VAR_NAMES (it's a categorical column, not a numeric feature).
    # Currently this only applies to ``pool_rank``; ``group_rank`` and
    # ``indneutralize`` go through Pattern 5b because the hard impl
    # validates the group column separately.
    m = re.match(r'^(\w+)\((\w+),\s*(\w+)\)$', f)
    if m:
        op_name, var_name, group_name = m.groups()
        if op_name not in OP_NAME_TO_IDX:
            return None
        if var_name not in var_names:
            return None
        if op_name != "pool_rank":
            # For other op(var, var) patterns, fall through to Pattern 5b
            # (which is the catch-all above). We re-run Pattern 5b explicitly
            # so the regex above does not match first.
            var_idx = var_names.index(var_name)
            if group_name in var_names:
                group_idx = var_names.index(group_name)
                return (
                    [var_idx, 0, group_idx, 0],
                    [
                        {"op": "identity", "gate": True},
                        {"op": "identity", "gate": True},
                    ],
                    {"op": op_name, "window": None, "gate": False},
                )
            # group_name is a categorical column, not in var_names —
            # for pool_rank we use the cached pool leaf set by
            # set_pool_leaf(...). For other ops, return None and let
            # the higher-level caller fall back.
            if op_name == "pool_rank":
                return (
                    [var_idx, 0, 0, 0],
                    [
                        {"op": "identity", "gate": True},
                        {"op": "identity", "gate": True},
                    ],
                    {"op": "pool_rank", "window": None, "gate": False, "group_col": group_name},
                )
            return None

    # P2.0 (2026-06-06): Pattern 17 — op1(var_a sym op2(var_b, N))
    # e.g. rank(close - ts_mean(volume, 20)), zscore(close / ts_std(close, 5))
    # Approximation: drop the outer unary op1 (rank/zscore/...), set root
    # to the binary sym, node0 = identity (passthrough var_a), node1 = op2
    # with the given window. Same trade-off as Pattern 8 for 3-layer nested
    # unary — the outer wrapper is lost but the skeleton is preserved. This
    # is a high-frequency GA seed shape in money-flow / volatility themes
    # that previously fell through to seed_pytorch_weights and then to
    # random init, wasting the seed signal.
    m = re.match(
        r'^(\w+)\((\w+)\s*([+\-*/])\s*(\w+)\((\w+),\s*(\d+)\)\)$', f
    )
    if m:
        root_name, var_left, sym, mid_name, var_right, win_str = m.groups()
        if root_name not in OP_NAME_TO_IDX or mid_name not in OP_NAME_TO_IDX:
            return None
        if var_left not in var_names or var_right not in var_names:
            return None
        var_left_idx = var_names.index(var_left)
        var_right_idx = var_names.index(var_right)
        window = int(win_str)
        binary_map = {'+': 'add', '-': 'sub', '*': 'mul', '/': 'div'}
        inner_op = binary_map.get(sym)
        if inner_op is None or inner_op not in OP_NAME_TO_IDX:
            return None
        return (
            [var_left_idx, 0, var_right_idx, 0],  # L0=var_left, L2=var_right
            [
                {"op": "identity", "gate": True},   # node0 = passthrough L0
                {"op": mid_name, "window": window, "gate": False},  # node1
            ],
            {"op": inner_op, "window": None, "gate": False},  # root = binary
        )

    # P2.0 (2026-06-06): Pattern 18 — op1(op2(var_a, N) sym var_b)
    # e.g. rank(ts_mean(close, 20) - open), zscore(ts_std(returns, 60) / volume)
    # Mirror of Pattern 17. Outer unary dropped, root = binary sym, node0 =
    # op2 with window, node1 = identity (passthrough var_b).
    m = re.match(
        r'^(\w+)\((\w+)\((\w+),\s*(\d+)\)\s*([+\-*/])\s*(\w+)\)$', f
    )
    if m:
        root_name, mid_name, var_left, win_str, sym, var_right = m.groups()
        if root_name not in OP_NAME_TO_IDX or mid_name not in OP_NAME_TO_IDX:
            return None
        if var_left not in var_names or var_right not in var_names:
            return None
        var_left_idx = var_names.index(var_left)
        var_right_idx = var_names.index(var_right)
        window = int(win_str)
        binary_map = {'+': 'add', '-': 'sub', '*': 'mul', '/': 'div'}
        inner_op = binary_map.get(sym)
        if inner_op is None or inner_op not in OP_NAME_TO_IDX:
            return None
        return (
            [var_left_idx, 0, var_right_idx, 0],  # L0=var_left, L2=var_right
            [
                {"op": mid_name, "window": window, "gate": False},  # node0
                {"op": "identity", "gate": True},   # node1 = passthrough L2
            ],
            {"op": inner_op, "window": None, "gate": False},  # root = binary
        )

    # P2.0 (2026-06-07): Pattern 17b — bare op2(var, N) sym var_b
    # e.g. ts_mean(close, 20) - open, ts_std(returns, 60) / volume
    # Same shape as Pattern 18 but WITHOUT the outer unary wrapper. Common
    # in volatility / mean-reversion GA outputs that don't need a
    # rank/zscore shell. node0 = op2 with window, node1 = identity, root =
    # binary sym.
    m = re.match(
        r'^(\w+)\((\w+),\s*(\d+)\)\s*([+\-*/])\s*(\w+)$', f
    )
    if m:
        mid_name, var_left, win_str, sym, var_right = m.groups()
        if mid_name not in OP_NAME_TO_IDX:
            return None
        if var_left not in var_names or var_right not in var_names:
            return None
        var_left_idx = var_names.index(var_left)
        var_right_idx = var_names.index(var_right)
        window = int(win_str)
        binary_map = {'+': 'add', '-': 'sub', '*': 'mul', '/': 'div'}
        inner_op = binary_map.get(sym)
        if inner_op is None or inner_op not in OP_NAME_TO_IDX:
            return None
        return (
            [var_left_idx, 0, var_right_idx, 0],  # L0=var_left, L2=var_right
            [
                {"op": mid_name, "window": window, "gate": False},  # node0
                {"op": "identity", "gate": True},   # node1 = passthrough L2
            ],
            {"op": inner_op, "window": None, "gate": False},  # root = binary
        )

    # P2.0 (2026-06-07): Pattern 18b — bare var_a sym op2(var_b, N)
    # e.g. close - ts_mean(volume, 20), open / ts_std(returns, 5)
    # Mirror of Pattern 17b. node0 = identity (passthrough var_a),
    # node1 = op2 with window, root = binary sym.
    m = re.match(
        r'^(\w+)\s*([+\-*/])\s*(\w+)\((\w+),\s*(\d+)\)$', f
    )
    if m:
        var_left, sym, mid_name, var_right, win_str = m.groups()
        if mid_name not in OP_NAME_TO_IDX:
            return None
        if var_left not in var_names or var_right not in var_names:
            return None
        var_left_idx = var_names.index(var_left)
        var_right_idx = var_names.index(var_right)
        window = int(win_str)
        binary_map = {'+': 'add', '-': 'sub', '*': 'mul', '/': 'div'}
        inner_op = binary_map.get(sym)
        if inner_op is None or inner_op not in OP_NAME_TO_IDX:
            return None
        return (
            [var_left_idx, 0, var_right_idx, 0],  # L0=var_left, L2=var_right
            [
                {"op": "identity", "gate": True},   # node0 = passthrough L0
                {"op": mid_name, "window": window, "gate": False},  # node1
            ],
            {"op": inner_op, "window": None, "gate": False},  # root = binary
        )

    return None

def _init_node(node: nn.Module, spec: dict):
    """Set a DiffAlphaNode's parameters from a spec dict.

    spec = {"op": str, "window": int|None, "gate": bool, ...}

    Unrecognized keys (e.g. ``q`` for quantile, ``cond_op`` for where)
    are ignored with a one-time warning. The Q value of quantile and
    the comparison operator of where are NOT currently consumed by
    the soft init — see Patterns 14 / 15 for the limitation. A full
    fix would require extending DiffAlphaNode with extra parameter
    tensors (q_logit, cond_op_logit) which is a larger architectural
    change; for now we surface the gap so operators can decide
    whether to fall back to ``seed_pytorch_weights``.
    """
    if spec.get("gate", False) or spec.get("op") == "identity":
        _init_gate(node, gate_on=True)
    else:
        op_name = spec.get("op", "identity")
        op_idx = OP_NAME_TO_IDX.get(op_name, 0)

        with torch.no_grad():
            node.op_logits.data.fill_(-2.0)
            node.op_logits.data[op_idx] = 5.0

            window_val = spec.get("window")
            if window_val is not None and not isinstance(window_val, (tuple, list)):
                t = (window_val - MIN_WINDOW) / (MAX_WINDOW - MIN_WINDOW)
                t = max(0.01, min(0.99, t))
                logit = math.log(t / (1 - t))
                node.window_logit.data.fill_(logit)
            # If window_val is a tuple/list (e.g. ``clip(x, lo, hi)`` which
            # stores ``(lo, hi)`` as its "window" payload), the bounds are
            # consumed by the arity=3 soft impl via the ``third_val``
            # argument — window_logit is not used. We leave it at the
            # default init (which is a random soft window — irrelevant
            # for clip since the soft impl ignores the window).

            node.gate_logit.data.fill_(-5.0)

    # Warn (once per spec-key/process) about unrecognized keys so P5
    # callers can see the init approximation gap. We use a module-level
    # dedupe set to avoid log spam — the limitation is static and well
    # documented in Patterns 14 / 15 below.
    extra_keys = set(spec.keys()) - {"op", "window", "gate"}
    if extra_keys:
        for k in sorted(extra_keys):
            if k in _WARNED_SPEC_KEYS:
                continue
            _WARNED_SPEC_KEYS.add(k)
            import logging
            _log = logging.getLogger(__name__)
            desc_map = {
                "q": "quantile's Q value (defaults to 0.5/median at apply time)",
                "cond_op": "where's comparison operator (defaults to '>' at apply time)",
            }
            _log.warning(
                "[init_from_formula] spec key %r (%s) is not consumed by "
                "_init_node; init will use the documented default. "
                "Pattern source: %r",
                k, desc_map.get(k, "no consumer registered"),
                spec.get("op"),
            )


def _init_gate(node: nn.Module, gate_on: bool = True):
    """Set gate to pass-through or normal."""
    with torch.no_grad():
        node.gate_logit.data.fill_(2.0 if gate_on else -5.0)


def compute_initial_tree_depth(formula: str) -> int:
    """Determine the appropriate tree depth for a given formula (min 2).

    Tree depth should grow with formula nesting so that the soft tree can
    host all sub-expressions. Each layer of operator composition needs at
    least one extra tree depth; cap at 6 to keep the param count bounded.
    """
    nesting = formula.count('(')
    if nesting <= 1:
        return 2
    return min(6, 2 + max(0, (nesting - 1) // 2))