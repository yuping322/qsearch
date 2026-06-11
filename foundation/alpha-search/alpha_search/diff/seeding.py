"""Seed DiffSearch with top formulas from MCTS/GA."""

import re
import importlib as _il
import logging
from typing import Optional

# BUG-67: defer torch loading so this module is importable on a torch-free
# host. Every other quantgpt/engine/diff/*.py submodule uses the same
# ``importlib.util.find_spec`` pattern; seeding.py was the lone holdout
# with a module-level ``import torch``. That broke the lazy ``__getattr__``
# loader in quantgpt/engine/diff/__init__.py, which routes
# ``quantgpt.engine.diff.seeding`` access through importlib — so a
# torch-free import crashed here even when the user only wanted, e.g.,
# ``formula_to_tree`` (a pure-Python function with no torch dependency).
_torch_spec = _il.util.find_spec("torch")
if _torch_spec is not None:
    torch = _il.import_module("torch")
else:
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


def formula_to_tree(formula: Optional[str]) -> Optional[dict]:
    """Parse formula into a tree structure compatible with DiffSearch initialization.

    Returns dict with:
        - op: operator name
        - args: list of child nodes (each a dict or leaf string)
        - window: int if applicable
    """
    if not formula:
        return None
    formula = formula.strip()

    op_match = re.match(r'^(\w+)\((.*)\)$', formula)
    if not op_match:
        return {"leaf": formula}

    op_name = op_match.group(1)
    inner = op_match.group(2)

    parts = _split_args(inner)

    if len(parts) == 3:
        left = formula_to_tree(parts[0].strip())
        right = formula_to_tree(parts[1].strip())
        window = int(parts[2].strip())
        return {"op": op_name, "args": [left, right], "window": window}

    elif len(parts) == 2:
        child = formula_to_tree(parts[0].strip())
        try:
            window = int(parts[1].strip())
            return {"op": op_name, "args": [child], "window": window}
        except ValueError:
            return {"op": op_name, "args": [child, formula_to_tree(parts[1].strip())]}

    elif len(parts) == 1:
        child = formula_to_tree(parts[0].strip())
        return {"op": op_name, "args": [child]}

    return {"leaf": formula}


def _split_args(s: str) -> list[str]:
    """Split comma-separated args respecting nested parentheses."""
    parts = []
    depth = 0
    current = []
    for ch in s:
        if ch == '(':
            depth += 1
            current.append(ch)
        elif ch == ')':
            depth -= 1
            current.append(ch)
        elif ch == ',' and depth == 0:
            parts.append(''.join(current).strip())
            current = []
        else:
            current.append(ch)
    parts.append(''.join(current).strip())
    return parts


def seed_pytorch_weights(soft_tree, formula: str, op_name_to_idx: dict,
                         var_names: list[str]) -> bool:
    """Set soft_tree op_logits to strongly prefer the given formula's structure.

    For each op appearing in the seed formula, adds +5.0 to that op's
    logit at every internal node of the soft tree. The bias is uniform
    across nodes (vs. init_tree_from_formula which sets per-node target
    ops discretely); together they reinforce a soft warm-start: undiscovered
    nodes prefer seed ops, and structurally-initialized nodes keep their
    discrete target while also accumulating the soft bias.

    R15 (2026-06-08): also biases ``leaf_logits`` toward the columns
    that appear in the seed formula (+1.0 per matching leaf index).
    Without this, when ``init_tree_from_formula``'s regex match fails
    and we fall back to softmax bias, the var softmax stays
    uniform — every leaf picks an arbitrary column and the
    ``empty_snap`` rate (low IC, all gates off) spikes. The leaf bias
    is half the op bias because var softmax saturation is more
    sensitive than op softmax saturation on TREE_DEPTH=3 (8 leaves).

    Returns True if at least one op OR var was biased, False otherwise
    (no recognized op/var in formula, or soft_tree has no internal_nodes).
    """
    tree = formula_to_tree(formula)
    if tree is None or "op" not in tree:
        return False

    seed_op_idxs = [
        op_name_to_idx[node["op"]]
        for node in _walk(tree)
        if node.get("op") is not None and node["op"] in op_name_to_idx
    ]
    # R15: collect seed vars (leaf strings from formula_to_tree).
    seed_vars = {
        node["leaf"].strip()
        for node in _walk(tree)
        if node.get("leaf") is not None
    }
    seed_var_idxs = [
        var_names.index(v) for v in seed_vars if v in var_names
    ]
    if not seed_op_idxs and not seed_var_idxs:
        return False

    # BUG-67: seed_pytorch_weights needs torch at call time. If torch
    # is missing (e.g. test host without torch) return False silently
    # rather than crashing — the soft-bias is an additive warm-start
    # and is allowed to be a no-op.
    if torch is None:
        logger.warning("seed_pytorch_weights: torch not installed, skipping")
        return False

    internal_nodes = getattr(soft_tree, "internal_nodes", None)
    if not internal_nodes:
        logger.warning("seed_pytorch_weights: soft_tree has no internal_nodes")
        return False

    try:
        with torch.no_grad():
            # Op bias: +5.0 (legacy behaviour, preserved verbatim).
            if seed_op_idxs:
                for node in internal_nodes:
                    for idx in seed_op_idxs:
                        node.op_logits[idx] = node.op_logits[idx] + 5.0
            # R15 var bias: +1.0 per matching leaf column. The bias
            # is half the op bias because var softmax saturation is
            # more sensitive on TREE_DEPTH=3 (8 leaves). Applied to
            # every leaf row uniformly — we have no per-leaf structural
            # information at this point (the structural pass is
            # init_tree_from_formula's job).
            if seed_var_idxs and hasattr(soft_tree, "leaf_logits"):
                for vi in seed_var_idxs:
                    soft_tree.leaf_logits[:, vi] = (
                        soft_tree.leaf_logits[:, vi] + 1.0
                    )
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("seed_pytorch_weights failed: %s", e)
        return False


def _walk(node):
    """Yield each tree node (BFS)."""
    if not isinstance(node, dict):
        return
    yield node
    for child in node.get("args", []) or []:
        yield from _walk(child)
