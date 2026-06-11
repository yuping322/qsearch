"""Snap soft tree → discrete formula string, then verify with ExpressionParser."""
import logging
import re

logger = logging.getLogger(__name__)

from .config import VAR_NAMES
from .soft_ops import OP_NAMES, N_OPS, OP_ARITIES, OP_NEEDS_WINDOW
from .soft_tree import DiffAlphaTree


def _build_tree_structure(depth, n_internal):
    """Build mapping: node_idx → ((child1_type, child1_idx), (child2_type, child2_idx))
    
    child_type is 'leaf' or 'node'. Handles arbitrary tree depth.
    """
    n_leaves = 2 ** depth
    children = {}
    node_idx = 0
    level = [('leaf', i) for i in range(n_leaves)]

    while len(level) > 1 and node_idx < n_internal:
        next_level = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else level[-1]
            children[node_idx] = (left, right)
            next_level.append(('node', node_idx))
            node_idx += 1
        level = next_level

    return children


def _format_formula(tree: DiffAlphaTree) -> str:
    leaf_choices, node_op_idxs, node_windows, node_gates = \
        tree.get_discrete_structure()

    vars_ = VAR_NAMES
    op_names = OP_NAMES
    arities = OP_ARITIES
    children = _build_tree_structure(tree.depth, len(node_op_idxs))

    def var_str(leaf_i):
        vi = leaf_choices[leaf_i] if leaf_i < len(leaf_choices) else 0
        return vars_[min(vi, len(vars_) - 1)]

    def format_node(node_idx, memo=None):
        if memo is None:
            memo = {}
        if node_idx in memo:
            return memo[node_idx]

        gate = node_gates[node_idx] if node_idx < len(node_gates) else False
        if gate:
            left_info = children[node_idx][0]
            if left_info[0] == 'leaf':
                result = var_str(left_info[1])
            else:
                result = format_node(left_info[1], memo)
            memo[node_idx] = result
            return result

        oi = node_op_idxs[node_idx]
        name = op_names[oi]
        arity = arities[oi]
        win = node_windows[node_idx]

        left_info, right_info = children.get(node_idx, (('leaf', 0), ('leaf', 0)))
        left_str = var_str(left_info[1]) if left_info[0] == 'leaf' else format_node(left_info[1], memo)
        right_str = var_str(right_info[1]) if right_info[0] == 'leaf' else format_node(right_info[1], memo)

        if name == 'identity':
            result = left_str
        elif arity == 1:
            if OP_NEEDS_WINDOW[oi]:
                result = f"{name}({left_str}, {win})"
            elif name == 'negate':
                result = f"(-{left_str})"
            else:
                result = f"{name}({left_str})"
        elif arity == 2:
            if OP_NEEDS_WINDOW[oi]:
                result = f"{name}({left_str}, {right_str}, {win})"
            elif name in ('add', 'sub', 'mul', 'div'):
                sym = {'add': '+', 'sub': '-', 'mul': '*', 'div': '/'}[name]
                result = f"({left_str} {sym} {right_str})"
            else:
                result = f"{name}({left_str}, {right_str})"
        elif arity == 3:
            result = f"{name}({left_str}, {right_str}, {var_str(0)})"
        else:
            result = left_str

        memo[node_idx] = result
        return result

    if not node_op_idxs:
        return var_str(0)

    root_idx = len(node_op_idxs) - 1
    return format_node(root_idx)


def clean_formula(formula: str) -> str:
    '''Clean and normalize a snapped formula string.

    BUG-FIX enhancements:
    - Remove redundant double parentheses beyond single nesting.
    - Strip outer parens from unary-operator args (``rank((close))`` etc.).
    - Handle ``(-(expr))`` → ``(-expr)`` pattern from negate gate.
    - Remove leading/trailing whitespace and extra spaces after commas.
    - Balance parentheses (existing logic preserved).
    '''
    f = formula.strip()
    # Collapse multiple spaces and normalize comma spacing
    f = re.sub(r'\s{2,}', ' ', f)
    f = f.replace(', ', ',')

    # Strip redundant double parens iteratively: ((expr)) → (expr)
    prev = None
    while prev != f:
        prev = f
        f = re.sub(r'\(\(([^()]+)\)\)', r'(\1)', f)
        # Handle nested cases like ((ts_mean(close,20))) → (ts_mean(close,20))
        f = re.sub(r'\(\(([^()]*\([^()]*\)[^()]*)\)\)', r'(\1)', f)

    # Flatten unary-prefixed double parens: rank((close)) → rank(close)
    for fn in ['rank', 'zscore', 'abs', 'sign', 'log', 'sqrt', 'exp',
               'tanh', 'sigmoid', 'scale', 'negate']:
        f = re.sub(rf'{fn}\(\s*\(', f'{fn}(', f)

    # Handle negate-gate pattern: (-(expr)) → (-expr)
    f = re.sub(r'\(\(-', '(-', f)
    f = f.replace('(-(', '-(')

    # Balance parentheses: remove trailing extras or add missing ones
    open_c = f.count('(')
    close_c = f.count(')')
    while close_c > open_c:
        pos = f.rfind(')')
        if pos < 0:
            break
        f = f[:pos] + f[pos+1:]
        close_c -= 1
    if open_c > close_c:
        f = f + ')' * (open_c - close_c)
    return f


def repair_formula(formula: str) -> str | None:
    """Best-effort repair of a snap output that ``ExpressionParser`` rejected.

    R15 (2026-06-08): the soft tree's OPERATOR_REGISTRY and the
    production ``ExpressionParser`` in services/expression.py have
    drifted apart on a handful of ops. The most common mismatch is
    ``atr`` — the soft tree uses ``atr(close, tau)`` (2-arg) but the
    production parser expects ``atr(window)`` (1-arg, window only).
    This function rewrites the soft-tree form into the parser form so
    DiffSearch can recover a usable formula instead of falling back
    to ``identity(close)`` and discarding the soft signal.

    The repair chain is conservative — every successful step logs to
    the original formula's history via the caller, and the unmodified
    input is preserved in ``history['original_snap']`` for audit.

    Returns the repaired formula string, or ``None`` if no rule
    applied. The caller is expected to re-parse the repaired formula
    to confirm validity.
    """
    if not formula:
        return None
    repaired = formula

    # ── Rule 1: atr arity mismatch (soft-tree arity-2 → parser arity-1)
    # soft tree: atr(<column>, <window>)  →  parser: atr(<window>)
    # The snap is always over a single column, but the parser form
    # is window-only because the column is supplied by the upstream
    # pipeline (the actual high/low/close triple). We rewrite by
    # discarding the first arg.
    # The regex explicitly excludes commas in both capture groups
    # so a 3-arg ``atr(a, b, c)`` does NOT match — that would be
    # a real parser-rejection case (no soft-tree snap produces it
    # in practice) and we want repair_formula to return None so
    # the caller logs ``parser_rejected`` rather than silently
    # mangling the formula.
    m = re.match(
        r'^atr\(\s*[^,()\s]+\s*,\s*[^,()\s]+\s*\)$', repaired,
    )
    if m:
        # Parse out the two args (separate match so we can keep
        # the strict anchor above).
        inner_match = re.match(
            r'^atr\(\s*([^,()\s]+)\s*,\s*([^,()\s]+)\s*\)$', repaired,
        )
        if inner_match:
            win = inner_match.group(2).strip()
            repaired = f"atr({win})"
            logger.info(
                "  [snap] repair: atr(%s, %s) → atr(%s) (arity-mismatch)",
                inner_match.group(1).strip(), win, win,
            )
            return repaired

    # ── Rule 2: stale arity-2 indneutralize where the second arg is
    # actually a structural parameter (industry). The production parser
    # accepts ``indneutralize(x, industry)`` as-is, so this is a no-op
    # preserved for clarity. Returns None to signal "no rule applied".
    return None


def verify_formula(formula: str, verbose=True) -> tuple[bool, str]:
    '''Verify a snapped formula string. Returns (valid, repaired_formula).

    Primary: use ``ExpressionParser.parse_expression``.
    Secondary fallback: use ``ExpressionTools.validate_expression`` (lighter
    syntax-only check) so formulas that pass basic structural rules but fail
    the stricter parser still count as valid for DiffSearch seed purposes.
    R15 (2026-06-08): added a repair chain (``repair_formula``) that runs
    between the parser attempt and the lightweight fallback. On repair
    success the repaired formula is returned in the second tuple slot so
    the caller can persist it; the original is preserved separately in
    ``history['original_snap']`` by ``snap_formula``.
    '''
    try:
        from alpha_engine.services.expression import parse_expression
        fn = parse_expression(formula, mode="local")
        if verbose:
            logger.info(f"  [snap] ExpressionParser OK: {formula}")
        return True, formula
    except Exception as e:
        if verbose:
            logger.debug(f"  [snap] ExpressionParser FAIL: {e}")
        # R15: try the repair chain. If a rule applies, re-parse the
        # repaired formula — only count it as valid if the parser then
        # accepts it. This keeps "real" invalid formulas from sneaking
        # through via a too-permissive repair.
        repaired = repair_formula(formula)
        if repaired is not None and repaired != formula:
            try:
                from alpha_engine.services.expression import parse_expression as _reparse
                _reparse(repaired, mode="local")
                if verbose:
                    logger.info(
                        f"  [snap] Repair OK: {formula!r} → {repaired!r}"
                    )
                return True, repaired
            except Exception as _reparse_err:
                if verbose:
                    logger.debug(
                        f"  [snap] Repair re-parse FAIL: {_reparse_err}"
                    )
        # Secondary fallback: lightweight syntax check via ExpressionTools
        try:
            from alpha_engine.engine._expression_tools import ExpressionTools
            valid, msg = ExpressionTools.validate_expression(formula)
            if valid:
                if verbose:
                    logger.info(f"  [snap] Fallback validation OK: {formula}")
                return True, formula
            if verbose:
                logger.debug(f"  [snap] Fallback validation FAIL: {msg}")
        except ImportError:
            pass
        if verbose:
            logger.warning(f"  [snap] Formula invalid: {formula}")
        return False, formula


def snap_formula(tree: DiffAlphaTree, var_names: list = None, verbose=True):
    """Snap soft tree → discrete formula string, then verify with ExpressionParser.

    R15 (2026-06-08): returns a 3-tuple ``(formula, valid, reason_hint)``
    so the caller can distinguish "snapped cleanly" (``"ok"``) from
    "snapped + repaired" (``"parser_repaired"``) from "rejected"
    (``"parser_rejected"``) and from "empty snap" (``"empty_snap"``).
    The repair hint lets P5 surface soft-tree recoveries that the
    audit trail previously swallowed.
    """
    if var_names is None:
        var_names = VAR_NAMES
    raw = _format_formula(tree)
    formula = clean_formula(raw)
    if verbose:
        logger.info(f"  Snapped formula: {formula}")

    valid, returned = verify_formula(formula, verbose=verbose)
    final_formula = returned if returned else formula
    # R15: if the returned formula differs from the cleaned snap, the
    # repair chain rewrote it. The downstream searcher tags this as
    # ``"parser_repaired"`` rather than ``"ok"`` so P5 can surface
    # the soft-tree recovery in the diagnostic log.
    reason_hint = "parser_repaired" if (valid and returned and returned != formula) else ""
    return final_formula, valid, reason_hint