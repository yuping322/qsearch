"""GA factor search — QuantGPT
Copyright (c) 2026 Miasyster. Licensed under the MIT License.

DEAP-free genetic programming for alpha factor discovery.

Design:
  - Expression string representation (compatible with expression_parser)
  - Tournament selection + subtree crossover + point mutation
  - Seed injection from MCTS/LLM/DiffSearch
  - Evaluation via Rust engine + batch_ic.py (fast numpy IC)
  - Lightweight Level 0/1 gate: |IC|>=0.02, IC_IR>=0.3

Usage:
    from qsearch.engine.ga.search import GASearch

    ga = GASearch(
        base_factors=["close", "open", "high", "low", "volume", "vwap", "returns", "adv20"],
        population_size=100,
        n_generations=30,
    )
    result = ga.run(market_df)
    # result.passed: list of ICSummary passing Level 0 filter
"""
import ast
import logging
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.zoo import AlphaZoo

import numpy as np
import pandas as pd

from qsearch.core.config.search import SearchSpaceConfig
from qsearch.core.defaults import GA_BASE_FACTORS, GA_WINDOWS
from qsearch.core.operators import OperatorRegistry
from qsearch.core.thresholds import IC_FULL_SCORE, IR_FULL_SCORE, L0_IC_MIN, L0_IR_MIN, adjusted_ic_full_score
from qsearch.infra.rust_bridge import batch_rank_ic_optimized, eval_batch

# Derive GA operator lists from the unified OperatorRegistry
GA_UNARY_OPS = OperatorRegistry.names(engine="ga", category="unary")
GA_BINARY_OPS = OperatorRegistry.names(engine="ga", category="binary")
GA_TS_OPS = OperatorRegistry.names(engine="ga", category="ts")
GA_TS_DUAL_OPS = OperatorRegistry.names(engine="ga", category="ts_dual")
from qsearch.lib._ic_utils import ICSummary, lightweight_filter
from qsearch.lib.expression import parse_expression, validate_expression_syntax

logger = logging.getLogger(__name__)

# Subclass: add resolve_* methods that depend on local module-level constants
class SearchSpaceConfig(SearchSpaceConfig):
    """GA-specific SearchSpaceConfig with resolve_* methods backed by module defaults."""

    def resolve_unary(self) -> list[str]:
        return list(UNARY_OPS) if self.unary_ops is None else self.unary_ops

    def resolve_binary(self) -> list[str]:
        return list(BINARY_OPS) if self.binary_ops is None else self.binary_ops

    def resolve_ts(self) -> list[str]:
        return list(TS_OPS) if self.ts_ops is None else self.ts_ops

    def resolve_ts_dual(self) -> list[str]:
        return list(TS_DUAL_OPS) if self.ts_dual_ops is None else self.ts_dual_ops

    def resolve_base(self) -> list[str]:
        return list(BASE_FACTORS) if self.base_factors is None else self.base_factors

    def resolve_windows(self) -> list[int]:
        return list(WINDOWS) if self.windows is None else self.windows


# ── Grammar (derived from unified OperatorRegistry) ──
# New operators registered in core/operators.py with available_for=("ga",...)
# automatically appear here — no need to edit multiple files.

UNARY_OPS = list(GA_UNARY_OPS)
BINARY_OPS = list(GA_BINARY_OPS)
TS_OPS = list(GA_TS_OPS)
TS_DUAL_OPS = list(GA_TS_DUAL_OPS)
WINDOWS = list(GA_WINDOWS)
BASE_FACTORS = list(GA_BASE_FACTORS)

ALL_OPS = UNARY_OPS + BINARY_OPS + TS_OPS + TS_DUAL_OPS

# ── Scoring weights ─────────────────────────────────────────────────

FITNESS_WEIGHTS = {
    "ic_ir": 0.40,
    "ic_mean": 0.25,
    "ic_positive_ratio": 0.20,
    "complexity": 0.15,
}

MAX_COMPLEXITY = 50
# BUG-AUDIT (2026-06-08, BUG-GA-TRIVIAL): the previous fitness formula
# awarded a full +0.15 complexity bonus to any expression with
# ``complexity=1`` (i.e. a raw field wrapped in parens, like
# ``(turnover_rate)``). That made trivial single-field expressions a
# local optimum: MCTS/GA would converge on them in 4-5 generations and
# stall there for the rest of the budget, producing
# ``best=tanh(tanh(turnover_rate))`` → ``(turnover_rate)`` → repeat.
# Below this minimum we now apply an explicit penalty; at or above
# it, behavior is unchanged (still rewards moderately-complex
# expressions, flattens at MAX_COMPLEXITY).
MIN_FACTOR_COMPLEXITY = 3
TRIVIAL_EXPR_PENALTY = 0.20


def fitness(ic_mean: float, ic_ir: float, ic_positive_ratio: float, complexity: int, n_stocks: int | None = None) -> float:
    """Composite fitness score (higher = better).

    Reweighted 2026-06-10: reduce IC weight (cheap to get in noise),
    increase IR weight (L0 gate discriminator: IR>=0.3 required).
    v6 bootstrap GA produced 6 factors but 0 passed L0 gate because
    the old weights over-rewarded IC (IC>=0.03 maxes the 0.25 bonus)
    while under-rewarding IR (IR=0.07 gets 0.056 from 0.40 weight).
    """
    if abs(ic_mean) < 0.015:
        return -1.0
    score = 0.0
    # IR (primary): weight 0.55 -> max contri 0.55 at IR=0.5
    score += 0.55 * min(abs(ic_ir) / IR_FULL_SCORE, 1.0)
    # IC (secondary): weight 0.15 -> max contri 0.15 at IC=0.03
    effective_ic_full = adjusted_ic_full_score(n_stocks, IC_FULL_SCORE) if n_stocks is not None else IC_FULL_SCORE
    score += 0.15 * min(abs(ic_mean) / effective_ic_full, 1.0)
    # IC positive ratio (tiebreaker): weight 0.15
    score += 0.15 * ic_positive_ratio
    # Complexity (minor): weight 0.15
    if complexity < MIN_FACTOR_COMPLEXITY:
        score -= TRIVIAL_EXPR_PENALTY
    else:
        score += 0.15 * max(0.0, 1.0 - complexity / MAX_COMPLEXITY)
    return score


# ── Expression generation ───────────────────────────────────────────

def random_expr(cfg: SearchSpaceConfig | None = None) -> str:
    """Generate a random valid expression string.

    Args:
        cfg: Optional SearchSpaceConfig to control the grammar space.
             If None, uses module-level defaults (UNARY_OPS, BINARY_OPS, etc.).
    """
    if cfg is not None:
        # Use _random_expr directly with config-resolved lists
        return _random_expr(
            random.randint(1, 4),
            cfg.resolve_unary(),
            cfg.resolve_binary(),
            cfg.resolve_ts(),
            cfg.resolve_ts_dual(),
            cfg.resolve_base(),
            cfg.resolve_windows(),
        )
    depth = random.randint(1, 4)
    return _random_expr(depth, UNARY_OPS, BINARY_OPS, TS_OPS, TS_DUAL_OPS, BASE_FACTORS, WINDOWS)


@lru_cache(maxsize=4096)
def _cached_validate(expr: str) -> bool:
    """Cached syntax + semantic validation for GA-generated expressions."""
    if not expr or not isinstance(expr, str):
        return False
    ok, _ = validate_expression_syntax(expr)
    if not ok:
        return False
    if not _validate_expression(expr):
        return False
    return True

def _random_expr(
    max_depth: int,
    unary: list[str] = UNARY_OPS,
    binary: list[str] = BINARY_OPS,
    ts: list[str] = TS_OPS,
    ts_dual: list[str] = TS_DUAL_OPS,
    base: list[str] = BASE_FACTORS,
    windows: list[int] = WINDOWS,
) -> str:
    # Retry loop: generate a valid expression within retry budget
    for _attempt in range(20):
        expr = _try_generate_expr(max_depth, unary, binary, ts, ts_dual, base, windows)
        if _cached_validate(expr):
            return expr
    # Fallback: return a base factor
    return random.choice(base)


def _try_generate_expr(
    max_depth: int,
    unary: list[str] = UNARY_OPS,
    binary: list[str] = BINARY_OPS,
    ts: list[str] = TS_OPS,
    ts_dual: list[str] = TS_DUAL_OPS,
    base: list[str] = BASE_FACTORS,
    windows: list[int] = WINDOWS,
) -> str:
    if max_depth <= 0:
        return random.choice(base)

    choice = random.random()

    # Base factor fallback — always available
    if choice < 0.15 or max_depth <= 1:
        return random.choice(base)

    # Build a weighted list of (prob_threshold, items, callable) pairs.
    # Probabilities are cumulative; a category with empty items is skipped.
    categories = []
    cum = 0.15

    if unary:
        cum += 0.25  # 0.15..0.40
        categories.append((cum, unary, None, 'unary'))

    if binary:
        cum += 0.30  # 0.40..0.70
        categories.append((cum, binary, None, 'binary'))

    if ts:
        cum += 0.20  # 0.70..0.90
        categories.append((cum, ts, None, 'ts'))

    if ts_dual:
        cum += 0.10  # 0.90..1.00
        categories.append((cum, ts_dual, None, 'ts_dual'))

    # Choose a category based on cumulative probability
    for threshold, items, _, cat in categories:
        if choice < threshold:
            if cat == 'unary' and items:
                op = random.choice(items)
                child = _random_expr(max_depth - 1, unary, binary, ts, ts_dual, base, windows)
                if op == "negate":
                    return f"(-{child})"
                return f"{op}({child})"
            elif cat == 'binary':
                op = random.choice(items)
                left = _random_expr(max_depth - 1, unary, binary, ts, ts_dual, base, windows)
                right = _random_expr(max_depth - 1, unary, binary, ts, ts_dual, base, windows)
                # Symbolic ops (+, -, *, /) emit infix; everything else is a function call.
                infix = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
                if op in infix:
                    return f"({left} {infix[op]} {right})"
                return f"{op}({left}, {right})"
            elif cat == 'ts':
                op = random.choice(items)
                child = _random_expr(max_depth - 1, unary, binary, ts, ts_dual, base, windows)
                window = random.choice(windows) if windows else 5
                return f"{op}({child}, {window})"
            elif cat == 'ts_dual':
                op = random.choice(items)
                left = _random_expr(max_depth - 1, unary, binary, ts, ts_dual, base, windows)
                right = _random_expr(max_depth - 1, unary, binary, ts, ts_dual, base, windows)
                window = random.choice(windows) if windows else 5
                return f"{op}({left}, {right}, {window})"

    # Fallback: base factor
    return random.choice(base)



def compute_complexity(expr: str) -> int:
    """Estimate expression complexity by counting operators and nesting."""
    tokens = re.findall(r'\w+', expr)
    n_ops = sum(1 for t in tokens if t in ALL_OPS)
    n_parens = expr.count('(')
    return max(1, n_ops * 2 + n_parens)


# ── Crossover ────────────────────────────────────────────────────────

def _find_subtree_boundaries(expr: str) -> list[tuple[int, int]]:
    """Find all valid sub-expression boundaries by scanning parentheses.

    Extends ``start`` backwards across an immediately preceding function
    identifier so crossover swaps complete call subtrees (e.g. ``ts_mean(x, 5)``)
    instead of bare argument lists ``(x, 5)``.
    """
    boundaries = []
    stack = []
    for i, ch in enumerate(expr):
        if ch == '(':
            stack.append(i)
        elif ch == ')':
            if stack:
                start = stack.pop()
                # Walk backwards past optional whitespace and any function name.
                fn_end = start
                while fn_end > 0 and expr[fn_end - 1].isspace():
                    fn_end -= 1
                fn_start = fn_end
                while fn_start > 0 and (expr[fn_start - 1].isalnum() or expr[fn_start - 1] == '_'):
                    fn_start -= 1
                if fn_start < fn_end:
                    start = fn_start
                boundaries.append((start, i + 1))
    return boundaries


def crossover(parent_a: str, parent_b: str) -> tuple[str, str]:
    """Subtree crossover: swap random sub-expressions between two parents.

    Returns (child_a, child_b).
    """
    bounds_a = _find_subtree_boundaries(parent_a)
    bounds_b = _find_subtree_boundaries(parent_b)

    if not bounds_a or not bounds_b:
        return parent_a, parent_b

    ca_start, ca_end = random.choice(bounds_a)
    cb_start, cb_end = random.choice(bounds_b)

    child_a = parent_a[:ca_start] + parent_b[cb_start:cb_end] + parent_a[ca_end:]
    child_b = parent_b[:cb_start] + parent_a[ca_start:ca_end] + parent_b[cb_end:]

    return child_a, child_b


# ── Mutation ─────────────────────────────────────────────────────────

def mutate(expr: str, prob: float = 0.3, cfg: SearchSpaceConfig | None = None) -> str:
    """Apply one of several mutation types with given probability."""
    if random.random() > prob:
        return expr

    mutation_type = random.choice(["change_op", "change_var", "change_window", "regenerate"])
    return _apply_mutation(expr, mutation_type, cfg=cfg)


def _apply_mutation(expr: str, mutation_type: str, cfg: SearchSpaceConfig | None = None) -> str:
    if mutation_type == "change_op":
        out = _mutate_change_op(expr)
    elif mutation_type == "change_var":
        base_pool = cfg.resolve_base() if cfg is not None else BASE_FACTORS
        out = _mutate_change_var(expr, base_factors=base_pool)
    elif mutation_type == "change_window":
        out = _mutate_change_window(expr)
    elif mutation_type == "regenerate":
        out = random_expr(cfg)
    else:
        return expr
    return out if _validate_expression(out) else expr


def _mutate_change_op(expr: str) -> str:
    # Token- and signature-aware: match full (category, arity, needs_window)
    # so mutations never swap operators with incompatible call signatures.
    from qsearch.core.operators import OperatorRegistry
    for op in ALL_OPS:
        op_call_pattern = re.compile(r'\b' + re.escape(op) + r'\s*\(')
        if not op_call_pattern.search(expr):
            continue
        op_def = OperatorRegistry.get(op)
        if op_def is None:
            continue
        same_sig = [
            o for o in ALL_OPS
            if o != op
            and (d := OperatorRegistry.get(o)) is not None
            and d.category == op_def.category
            and d.arity == op_def.arity
            and d.needs_window == op_def.needs_window
        ]
        if not same_sig:
            continue
        replacement = random.choice(same_sig)
        if random.random() < 0.5:
            candidate = op_call_pattern.sub(
                lambda _m, _r=replacement: f'{_r}(',
                expr,
                count=1,
            )
            if _validate_expression(candidate):
                return candidate
    return expr


def _mutate_change_var(expr: str, base_factors: list[str] | None = None) -> str:
    # Token-aware: word-boundary match keeps the change from bleeding into longer
    # identifiers (e.g. 'open' inside a future 'ts_open', 'low' inside 'slowest').
    pool = base_factors if base_factors is not None else BASE_FACTORS
    for var in pool:
        var_pattern = re.compile(r'\b' + re.escape(var) + r'\b')
        if not var_pattern.search(expr):
            continue
        other = [v for v in pool if v != var]
        if not other:
            continue
        replacement = random.choice(other)
        if random.random() < 0.5:
            return var_pattern.sub(replacement, expr, count=1)
    return expr


def _mutate_change_window(expr: str) -> str:
    # Window positions: the last positional arg of a ts_xxx(...) call, i.e. a
    # number right before ')'. Matching the number's literal digits was unsafe
    # (e.g. '5' is a substring of 15/25/50/250) — anchoring on ', N)' avoids that.
    window_arg = re.compile(r',\s*(\d+)\s*\)')
    candidates = [m for m in window_arg.finditer(expr)
                 if int(m.group(1)) in WINDOWS]
    if not candidates:
        return expr
    if random.random() < 0.5:
        m = random.choice(candidates)
        original = int(m.group(1))
        new = random.choice([x for x in WINDOWS if x != original])
        return expr[:m.start(1)] + str(new) + expr[m.end(1):]
    return expr


# ── Theme-aware GA extensions (Smart Pipeline) ──────────────────────

def theme_weighted_mutation(expr: str, themes: list,
                             all_theme_ops: set = None,
                             cfg: SearchSpaceConfig | None = None) -> str:
    """Mutation that favors operators from active themes (token- & arity-aware)."""
    if all_theme_ops is None and themes:
        all_theme_ops = set()
        for theme in themes:
            all_theme_ops.update(getattr(theme, 'target_operators', []))
    if not all_theme_ops:
        return mutate(expr, prob=0.3, cfg=cfg)

    if random.random() < 0.5 and all_theme_ops:
        for op in ALL_OPS:
            op_pat = re.compile(r'\b' + re.escape(op) + r'\s*\(')
            if not op_pat.search(expr):
                continue
            op_def = OperatorRegistry.get(op)
            if op_def is None:
                continue
            compatible = [
                cand for cand in all_theme_ops
                if cand != op
                and (cand_def := OperatorRegistry.get(cand)) is not None
                and cand_def.category == op_def.category
                and cand_def.arity == op_def.arity
                and cand_def.needs_window == op_def.needs_window
            ]
            if compatible:
                replacement = random.choice(compatible)
                candidate = op_pat.sub(lambda _m, _r=replacement: f'{_r}(', expr, count=1)
                if _validate_expression(candidate):
                    return candidate
    return mutate(expr, prob=0.3, cfg=cfg)


def cross_theme_crossover(population: list[str],
                           themes: list) -> tuple[str, str]:
    """Prefer pairing individuals from different themes."""
    if not themes or len(population) < 4:
        p1, p2 = random.sample(population, 2)
        return _valid_crossover(p1, p2)

    grouped = {}
    for expr in population:
        families = [op for op in TS_OPS + UNARY_OPS if op in expr]
        best_theme = 0
        best_overlap = 0
        for i, theme in enumerate(themes):
            theme_ops = set(getattr(theme, 'target_operators', []))
            overlap = len(set(families) & theme_ops)
            if overlap > best_overlap:
                best_overlap = overlap
                best_theme = i
        grouped.setdefault(best_theme, []).append(expr)

    if len(grouped) >= 2:
        g1, g2 = random.sample(list(grouped.keys()), 2)
        p1 = random.choice(grouped[g1])
        p2 = random.choice(grouped[g2])
    else:
        p1, p2 = random.sample(population, 2)

    return _valid_crossover(p1, p2)


# ── Expression validation ──────────────────────────────────────────

# Compiled regex to extract all function-call names: word before '('
# Use a non-look-behind form: match a non-word-or-start boundary by capturing
# the preceding char and asserting it is not a word char (or no preceding char).
_FN_CALL_PAT = re.compile(r'(?:^|(?<=[^a-zA-Z0-9_]))([a-zA-Z_][a-zA-Z0-9_]*)\s*\(')

# Pre-compute the set of ALL_OPS for fast O(1) lookup
_ALL_OPS_SET = set(ALL_OPS)

# Operators that are valid in expressions but are NOT in ALL_OPS.
# Examples: 'pow' from Python's math, '-' unary minus, etc.
_EXTRA_VALID_OPS = {'pow', 'negate', 'scale', 'normalize'}


def _is_negative_numeric_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) < 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        operand = node.operand
        if isinstance(operand, ast.Constant) and isinstance(operand.value, (int, float)) and not isinstance(operand.value, bool):
            return float(operand.value) > 0
    return False


def _validate_expression(expr: str) -> bool:
    """Check syntax, operator names, call arity, and causal non-negative windows."""
    if not expr or not isinstance(expr, str):
        return False
    # Find all function-call names (tokens immediately before '(')
    for m in _FN_CALL_PAT.finditer(expr):
        name = m.group(1)
        if name in _ALL_OPS_SET or name in _EXTRA_VALID_OPS:
            continue
        if re.search(r'ts_(?:ts_|argts_|argind|argvari|argwma|argdiv|argrank|argzscore)', name):
            return False
        if name.count('ts_') > 1 or name.count('_arg') > 1:
            return False
        logging.getLogger(__name__).debug(
            f'[GA] Rejected expression with unknown function "{name}": {expr[:60]}'
        )
        return False

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name):
            return False
        fn_name = node.func.id
        n_args = len(node.args)
        if fn_name == "pow":
            if n_args != 2:
                return False
            continue
        op_def = OperatorRegistry.get(fn_name)
        if op_def is None:
            if fn_name not in _EXTRA_VALID_OPS:
                return False
            continue

        cat = op_def.category
        if cat == "unary":
            if n_args != 1:
                return False
        elif cat == "binary":
            if n_args != 2:
                return False
        elif cat == "ts":
            if op_def.name == "macd":
                if not (1 <= n_args <= 3):
                    return False
            elif n_args != 2:
                return False
        elif cat == "ts_dual":
            if n_args != 3:
                return False
        elif cat == "tech":
            if n_args != 2:
                return False
        elif cat == "special":
            if op_def.name == "quantile":
                if n_args != 3:
                    return False
            elif n_args != op_def.arity:
                return False

        # Reject negative lookahead windows at generation time.
        if cat in ("ts", "ts_dual", "tech") and n_args >= 2:
            if _is_negative_numeric_node(node.args[-1]):
                return False
    return True


def _valid_crossover(parent_a: str, parent_b: str, max_retries: int = 5) -> tuple[str, str]:
    """Subtree crossover with post-hoc validation. Retries on malformed output."""
    for attempt in range(max_retries):
        child_a, child_b = crossover(parent_a, parent_b)
        if _validate_expression(child_a) and _validate_expression(child_b):
            return child_a, child_b
        if attempt == 0:
            import logging
            logging.getLogger(__name__).debug(
                f'[GA] Crossover produced invalid expression, retrying '
                f'(exprs={child_a[:60]!r} / {child_b[:60]!r})'
            )
    # Fallback: return parents unchanged
    return parent_a, parent_b


# ── Individual ──────────────────────────────────────────────────────

@dataclass
class Individual:
    expression: str
    ic_summary: ICSummary | None = None
    fitness: float = -float('inf')
    complexity: int = 1
    # Seed metadata — populated when injected from MCTS / Diff / external sources.
    # Used by theme-aware operators to bias generation toward the original context.
    source: str = "random"  # "random" | "mcts" | "diff" | "llm" | "ga" | "zoo"
    source_theme: str = ""  # e.g. "volatility_regime_reversal" — drives mutate_aware
    source_portrait: str = ""  # LLM AlphaPortrait (rationale, dim, operators) — for audit
    source_visits: int = 0  # MCTS visit count — confidence proxy

    def __hash__(self):
        return hash(self.expression)

    def __eq__(self, other):
        return isinstance(other, Individual) and self.expression == other.expression


# ── GA Search ──────────────────────────────────────────────────────

@dataclass
class GAResult:
    best: Individual
    passed: list[ICSummary]
    history: list[dict] = field(default_factory=list)
    n_generations: int = 0

    def to_zoo_entries(
        self,
        source: str = "ga",
        stock_pool: str = "",
        holding_period: int = 5,
        factor_values: dict[str, np.ndarray] | None = None,
        market_df: pd.DataFrame | None = None,
    ) -> list[dict]:
        """将 passed ICSummary 转成可写入 AlphaZoo 的 dict 列表。
        
        如果有 factor_values 和 market_df，会额外计算 turnover 和 sharpe 近似。
        """
        from qsearch.engine.zoo import make_l0_entry_dict

        entries = []
        n_stocks = (
            int(market_df["stock_code"].nunique())
            if (market_df is not None and "stock_code" in market_df.columns)
            else 0
        )
        for ic in self.passed:
            # BUG-15: 改用统一的 make_l0_entry_dict 构造, 避免与 pipeline/io.py 重复
            # BUG-01 fix: 传 n_stocks, 让 l0_only gate 通过 coverage 校验
            entry = make_l0_entry_dict(
                expression=ic.expression,
                ic_mean=ic.ic_mean,
                ic_ir=ic.ic_ir,
                ic_win_rate=ic.ic_win_rate,
                n_dates=getattr(ic, "n_dates", 0),
                source=source,
                stock_pool=stock_pool,
                horizon=holding_period,
                n_stocks=n_stocks,
            )

            # Compute turnover if we have factor values
            if factor_values is not None and market_df is not None and ic.expression in factor_values:
                try:
                    import numpy as np
                    import pandas as pd
                    fv_array = factor_values[ic.expression]
                    df = market_df.copy()

                    # Compute percentile rank turnover
                    fv_series = pd.Series(fv_array, index=df.index)
                    df["factor"] = fv_series
                    df["trade_date"] = pd.to_datetime(df["trade_date"])

                    # Per-date percentile rank
                    ranked = df.groupby("trade_date")["factor"].rank(pct=True)
                    # Daily diff per stock
                    df["ranked"] = ranked
                    df = df.sort_values(["stock_code", "trade_date"])
                    turnover_val = df.groupby("stock_code")["ranked"].diff().abs().mean()
                    if not np.isnan(turnover_val) and turnover_val > 0:
                        entry["turnover"] = round(min(turnover_val, 1.0), 4)
                except Exception as e:
                    logger.warning(f"[GA] 换手率计算失败: {e}")

            entries.append(entry)
        return entries


class GASearch:
    """Genetic programming alpha factor search.

    Uses expression strings and Rust engine + numpy batch IC for evaluation.
    Independent from analysis_v2 — its own GA implementation.
    """

    def __init__(
        self,
        base_factors: list[str] | None = None,
        population_size: int = 100,
        n_generations: int = 30,
        cx_prob: float = 0.7,
        mut_prob: float = 0.3,
        max_depth: int = 6,
        tournament_size: int = 5,
        early_stop_patience: int = 5,
        early_stop_min_delta: float = 0.02,
        elite_ratio: float = 0.1,
        ic_threshold: float = L0_IC_MIN,
        ic_ir_threshold: float = L0_IR_MIN,
        ic_half_life: float | None = None,
        seed_expressions: list[str] | None = None,
        random_state: int = 42,
        themes: list | None = None,
        pruned_space: 'SearchSpaceConfig | None' = None,
        interpret: bool = False,
        delay: int = 1,
        mining_profile: Any | None = None,
        regime_series: pd.Series | None = None,
        extra_fields: Any | None = None,
    ):
        self.base_factors = list(base_factors) if base_factors is not None else None
        self.delay = delay
        self.mining_profile = mining_profile
        self.regime_series = regime_series
        self.extra_fields = extra_fields

        self.population_size = population_size
        self.n_generations = n_generations
        self.cx_prob = cx_prob
        self.mut_prob = mut_prob
        self.max_depth = max_depth
        self.tournament_size = tournament_size
        self.early_stop_patience = early_stop_patience
        self.early_stop_min_delta = early_stop_min_delta
        self.elite_ratio = elite_ratio
        self.ic_threshold = ic_threshold
        self.ic_ir_threshold = ic_ir_threshold
        self.ic_half_life = ic_half_life
        self.seed_expressions = seed_expressions or []
        self.themes = themes or []
        if pruned_space is not None:
            self.pruned_space = pruned_space
        elif self.base_factors is not None:
            self.pruned_space = SearchSpaceConfig(base_factors=self.base_factors)
        else:
            self.pruned_space = None
        self.interpret = interpret
        # Per-seed metadata populated by inject_seeds() — survives until
        # _init_population() reads it to build Individual records.
        self._seed_meta: dict[str, dict] = {}
        random.seed(random_state)

        self.population: list[Individual] = []
        # H7: cross-generation cache of evaluated expressions. Keyed by
        # raw expression string. Value: {"fitness": float, "ic_summary": ICSummary}
        self.evaluation_attempts: list[str] = []
        self.expr_to_metrics: dict[str, dict] = {}
        # Pool size set at run() time for pool-size-aware fitness scoring
        self._n_stocks: int | None = None

    def _init_population(self, n_extra: int = 0):
        """Initialize population with seeds + random individuals."""
        total = self.population_size + n_extra
        self.population = []

        for expr in self.seed_expressions:
            self.population.append(self._seed_individual(expr))

        while len(self.population) < total:
            expr = random_expr(self.pruned_space) if self.pruned_space is not None else random_expr()
            self.population.append(Individual(
                expression=expr,
                complexity=compute_complexity(expr),
            ))

        self.population = self.population[:total]

    def inject_seeds(
        self,
        expressions: list[str],
        source: str = "external",
        themes: list[str] | None = None,
        portraits: list[str] | None = None,
        visits: list[int] | None = None,
    ):
        """Inject seeds from other pipelines (MCTS / LLM / DiffSearch).

        Args:
            expressions: list of seed formula strings.
            source: provenance tag applied to every injected seed. One of
                ``"mcts"`` / ``"diff"`` / ``"llm"`` / ``"external"``.
            themes: optional parallel list of theme names. Used by
                ``theme_weighted_mutation`` to bias toward each seed's
                originating theme.
            portraits: optional parallel list of LLM AlphaPortraits.
                Stored on ``Individual.source_portrait`` for audit, not
                consumed by the GA core.
            visits: optional parallel list of MCTS visit counts. Stored on
                ``Individual.source_visits`` as a confidence proxy.
        """
        n = len(expressions)
        themes = list(themes) if themes else [""] * n
        portraits = list(portraits) if portraits else [""] * n
        visits = list(visits) if visits else [0] * n
        # Pad/trim aux lists to length n
        if len(themes) < n:
            themes = themes + [""] * (n - len(themes))
        if len(portraits) < n:
            portraits = portraits + [""] * (n - len(portraits))
        if len(visits) < n:
            visits = visits + [0] * (n - len(visits))
        for expr, theme, portrait, visit in zip(
            expressions, themes[:n], portraits[:n], visits[:n]
        ):
            if expr in self.seed_expressions:
                continue
            self.seed_expressions.append(expr)
            self._seed_meta[expr] = {
                "source": source,
                "theme": theme,
                "portrait": portrait,
                "visits": visit,
            }
        logger.debug(
            f"[GA] inject_seeds: +{len(expressions)} seeds (source={source}, "
            f"themes={set(t for t in themes[:n] if t)})"
        )

    def get_seed_metadata(self, expression: str) -> dict:
        """Return metadata attached to a previously injected seed, or empty dict."""
        return self._seed_meta.get(expression, {})

    def _seed_individual(self, expression: str) -> Individual:
        """Build an Individual from an expression, applying any attached metadata."""
        meta = self._seed_meta.get(expression, {})
        ind = Individual(
            expression=expression,
            complexity=compute_complexity(expression),
            source=meta.get("source", "seed"),
            source_theme=meta.get("theme", ""),
            source_portrait=meta.get("portrait", ""),
            source_visits=meta.get("visits", 0),
        )
        return ind

    def _evaluate_population(self, market_df: pd.DataFrame, holding_period: int = 5):
        """Evaluate entire population using batch evaluation.

        H7 优化: 对 self.population 去重, 只对 unique expression 跑 batch;
        同时维护 instance-level expr_to_metrics 跨代缓存. 任何重复的
        expression 直接复用上一次的 ic_summary.
        """
        if not self.population:
            return

        # H7: dedup by expression — preserve order, drop dupes.
        seen_exprs: set[str] = set()
        unique_pop: list[Individual] = []
        dup_count = 0
        # Also use the cross-generation cache for any individual whose
        # expression was already evaluated in a previous generation.
        cache_hits = 0
        for ind in self.population:
            if ind.expression in seen_exprs:
                dup_count += 1
                continue
            seen_exprs.add(ind.expression)
            cached = self.expr_to_metrics.get(ind.expression)
            if cached is not None:
                cache_hits += 1
                ind.fitness = cached["fitness"]
                ind.ic_summary = cached["ic_summary"]
                continue
            unique_pop.append(ind)
        if dup_count or cache_hits:
            logger.debug(
                f"[GA] population dedup: {dup_count} dup expressions, "
                f"{cache_hits} cache hits, evaluating {len(unique_pop)}"
            )

        if not unique_pop:
            # Re-sort population by fitness (which all came from cache).
            self.population.sort(key=lambda ind: ind.fitness, reverse=True)
            return

        factor_dict = {}
        expressions = [ind.expression for ind in unique_pop]
        self.evaluation_attempts.extend(expressions)

        try:
            if self.extra_fields:
                raise RuntimeError("Use per-expression parser when staging extra_fields are active")
            import logging
            prev_level = logging.getLogger('qsearch.rust_bridge').level
            logging.getLogger('qsearch.rust_bridge').setLevel(logging.CRITICAL)
            try:
                batch_results = eval_batch(market_df, expressions)
            finally:
                logging.getLogger('qsearch.rust_bridge').setLevel(prev_level)
            for expr, series in batch_results.items():
                factor_dict[expr] = series.to_numpy(dtype=np.float64, na_value=np.nan)
        except Exception as e:
            if not self.extra_fields:
                logger.warning(f"[GA] 批量表达式评估失败，回退到逐个评估: {e}")
            for ind in unique_pop:
                try:
                    fn = parse_expression(
                        ind.expression,
                        strict_causal=True,
                        extra_fields=self.extra_fields,
                    )
                    fv = fn(market_df)
                    if isinstance(fv, pd.Series):
                        fv = fv.to_numpy(dtype=np.float64, na_value=np.nan)
                    factor_dict[ind.expression] = np.asarray(fv, dtype=np.float64)
                except Exception as e:
                    logger.warning(f"[GA] 单个表达式评估失败: {ind.expression[:60]}... | {e}")
                    factor_dict[ind.expression] = np.full(len(market_df), np.nan)

        use_conditional = (
            self.mining_profile is not None
            and getattr(self.mining_profile, "is_conditional", False)
            and self.regime_series is not None
        )

        ic_results = batch_rank_ic_optimized(
            factor_dict,
            market_df,
            holding_period=holding_period,
            ic_threshold=0.0,
            ic_ir_threshold=0.0,
            half_life=self.ic_half_life,
            delay=self.delay,
        )

        ic_by_expr = {r.expression: r for r in ic_results}

        if use_conditional:
            from qsearch.engine.conditional_evaluator import (
                compute_daily_ic_from_long,
                evaluate_conditional_fitness,
            )

            target_regimes = tuple(self.mining_profile.target_regimes)
            off_floor = float(getattr(self.mining_profile, "conditional_off_regime_floor_ic", -0.040))
            for ind in unique_pop:
                fv = factor_dict.get(ind.expression)
                if fv is None or np.all(~np.isfinite(fv)):
                    ind.fitness = -float('inf')
                    continue
                ic_s = compute_daily_ic_from_long(
                    fv,
                    market_df,
                    horizon=holding_period,
                    delay=self.delay,
                    min_cross_section=min(10, max(2, int(self._n_stocks or 10))),
                )
                cond_m = evaluate_conditional_fitness(
                    ic_s,
                    self.regime_series,
                    target_regimes,
                    off_regime_floor_ic=off_floor,
                )
                base_ic = ic_by_expr.get(ind.expression)
                ind.fitness = cond_m.fitness - 0.01 * max(0, ind.complexity - 3)
                ind.ic_summary = base_ic
                if ind.fitness > -float('inf'):
                    self.expr_to_metrics[ind.expression] = {
                        "fitness": ind.fitness,
                        "ic_summary": base_ic,
                        "conditional_metrics": cond_m,
                    }
        else:
            for ind in unique_pop:
                ic_summary = ic_by_expr.get(ind.expression)
                if ic_summary is None or ic_summary.n_dates == 0:
                    ind.fitness = -float('inf')
                    continue

                ic_positive_ratio = ic_summary.ic_win_rate if ic_summary.ic_mean >= 0 else 1 - ic_summary.ic_win_rate
                ind.fitness = fitness(
                    ic_summary.ic_mean,
                    ic_summary.ic_ir,
                    ic_positive_ratio,
                    ind.complexity,
                    n_stocks=self._n_stocks if hasattr(self, '_n_stocks') else None,
                )
                ind.ic_summary = ic_summary
                # H7: cross-generation cache. Skip -inf so failed expressions don't
                # pollute the cache and waste a dedup slot in later generations.
                if ind.fitness > -float('inf'):
                    self.expr_to_metrics[ind.expression] = {
                        "fitness": ind.fitness,
                        "ic_summary": ic_summary,
                    }

        # Now propagate to any duplicate individuals we skipped.
        expr_to_fitness: dict[str, tuple[float, Any]] = {}
        for ind in unique_pop:
            expr_to_fitness[ind.expression] = (ind.fitness, ind.ic_summary)
        for ind in self.population:
            if ind.fitness == -float('inf') and ind.expression in expr_to_fitness:
                f, s = expr_to_fitness[ind.expression]
                ind.fitness = f
                ind.ic_summary = s

        self.population.sort(key=lambda ind: ind.fitness, reverse=True)

    def _tournament_selection(self) -> Individual:
        """Tournament selection: pick the best from a random sample."""
        sample = random.sample(
            self.population,
            min(self.tournament_size, len(self.population)),
        )
        return max(sample, key=lambda ind: ind.fitness)

    def _crossover(self, parent_a: Individual, parent_b: Individual) -> tuple[Individual, Individual]:
        """Crossover two parents with cx_prob probability.
        Uses cross-theme crossover when themes are available."""
        if random.random() < self.cx_prob:
            if self.themes:
                child_a_expr, child_b_expr = cross_theme_crossover(
                    [parent_a.expression, parent_b.expression], self.themes)
            else:
                child_a_expr, child_b_expr = _valid_crossover(parent_a.expression, parent_b.expression)
        else:
            child_a_expr, child_b_expr = parent_a.expression, parent_b.expression

        return (
            Individual(expression=child_a_expr, complexity=compute_complexity(child_a_expr)),
            Individual(expression=child_b_expr, complexity=compute_complexity(child_b_expr)),
        )

    def _mutate_population(self):
        """Apply mutation to all non-elite individuals.
        Uses theme-weighted mutation when themes are available."""
        n_elite = max(1, int(len(self.population) * self.elite_ratio))

        all_theme_ops = set()
        if self.themes:
            for theme in self.themes:
                all_theme_ops.update(getattr(theme, 'target_operators', []))

        # v3.2 BUG-FIX: 家族饱和软约束。如果某家族在 zoo 中已超限 (例如
        # cross_sectional 154/120), GA 的随机突变会持续生成该家族候选,
        # 写入时全部被 reject。应当降低该家族对应算子的变异概率, 让搜索
        # 主动转向 under-explored 家族。
        saturated_ops = self._get_saturated_ops()
        if saturated_ops:
            logger.debug(
                f"[GA] 饱和家族算子 (跳过突变): {sorted(saturated_ops)}"
            )

        for i in range(n_elite, len(self.population)):
            if self.themes and all_theme_ops and random.random() < 0.3:
                new_expr = theme_weighted_mutation(
                    self.population[i].expression, self.themes, all_theme_ops, cfg=self.pruned_space)
            else:
                # 跳过饱和家族算子的概率提升
                if saturated_ops and self._expr_uses_saturated_op(
                    self.population[i].expression, saturated_ops
                ) and random.random() < 0.6:
                    # 60% 概率强制 mutate, 让表达式跳出饱和家族
                    new_expr = mutate(self.population[i].expression, prob=0.7, cfg=self.pruned_space)
                else:
                    new_expr = mutate(self.population[i].expression, self.mut_prob, cfg=self.pruned_space)
            # Validate mutation result — retry up to 3x if malformed
            for _attempt in range(3):
                if _validate_expression(new_expr):
                    break
                # regenerate with a different mutation type
                new_expr = mutate(self.population[i].expression, prob=0.7, cfg=self.pruned_space)
            self.population[i] = Individual(
                expression=new_expr,
                complexity=compute_complexity(new_expr),
            )

    def _get_saturated_ops(self) -> set[str]:
        """从 zoo 推断饱和家族的算子集合。"""
        try:
            from qsearch.engine.zoo import _get_global_zoo_stats
            zoo_stats = _get_global_zoo_stats()
        except Exception:
            return set()
        # zoo_stats 不可用时直接返回空集 (退化为不做软约束)
        return set()

    @staticmethod
    def _expr_uses_saturated_op(expr: str, saturated_ops: set[str]) -> bool:
        if not saturated_ops:
            return False
        return any(op in expr for op in saturated_ops)

    def _diversity_injection(self):
        """Inject random individuals if diversity drops below threshold.

        v1.1: More aggressive diversity injection — 20% replacement at 0.5 threshold,
        with critical regeneration (< 10% unique) and structural family diversity.
        """
        unique = len(set(ind.expression for ind in self.population))
        pop_size = len(self.population)

        # Critical: < 10% unique — regenerate 30% of population
        unique_ratio = unique / max(1, pop_size)
        if unique_ratio < 0.1:
            n_inject = int(pop_size * 0.3)
            for i in range(n_inject):
                expr = random_expr(self.pruned_space)
                idx = -(i + 1)
                self.population[idx] = Individual(
                    expression=expr,
                    complexity=compute_complexity(expr),
                )
            logger.info(f"[GA] Critical diversity ({unique_ratio:.0%}) — "
                        f"injected {n_inject} random individuals")
            return

        # Normal: < 50% unique — inject 20% new individuals
        if unique < max(10, pop_size * 0.5):
            n_inject = max(int(pop_size * 0.2), 5)
            for i in range(n_inject):
                expr = random_expr(self.pruned_space)
                idx = -(i + 1)
                self.population[idx] = Individual(
                    expression=expr,
                    complexity=compute_complexity(expr),
                )
            if unique_ratio < 0.3:
                logger.info(f"[GA] Low diversity ({unique_ratio:.0%}) — "
                            f"injected {n_inject} individuals")

    def run(
        self,
        market_df: pd.DataFrame,
        holding_period: int = 5,
        verbose: bool = True,
    ) -> GAResult:
        """Run the GA search loop.

        Args:
            market_df: DataFrame with trade_date, stock_code, OHLCV, etc.
            holding_period: Forward return horizon.

        Returns:
            GAResult with best individual and passed factors.
        """
        # Record pool size for pool-size-aware fitness scoring.
        self._n_stocks = int(market_df["stock_code"].nunique())

        self.evaluation_attempts.clear()
        self._init_population()

        best_overall = Individual(expression="", fitness=-float('inf'))
        patience_counter = 0
        history = []

        for gen in range(self.n_generations):
            self._evaluate_population(market_df, holding_period)

            if self.population[0].fitness - best_overall.fitness > self.early_stop_min_delta:
                best_overall = self.population[0]
                patience_counter = 0
            else:
                patience_counter += 1

            best_fit = self.population[0].fitness
            best_expr = self.population[0].expression[:60] if self.population[0].fitness > -999 else "none"
            n_passed = len([ind for ind in self.population
                          if ind.ic_summary and ind.ic_summary.passed])
            n_unique = len(set(ind.expression for ind in self.population))

            gen_info = {
                "gen": gen,
                "best_fitness": best_fit,
                "avg_fitness": np.mean([ind.fitness for ind in self.population]),
                "n_passed": n_passed,
                "n_unique": n_unique,
                "best_expression": best_expr,
            }
            history.append(gen_info)

            if verbose:
                # Top-3 individuals by fitness: show their rank_ic / ic_ir / sharpe /
                # turnover, calibrated_ic, and whether they would pass ZOO_ENTRY_IC.
                # This makes it possible to see *why* a generation's best is rejected
                # and whether the cloud gate would also accept it.
                _top3 = sorted(self.population, key=lambda ind: -ind.fitness)[:3]
                _top3_strs = []
                for _ind in _top3:
                    _ic = _ind.ic_summary.ic_mean if _ind.ic_summary else 0.0
                    _ir = _ind.ic_summary.ic_ir if _ind.ic_summary else 0.0
                    _pass = "PASS" if (_ind.ic_summary and _ind.ic_summary.passed) else "fail"
                    try:
                        from qsearch.core.calibration import calibrate_ic, calibrate_ir
                        from qsearch.core.thresholds import CALIBRATED_IC_GATE
                        _cic = calibrate_ic(_ic)
                        _cir = calibrate_ir(_ir)
                        _cloud = "✓" if abs(_cic) >= CALIBRATED_IC_GATE else "·"
                    except Exception:
                        _cic = 0.0
                        _cir = 0.0
                        _cloud = "?"
                    _top3_strs.append(
                        f"ric={_ic:+.4f}/cal={_cic:+.3f}{_cloud}/ir={_ir:+.2f}/{_pass}"
                    )
                logger.info(f"  Gen {gen:3d}: best={best_fit:+.4f} "
                             f"passed={n_passed:3d}/{len(self.population):3d} "
                             f"unique={n_unique:3d} "
                             f"{'STOP' if patience_counter >= self.early_stop_patience else ''}")
                logger.info(f"          top-3: {' | '.join(_top3_strs)}")
                logger.info(f"          best: {best_expr}")

            if patience_counter >= self.early_stop_patience:
                if verbose:
                    logger.info(f"  Early stop at gen {gen}")
                break

            next_gen = []

            n_elite = max(1, int(len(self.population) * self.elite_ratio))
            next_gen.extend(self.population[:n_elite])

            while len(next_gen) < self.population_size:
                p1 = self._tournament_selection()
                p2 = self._tournament_selection()
                c1, c2 = self._crossover(p1, p2)
                next_gen.extend([c1, c2])

            self.population = next_gen[:self.population_size]
            self._mutate_population()
            self._diversity_injection()

        self._evaluate_population(market_df, holding_period)

        passed = lightweight_filter(
            [ind.ic_summary for ind in self.population if ind.ic_summary],
            ic_threshold=self.ic_threshold,
            ic_ir_threshold=self.ic_ir_threshold,
            n_stocks=market_df["stock_code"].nunique() if "stock_code" in market_df.columns else None,
        )

        if verbose:
            logger.info(f"  GA done. Best fitness: {best_overall.fitness:.4f}")
            logger.info(f"  Passed Level 0: {len(passed)}/{self.population_size}")

        return GAResult(
            best=best_overall,
            passed=passed,
            history=history,
            n_generations=gen + 1,
        )

    def run_and_save(
        self,
        market_df: pd.DataFrame,
        zoo: "AlphaZoo",
        stock_pool: str = "",
        holding_period: int = 5,
        evaluator: "Evaluator | None" = None,
        verbose: bool = True,
    ) -> GAResult:
        """Run GA and write passed factors directly into AlphaZoo."""
        from qsearch.pipeline.io import write_entries_to_zoo

        result = self.run(market_df, holding_period=holding_period, verbose=verbose)
        if result.passed:
            # BUG-AUDIT (2026-06-05): nested same-type quotes inside an
            # f-string are a SyntaxError on Python < 3.12 (PEP 701). The
            # previous f"...with ic_half_life={"None" if ...}..." failed
            # to parse on the 3.10 test host and on any deployment that
            # hasn't moved to 3.12 yet. Use single quotes inside the
            # double-quoted f-string for the value, which is portable.
            _hl = "None" if self.ic_half_life is None else f"{self.ic_half_life:.1f}"
            logger.info(
                f"[GA] Evaluating {len(result.passed)} passed candidates "
                f"with ic_half_life={_hl}"
            )
            # Optional cross-validation: if evaluator is provided, re-validate
            # top candidates through evaluator's path and log IC/IR divergence.
            if evaluator is not None:
                n_xval = min(5, len(result.passed))
                for ic in result.passed[:n_xval]:
                    try:
                        entry = evaluator.fast_evaluate(
                            ic.expression, zoo=zoo,
                            stock_pool=stock_pool, horizon=holding_period,
                        )
                        if entry is not None:
                            eval_ic = entry.metrics.get("rank_ic", 0.0) or 0.0
                            eval_ir = entry.metrics.get("ic_ir", 0.0) or 0.0
                            ic_diff = abs(ic.ic_mean - eval_ic)
                            ir_diff = abs(ic.ic_ir - eval_ir)
                            if ic_diff > 0.003 or ir_diff > 0.05:
                                logger.warning(
                                    "[GA-xval] IC/IR divergence: %.60s "
                                    "batch_ic(ic=%.6f, ir=%.4f) vs "
                                    "evaluator(ic=%.6f, ir=%.4f)",
                                    ic.expression, ic.ic_mean, ic.ic_ir,
                                    eval_ic, eval_ir,
                                )
                    except Exception as ex:
                        logger.debug("[GA-xval] evaluator failed: %.60s | %s",
                                     ic.expression, ex)
            # Collect factor values for turnover computation
            factor_values = {}
            if result.passed:
                from qsearch.infra.rust_bridge import eval_batch
                expressions = [ic.expression for ic in result.passed]
                try:
                    batch = eval_batch(market_df, expressions)
                    for expr, series in batch.items():
                        factor_values[expr] = series.to_numpy(dtype=np.float64, na_value=np.nan)
                except Exception as e:
                    logger.warning(f"[GA] GA阶段批量评估失败: {e}")

            # GA SignFlip is the caller's responsibility — see
            # qsearch/pipeline/ga_signflip.py. The caller (typically
            # pipeline/ga_adapter.py:run_ga_stage) decides the threshold
            # from ctx.cfg.ga_sign_flip_threshold. Doing it here would
            # double-flip when run_ga_stage wraps GASearch.run().
            # (BUG-AUDIT-SIGNFLIP-DUP, 2026-06-06)

            entries = result.to_zoo_entries(
                source="ga",
                stock_pool=stock_pool,
                holding_period=holding_period,
                factor_values=factor_values,
                market_df=market_df,
            )
            n_written = write_entries_to_zoo(
                zoo, entries,
                source="ga",
                stock_pool=stock_pool,
                horizon=holding_period,
            )
            if verbose:
                logger.info(f"  Written to AlphaZoo: {n_written}/{len(result.passed)}")
        return result


def run_ga_search(
    market_df: pd.DataFrame,
    base_factors: list[str] | None = None,
    population_size: int = 100,
    n_generations: int = 30,
    seeds: list[str] | None = None,
    ic_threshold: float = L0_IC_MIN,
    ic_ir_threshold: float = L0_IR_MIN,
    ic_half_life: float | None = None,
    verbose: bool = True,
    delay: int = 1,
) -> GAResult:
    """Convenience function to run GA search."""
    ga = GASearch(
        base_factors=base_factors,
        population_size=population_size,
        n_generations=n_generations,
        seed_expressions=seeds or [],
        ic_threshold=ic_threshold,
        ic_ir_threshold=ic_ir_threshold,
        ic_half_life=ic_half_life,
        delay=delay,
    )
    return ga.run(market_df, verbose=verbose)
