"""Canonical operator registry — single source of truth for all expression operators.

All modules (engine, pipeline, LLM) should import operator definitions from here.
"""

from dataclasses import dataclass
from typing import FrozenSet, Optional

# R15 (2026-06-08): re-export the LLM agent field allowlist from the field
# registry so there's a single source of truth. Before R15, this module
# hand-curated an 18-field set that included two phantom fields
# (``pcf``, ``hl_range``) which don't exist in any
# ``data/stocks/*.parquet`` — LLM suggestions referencing them silently
# failed at eval. See ``qsearch/core/field_registry.py`` for the SSOT.
from qsearch.core.field_registry import LLM_AGENT_ALLOW_FIELDS  # noqa: F401  (re-export)


@dataclass(frozen=True)
class OperatorDef:
    name: str
    category: str  # unary, ts, ts_dual, binary, special, tech
    arity: int
    needs_window: bool = False
    is_cross_sectional: bool = False
    is_transparent: bool = False
    aliases: tuple[str, ...] = ()
    available_for: tuple[str, ...] = ("mcts", "ga", "diff")


class OperatorRegistry:
    _by_name: dict[str, OperatorDef] = {}

    @classmethod
    def register(cls, op: OperatorDef):
        cls._by_name[op.name] = op
        for alias in op.aliases:
            cls._by_name[alias] = op

    @classmethod
    def get(cls, name: str) -> Optional[OperatorDef]:
        return cls._by_name.get(name.lower())

    @classmethod
    def get_canonical(cls, name: str) -> Optional[str]:
        op = cls.get(name)
        if op is None:
            return None
        return op.name

    @classmethod
    def names(cls, engine: str = "", category: str = "") -> list[str]:
        result = []
        for name, op in cls._by_name.items():
            if engine and engine not in op.available_for:
                continue
            if category and op.category != category:
                continue
            if name in op.aliases:
                continue
            result.append(name)
        return sorted(result)

    @classmethod
    def names_by_category(cls, category: str, engine: str = "") -> list[str]:
        return cls.names(engine=engine, category=category)

    @classmethod
    def all_ops(cls, engine: str = "") -> FrozenSet[str]:
        return frozenset(cls.names(engine=engine))

    @classmethod
    def needs_window(cls, name: str) -> bool:
        op = cls.get(name)
        return op.needs_window if op else False

    @classmethod
    def is_cross_sectional(cls, name: str) -> bool:
        op = cls.get(name)
        return op.is_cross_sectional if op else False


# ── Register all operators ──────────────────────────────────────

_OPERATOR_DEFS = [
    # Unary
    ("rank",            "unary", 1, False, True,  False, (), ("mcts","ga","diff")),
    ("zscore",          "unary", 1, False, True,  False, (), ("mcts","ga","diff")),
    ("scale",           "unary", 1, False, True,  False, (), ("mcts","ga","diff")),
    ("sign",            "unary", 1, False, False, True,  ("ts_sign",), ("mcts","ga","diff")),
    ("abs",             "unary", 1, False, False, True,  (), ("mcts","ga","diff")),
    ("log",             "unary", 1, False, False, True,  (), ("mcts","ga","diff")),
    ("sqrt",            "unary", 1, False, False, True,  (), ("mcts","ga","diff")),
    ("tanh",            "unary", 1, False, False, True,  (), ("mcts","ga","diff")),
    ("sigmoid",         "unary", 1, False, False, True,  (), ("mcts","ga","diff")),
    ("normalize",       "unary", 1, False, False, True,  (), ("mcts","ga","diff")),
    ("exp",             "unary", 1, False, False, True,  (), ("mcts","ga","diff")),
    ("negate",          "unary", 1, False, False, False, (), ("mcts","ga","diff")),
    # Time-series
    ("ts_mean",         "ts", 1, True,  False, False, ("Ma", "sma"), ("mcts","ga","diff")),
    ("ts_std",          "ts", 1, True,  False, False, ("Std",), ("mcts","ga","diff")),
    ("ts_max",          "ts", 1, True,  False, False, ("Max",), ("mcts","ga","diff")),
    ("ts_min",          "ts", 1, True,  False, False, ("Min",), ("mcts","ga","diff")),
    ("ts_sum",          "ts", 1, True,  False, False, ("Sum",), ("mcts","ga","diff")),
    ("ts_shift",        "ts", 1, True,  False, False, ("Delay",), ("mcts","ga","diff")),
    ("ts_delta",        "ts", 1, True,  False, False, ("Diff",), ("mcts","ga","diff")),
    ("ts_rank",         "ts", 1, True,  False, False, ("Rank",), ("mcts","ga","diff")),
    ("ts_argmax",       "ts", 1, True,  False, False, (), ("mcts","ga","diff")),
    ("ts_argmin",       "ts", 1, True,  False, False, (), ("mcts","ga","diff")),
    ("ts_zscore",       "ts", 1, True,  False, False, (), ("mcts","ga","diff")),
    ("decay_linear",    "ts", 1, True,  False, False, ("ts_decay_linear", "wma"), ("mcts","ga","diff")),
    ("ts_av_diff",      "ts", 1, True,  False, False, ("av_diff",), ("mcts","ga","diff")),
    ("product",         "ts", 1, True,  False, False, (), ("mcts","ga","diff")),
    ("ema",             "ts", 1, True,  False, False, (), ("mcts","ga","diff")),
    # P1.8 (2026-06-06): sma / wma are exact aliases of ts_mean /
    # decay_linear respectively. Added to ts_mean / decay_linear's
    # ``aliases`` tuple above so the registry dispatches them to the
    # correct OperatorDef (no second registration — that would shadow
    # the canonical entry in ``_by_name`` and silently remove
    # ``ts_mean`` / ``decay_linear`` from DIFF_OPS).
    ("rsi",             "ts", 1, True,  False, False, (), ("mcts","ga","diff")),
    ("macd",            "ts", 1, True,  False, False, (), ("mcts","ga","diff")),
    ("Med",             "ts", 1, True,  False, False, ("med", "ts_median", "median"), ("mcts","ga","diff")),
    ("Skew",            "ts", 1, True,  False, False, ("skew", "ts_skewness"), ("mcts","ga","diff")),
    ("Kurt",            "ts", 1, True,  False, False, ("kurt", "ts_kurtosis"), ("mcts","ga","diff")),
    ("Vari",            "ts", 1, True,  False, False, ("vari", "ts_variance"), ("mcts","ga","diff")),
    ("Autocorr",        "ts", 1, True,  False, False, ("autocorr", "ts_autocorr"), ("mcts","ga","diff")),
    ("quantile",        "special", 3, True, False, False, (), ("mcts","ga","diff")),
    # Dual time-series
    ("ts_corr",         "ts_dual", 2, True,  False, False, ("Corr",), ("mcts","ga","diff")),
    ("ts_cov",          "ts_dual", 2, True,  False, False, ("Cov",), ("mcts","ga","diff")),
    ("weighted_ts_corr", "ts_dual", 2, True,  False, False, (), ("mcts","ga","diff")),
    # Binary
    ("add",             "binary", 2, False, False, False, (), ("mcts","ga","diff")),
    ("sub",             "binary", 2, False, False, False, (), ("mcts","ga","diff")),
    ("mul",             "binary", 2, False, False, False, (), ("mcts","ga","diff")),
    ("div",             "binary", 2, False, False, False, (), ("mcts","ga","diff")),
    ("power",           "binary", 2, False, False, True,  (), ("mcts","ga","diff")),
    ("sign_power",      "binary", 2, False, False, True,  (), ("mcts","ga","diff")),
    ("max",             "binary", 2, False, False, False, ("Greater","greater"), ("mcts","ga","diff")),
    ("min",             "binary", 2, False, False, False, ("Less","less"), ("mcts","ga","diff")),
    # Special
    ("where",           "special", 3, False, False, False, ("ifelse",), ("mcts","ga","diff")),
    ("trade_when",      "special", 3, False, False, False, (), ("mcts",)),
    # BUG-AUDIT fix: clip / indneutralize / group_rank / group_zscore all
    # take 2 inputs (the runtime parser at qsearch/services/expression.py
    # raises `requires 2 arguments: (expression, group_column)` for these
    # and the validator at qsearch/engine/_expression_tools.py:482-500
    # also enforces n == 2). The previous arity=1 was inconsistent with
    # those two call sites and would mislead any consumer that trusts
    # `OperatorRegistry.get(name).arity` to pick the right parser branch.
    ("clip",            "special", 3, False, False, False, (), ("mcts","diff")),
    ("group_rank",      "special", 2, False, True,  False, (), ("mcts","diff")),
    ("group_zscore",    "special", 2, False, True,  False, (), ("mcts","diff")),
    ("pool_rank",       "special", 2, False, True,  False, (), ("mcts","ga","diff")),
    ("industry_zscore", "special", 1, False, True,  False, (), ("mcts","ga","diff")),
    ("obv",             "binary",  2, False, False, False, (), ("mcts","ga","diff")),
    ("vpd",             "ts_dual", 3, True,  False, False, (), ("mcts","ga","diff")),
    ("indneutralize",   "special", 2, False, True,  False, ("IndNeutralize",), ("mcts","diff")),
    # Technical
    ("atr",             "tech", 1, True,  False, False, (), ("mcts","ga","diff")),
    ("boll_upper",      "tech", 1, True,  False, False, (), ("mcts","ga","diff")),
    ("boll_lower",      "tech", 1, True,  False, False, (), ("mcts","ga","diff")),
    ("boll_mid",        "tech", 1, True,  False, False, (), ("mcts","diff")),
]

for _name, _cat, _arity, _window, _cs, _trans, _aliases, _engines in _OPERATOR_DEFS:
    OperatorRegistry.register(OperatorDef(
        name=_name, category=_cat, arity=_arity,
        needs_window=_window, is_cross_sectional=_cs,
        is_transparent=_trans, aliases=_aliases,
        available_for=_engines,
    ))

# ── Compatibility constants ─────────────────────────────────────

UNARY_OPS: FrozenSet[str] = frozenset(OperatorRegistry.names(category="unary"))
TS_OPS: FrozenSet[str] = frozenset(OperatorRegistry.names(category="ts"))
TS_DUAL_OPS: FrozenSet[str] = frozenset(OperatorRegistry.names(category="ts_dual"))
BINARY_OPS: FrozenSet[str] = frozenset(OperatorRegistry.names(category="binary"))
SPECIAL_OPS: FrozenSet[str] = frozenset(OperatorRegistry.names(category="special"))
TECH_OPS: FrozenSet[str] = frozenset(OperatorRegistry.names(category="tech"))
ALL_OPS: FrozenSet[str] = UNARY_OPS | TS_OPS | TS_DUAL_OPS | BINARY_OPS | SPECIAL_OPS | TECH_OPS

OPERATOR_ALIASES: dict[str, str] = {}
for _name, _op in list(OperatorRegistry._by_name.items()):
    if _name in _op.aliases:
        OPERATOR_ALIASES[_name] = _op.name

# LLM hallucination → canonical operator mapping. The 2026-06 audit found
# that 18% of LLM-generated formulas used non-canonical names like ``ifelse``
# or ``delay``; this map lets the parser rewrite them to the canonical
# name before evaluation. Each entry is ``{hallucinated_name: canonical}``.
# These are added to OPERATOR_ALIASES so the existing alias-resolution path
# (which the test exercises) picks them up automatically.
_LLM_HALLUCINATION_ALIASES: dict[str, str] = {
    "ifelse": "where",
    "mean":   "ts_mean",
    "std":    "ts_std",
    "delay":  "ts_shift",
    "diff":   "ts_delta",
    "delta":  "ts_delta",
}
for _hallu, _canonical in _LLM_HALLUCINATION_ALIASES.items():
    OPERATOR_ALIASES.setdefault(_hallu, _canonical)


def to_prompt_text() -> str:
    return f"""一元运算 (1个参数):
  {', '.join(sorted(UNARY_OPS))}

时序运算 (2个参数: 列, 窗口整数1~500):
  {', '.join(sorted(TS_OPS))}

双列时序 (3个参数: 列1, 列2, 窗口):
  {', '.join(sorted(TS_DUAL_OPS))}

二元运算 (2个表达式参数):
  {', '.join(sorted(BINARY_OPS))}

条件/特殊 (3个参数):
  {', '.join(sorted(SPECIAL_OPS))}

技术指标:
  {', '.join(sorted(TECH_OPS))}
"""


def to_comma_list() -> str:
    return ", ".join(sorted(ALL_OPS))


# ── P3.5 LLM Agent prompt allow/deny lists (2026-06-05) ──
# P3.5 (smart_pipeline._phase3_5_llm_agent) asks the LLM to produce
# factor variations. The prompt lists what the LLM is allowed to use.
# Keep these in sync with _OPERATOR_DEFS — when you add an operator,
# add it here too (or rely on the default: all of ALL_OPS minus the
# denylist). The fields list intentionally does NOT include every
# field in engine._expression_tools.ALL_COLUMNS — it's a hand-curated
# subset of 18 high-signal fields.
#
# Denylist rationale:
#   - ifelse / where: expression parser has limited conditional support
#   - mean / sum / pos / neg: ambiguous, can be replaced by add/sub/sign
#   - ts_lowest / ts_highest / ts_low / ts_high: alias clutter
#   - ts_skewness / ts_kurtosis: rarely useful, confuse LLM
LLM_AGENT_DENY_OPS: frozenset[str] = frozenset({
    "ifelse", "where", "mean", "sum", "pos", "neg",
    "ts_lowest", "ts_highest", "ts_low", "ts_high",
    "ts_skewness", "ts_kurtosis",
})

# Allowlist = all of ALL_OPS minus the denylist. Computed at import time
# so a new operator automatically appears in LLM prompts unless we
# explicitly deny it. This removes the "forgot to update the prompt"
# foot-gun documented in the 2026-06-06 audit.
LLM_AGENT_ALLOW_OPS: frozenset[str] = frozenset(
    op for op in ALL_OPS if op not in LLM_AGENT_DENY_OPS
)

# R15 (2026-06-08): removed the hand-curated 18-field set in favour of the
# registry-derived ``LLM_AGENT_ALLOW_FIELDS`` (re-exported at the top of
# this module). The phantom fields ``pcf`` and ``hl_range`` that lived
# here before R15 are NOT in the registry and therefore cannot re-appear
# in the LLM prompt. ``to_llm_agent_prompt_lists`` (below) reads from
# the re-exported name, so all existing callers keep working unchanged.


def to_llm_agent_prompt_lists() -> tuple[str, str, str]:
    """Return (allow_ops_csv, deny_ops_csv, allow_fields_csv) for the P3.5 LLM prompt.

    Computed from the module-level frozensets above so adding a new
    operator to _OPERATOR_DEFS automatically widens the allowlist
    (unless explicitly denied). Fields remain hand-curated.
    """
    allow_ops = ", ".join(sorted(LLM_AGENT_ALLOW_OPS))
    deny_ops = ", ".join(sorted(LLM_AGENT_DENY_OPS))
    allow_fields = ", ".join(sorted(LLM_AGENT_ALLOW_FIELDS))
    return allow_ops, deny_ops, allow_fields


# ── P1.6 (2026-06-05): high-yield operator-combination templates ──
# Empirically chosen from the 1759 factors in data/alpha_zoo.db:
#   - rank is in 56.9% of factors (most prevalent)
#   - decay_linear is in 7.7% of factors
#   - ts_corr is in 18.9% of factors
#   - indneutralize (cross-sectional) is in 7.1% of factors
# These templates are concrete (no N placeholder) and 3-6 layers deep —
# MCTS / GA are free to mutate them but they have already passed basic
# parse-validate. P2.5 (smart_pipeline.py) injects them per-theme before
# the hypothesis-specific templates to bias the search toward known-good
# shapes.
HIGH_YIELD_TEMPLATES = [
    # 1. rank + decay_linear (mean-reversion / momentum)
    "rank(decay_linear(close - ts_mean(close, 20), 5))",
    "rank(decay_linear(returns, 10))",
    "rank(decay_linear(close, 5) - decay_linear(close, 20))",
    # 2. ts_corr + rank (cross-asset correlation)
    "rank(ts_corr(close, volume, 20))",
    "rank(ts_corr(close, roe, 60))",
    "rank(ts_corr(close, margin_balance, 20))",
    # 3. Two-layer: rank(decay + ts_corr)
    "rank(decay_linear(ts_corr(close, volume, 10), 5))",
    "rank(ts_corr(decay_linear(close, 5), volume, 20))",
    # 4. Three-layer: cross-sectional indneutralize
    "rank(indneutralize(decay_linear(close, 20), industry))",
    "rank(decay_linear(indneutralize(close, industry), 10))",
    # 5. Capital-flow × price (the new 0-use-field patterns)
    "rank(decay_linear(margin_balance, 5))",
    "rank(ts_corr(returns, margin_balance, 20))",
]


# ── Operator family classification ──
# Used by knowledge_loader, family_failures, coverage, theme_generator.
# SSOT: keep in sync with core.operators.OperatorDef.

FAMILY_TO_OPERATORS: dict[str, list[str]] = {
    "ts_shift": ["ts_shift"],
    "boll_mid": ["boll_mid"],
    "smoothing": ["sma", "ema", "wma", "ts_av_diff"],
    "conditional": ["where", "trade_when", "clip"],
    "volatility": ["ts_std", "atr", "med", "skew", "kurt", "vari", "autocorr"],
    "power": ["power", "sign_power"],
    "arithmetic": ["add", "sub", "mul", "div"],
    "momentum": ["rsi", "macd", "ts_delta"],
    "technical": ["rsi", "macd", "atr", "boll_lower", "boll_mid", "boll_upper", "obv", "vpd"],
    "sign": ["sign", "sign_power"],
    "correlation": ["ts_corr", "ts_cov", "weighted_ts_corr"],
    "transform": ["zscore", "scale", "abs", "log", "sqrt", "tanh", "sigmoid", "exp", "negate", "normalize", "quantile"],
    "cross_sectional": ["rank", "zscore", "group_rank", "group_zscore", "pool_rank", "industry_zscore", "indneutralize", "ts_zscore"],
    "ts_decay_linear": ["decay_linear"],
    "ts_delta": ["ts_delta"],
    "ts_volatility": ["ts_std", "atr"],
    "ts_corr": ["ts_corr", "ts_cov"],
    "ts_rank": ["ts_rank"],
    "ts_mean": ["ts_mean", "ts_sum", "ts_min", "ts_max"],
    "ts_std": ["ts_std"],
    "ts_sum": ["ts_sum"],
    "ts_zscore": ["ts_zscore"],
    "product": ["product"],
    "ts_argmax": ["ts_argmax"],
    "ts_argmin": ["ts_argmin"],
    "max_min": ["max", "min"],
}

_OPERATOR_TO_FAMILIES: dict[str, list[str]] = {}
for _fam, _ops in FAMILY_TO_OPERATORS.items():
    for _op in _ops:
        _OPERATOR_TO_FAMILIES.setdefault(_op, []).append(_fam)


def _format_families(families: list[str]) -> str:
    """Format family labels with operator examples for LLM prompt."""
    parts = []
    for fam in sorted(families):
        ops = FAMILY_TO_OPERATORS.get(fam, [])
        if ops:
            parts.append(f"{fam} ({', '.join(ops[:3])})")
        else:
            parts.append(fam)
    return ", ".join(parts)


def extract_operator_family(expression: str) -> list[str]:
    """Return all operator families referenced in `expression`.

    Example: 'rank(decay_linear(close, 10))' → ['cross_sectional', 'ts_decay_linear']
    """
    if not expression:
        return []
    try:
        from qsearch.lib.expression import extract_components

        comps = extract_components(expression)
        ops = list(comps.get("operators") or [])
    except Exception as exc:
        import logging
        logging.getLogger(__name__).debug(
            "[extract_operator_family] parse failed for %r: %s",
            expression[:80], exc,
        )
        return []
    families: list[str] = []
    seen: set[str] = set()
    for op in ops:
        for fam in _OPERATOR_TO_FAMILIES.get(op, []):
            if fam not in seen:
                families.append(fam)
                seen.add(fam)
    return families
