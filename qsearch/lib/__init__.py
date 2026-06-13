"""qsearch.lib — 基础库层

不依赖任何业务模块的纯计算能力：表达式解析、中性化处理、行业分类。
是系统的最底层依赖。
"""

from qsearch.lib.expression import (
    parse_expression,
    ExpressionParser,
    normalize_expression,
    extract_components,
    validate_expression_syntax,
    compute_factor_values,
)
from qsearch.lib.neutralize import (
    cap_neutralize,
    industry_neutralize,
    neutralize_factor,
)
from qsearch.lib.industry import (
    compute_industry_signals,
)

from qsearch.lib._utils import (
    json_default,
    sanitize_for_json,
    safe_apply_factor,
    strip_outer_rank,
)
from qsearch.lib._trajectory import (
    TrajectoryMetrics,
    analyze_trajectory,
)
from qsearch.lib._ic_utils import (
    ICSummary,
    decay_adjusted_ir,
    _estimate_half_life_from_ic_series,
    _cross_sectional_ic_numpy,
    lightweight_filter,
    compute_ic_summary_from_series,
)
from qsearch.lib._evolution import (
    EvolutionStrategy,
    InsightSignal,
    INSIGHT_CONFIDENCE_THRESHOLD,
    INSIGHT_MIN_EVIDENCE,
    select_strategy,
)

__all__ = [
    # expression
    "parse_expression",
    "ExpressionParser",
    "normalize_expression",
    "extract_components",
    "validate_expression_syntax",
    "compute_factor_values",
    # neutralize
    "cap_neutralize",
    "industry_neutralize",
    "neutralize_factor",
    # industry
    "compute_industry_signals",
    # utils
    "json_default",
    "sanitize_for_json",
    "safe_apply_factor",
    "strip_outer_rank",
    # trajectory
    "TrajectoryMetrics",
    "analyze_trajectory",
    # ic_utils
    "ICSummary",
    "decay_adjusted_ir",
    "_estimate_half_life_from_ic_series",
    "_cross_sectional_ic_numpy",
    "lightweight_filter",
    "compute_ic_summary_from_series",
    # evolution
    "EvolutionStrategy",
    "InsightSignal",
    "INSIGHT_CONFIDENCE_THRESHOLD",
    "INSIGHT_MIN_EVIDENCE",
    "select_strategy",
]
