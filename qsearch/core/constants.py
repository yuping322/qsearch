"""Cross-domain constants. A 股域 and WQ BRAIN 域 are kept SEPARATE."""
from __future__ import annotations
from typing import Final

# 表达式引擎常量
DEFAULT_INDUSTRY_COL: Final[str] = "industry"
"""默认行业字段名，用于 industry_zscore / indneutralize 等算子。"""
GROUP_KEYS: Final[frozenset[str]] = frozenset({"industry", "sector", "sub_industry"})
"""分组/中性化字段集合，用于 group_rank, indneutralize 等算子。"""

# A 股域
VALID_UNIVERSES_AS: Final[frozenset[str]] = frozenset({
    "small_scale", "hs300", "csi500", "csi1000", "csi2000", "all_a", "sz50",
})
INDUSTRY_ALIASES: Final[frozenset[str]] = frozenset({
    "银行", "医药", "电子", "食品饮料", "半导体", "白酒", "保险", "证券", "家用电器",
})
VALID_BENCHMARKS_AS: Final[frozenset[str]] = frozenset({"hs300", "zz500", "csi1000", "sz50"})

# WQ BRAIN 域
VALID_REGIONS_WQ: Final[frozenset[str]] = frozenset({"USA"})
VALID_UNIVERSES_WQ: Final[frozenset[str]] = frozenset({"TOP3000", "TOP1000", "TOP500", "TOP200"})
VALID_NEUTRALIZATIONS_WQ: Final[frozenset[str]] = frozenset({"MARKET", "SUBINDUSTRY", "INDUSTRY", "SECTOR", "NONE"})
VALID_WQ_ACCOUNTS: Final[frozenset[str]] = frozenset({"primary", "alt"})

# Limits
N_GROUPS_MIN: Final[int] = 2
N_GROUPS_MAX: Final[int] = 20
HOLDING_PERIOD_MIN: Final[int] = 1
HOLDING_PERIOD_MAX: Final[int] = 60
EXPRESSION_MAX_LEN: Final[int] = 2000
TAG_MAX_LEN: Final[int] = 100
DECAY_MIN: Final[int] = 0
DECAY_MAX: Final[int] = 20
TRUNCATION_MIN: Final[float] = 0.0
TRUNCATION_MAX: Final[float] = 0.5
MAX_COMBINATIONS_WQ: Final[int] = 36
MAX_BATCH_SUBMIT_WQ: Final[int] = 50
MAX_BATCH_ALPHA_IDS: Final[int] = 100
MAX_FACTOR_VALUES_DATE_DAYS: Final[int] = 750
