"""Legacy constants, validators, and helpers — preserved for backward compat.

Older code paths (especially REST route modules) still import these names from
``quantgpt.core.schemas``. They are re-exported by the package's ``__init__.py``
and should be migrated to the new domain-specific sub-modules
(``core.schemas.a_share``, ``core.schemas.common``) over time.
"""

import re
from datetime import datetime

# ---- Constants ----

VALID_UNIVERSES = {"small_scale", "hs300", "csi500", "csi1000", "csi2000", "all_a", "sz50"}
# Short Chinese aliases for industry pools (resolved dynamically as 行业_{name})
_INDUSTRY_ALIASES = {"银行", "医药", "电子", "食品饮料", "半导体", "白酒", "保险", "证券", "家用电器"}
VALID_BENCHMARKS = {"hs300", "zz500", "csi1000", "sz50"}

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---- Reusable Pydantic validators ----
# Usage:  _validate_date = field_validator("start_date", "end_date")(validate_date_format)
#         _validate_universe = field_validator("universe")(validate_universe_value)

def validate_date_format(cls, v):  # noqa: N805 (Pydantic convention)
    """Ensure date matches YYYY-MM-DD and is a real calendar date."""
    if v is None:
        return v
    if not _DATE_RE.match(v):
        raise ValueError("日期格式必须为 YYYY-MM-DD")
    try:
        datetime.strptime(v, "%Y-%m-%d")
    except ValueError:
        raise ValueError(f"无效日期: {v}")
    return v


def validate_universe_value(cls, v: str) -> str:  # noqa: N805
    if v.startswith("行业_") or v.startswith("概念_"):
        return v
    if v in VALID_UNIVERSES or v in _INDUSTRY_ALIASES:
        return v
    valid = VALID_UNIVERSES | _INDUSTRY_ALIASES | {"行业_*", "概念_*"}
    raise ValueError(f"universe 必须是 {valid} 之一")


def validate_benchmark_value(cls, v: str) -> str:  # noqa: N805
    if v not in VALID_BENCHMARKS:
        raise ValueError(f"benchmark 必须是 {VALID_BENCHMARKS} 之一")
    return v


# ---- Common data-fetching helper ----

def fetch_market_data(universe: str, start_date: str, end_date: str):
    """Fetch market data for the given universe and date range.

    Returns:
        (market_df, stock_codes) tuple.

    Raises:
        ValueError: If no data is fetched.
    """
    from alpha_engine.data.market import MarketDataFetcher, get_universe
    stock_codes = get_universe(universe, date=start_date)
    fetcher = MarketDataFetcher()
    market_df = fetcher.fetch_stocks(stock_codes, start_date, end_date)

    if market_df is None or len(market_df) == 0:
        raise ValueError("未获取到行情数据")
    return market_df, stock_codes
