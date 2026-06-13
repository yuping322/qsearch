"""qsearch.lib._utils — 纯工具函数

不依赖任何业务模块的纯计算/序列化工具函数。
是系统的最底层依赖的一部分。
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def json_default(obj: Any) -> Any:
    """Convert numpy types to native Python for JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def sanitize_for_json(obj: Any) -> Any:
    """Recursively sanitize an object for JSON serialization."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return str(obj)
    return obj


def safe_apply_factor(df: pd.DataFrame, factor_func) -> pd.Series:
    """Apply factor function to a DataFrame, returning NaN on error.

    Unified version used by both online and offline modules.
    """
    try:
        result = factor_func(df)
        if isinstance(result, pd.Series):
            result.index = df.index
        return result
    except Exception as e:
        logger.warning(f"Factor computation failed: {e}")
        return pd.Series(np.nan, index=df.index)


def strip_outer_rank(expression: str) -> str:
    """Remove the outermost ``rank(...)`` wrapper if present.

    ``rank(ts_mean(close, 20))`` → ``ts_mean(close, 20)``
    ``rank(rank(close))`` → ``rank(close)`` (only one layer)
    """
    expr = expression.strip()
    if expr.startswith("rank(") and expr.endswith(")"):
        inner = expr[5:-1]
        depth = 0
        for i, ch in enumerate(inner):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if depth < 0:
                break
        if depth == 0:
            return inner
    return expr


__all__ = [
    "json_default",
    "sanitize_for_json",
    "safe_apply_factor",
    "strip_outer_rank",
]
