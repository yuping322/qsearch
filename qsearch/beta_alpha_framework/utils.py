"""Small utilities shared by the beta + alpha framework."""

from __future__ import annotations

import numpy as np
import pandas as pd


def minmax_by_date(frame: pd.DataFrame, col: str, out_col: str) -> pd.DataFrame:
    """Add a per-date min-max normalized column."""
    out = frame.copy()

    def _scale(s: pd.Series) -> pd.Series:
        lo = s.min()
        hi = s.max()
        if not np.isfinite(lo) or not np.isfinite(hi) or hi == lo:
            return pd.Series(0.5, index=s.index)
        return (s - lo) / (hi - lo)

    out[out_col] = out.groupby("trade_date", group_keys=False)[col].apply(_scale)
    return out


def safe_mean(series: pd.Series) -> float:
    value = series.replace([np.inf, -np.inf], np.nan).mean()
    if pd.isna(value):
        return 0.5
    return float(value)


def pct_return(series: pd.Series) -> pd.Series:
    """Convert qsearch percentage returns into decimal returns."""
    return series.astype(float) / 100.0

