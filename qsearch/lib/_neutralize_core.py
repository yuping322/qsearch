"""Factor neutralization — qsearch.lib._neutralize_core

Canonical pure-pandas/numpy neutralization implementation.
Moved from engine/_neutralize.py per ADR-0004.

Removes systematic exposures (industry, market-cap) from factor values
so the signal captures alpha rather than beta/style tilts.

Design contract:
    1. Pure pandas/numpy — no external API calls (baostock, etc.).
    2. Accepts Series (MultiIndex or flat) aligned with auxiliary labels.
    3. Date-grouping is automatic when a ``trade_date`` column or
       MultiIndex level is detected.
    4. Methods match scripts/backtest_v62 (zscore) and
       quantgpt/services/neutralize (demean, regression).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from quant_core.factors import group_neutralize as _qc_group_neutralize

logger = logging.getLogger(__name__)


def industry_neutralize(
    factor_values: pd.Series | pd.DataFrame,
    industry: pd.Series | None = None,
    *,
    method: str = "demean",
    min_group_size: int = 3,
    fallback: str = "zero",
) -> pd.Series:
    """Industry-neutralize factor values.

    Args:
        factor_values: Series of factor values. If the index contains a
            ``trade_date`` level (MultiIndex) or ``trade_date`` column in
            a DataFrame index, grouping is automatic. Otherwise a single
            cross-section is assumed.
        industry: Series of industry labels aligned with *factor_values*.
        method: ``"demean"`` subtracts industry mean (default);
            ``"zscore"`` does within-industry z-score (v62 style);
            ``"regression"`` returns residual after dummy regression.
        min_group_size: Minimum stocks in an industry to compute stats.
            Below this, ``fallback`` is applied.
        fallback: ``"zero"`` (default) or ``"global"``. What to return
            for groups smaller than ``min_group_size``.
            ``"global"`` subtracts global mean / scales by global std.

    Returns:
        Neutralized factor values (same index as input).

    Example:
        >>> fv = pd.Series([1.0, 2.0, 3.0, 4.0],
        ...                index=pd.MultiIndex.from_tuples([
        ...                    ("2024-01-01", "A"), ("2024-01-01", "B"),
        ...                    ("2024-01-01", "C"), ("2024-01-01", "D")],
        ...                names=["trade_date", "stock_code"]))
        >>> ind = pd.Series(["Tech", "Tech", "Fin", "Fin"], index=fv.index)
        >>> industry_neutralize(fv, ind, method="zscore")
    """
    if isinstance(factor_values, pd.DataFrame):
        df_in = factor_values
        if "factor_value" not in df_in.columns or "industry" not in df_in.columns:
            raise ValueError("DataFrame input must contain 'factor_value' and 'industry' columns")
        work = df_in[["factor_value", "industry"]].copy()
        date_series = df_in["trade_date"] if "trade_date" in df_in.columns else None
        out_index = df_in.index
    else:
        if industry is None:
            raise TypeError("industry_neutralize() missing required argument: 'industry'")
        if len(factor_values) != len(industry):
            raise ValueError("factor_values and industry must have the same length")
        work = pd.DataFrame({"factor_value": factor_values.values, "industry": industry.values})
        work.index = factor_values.index
        date_series = None
        out_index = factor_values.index

    # Detect date grouping (column or MultiIndex level)
    date_col = _detect_date_column(work.index)
    pos_idx = pd.RangeIndex(len(work))
    if date_series is not None:
        work_pos = work.reset_index(drop=True)
        ds_pos = pd.Series(date_series.to_numpy(), index=pos_idx)
        result = work_pos.groupby(ds_pos, group_keys=False).apply(
            lambda g: _industry_neutralize_group(g, method=method, min_group_size=min_group_size, fallback=fallback)
        )
        result = _flatten_groupby_result(result).reindex(pos_idx)
    elif date_col is not None:
        ds_pos = pd.Series(work.index.get_level_values(date_col).to_numpy(), index=pos_idx)
        work_pos = work.reset_index(drop=True)
        result = work_pos.groupby(ds_pos, group_keys=False).apply(
            lambda g: _industry_neutralize_group(g, method=method, min_group_size=min_group_size, fallback=fallback)
        )
        result = _flatten_groupby_result(result).reindex(pos_idx)
    else:
        result = _flatten_groupby_result(
            _industry_neutralize_group(work, method=method, min_group_size=min_group_size, fallback=fallback)
        )

    return pd.Series(result.to_numpy(), index=out_index)


def cap_neutralize(
    factor_values: pd.Series | pd.DataFrame,
    market_cap: pd.Series | None = None,
    *,
    min_obs: int = 5,
) -> pd.Series:
    """Market-cap neutralize factor values (cross-sectional regression residual).

    Regresses factor values on log(market_cap) per date and returns residuals.

    Args:
        factor_values: Factor values Series.
        market_cap: Market-cap values Series (same index).
        min_obs: Minimum valid observations per date to run regression.
            Below this, original values are returned unchanged.

    Returns:
        Residual Series (same index as input).
    """
    if isinstance(factor_values, pd.DataFrame):
        df_in = factor_values
        if "factor_value" not in df_in.columns or "market_cap" not in df_in.columns:
            raise ValueError("DataFrame input must contain 'factor_value' and 'market_cap' columns")
        work = df_in[["factor_value", "market_cap"]].copy()
        date_series = df_in["trade_date"] if "trade_date" in df_in.columns else None
        out_index = df_in.index
    else:
        if market_cap is None:
            raise TypeError("cap_neutralize() missing required argument: 'market_cap'")
        if len(factor_values) != len(market_cap):
            raise ValueError("factor_values and market_cap must have the same length")
        work = pd.DataFrame({"factor_value": factor_values.values, "market_cap": market_cap.values})
        work.index = factor_values.index
        date_series = None
        out_index = factor_values.index

    date_col = _detect_date_column(work.index)
    pos_idx = pd.RangeIndex(len(work))
    if date_series is not None:
        work_pos = work.reset_index(drop=True)
        ds_pos = pd.Series(date_series.to_numpy(), index=pos_idx)
        result = work_pos.groupby(ds_pos, group_keys=False).apply(
            lambda g: _cap_neutralize_group(g, min_obs=min_obs)
        )
        result = _flatten_groupby_result(result).reindex(pos_idx)
    elif date_col is not None:
        ds_pos = pd.Series(work.index.get_level_values(date_col).to_numpy(), index=pos_idx)
        work_pos = work.reset_index(drop=True)
        result = work_pos.groupby(ds_pos, group_keys=False).apply(
            lambda g: _cap_neutralize_group(g, min_obs=min_obs)
        )
        result = _flatten_groupby_result(result).reindex(pos_idx)
    else:
        result = _flatten_groupby_result(_cap_neutralize_group(work, min_obs=min_obs))

    return pd.Series(result.to_numpy(), index=out_index)


def neutralize(
    factor_values: pd.Series,
    df: pd.DataFrame,
    *,
    industry_col: str | None = None,
    cap_col: str | None = None,
    method: str = "demean",
    min_group_size: int = 3,
    fallback: str = "zero",
    min_obs: int = 5,
) -> pd.Series:
    """Unified neutralization wrapper.

    Args:
        factor_values: Factor values Series. Index should align with ``df``
            rows (same length and ideally same index).
        df: DataFrame containing ``trade_date``, ``stock_code``, and
            optionally the columns named by ``industry_col`` / ``cap_col``.
        industry_col: Column name for industry labels. If None, skip
            industry neutralization.
        cap_col: Column name for market-cap values. If None, skip
            cap neutralization.
        method: Industry neutralization method (see :func:`industry_neutralize`).
        min_group_size: Min stocks per industry group.
        fallback: ``"zero"`` or ``"global"`` for tiny industry groups.
        min_obs: Min valid observations for cap regression.

    Returns:
        Neutralized factor values Series.
    """
    if not industry_col and not cap_col:
        return factor_values.copy()

    if len(factor_values) != len(df):
        raise ValueError("factor_values and df must have the same number of rows")

    # Re-index df to match factor_values if possible
    if not factor_values.index.equals(df.index):
        try:
            df = df.loc[factor_values.index]
        except KeyError:
            pass  # Fall through; we'll align by position below

    result = factor_values.copy()

    if industry_col and industry_col in df.columns:
        ind = pd.Series(df[industry_col].values, index=result.index)
        result = industry_neutralize(
            result, ind, method=method, min_group_size=min_group_size, fallback=fallback
        )

    if cap_col and cap_col in df.columns:
        cap = pd.Series(df[cap_col].values, index=result.index)
        result = cap_neutralize(result, cap, min_obs=min_obs)

    return result


# ── Internal helpers ────────────────────────────────────────────────


def _detect_date_column(index: pd.Index) -> str | None:
    """Return the name of a date-like index level if present."""
    if isinstance(index, pd.MultiIndex):
        for level_name in index.names:
            if level_name is not None and "date" in str(level_name).lower():
                return level_name
    return None


def _flatten_groupby_result(result):
    """Flatten the occasional DataFrame wrapper from groupby.apply."""
    if isinstance(result, pd.DataFrame):
        if len(result) == 1:
            return result.iloc[0]
        return result.stack()
    return result


def _industry_neutralize_group(
    group: pd.DataFrame,
    *,
    method: str,
    min_group_size: int,
    fallback: str,
) -> pd.Series:
    """Neutralize a single date cross-section."""
    fv = group["factor_value"]
    ind = group["industry"]

    if method == "demean":
        return _qc_group_neutralize(fv, group=ind)

    if method == "zscore":
        out = pd.Series(np.nan, index=fv.index)
        global_mu = fv.mean()
        global_sigma = fv.std()
        for label, mask in ind.groupby(ind).groups.items():
            mask = ind == label
            n = mask.sum()
            if n < min_group_size:
                if fallback == "global" and global_sigma and global_sigma > 1e-10:
                    out.loc[mask] = (fv[mask] - global_mu) / global_sigma
                else:
                    out.loc[mask] = 0.0
                continue
            sub = fv[mask]
            mu = sub.mean()
            sigma = sub.std()
            if sigma is None or sigma < 1e-10:
                out.loc[mask] = 0.0
            else:
                out.loc[mask] = (sub - mu) / sigma
        return out

    if method == "regression":
        dummies = pd.get_dummies(ind, prefix="ind", drop_first=True)
        if dummies.empty:
            return fv
        valid = fv.notna() & dummies.notna().all(axis=1)
        if valid.sum() < min_group_size:
            return fv
        X = np.column_stack([np.ones(valid.sum()), dummies[valid].values.astype(float)])
        y = fv[valid].values.astype(float)
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            residuals = np.full(len(fv), np.nan)
            residuals[valid] = y - X @ beta
            return pd.Series(residuals, index=fv.index)
        except Exception:
            return fv

    raise ValueError(f"Unknown industry neutralization method: {method!r}")


def _cap_neutralize_group(group: pd.DataFrame, *, min_obs: int) -> pd.Series:
    """Cap-neutralize a single date cross-section."""
    fv = group["factor_value"].values.astype(float)
    cap = group["market_cap"].values.astype(float)

    with np.errstate(invalid="ignore", divide="ignore"):
        log_cap = np.where(cap > 0, np.log(cap + 1.0), np.nan)
    valid = ~(np.isnan(fv) | np.isnan(log_cap) | (log_cap == 0))
    if valid.sum() < min_obs:
        return pd.Series(fv, index=group.index)

    X = np.column_stack([np.ones(valid.sum()), log_cap[valid]])
    y = fv[valid]
    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        predicted = X @ beta
        residuals = np.full(len(fv), np.nan)
        residuals[valid] = y - predicted
        return pd.Series(residuals, index=group.index)
    except Exception:
        return pd.Series(fv, index=group.index)
