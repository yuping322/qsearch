"""qgrid.portfolio — multi-factor composition primitives.

Lifts the cross-factor IC-weighted scoring from scripts/backtest_v36_monthly_uncorrelated
and the percentile-rank averaging from scripts/build_v27_aplus into reusable
qgrid.portfolio primitives.

Design contract:
    1. `compose_factors()` combines multiple factor DataFrames into a
       single composite factor using one of two methods:
         - "equal_weight": average of cross-sectional percentile ranks
         - "ic_weighted": weighted average of rank-based z-scores,
                          weights supplied by the caller (e.g. ICs)
    2. Input factors may be wide (date × stock) or long (MultiIndex Series).
    3. Optional exponential smoothing across rebalance dates.

The cross-factor IC-weighted scoring in v36 is intentionally *not* in this
module — it lives at qgrid.engine.composite (separate PR). This module
provides the lower-level "combine N factors → 1 composite" primitive.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from qsearch.lib._dataframe import to_wide as _to_wide

logger = logging.getLogger(__name__)


@dataclass
class ComposeConfig:
    """Configuration for multi-factor composition.

    Attributes:
        method: "equal_weight" or "ic_weighted". Default is
                "equal_weight" (simpler, no IC needed).
        min_stocks_per_date: Minimum number of valid (non-NaN) stocks
                             per date to emit a composite value.
                             Below this, the date is skipped.
                             Must be ≥ 1.
        smoothing: Exponential smoothing factor for the composite
                   across consecutive dates. 0.0 = no smoothing
                   (default). 0.5 = half new + half old. Must be
                   in [0, 1).
        nan_fill: Value to use for NaN in the percentile rank of a
                  single factor. Default 0.5 (mid-rank). This is
                  a neutral default; the caller can override.
    """

    method: str = "equal_weight"
    min_stocks_per_date: int = 10
    smoothing: float = 0.0
    nan_fill: float = 0.5

    def __post_init__(self) -> None:
        if self.method not in ("equal_weight", "ic_weighted"):
            raise ValueError(
                f"method must be 'equal_weight' or 'ic_weighted', got {self.method!r}"
            )
        if self.min_stocks_per_date < 1:
            raise ValueError(f"min_stocks_per_date must be ≥ 1, got {self.min_stocks_per_date}")
        if self.smoothing < 0 or self.smoothing >= 1:
            raise ValueError(f"smoothing must be in [0, 1), got {self.smoothing}")


@dataclass
class ComposeResult:
    """Result of a multi-factor composition.

    Attributes:
        composite: Wide DataFrame (date × stock) of composite factor values.
                   Same shape conventions as the input factors.
        method: The composition method used.
        n_factors: Number of input factors.
        n_dates: Number of dates in the output (may be < input if some
                 dates had < min_stocks_per_date valid values).
        config: The ComposeConfig used.
    """

    composite: pd.DataFrame
    method: str
    n_factors: int
    n_dates: int
    config: ComposeConfig


def _cross_sectional_percentile(
    cs: pd.Series,
    nan_fill: float,
) -> pd.Series:
    """Convert a cross-section to percentile rank in [0, 1]."""
    return cs.rank(pct=True).fillna(nan_fill)


def _cross_sectional_zscore(
    cs: pd.Series,
    nan_fill: float = 0.0,
) -> pd.Series:
    """Convert a cross-section to a z-score (mean 0, std 1).

    NaN values are filled with `nan_fill` (default 0.0).
    """
    valid = cs.dropna()
    if len(valid) < 2:
        return pd.Series(nan_fill, index=cs.index)
    mu = valid.mean()
    sd = valid.std()
    if sd == 0 or pd.isna(sd):
        return pd.Series(nan_fill, index=cs.index)
    return ((cs - mu) / sd).fillna(nan_fill)


def _validate_weights(
    weights: dict[str, float],
    factor_names: list[str],
) -> dict[str, float]:
    """Validate and normalize IC weights.

    - All factor names must appear in weights
    - Weights must be non-negative
    - Weights are normalized to sum to 1
    """
    missing = [n for n in factor_names if n not in weights]
    if missing:
        raise ValueError(f"weights missing for factors: {missing}")
    extra = [n for n in weights if n not in factor_names]
    if extra:
        raise ValueError(f"weights has unknown factors: {extra}")
    clipped = {n: max(0.0, float(weights[n])) for n in factor_names}
    total = sum(clipped.values())
    if total <= 0:
        raise ValueError("weights sum must be > 0 after clipping negatives")
    return {n: w / total for n, w in clipped.items()}


def compose_factors(
    factors: dict[str, pd.DataFrame | pd.Series],
    weights: Optional[dict[str, float]] = None,
    config: Optional[ComposeConfig] = None,
) -> ComposeResult:
    """Combine multiple factors into a single composite factor.

    Equal-weight method: at each date, average the cross-sectional
    percentile ranks of all valid factors. Stocks with NaN in a
    particular factor get `nan_fill` (default 0.5 = mid-rank) for
    that factor.

    IC-weighted method: at each date, compute the cross-sectional
    z-score of each factor and take a weighted average, where
    weights come from the `weights` argument (e.g. IC values from
    a recent window). Stocks with NaN get 0 for that factor.

    Args:
        factors: Dict mapping factor_name -> DataFrame/Series. Each
                 factor has shape (date, stock). See `_to_wide` for
                 accepted input shapes.
        weights: Required for method="ic_weighted", ignored for
                 method="equal_weight". Maps factor_name -> weight.
                 Weights are non-negative and normalized to sum to 1.
                 A weight of 0 effectively excludes a factor.
        config: ComposeConfig. If None, uses defaults
                (equal_weight, no smoothing, mid-rank NaN fill).

    Returns:
        ComposeResult. The `.composite` is a wide DataFrame with the
        same date index as the union of input factor dates (intersection
        is also used — see below). NaN in the composite means that date
        was skipped due to insufficient valid stocks.

    Raises:
        ValueError: If `factors` is empty, if shape mismatches prevent
                    alignment, if `weights` is missing for IC-weighted
                    method, or if any config validation fails.

    Example:
        >>> f1 = ...   # DataFrame, momentum factor
        >>> f2 = ...   # DataFrame, value factor
        >>> cfg = ComposeConfig(method="equal_weight")
        >>> result = compose_factors({"mom": f1, "val": f2}, config=cfg)
        >>> result.composite  # DataFrame, equal-weight composite
    """
    cfg = config or ComposeConfig()

    if not factors:
        raise ValueError("factors dict must be non-empty")

    if cfg.method == "ic_weighted" and weights is None:
        raise ValueError("weights argument is required for method='ic_weighted'")

    # Coerce all factors to wide DataFrames
    wide: dict[str, pd.DataFrame] = {
        name: _to_wide(f, f"factor[{name}]") for name, f in factors.items()
    }
    factor_names = list(wide.keys())

    # Compute common stock axis (intersection)
    common_stocks: Optional[pd.Index] = None
    for f in wide.values():
        if common_stocks is None:
            common_stocks = f.columns
        else:
            common_stocks = common_stocks.intersection(f.columns)
    if common_stocks is None or len(common_stocks) < cfg.min_stocks_per_date:
        raise ValueError(
            f"Need at least {cfg.min_stocks_per_date} common stocks, "
            f"got {len(common_stocks) if common_stocks is not None else 0}."
        )

    # Compute common date axis (intersection)
    common_dates: Optional[pd.Index] = None
    for f in wide.values():
        if common_dates is None:
            common_dates = f.index
        else:
            common_dates = common_dates.intersection(f.index)
    if common_dates is None or len(common_dates) == 0:
        raise ValueError("No common dates across input factors")

    # Validate IC weights (if used)
    norm_weights: Optional[dict[str, float]] = None
    if cfg.method == "ic_weighted":
        norm_weights = _validate_weights(weights, factor_names)  # type: ignore[arg-type]

    # Build composite
    composite = pd.DataFrame(
        np.nan, index=common_dates, columns=common_stocks, dtype=float
    )
    prev_composite: Optional[pd.Series] = None

    for date in common_dates:
        if cfg.method == "equal_weight":
            total = pd.Series(0.0, index=common_stocks)
            n_valid = 0
            for name, f in wide.items():
                cs = f.loc[date, common_stocks]
                total = total.add(_cross_sectional_percentile(cs, cfg.nan_fill), fill_value=0.0)
                n_valid += 1
            if n_valid == 0:
                continue
            comp_cs = total / n_valid
        else:  # "ic_weighted"
            assert norm_weights is not None
            total = pd.Series(0.0, index=common_stocks)
            for name, f in wide.items():
                cs = f.loc[date, common_stocks]
                z = _cross_sectional_zscore(cs, nan_fill=0.0)
                total = total.add(z * norm_weights[name], fill_value=0.0)
            comp_cs = total

        # Apply smoothing (exponential across dates)
        if cfg.smoothing > 0 and prev_composite is not None:
            pc = prev_composite.reindex(comp_cs.index, fill_value=cfg.nan_fill)
            comp_cs = comp_cs * cfg.smoothing + pc * (1.0 - cfg.smoothing)

        # Check min_stocks_per_date
        n_valid_stocks = comp_cs.notna().sum()
        if n_valid_stocks < cfg.min_stocks_per_date:
            continue

        composite.loc[date] = comp_cs
        prev_composite = comp_cs.copy()

    return ComposeResult(
        composite=composite,
        method=cfg.method,
        n_factors=len(factor_names),
        n_dates=int(composite.notna().any(axis=1).sum()),
        config=cfg,
    )
