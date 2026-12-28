"""Forward information coefficient (IC) computation.

Lifts the per-date Spearman-IC logic from scripts/backtest_v39_forward_ic_fix
and scripts/backtest_v40_forward_60d_ic into a reusable qgrid.engine primitive.

Design contract:
    1. `forward_ic()` computes the rank IC between a factor and
       forward returns at each cross-section (date), then returns
       the mean IC, IC std, IC IR, and optionally the per-date IC
       series.
    2. Input factors / returns may be wide (date × stock) or long
       (MultiIndex Series).
    3. NaN handling: drop NaN pairwise before computing Spearman.
    4. A date is skipped if fewer than `min_stocks` valid pairs
       remain after dropping NaN.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qsearch.lib._dataframe import to_wide as _to_wide

logger = logging.getLogger(__name__)


@dataclass
class ForwardICConfig:
    """Configuration for forward IC computation.

    Attributes:
        min_stocks: Minimum number of valid (factor, ret) pairs
                    per date to compute IC. Below this the date
                    is skipped. Must be ≥ 3.
        nan_policy: "drop" (default) — drop NaN pairwise before
                    computing Spearman. Only "drop" is supported.
    """

    min_stocks: int = 10
    nan_policy: str = "drop"

    def __post_init__(self) -> None:
        if self.min_stocks < 3:
            raise ValueError(f"min_stocks must be ≥ 3, got {self.min_stocks}")
        if self.nan_policy not in ("drop",):
            raise ValueError(f"nan_policy must be 'drop', got {self.nan_policy!r}")


@dataclass
class ForwardICResult:
    """Result of a forward IC computation.

    Attributes:
        per_date_ic: Series, date → rank IC (Spearman correlation).
                     Dates with < min_stocks valid pairs are omitted.
        mean_ic: Mean rank IC across all dates.
        ic_std: Standard deviation of rank IC across dates.
        ic_ir: Information ratio = mean_ic / ic_std (if ic_std > 0).
        n_dates: Number of dates where IC was computed.
        hit_rate: Fraction of dates with positive IC.
        config: The ForwardICConfig used.
    """

    per_date_ic: pd.Series
    mean_ic: float
    ic_std: float
    ic_ir: float
    n_dates: int
    hit_rate: float
    config: ForwardICConfig

    def summary_dict(self) -> dict:
        """Return summary metrics as a flat dict (for logging / JSON)."""
        return {
            "n_dates": self.n_dates,
            "mean_ic": self.mean_ic,
            "ic_std": self.ic_std,
            "ic_ir": self.ic_ir,
            "hit_rate": self.hit_rate,
        }


def forward_ic(
    factor: pd.DataFrame | pd.Series,
    forward_returns: pd.DataFrame | pd.Series,
    config: ForwardICConfig | None = None,
) -> ForwardICResult:
    """Compute the forward rank IC (Spearman correlation) of a factor.

    At each cross-section (date), the function drops NaN values from
    both factor and forward returns, then computes the Spearman
    correlation between the remaining factor values and forward
    returns. Dates with fewer than `min_stocks` valid pairs are
    skipped.

    Args:
        factor: Cross-sectional factor values. Wide
                (date × stock) or long (MultiIndex) or single-index
                Series. See `_to_wide` for accepted shapes.
        forward_returns: Forward returns, same shape conventions as
                         `factor`. Typically the per-period return
                         over the holding horizon (e.g. 5d, 20d, 60d).
        config: ForwardICConfig. If None, uses defaults
                (min_stocks=10, nan_policy="drop").

    Returns:
        ForwardICResult. If no dates have enough valid pairs,
        `per_date_ic` is empty and summary fields are NaN.

    Example:
        >>> factor_wide = ...   # DataFrame, date × stock
        >>> fwd_20d = close.pct_change(20).shift(-20)  # period return
        >>> result = forward_ic(factor_wide, fwd_20d)
        >>> print(result.summary_dict())
    """
    cfg = config or ForwardICConfig()
    factor_wide = _to_wide(factor, "factor")
    ret_wide = _to_wide(forward_returns, "forward_returns")

    # Align on common date and stock axes.
    common_dates = factor_wide.index.intersection(ret_wide.index)
    common_stocks = factor_wide.columns.intersection(ret_wide.columns)
    if len(common_dates) == 0:
        raise ValueError("No common dates between factor and forward_returns")
    if len(common_stocks) < cfg.min_stocks:
        raise ValueError(
            f"Need at least {cfg.min_stocks} aligned stocks, "
            f"got {len(common_stocks)}."
        )

    factor_wide = factor_wide.loc[common_dates, common_stocks]
    ret_wide = ret_wide.loc[common_dates, common_stocks]

    ic_records: list[tuple[pd.Timestamp, float]] = []

    for date in common_dates:
        f_cs = factor_wide.loc[date]
        r_cs = ret_wide.loc[date]
        # Pairwise drop NaN and +/-inf
        f_arr = f_cs.to_numpy(dtype=np.float64, copy=False)
        r_arr = r_cs.to_numpy(dtype=np.float64, copy=False)
        mask = np.isfinite(f_arr) & np.isfinite(r_arr)
        if int(mask.sum()) < cfg.min_stocks:
            continue
        f_valid = f_arr[mask]
        r_valid = r_arr[mask]
        if float(np.std(f_valid)) == 0.0 or float(np.std(r_valid)) == 0.0:
            continue
        try:
            ic_val, _ = spearmanr(f_valid, r_valid)
        except Exception:
            continue
        if np.isfinite(ic_val):
            ic_records.append((date, float(ic_val)))

    per_date_ic = (
        pd.Series([v for _, v in ic_records], index=[d for d, _ in ic_records], name="ic")
        if ic_records
        else pd.Series(dtype=float, name="ic")
    )

    n_dates = len(per_date_ic)
    if n_dates == 0:
        logger.warning("forward_ic: no dates had ≥ %d valid pairs — returning NaN summaries", cfg.min_stocks)
        return ForwardICResult(
            per_date_ic=per_date_ic,
            mean_ic=float("nan"),
            ic_std=float("nan"),
            ic_ir=float("nan"),
            n_dates=0,
            hit_rate=float("nan"),
            config=cfg,
        )

    mean_ic = float(per_date_ic.mean())
    ic_std = float(per_date_ic.std(ddof=1)) if n_dates > 1 else 0.0
    ic_ir = mean_ic / ic_std if ic_std > 0 else 0.0
    hit_rate = float((per_date_ic > 0).mean())

    return ForwardICResult(
        per_date_ic=per_date_ic,
        mean_ic=mean_ic,
        ic_std=ic_std,
        ic_ir=ic_ir,
        n_dates=n_dates,
        hit_rate=hit_rate,
        config=cfg,
    )
