"""Long-only top-K backtest with NAV tracking.

Lifts the rebalance logic that was hand-rolled in scripts/backtest_long_only_v6
through scripts/backtest_long_only_v7 into a reusable qgrid.engine primitive.

Design contract:
    1. Caller supplies pre-computed factor values + daily stock returns.
    2. The function tracks a NAV-based long-only portfolio, rebalancing
       every `rebalance_freq` days to the top-K stocks by factor value.
    3. Transaction cost is applied as `cost_rate * turnover` on each
       rebalance (one-way; turnover = 1 - overlap / K).
    4. Benchmark is the equal-weight mean of all valid stocks per day.

The cross-factor (multi-factor IC-weighted) scoring in v6/v7 is intentionally
*not* in this module — it lives at qgrid.engine.composite (separate PR).
This module is single-factor by design; multi-factor callers should
combine factors upstream and call this once.

Differences from `monthly_rebalance_backtest`:
    - *Period vs daily*: this module tracks daily NAV, while the monthly
      module computes per-period returns. NAV tracking is more realistic
      (catches intra-period drift) but requires daily returns.
    - *Top-K vs quantile*: this module selects the top-K stocks directly,
      while the monthly module uses quantile bins (n_groups).
    - *Single leg only*: long-only is the only mode here; the monthly
      module supports both long-short and long-only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qsearch.lib._dataframe import to_wide as _to_wide

logger = logging.getLogger(__name__)


@dataclass
class LongOnlyConfig:
    """Configuration for long-only top-K backtest.

    Attributes:
        rebalance_freq: Rebalance every N trading days. 5 ≈ weekly,
                        20 ≈ monthly. Must be ≥ 1.
        top_k: Number of stocks to hold long. Must be ≥ 2.
        cost_rate: One-way transaction cost as decimal.
                   0.003 = 0.3% per side. Applied symmetrically
                   on each rebalance (entry + exit).
        min_stocks: Minimum number of valid stocks per rebalance
                    to actually execute. Below this the period is
                    skipped (no rebalance). Must be ≥ 2.
        min_rebalance_periods: Minimum number of executed rebalances
                               to compute summary metrics. Below this
                               the result still has nav but summary
                               fields return NaN. Must be ≥ 1.
    """

    rebalance_freq: int = 5
    top_k: int = 20
    cost_rate: float = 0.003
    min_stocks: int = 10
    min_rebalance_periods: int = 5

    def __post_init__(self) -> None:
        if self.rebalance_freq < 1:
            raise ValueError(f"rebalance_freq must be ≥ 1, got {self.rebalance_freq}")
        if self.top_k < 2:
            raise ValueError(f"top_k must be ≥ 2, got {self.top_k}")
        if self.cost_rate < 0 or self.cost_rate > 1:
            raise ValueError(f"cost_rate must be in [0, 1], got {self.cost_rate}")
        if self.min_stocks < 2:
            raise ValueError(f"min_stocks must be ≥ 2, got {self.min_stocks}")
        if self.min_rebalance_periods < 1:
            raise ValueError(f"min_rebalance_periods must be ≥ 1, got {self.min_rebalance_periods}")


@dataclass
class LongOnlyResult:
    """Result of a long-only NAV-tracking backtest.

    Attributes:
        nav: Series, daily NAV (starts at 1.0).
        benchmark_nav: Series, daily equal-weight benchmark NAV.
        per_rebalance: DataFrame, one row per executed rebalance.
                       Columns: date, selected_stocks, cost, turnover.
        n_rebalances: Number of executed rebalance periods.
        total_return: Cumulative portfolio return.
        total_excess: Cumulative excess return vs benchmark.
        annual_return: Annualized portfolio return (CAGR).
        annual_sharpe: Annualized Sharpe ratio (daily_std → annual).
        excess_sharpe: Annualized excess Sharpe (portfolio - benchmark).
        max_drawdown: Maximum drawdown as a negative fraction.
        avg_turnover: Mean turnover per rebalance (fraction of
                      portfolio that turned over, 0..1).
        win_rate: Fraction of trading days with positive excess.
        config: The LongOnlyConfig used.
    """

    nav: pd.Series
    benchmark_nav: pd.Series
    per_rebalance: pd.DataFrame
    n_rebalances: int
    total_return: float
    total_excess: float
    annual_return: float
    annual_sharpe: float
    excess_sharpe: float
    max_drawdown: float
    avg_turnover: float
    win_rate: float
    config: LongOnlyConfig

    def summary_dict(self) -> dict:
        """Return summary metrics as a flat dict (for logging / JSON)."""
        return {
            "n_rebalances": self.n_rebalances,
            "total_return_pct": self.total_return * 100,
            "total_excess_pct": self.total_excess * 100,
            "annual_return_pct": self.annual_return * 100,
            "annual_sharpe": self.annual_sharpe,
            "excess_sharpe": self.excess_sharpe,
            "max_drawdown_pct": self.max_drawdown * 100,
            "avg_turnover": self.avg_turnover,
            "win_rate_pct": self.win_rate * 100,
        }


def _top_k_selection(
    cross_section: pd.Series,
    top_k: int,
) -> list[str]:
    """Return the top-K stocks by factor value (NaNs dropped).

    Ties are broken by stock_code alphabetical order (stable).
    """
    valid = cross_section.dropna()
    if len(valid) < top_k:
        return []
    # Sort by factor value (desc), then by stock_code (asc) for stability
    sorted_codes = valid.sort_values(ascending=False, kind="mergesort").index.tolist()
    return sorted_codes[:top_k]


def long_only_backtest(
    factor: pd.DataFrame | pd.Series,
    daily_returns: pd.DataFrame | pd.Series,
    config: LongOnlyConfig | None = None,
) -> LongOnlyResult:
    """Run a long-only top-K NAV-tracking backtest on a single factor.

    The factor is the cross-sectional signal. `daily_returns` is the
    per-stock per-day return. On each rebalance date, the function:
        1. Selects the top-K stocks by factor value.
        2. Pays `cost_rate * turnover` on portfolio_value.
        3. Re-equal-weights positions to portfolio_value / K.

    On non-rebalance days, each position's market value drifts by its
    daily return (no cost). The portfolio NAV is the sum of all
    position values. Benchmark is the equal-weight mean of all valid
    stocks per day, compounded to NAV.

    Args:
        factor: Cross-sectional factor values. Wide
                (date × stock) or long (MultiIndex) or single-index
                Series. See `_monthly_rebalance._to_wide` for shapes.
        daily_returns: Per-stock daily returns, same shape
                       conventions as `factor`. The function uses
                       `daily_returns` directly (no precomputation
                       needed) — it expects DAILY returns, not
                       period returns.
        config: LongOnlyConfig. If None, uses defaults
                (5d rebalance, top-20, 0.3% cost).

    Returns:
        LongOnlyResult. If fewer than config.min_rebalance_periods
        rebalances were executed, summary metrics return NaN but
        nav is still populated.

    Example:
        >>> factor_wide = ...   # DataFrame, date × stock
        >>> daily_ret = factor_wide.pct_change()  # daily returns
        >>> cfg = LongOnlyConfig(rebalance_freq=5, top_k=20)
        >>> result = long_only_backtest(factor_wide, daily_ret, cfg)
        >>> print(result.summary_dict())
    """
    cfg = config or LongOnlyConfig()
    factor_wide = _to_wide(factor, "factor")
    ret_wide = _to_wide(daily_returns, "daily_returns")

    # Align on common date and stock axes.
    common_dates = factor_wide.index.intersection(ret_wide.index)
    common_stocks = factor_wide.columns.intersection(ret_wide.columns)
    if len(common_dates) < cfg.rebalance_freq + 2:
        raise ValueError(
            f"Need at least {cfg.rebalance_freq + 2} aligned dates "
            f"(got {len(common_dates)}) so that one full rebalance "
            f"period can be observed."
        )
    if cfg.top_k > len(common_stocks):
        raise ValueError(
            f"top_k={cfg.top_k} exceeds number of available stocks "
            f"({len(common_stocks)})."
        )
    if len(common_stocks) < cfg.min_stocks:
        raise ValueError(
            f"Need at least {cfg.min_stocks} aligned stocks, "
            f"got {len(common_stocks)}."
        )

    factor_wide = factor_wide.loc[common_dates, common_stocks].sort_index()
    ret_wide = ret_wide.loc[common_dates, common_stocks].sort_index()

    all_dates = factor_wide.index.tolist()
    n_dates = len(all_dates)
    rebalance_dates_set = set(all_dates[:: cfg.rebalance_freq])

    # Vectorized array lookup (avoids O(T*N) Python dict memory explosion on Full-A)
    ret_arr = ret_wide.to_numpy(dtype=np.float64, copy=False)
    stock_to_col = {s: idx for idx, s in enumerate(common_stocks)}

    # Per-day benchmark return: equal-weight mean of valid stocks
    bench_daily = ret_wide.mean(axis=1).fillna(0.0)

    # ── NAV simulation ──
    nav_hist = np.full(n_dates, np.nan)
    bm_hist = np.full(n_dates, np.nan)
    # Initialize: bm_hist[0] = 1.0 * (1 + bench_daily[d0]) — compound
    # day 0's return so the final NAV matches product over all days.
    first_bm_ret = float(bench_daily.loc[all_dates[0]]) if not pd.isna(bench_daily.loc[all_dates[0]]) else 0.0
    bm_hist[0] = 1.0 * (1.0 + first_bm_ret)
    nav_hist[0] = 1.0
    positions: dict[str, float] = {}  # stock_code -> market value
    records: list[dict] = []

    for di in range(1, n_dates):
        date = all_dates[di]

        # Carry forward positions; update by today's return
        if positions:
            row_rets = ret_arr[di]
            for sc in list(positions.keys()):
                ci = stock_to_col.get(sc)
                v = row_rets[ci] if ci is not None else np.nan
                ret = float(v) if np.isfinite(v) else 0.0
                positions[sc] *= (1.0 + ret)
            portfolio_value = sum(positions.values())
        else:
            portfolio_value = nav_hist[di - 1]

        # Rebalance on this date
        if date in rebalance_dates_set and di > 0:
            cross = factor_wide.loc[date]
            selected = _top_k_selection(cross, cfg.top_k)
            n_sel = len(selected)
            if n_sel >= cfg.min_stocks:
                new_set = set(selected)
                # Turnover: fraction of selected stocks that turned over
                if positions:
                    overlap = len(set(positions.keys()) & new_set)
                    turnover = 1.0 - overlap / max(n_sel, 1)
                else:
                    turnover = 1.0

                # Cost: one-way cost_rate * turnover
                cost = cfg.cost_rate * turnover * portfolio_value
                portfolio_value -= cost

                # Re-equal-weight across actual selected stocks (never lose NAV when n_sel < top_k)
                positions = {sc: portfolio_value / n_sel for sc in selected}

                records.append(
                    {
                        "date": date,
                        "selected_stocks": ",".join(sorted(selected)),
                        "cost": cost,
                        "turnover": turnover,
                    }
                )

        # Benchmark NAV: equal-weight return at this date
        bm_ret = float(bench_daily.loc[date]) if not pd.isna(bench_daily.loc[date]) else 0.0
        bm_hist[di] = bm_hist[di - 1] * (1.0 + bm_ret)

        nav_hist[di] = sum(positions.values()) if positions else portfolio_value

    nav_s = pd.Series(nav_hist, index=all_dates, name="nav")
    bm_s = pd.Series(bm_hist, index=all_dates, name="benchmark_nav")

    per_reb = pd.DataFrame(records).set_index("date") if records else pd.DataFrame(
        columns=["selected_stocks", "cost", "turnover"]
    )

    n_reb = len(per_reb)

    # ── Summary metrics ──
    if n_reb < cfg.min_rebalance_periods:
        logger.warning(
            "long_only_backtest: only %d rebalances executed, "
            "min_rebalance_periods=%d — summary metrics will be NaN",
            n_reb,
            cfg.min_rebalance_periods,
        )
        return LongOnlyResult(
            nav=nav_s,
            benchmark_nav=bm_s,
            per_rebalance=per_reb,
            n_rebalances=n_reb,
            total_return=float("nan"),
            total_excess=float("nan"),
            annual_return=float("nan"),
            annual_sharpe=float("nan"),
            excess_sharpe=float("nan"),
            max_drawdown=float("nan"),
            avg_turnover=float(per_reb["turnover"].mean()) if n_reb > 0 else float("nan"),
            win_rate=float("nan"),
            config=cfg,
        )

    total_return = float(nav_s.iloc[-1] - 1.0)
    total_excess = float(nav_s.iloc[-1] - bm_s.iloc[-1])

    # Annualized metrics
    if n_dates >= 2:
        actual_days = (all_dates[-1] - all_dates[0]).days
        actual_years = actual_days / 365.25
    else:
        actual_years = cfg.rebalance_freq / 252.0
    annual_return = (
        float((1 + total_return) ** (1 / max(actual_years, 0.01)) - 1)
        if (1 + total_return) > 0
        else -1.0
    )

    daily_ret_s = nav_s.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
    daily_bench_s = bm_s.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
    excess_daily = (daily_ret_s - daily_bench_s).replace([np.inf, -np.inf], np.nan).dropna()

    ret_std = float(daily_ret_s.std()) if len(daily_ret_s) > 1 else 0.0
    if len(daily_ret_s) > 1 and np.isfinite(ret_std) and ret_std > 1e-12:
        annual_sharpe = float(daily_ret_s.mean() / ret_std * np.sqrt(252))
    else:
        annual_sharpe = 0.0
    exc_std = float(excess_daily.std()) if len(excess_daily) > 1 else 0.0
    if len(excess_daily) > 1 and np.isfinite(exc_std) and exc_std > 1e-12:
        excess_sharpe = float(excess_daily.mean() / exc_std * np.sqrt(252))
    else:
        excess_sharpe = 0.0

    # Max drawdown on NAV (guard zero/non-positive peak)
    cummax = nav_s.cummax()
    safe_cummax = cummax.where(cummax > 0.0, np.nan)
    drawdown = ((nav_s - cummax) / safe_cummax).dropna()
    max_dd = float(drawdown.min()) if not drawdown.empty else 0.0

    avg_turnover = float(per_reb["turnover"].mean()) if n_reb > 0 else 0.0
    win_rate = float((excess_daily > 0).mean()) if not excess_daily.empty else 0.0

    return LongOnlyResult(
        nav=nav_s,
        benchmark_nav=bm_s,
        per_rebalance=per_reb,
        n_rebalances=n_reb,
        total_return=total_return,
        total_excess=total_excess,
        annual_return=annual_return,
        annual_sharpe=annual_sharpe,
        excess_sharpe=excess_sharpe,
        max_drawdown=max_dd,
        avg_turnover=avg_turnover,
        win_rate=win_rate,
        config=cfg,
    )
