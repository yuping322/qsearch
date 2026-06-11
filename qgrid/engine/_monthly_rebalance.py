"""Monthly / periodic rebalance backtest — single-factor long-short.

Lifts the rebalance logic that was hand-rolled in scripts/backtest_v36_*
through scripts/backtest_v55_* into a reusable qgrid.engine primitive.

Design contract (kept narrow so users compose higher-level flows):
    1. Caller supplies pre-computed factor values + forward returns.
    2. The function handles rebalance scheduling, cross-sectional
       sorting, cost drag, and metric computation.
    3. Long-only mode skips the short leg; benchmark is always the
       equal-weight mean of all stocks in the cross-section.

Source-of-truth (per the 2026-06-11 scripts/ audit):
    - backtest_v36_monthly_uncorrelated.py (20d monthly + uncorrelated)
    - backtest_v45_monthly.py (30d monthly + IC/DB hybrid)
    - backtest_v49_weekly.py (5d weekly variant)
    - backtest_v51_crosspool_weekly.py (cross-pool weekly)
    - backtest_v55_final.py (orphan output — see CLAUDE.md, source lost)

The cross-factor (multi-factor IC-weighted) scoring in v36 is intentionally
*not* in this module — it lives at qgrid.engine.composite (separate PR).
This module is single-factor by design; multi-factor callers should
combine factors upstream and call this once.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RebalanceConfig:
    """Configuration for periodic rebalance backtest.

    Attributes:
        rebalance_freq: Rebalance every N trading days. 20 ≈ monthly,
                        5 ≈ weekly, 60 ≈ quarterly. Must be ≥ 1.
        n_groups: Number of quantile groups for cross-sectional sort.
                  Top group = long leg, bottom group = short leg
                  (unless long_only). Must be ≥ 2.
        long_only: If True, only the top group is held (no short leg).
                   If False, equal-weight long top + short bottom.
        cost_rate: One-way transaction cost as decimal.
                   0.003 = 0.3% per side. Applied symmetrically
                   on each rebalance (entry + exit).
        min_stocks: Minimum number of valid stocks per rebalance
                    to actually execute. Below this the period is
                    skipped (no return recorded). Must be ≥ 5.
        min_rebalance_periods: Minimum number of executed rebalances
                               to compute summary metrics. Below this
                               the result still has per_rebalance but
                               summary fields return NaN. Must be ≥ 1.
    """

    rebalance_freq: int = 20
    n_groups: int = 5
    long_only: bool = False
    cost_rate: float = 0.003
    min_stocks: int = 10
    min_rebalance_periods: int = 5

    def __post_init__(self) -> None:
        if self.rebalance_freq < 1:
            raise ValueError(f"rebalance_freq must be ≥ 1, got {self.rebalance_freq}")
        if self.n_groups < 2:
            raise ValueError(f"n_groups must be ≥ 2, got {self.n_groups}")
        if self.cost_rate < 0 or self.cost_rate > 1:
            raise ValueError(f"cost_rate must be in [0, 1], got {self.cost_rate}")
        if self.min_stocks < 1:
            raise ValueError(f"min_stocks must be ≥ 1, got {self.min_stocks}")
        if self.min_rebalance_periods < 1:
            raise ValueError(f"min_rebalance_periods must be ≥ 1, got {self.min_rebalance_periods}")


@dataclass
class RebalanceResult:
    """Result of a periodic rebalance backtest.

    All summary metrics are computed from `excess_returns` (the
    per-period excess return net of transaction costs). The
    portfolio and benchmark return series are the raw per-period
    returns before costs; their difference minus cost = excess_returns.

    Attributes:
        per_rebalance: DataFrame, one row per executed rebalance.
                       Columns: date, portfolio_return, benchmark_return,
                       excess_gross, excess_net, turnover, n_stocks.
        portfolio_returns: Series, period-end date → portfolio return.
        benchmark_returns: Series, period-end date → benchmark return.
        excess_returns: Series, period-end date → excess return (net).
        n_rebalances: Number of executed rebalance periods.
        total_return: Cumulative portfolio return.
        total_excess: Cumulative excess return (net of costs).
        annual_return: Annualized portfolio return (CAGR).
        annual_sharpe: Annualized Sharpe ratio (period_std → annual).
        max_drawdown: Maximum drawdown as a negative fraction.
        avg_turnover: Mean turnover per rebalance (fraction of
                      portfolio that turned over, 0..1).
        win_rate: Fraction of periods with positive excess_net.
        config: The RebalanceConfig used.
    """

    per_rebalance: pd.DataFrame
    portfolio_returns: pd.Series
    benchmark_returns: pd.Series
    excess_returns: pd.Series
    n_rebalances: int
    total_return: float
    total_excess: float
    annual_return: float
    annual_sharpe: float
    max_drawdown: float
    avg_turnover: float
    win_rate: float
    config: RebalanceConfig

    def summary_dict(self) -> dict:
        """Return summary metrics as a flat dict (for logging / JSON)."""
        return {
            "n_rebalances": self.n_rebalances,
            "total_return_pct": self.total_return * 100,
            "total_excess_pct": self.total_excess * 100,
            "annual_return_pct": self.annual_return * 100,
            "annual_sharpe": self.annual_sharpe,
            "max_drawdown_pct": self.max_drawdown * 100,
            "avg_turnover": self.avg_turnover,
            "win_rate_pct": self.win_rate * 100,
        }


def _to_wide(
    x: pd.DataFrame | pd.Series,
    name_hint: str = "value",
) -> pd.DataFrame:
    """Coerce a long/wide factor/returns input to a wide DataFrame.

    Accepts:
        - DataFrame wide: index=trade_date, columns=stock_code
        - Series MultiIndex (trade_date, stock_code): unstacked
        - DataFrame long: columns include trade_date + stock_code + value

    Returns a DataFrame with DatetimeIndex (sorted) and stock_code columns.
    """
    if isinstance(x, pd.DataFrame):
        if {"trade_date", "stock_code"}.issubset(x.columns):
            # Long format → pivot to wide
            return x.pivot(index="trade_date", columns="stock_code", values=x.columns.difference(["trade_date", "stock_code"])[0])
        # Assume already wide
        out = x.copy()
        if not isinstance(out.index, pd.DatetimeIndex):
            try:
                out.index = pd.to_datetime(out.index)
            except Exception as e:
                raise ValueError(f"{name_hint}: cannot convert index to DatetimeIndex: {e}")
        return out.sort_index()

    if isinstance(x, pd.Series):
        if isinstance(x.index, pd.MultiIndex) and x.index.names == ["trade_date", "stock_code"]:
            return x.unstack("stock_code").sort_index()
        # Single index assumed to be trade_date
        if not isinstance(x.index, pd.DatetimeIndex):
            try:
                x.index = pd.to_datetime(x.index)
            except Exception as e:
                raise ValueError(f"{name_hint}: cannot convert Series index to DatetimeIndex: {e}")
        return x.to_frame(name_hint).sort_index()

    raise TypeError(f"{name_hint}: expected DataFrame or Series, got {type(x)}")


def _select_groups(
    cross_section: pd.Series,
    n_groups: int,
    long_only: bool,
) -> tuple[list[str], list[str]]:
    """Return (long_stocks, short_stocks) by quantile rank.

    `cross_section` is a single-date factor series indexed by stock_code.
    NaNs are dropped before sorting.
    """
    valid = cross_section.dropna()
    if len(valid) < n_groups:
        return [], []

    try:
        ranks = valid.rank(method="first")
    except Exception:
        ranks = valid.rank()
    bins = pd.qcut(ranks, q=n_groups, labels=False, duplicates="drop")

    if bins.nunique() < 2:
        # All stocks in same bin — degenerate, return top-half long
        sorted_codes = valid.sort_values(ascending=False).index.tolist()
        half = max(1, len(sorted_codes) // 2)
        return sorted_codes[:half], []

    top_label = int(bins.max())
    bottom_label = int(bins.min())
    long_stocks = valid.index[bins == top_label].tolist()
    short_stocks = [] if long_only else valid.index[bins == bottom_label].tolist()
    return long_stocks, short_stocks


def monthly_rebalance_backtest(
    factor: pd.DataFrame | pd.Series,
    forward_returns: pd.DataFrame | pd.Series,
    config: RebalanceConfig | None = None,
) -> RebalanceResult:
    """Run a periodic rebalance long-short backtest on a single factor.

    The factor and forward_returns must align on dates and stocks.
    `forward_returns` should be the per-period return, where one
    period = `config.rebalance_freq` trading days. If your returns
    are daily, precompute period returns upstream (e.g.
    `df.groupby(level=1).pct_change(rebalance_freq)` or similar).

    Args:
        factor: Cross-sectional factor values. Wide
                (date × stock) or long (MultiIndex) or single-index
                Series. See module docstring for accepted shapes.
        forward_returns: Forward per-period returns, same shape
                        conventions as `factor`. The return over one
                        rebalance period (= rebalance_freq trading
                        days), not daily.
        config: RebalanceConfig. If None, uses defaults
                (monthly 20d, long-short 5 groups, 0.3% cost).

    Returns:
        RebalanceResult. If fewer than config.min_rebalance_periods
        rebalances were executed, summary metrics return NaN but
        per_rebalance is still populated.

    Example:
        >>> factor_wide = ...    # DataFrame, date × stock
        >>> period_ret = factor_wide.pct_change(20).shift(-20)
        >>> cfg = RebalanceConfig(rebalance_freq=20, long_only=True)
        >>> result = monthly_rebalance_backtest(factor_wide, period_ret, cfg)
        >>> print(result.summary_dict())
    """
    cfg = config or RebalanceConfig()
    factor_wide = _to_wide(factor, "factor")
    ret_wide = _to_wide(forward_returns, "forward_returns")

    # Align on common date and stock axes.
    # We need at least rebalance_freq+1 dates so that one rebalance
    # transition (date[i] → date[i+rebalance_freq]) is possible.
    common_dates = factor_wide.index.intersection(ret_wide.index)
    common_stocks = factor_wide.columns.intersection(ret_wide.columns)
    if len(common_dates) < cfg.rebalance_freq + 2:
        raise ValueError(
            f"Need at least {cfg.rebalance_freq + 2} aligned dates "
            f"(got {len(common_dates)}) so that one full rebalance "
            f"period can be observed. Check factor/returns alignment."
        )
    if len(common_stocks) < cfg.min_stocks:
        raise ValueError(
            f"Need at least {cfg.min_stocks} aligned stocks, "
            f"got {len(common_stocks)}."
        )

    factor_wide = factor_wide.loc[common_dates, common_stocks]
    ret_wide = ret_wide.loc[common_dates, common_stocks]

    # Build rebalance schedule: dates[0::rebalance_freq]
    # We execute on the i-th date in the schedule, hold until the (i+1)-th.
    reb_dates = common_dates[:: cfg.rebalance_freq].tolist()
    if len(reb_dates) < 2:
        raise ValueError(
            f"Need at least 2 rebalance dates, got {len(reb_dates)}. "
            f"Increase date range or decrease rebalance_freq."
        )

    records: list[dict] = []
    prev_stocks: set[str] = set()

    for i in range(len(reb_dates) - 1):
        exec_date = reb_dates[i]
        next_date = reb_dates[i + 1]

        cross = factor_wide.loc[exec_date]
        if cross.isna().all():
            continue

        long_stocks, short_stocks = _select_groups(cross, cfg.n_groups, cfg.long_only)
        n_long = len(long_stocks)
        if n_long < cfg.min_stocks:
            continue
        n_short = len(short_stocks)
        if not cfg.long_only and n_short < cfg.min_stocks:
            continue

        # Period returns for each leg
        long_ret_series = ret_wide.loc[next_date, long_stocks].dropna()
        if len(long_ret_series) < cfg.min_stocks * 0.5:
            continue
        long_ret = float(long_ret_series.mean()) if not cfg.long_only or True else 0.0
        # Equal-weight long: average of long leg
        long_ret = float(long_ret_series.mean()) if not long_ret_series.empty else 0.0

        if cfg.long_only:
            port_ret = long_ret
        else:
            short_ret_series = ret_wide.loc[next_date, short_stocks].dropna()
            if len(short_ret_series) < cfg.min_stocks * 0.5:
                continue
            short_ret = float(short_ret_series.mean())
            # Long-short: equal-weight long minus equal-weight short
            port_ret = (long_ret + short_ret) / 2.0

        # Benchmark: equal-weight mean of all valid stocks
        bench_series = ret_wide.loc[next_date].dropna()
        bench_ret = float(bench_series.mean()) if not bench_series.empty else 0.0

        # Turnover: fraction of long leg that changed (symmetric on both legs)
        curr_stocks = set(long_stocks) | set(short_stocks)
        if prev_stocks:
            n_exited = len(prev_stocks - curr_stocks)
            n_entered = len(curr_stocks - prev_stocks)
            total_leg = len(curr_stocks) if curr_stocks else 1
            turnover = (n_exited + n_entered) / (2 * total_leg)
        else:
            turnover = 1.0  # first rebalance: full turnover

        # Cost: 2 sides × cost_rate × turnover
        cost = cfg.cost_rate * 2.0 * turnover

        excess_gross = port_ret - bench_ret
        excess_net = excess_gross - cost

        records.append(
            {
                "date": next_date,
                "portfolio_return": port_ret,
                "benchmark_return": bench_ret,
                "excess_gross": excess_gross,
                "excess_net": excess_net,
                "turnover": turnover,
                "n_stocks": len(curr_stocks),
                "cost": cost,
            }
        )
        prev_stocks = curr_stocks

    per_reb = pd.DataFrame(records).set_index("date") if records else pd.DataFrame(
        columns=[
            "portfolio_return",
            "benchmark_return",
            "excess_gross",
            "excess_net",
            "turnover",
            "n_stocks",
            "cost",
        ]
    )

    port_ret_s = per_reb["portfolio_return"] if not per_reb.empty else pd.Series(dtype=float)
    bench_ret_s = per_reb["benchmark_return"] if not per_reb.empty else pd.Series(dtype=float)
    excess_s = per_reb["excess_net"] if not per_reb.empty else pd.Series(dtype=float)

    n_reb = len(per_reb)
    if n_reb < cfg.min_rebalance_periods:
        logger.warning(
            "monthly_rebalance_backtest: only %d rebalances executed, "
            "min_rebalance_periods=%d — summary metrics will be NaN",
            n_reb,
            cfg.min_rebalance_periods,
        )
        return RebalanceResult(
            per_rebalance=per_reb,
            portfolio_returns=port_ret_s,
            benchmark_returns=bench_ret_s,
            excess_returns=excess_s,
            n_rebalances=n_reb,
            total_return=float("nan"),
            total_excess=float("nan"),
            annual_return=float("nan"),
            annual_sharpe=float("nan"),
            max_drawdown=float("nan"),
            avg_turnover=float(per_reb["turnover"].mean()) if n_reb > 0 else float("nan"),
            win_rate=float((excess_s > 0).mean()) if n_reb > 0 else float("nan"),
            config=cfg,
        )

    # Total cumulative
    total_return = float((1 + port_ret_s).prod() - 1) if not port_ret_s.empty else 0.0
    total_excess = float((1 + excess_s).prod() - 1) if not excess_s.empty else 0.0

    # Annualized metrics
    # Convert period-frequency to annual: annualization_factor = 252 / rebalance_freq
    # But use actual date gaps from per_reb.index for robustness
    if n_reb >= 2:
        actual_days = (per_reb.index[-1] - per_reb.index[0]).days
        actual_years = actual_days / 365.25
    else:
        actual_years = cfg.rebalance_freq / 252.0
    annual_return = float((1 + total_return) ** (1 / max(actual_years, 0.01)) - 1)

    period_std = float(excess_s.std(ddof=1)) if n_reb > 1 else 0.0
    if period_std > 0 and actual_years > 0:
        # Sharpe over the rebalance periods, annualized
        annual_sharpe = float(excess_s.mean() / period_std * np.sqrt(n_reb / max(actual_years, 0.01)))
    else:
        annual_sharpe = 0.0

    # Max drawdown on the cumulative excess return
    cum = (1 + excess_s).cumprod()
    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    max_dd = float(drawdown.min()) if not drawdown.empty else 0.0

    avg_turnover = float(per_reb["turnover"].mean())
    win_rate = float((excess_s > 0).mean())

    return RebalanceResult(
        per_rebalance=per_reb,
        portfolio_returns=port_ret_s,
        benchmark_returns=bench_ret_s,
        excess_returns=excess_s,
        n_rebalances=n_reb,
        total_return=total_return,
        total_excess=total_excess,
        annual_return=annual_return,
        annual_sharpe=annual_sharpe,
        max_drawdown=max_dd,
        avg_turnover=avg_turnover,
        win_rate=win_rate,
        config=cfg,
    )
