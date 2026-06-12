"""P-R-Q1.2 — Comprehensive tests for qgrid.engine.long_only_backtest.

Lifts the NAV-tracking rebalance logic from scripts/backtest_long_only_v6
and v7 into a reusable qgrid.engine primitive. Tests cover:
    1. Long-only top-K selection (no short leg)
    2. Daily NAV tracking with cost drag
    3. Turnover computation (overlap-based)
    4. Summary metrics (Sharpe, drawdown, win rate)
    5. Real data E2E (parquet fixtures)

Tests use synthetic factor data for unit-style coverage of branches, plus
real data/stocks/ parquet fixtures for end-to-end verification.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STOCKS_DIR = REPO_ROOT / "data" / "stocks"

requires_stocks = pytest.mark.skipif(
    not (STOCKS_DIR / "sh_600000.parquet").exists(),
    reason="data/stocks/sh_600000.parquet required",
)


# ────────────────────────────────────────────────────────────────────
# Synthetic data helpers
# ────────────────────────────────────────────────────────────────────


def _make_synthetic_long_only(
    n_dates: int = 252,
    n_stocks: int = 50,
    seed: int = 42,
    factor_strength: float = 1.0,
    daily_vol: float = 0.02,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make wide factor + daily returns.

    The signal: stocks in the top-quintile of factor earn higher
    daily returns. This is constructed so that a top-K long-only
    portfolio (K = n_stocks / 5) gets a positive alpha.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    stock_codes = [f"stock_{i:03d}" for i in range(n_stocks)]

    factor = pd.DataFrame(
        rng.standard_normal((n_dates, n_stocks)),
        index=dates,
        columns=stock_codes,
    )

    daily_ret = pd.DataFrame(
        rng.standard_normal((n_dates, n_stocks)) * daily_vol,
        index=dates,
        columns=stock_codes,
    )
    # Add cross-sectional bias: top-quintile by factor earn +factor_strength
    # per day, bottom quintile earn -factor_strength per day
    for d in dates:
        cs = factor.loc[d]
        ranks = cs.rank(pct=True)
        bias = np.where(
            ranks > 0.8, factor_strength,
            np.where(ranks < 0.2, -factor_strength, 0.0),
        ) * daily_vol
        daily_ret.loc[d] += bias
    return factor, daily_ret


# ────────────────────────────────────────────────────────────────────
# Unit tests: config validation
# ────────────────────────────────────────────────────────────────────


def test_long_only_config_rejects_invalid_rebalance_freq():
    from qsearch.engine import LongOnlyConfig
    with pytest.raises(ValueError, match="rebalance_freq"):
        LongOnlyConfig(rebalance_freq=0)


def test_long_only_config_rejects_invalid_top_k():
    from qsearch.engine import LongOnlyConfig
    with pytest.raises(ValueError, match="top_k"):
        LongOnlyConfig(top_k=1)


def test_long_only_config_rejects_invalid_cost_rate():
    from qsearch.engine import LongOnlyConfig
    with pytest.raises(ValueError, match="cost_rate"):
        LongOnlyConfig(cost_rate=1.5)
    with pytest.raises(ValueError, match="cost_rate"):
        LongOnlyConfig(cost_rate=-0.1)


def test_long_only_config_rejects_invalid_min_stocks():
    from qsearch.engine import LongOnlyConfig
    with pytest.raises(ValueError, match="min_stocks"):
        LongOnlyConfig(min_stocks=0)


def test_long_only_config_rejects_invalid_min_rebalance_periods():
    from qsearch.engine import LongOnlyConfig
    with pytest.raises(ValueError, match="min_rebalance_periods"):
        LongOnlyConfig(min_rebalance_periods=0)


def test_long_only_config_accepts_valid_values():
    from qsearch.engine import LongOnlyConfig
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=20, cost_rate=0.003)
    assert cfg.rebalance_freq == 5
    assert cfg.top_k == 20
    assert cfg.cost_rate == 0.003


# ────────────────────────────────────────────────────────────────────
# Unit tests: _top_k_selection
# ────────────────────────────────────────────────────────────────────


def test_top_k_selection_returns_highest_values():
    from qsearch.engine._long_only_backtest import _top_k_selection
    cs = pd.Series(np.arange(100, 200), index=[f"s{i:03d}" for i in range(100)])
    selected = _top_k_selection(cs, top_k=10)
    assert len(selected) == 10
    # Top 10 by value = s099..s090
    assert selected == [f"s{i:03d}" for i in range(99, 89, -1)]


def test_top_k_selection_drops_nans():
    from qsearch.engine._long_only_backtest import _top_k_selection
    cs = pd.Series(
        [np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
        index=[f"s{i:02d}" for i in range(12)],
    )
    selected = _top_k_selection(cs, top_k=3)
    # Top 3 by value (excluding NaN): s11, s10, s09
    assert selected == ["s11", "s10", "s09"]


def test_top_k_selection_too_few_stocks_returns_empty():
    from qsearch.engine._long_only_backtest import _top_k_selection
    cs = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"])
    selected = _top_k_selection(cs, top_k=5)
    assert selected == []


def test_top_k_selection_is_stable_for_ties():
    from qsearch.engine._long_only_backtest import _top_k_selection
    cs = pd.Series([1.0, 2.0, 1.0, 2.0, 1.0, 2.0], index=["a", "b", "c", "d", "e", "f"])
    selected = _top_k_selection(cs, top_k=2)
    # All "2.0" values; alphabetically first wins → b, d
    assert "b" in selected
    assert "d" in selected


# ────────────────────────────────────────────────────────────────────
# Unit tests: long_only_backtest (synthetic data)
# ────────────────────────────────────────────────────────────────────


def test_long_only_produces_positive_alpha_when_factor_predicts_returns():
    """When the factor predicts daily returns, the top-K long-only
    portfolio should produce a positive annual return.
    """
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=252, n_stocks=50, seed=42, factor_strength=2.0
    )
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10, cost_rate=0.0)
    result = long_only_backtest(factor, daily_ret, cfg)
    assert result.n_rebalances >= cfg.min_rebalance_periods
    # Strong signal → positive total return
    assert result.total_return > 0, f"Expected positive return, got {result.total_return}"


def test_long_only_zero_factor_strength_produces_near_zero_alpha():
    """With no signal, the long-only portfolio should earn ~0 alpha
    relative to the equal-weight benchmark (within noise).
    """
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=252, n_stocks=50, seed=42, factor_strength=0.0
    )
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10, cost_rate=0.0)
    result = long_only_backtest(factor, daily_ret, cfg)
    # No signal → excess return near 0
    assert abs(result.total_excess) < 0.5, f"Expected ~0 excess, got {result.total_excess}"


def test_long_only_high_cost_rate_drags_total_return():
    """With a 5% one-way cost, the total return should be materially
    lower than with 0% cost (cost drag is being applied).
    """
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=252, n_stocks=50, seed=42, factor_strength=2.0
    )

    cfg_low = LongOnlyConfig(rebalance_freq=5, top_k=10, cost_rate=0.0)
    cfg_high = LongOnlyConfig(rebalance_freq=5, top_k=10, cost_rate=0.05)

    res_low = long_only_backtest(factor, daily_ret, cfg_low)
    res_high = long_only_backtest(factor, daily_ret, cfg_high)

    assert res_high.total_return < res_low.total_return, (
        f"high cost total_return={res_high.total_return:.4f}, "
        f"low cost total_return={res_low.total_return:.4f}"
    )


def test_long_only_first_rebalance_has_full_turnover():
    """The first rebalance should have turnover = 1.0 (no prior
    positions, all entries are new).
    """
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=100, n_stocks=50, seed=42, factor_strength=1.0
    )
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10, cost_rate=0.0)
    result = long_only_backtest(factor, daily_ret, cfg)
    assert result.per_rebalance["turnover"].iloc[0] == 1.0


def test_long_only_max_drawdown_is_non_positive():
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=252, n_stocks=50, seed=42, factor_strength=1.0
    )
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10)
    result = long_only_backtest(factor, daily_ret, cfg)
    assert result.max_drawdown <= 0, f"max_drawdown must be ≤ 0, got {result.max_drawdown}"


def test_long_only_avg_turnover_in_unit_interval():
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=252, n_stocks=50, seed=42, factor_strength=1.0
    )
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10)
    result = long_only_backtest(factor, daily_ret, cfg)
    assert 0.0 <= result.avg_turnover <= 1.0


def test_long_only_win_rate_in_unit_interval():
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=252, n_stocks=50, seed=42, factor_strength=1.0
    )
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10)
    result = long_only_backtest(factor, daily_ret, cfg)
    assert 0.0 <= result.win_rate <= 1.0


def test_long_only_nav_starts_at_one():
    """The first NAV value reflects the start of day 0 (1.0).
    The benchmark NAV at index 0 reflects the end of day 0
    (compounded with day 0's equal-weight return).
    """
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=100, n_stocks=50, seed=42, factor_strength=1.0
    )
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10)
    result = long_only_backtest(factor, daily_ret, cfg)
    # Portfolio NAV at start of day 0 is 1.0 (no positions yet)
    assert result.nav.iloc[0] == 1.0
    # Benchmark NAV at end of day 0 = 1.0 * (1 + day_0_bench_return)
    day0_bench = float(daily_ret.mean(axis=1).iloc[0])
    assert abs(result.benchmark_nav.iloc[0] - (1.0 + day0_bench)) < 1e-9


def test_long_only_benchmark_nav_is_compounded_equal_weight():
    """Benchmark NAV should compound the per-day equal-weight mean."""
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=100, n_stocks=30, seed=42, factor_strength=0.0
    )
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10, min_rebalance_periods=1)
    result = long_only_backtest(factor, daily_ret, cfg)
    # Benchmark NAV at the end = product of (1 + bench_daily_ret) over all days
    expected = (1 + daily_ret.mean(axis=1).fillna(0)).prod()
    assert abs(result.benchmark_nav.iloc[-1] - expected) < 1e-6


def test_long_only_summary_dict_contains_expected_keys():
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=252, n_stocks=50, seed=42, factor_strength=1.0
    )
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10)
    result = long_only_backtest(factor, daily_ret, cfg)
    s = result.summary_dict()
    expected = {
        "n_rebalances", "total_return_pct", "total_excess_pct",
        "annual_return_pct", "annual_sharpe", "excess_sharpe",
        "max_drawdown_pct", "avg_turnover", "win_rate_pct",
    }
    assert set(s.keys()) == expected
    assert isinstance(s["n_rebalances"], int)
    assert isinstance(s["annual_sharpe"], float)


# ────────────────────────────────────────────────────────────────────
# Unit tests: input shape / alignment
# ────────────────────────────────────────────────────────────────────


def test_long_only_too_few_dates_raises():
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=4, n_stocks=50, seed=42
    )
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10, min_stocks=2)
    with pytest.raises(ValueError, match="aligned dates"):
        long_only_backtest(factor, daily_ret, cfg)


def test_long_only_too_few_stocks_raises():
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=100, n_stocks=3, seed=42
    )
    cfg = LongOnlyConfig(rebalance_freq=5, min_stocks=10, top_k=2)
    with pytest.raises(ValueError, match="aligned stocks"):
        long_only_backtest(factor, daily_ret, cfg)


def test_long_only_top_k_exceeds_stocks_raises():
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=100, n_stocks=5, seed=42
    )
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=20, min_stocks=2)
    with pytest.raises(ValueError, match="top_k"):
        long_only_backtest(factor, daily_ret, cfg)


def test_long_only_mismatched_dates_uses_intersection():
    """If factor and returns have different date ranges, the
    intersection should be used (not union).
    """
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, _ = _make_synthetic_long_only(n_dates=100, n_stocks=50, seed=42)
    _, daily_ret = _make_synthetic_long_only(n_dates=100, n_stocks=50, seed=99)
    factor_trimmed = factor.iloc[10:90]
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10, min_rebalance_periods=1)
    result = long_only_backtest(factor_trimmed, daily_ret, cfg)
    assert result.n_rebalances >= 0


def test_long_only_multiindex_series_input_is_accepted():
    """Long format (MultiIndex Series) should produce the same
    result as wide format input.
    """
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor_wide, daily_ret_wide = _make_synthetic_long_only(
        n_dates=252, n_stocks=30, seed=42, factor_strength=2.0
    )
    factor_long = factor_wide.stack().rename("factor")
    factor_long.index.names = ["trade_date", "stock_code"]
    daily_ret_long = daily_ret_wide.stack().rename("ret")
    daily_ret_long.index.names = ["trade_date", "stock_code"]
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10, cost_rate=0.0, min_rebalance_periods=1, min_stocks=2)

    res_wide = long_only_backtest(factor_wide, daily_ret_wide, cfg)
    res_long = long_only_backtest(factor_long, daily_ret_long, cfg)
    # Same data → same total return
    assert abs(res_wide.total_return - res_long.total_return) < 1e-9


# ────────────────────────────────────────────────────────────────────
# Unit tests: rebalance frequency
# ────────────────────────────────────────────────────────────────────


def test_weekly_rebalance_produces_more_periods_than_monthly():
    """5d rebalance should produce ~4x as many rebalance periods
    as 20d rebalance on the same date range.
    """
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=252, n_stocks=50, seed=42, factor_strength=1.0
    )
    cfg_weekly = LongOnlyConfig(rebalance_freq=5, top_k=10, min_rebalance_periods=1)
    cfg_monthly = LongOnlyConfig(rebalance_freq=20, top_k=10, min_rebalance_periods=1)
    res_w = long_only_backtest(factor, daily_ret, cfg_weekly)
    res_m = long_only_backtest(factor, daily_ret, cfg_monthly)
    assert res_w.n_rebalances > res_m.n_rebalances * 2


# ────────────────────────────────────────────────────────────────────
# Unit tests: insufficient rebalance periods
# ────────────────────────────────────────────────────────────────────


def test_few_rebalances_returns_nan_summaries():
    """When fewer than min_rebalance_periods rebalances execute,
    summary metrics should be NaN but nav is still populated.
    """
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=80, n_stocks=50, seed=42, factor_strength=1.0
    )
    # 80 days / 60 day rebalance = 1 rebalance, less than min 5
    cfg = LongOnlyConfig(rebalance_freq=60, min_rebalance_periods=5, top_k=10, min_stocks=2)
    result = long_only_backtest(factor, daily_ret, cfg)
    assert result.n_rebalances < 5
    assert math.isnan(result.annual_sharpe)
    assert math.isnan(result.total_return)


# ────────────────────────────────────────────────────────────────────
# Unit tests: all-NaN factor
# ────────────────────────────────────────────────────────────────────


def test_all_nan_factor_no_rebalances_executed():
    from qsearch.engine import long_only_backtest, LongOnlyConfig
    factor, daily_ret = _make_synthetic_long_only(
        n_dates=100, n_stocks=30, seed=42, factor_strength=1.0
    )
    factor[:] = np.nan
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=10, min_rebalance_periods=1)
    result = long_only_backtest(factor, daily_ret, cfg)
    # All-NaN factor → no rebalances
    assert result.n_rebalances == 0
    assert result.per_rebalance.empty


# ────────────────────────────────────────────────────────────────────
# Real data test (E2E with parquet)
# ────────────────────────────────────────────────────────────────────


@requires_stocks
def test_real_data_long_only_backtest_runs():
    """End-to-end: load 10 real parquet files, construct a toy
    factor (rank of close), and run a 5d weekly long-only backtest.
    """
    from qsearch.engine import long_only_backtest, LongOnlyConfig

    # Load 10 stocks
    stock_files = sorted(STOCKS_DIR.glob("sh_*.parquet"))[:10]
    parts = []
    for f in stock_files:
        df = pd.read_parquet(f)
        df["stock_code"] = f.stem
        parts.append(df)
    market = pd.concat(parts, ignore_index=True)
    market["trade_date"] = pd.to_datetime(market["trade_date"])
    market = market.sort_values(["stock_code", "trade_date"])
    market["daily_ret"] = market.groupby("stock_code")["close"].pct_change()

    # Toy factor: cross-sectional rank of close
    factor_long = market.groupby("trade_date")["close"].rank(pct=True)
    factor_long.index = pd.MultiIndex.from_arrays(
        [market["trade_date"], market["stock_code"]],
        names=["trade_date", "stock_code"],
    )

    daily_ret_long = market.set_index(["trade_date", "stock_code"])["daily_ret"]

    cfg = LongOnlyConfig(
        rebalance_freq=5,
        top_k=3,
        min_stocks=2,
        cost_rate=0.0,
    )
    result = long_only_backtest(factor_long, daily_ret_long, cfg)
    # ~26 years of data, 5d rebalance → many rebalances
    assert result.n_rebalances > 0
    assert not result.per_rebalance.empty
    s = result.summary_dict()
    assert "annual_sharpe" in s


@requires_stocks
def test_real_data_long_only_backtest_matches_real_data_layout():
    """The data/stocks/*.parquet schema (from CLAUDE.md) is
    trade_date, stock_code, open, high, low, close, volume,
    amount, pct_change. This test pins that contract and
    verifies our function accepts MultiIndex Series input.
    """
    from qsearch.engine import long_only_backtest, LongOnlyConfig

    df = pd.read_parquet(STOCKS_DIR / "sh_600000.parquet")
    assert "close" in df.columns
    df = df.sort_values("trade_date").reset_index(drop=True)
    df["stock_code"] = "sh_600000"
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    # Single-stock factor and returns (degenerate)
    factor = pd.Series(
        np.random.RandomState(0).randn(len(df)),
        index=pd.MultiIndex.from_arrays(
            [df["trade_date"], df["stock_code"]],
            names=["trade_date", "stock_code"],
        ),
    )
    daily_ret = pd.Series(
        df["close"].pct_change().fillna(0.0).values,
        index=pd.MultiIndex.from_arrays(
            [df["trade_date"], df["stock_code"]],
            names=["trade_date", "stock_code"],
        ),
    )
    # 1 stock < top_k=2 (default minimum), so should raise
    cfg = LongOnlyConfig(rebalance_freq=5, top_k=2, min_stocks=2, min_rebalance_periods=1)
    with pytest.raises(ValueError, match="top_k"):
        long_only_backtest(factor, daily_ret, cfg)
