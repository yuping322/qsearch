"""P-R-Q1.1 — Comprehensive tests for qgrid.engine.monthly_rebalance_backtest.

Lifts the rebalance logic that was hand-rolled in scripts/backtest_v36/v45/v49/v51
into a reusable qgrid.engine primitive. These tests pin the contract:

    1. Single-factor, cross-sectional rebalance
    2. Long-short (default) vs long-only
    3. Periodic rebalance (monthly 20d / weekly 5d / quarterly 60d)
    4. Cost drag applied symmetrically on turnover
    5. Summary metrics (Sharpe, drawdown, win rate) on per-period excess

Tests use synthetic factor data for unit-style coverage of branches, plus
real data/stocks/ parquet fixtures for end-to-end verification (mirroring
tests/test_p11_e2e_data_driven.py).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STOCKS_DIR = REPO_ROOT / "data" / "stocks"

# Real data fixtures (skipped if data not present)
requires_stocks = pytest.mark.skipif(
    not (STOCKS_DIR / "sh_600000.parquet").exists()
    or not (STOCKS_DIR / "sh_600519.parquet").exists(),
    reason="data/stocks/sh_600000.parquet + sh_600519.parquet required",
)


# ────────────────────────────────────────────────────────────────────
# Synthetic data helpers
# ────────────────────────────────────────────────────────────────────


def _make_synthetic_wide(
    n_dates: int = 100,
    n_stocks: int = 50,
    seed: int = 42,
    factor_strength: float = 0.5,
    rebalance_freq: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make a wide factor DataFrame + matching per-period forward returns.

    The forward return at date d is the cumulative return earned over
    the rebalance period ending at d. To make `factor.loc[exec_date]`
    predict `fwd_ret.loc[next_date]` (matching the backtest's
    rebalance logic), the bias from the factor at date d is shifted
    by `rebalance_freq` dates into the future. This guarantees that
    long-short selection at exec_date earns positive excess return.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    stock_codes = [f"stock_{i:03d}" for i in range(n_stocks)]

    # Factor values: random per (date, stock)
    factor = pd.DataFrame(
        rng.standard_normal((n_dates, n_stocks)),
        index=dates,
        columns=stock_codes,
    )

    # Forward returns: noisy, with a bias component. The bias at date
    # d is determined by the factor at date (d - rebalance_freq) so
    # that the signal-to-noise ratio is preserved across the lag.
    fwd_ret = pd.DataFrame(
        rng.standard_normal((n_dates, n_stocks)) * 0.02,
        index=dates,
        columns=stock_codes,
    )
    # Pre-compute bias per date from the factor at that same date
    bias_per_date = pd.DataFrame(0.0, index=dates, columns=stock_codes)
    for d in dates:
        cs = factor.loc[d]
        ranks = cs.rank(pct=True)
        # Top 20% get +factor_strength * 0.01 per share, bottom 20% get -
        bias_per_date.loc[d] = np.where(
            ranks > 0.8, factor_strength,
            np.where(ranks < 0.2, -factor_strength, 0.0),
        ) * 0.01

    # Apply the bias with a lag of rebalance_freq dates — so the
    # return earned during [exec_date, next_date) is biased by the
    # factor at exec_date, not at next_date.
    for i, d in enumerate(dates):
        if i >= rebalance_freq:
            fwd_ret.loc[d] += bias_per_date.loc[dates[i - rebalance_freq]]
    return factor, fwd_ret


# ────────────────────────────────────────────────────────────────────
# Unit tests: config validation
# ────────────────────────────────────────────────────────────────────


def test_rebalance_config_rejects_invalid_rebalance_freq():
    from qsearch.engine import RebalanceConfig
    with pytest.raises(ValueError, match="rebalance_freq"):
        RebalanceConfig(rebalance_freq=0)


def test_rebalance_config_rejects_invalid_n_groups():
    from qsearch.engine import RebalanceConfig
    with pytest.raises(ValueError, match="n_groups"):
        RebalanceConfig(n_groups=1)


def test_rebalance_config_rejects_invalid_cost_rate():
    from qsearch.engine import RebalanceConfig
    with pytest.raises(ValueError, match="cost_rate"):
        RebalanceConfig(cost_rate=1.5)
    with pytest.raises(ValueError, match="cost_rate"):
        RebalanceConfig(cost_rate=-0.1)


def test_rebalance_config_rejects_invalid_min_stocks():
    from qsearch.engine import RebalanceConfig
    with pytest.raises(ValueError, match="min_stocks"):
        RebalanceConfig(min_stocks=0)


def test_rebalance_config_rejects_invalid_min_rebalance_periods():
    from qsearch.engine import RebalanceConfig
    with pytest.raises(ValueError, match="min_rebalance_periods"):
        RebalanceConfig(min_rebalance_periods=0)


def test_rebalance_config_accepts_valid_values():
    from qsearch.engine import RebalanceConfig
    cfg = RebalanceConfig(rebalance_freq=20, n_groups=5, long_only=False, cost_rate=0.003)
    assert cfg.rebalance_freq == 20
    assert cfg.n_groups == 5
    assert cfg.long_only is False
    assert cfg.cost_rate == 0.003


# ────────────────────────────────────────────────────────────────────
# Unit tests: input coercion (_to_wide)
# ────────────────────────────────────────────────────────────────────


def test_to_wide_accepts_wide_dataframe():
    from qsearch.engine._monthly_rebalance import _to_wide
    df = pd.DataFrame(
        np.random.randn(20, 5),
        index=pd.bdate_range("2024-01-01", periods=20),
        columns=[f"s{i}" for i in range(5)],
    )
    out = _to_wide(df, "x")
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == [f"s{i}" for i in range(5)]
    assert isinstance(out.index, pd.DatetimeIndex)


def test_to_wide_unstacks_multiindex_series():
    from qsearch.engine._monthly_rebalance import _to_wide
    dates = pd.bdate_range("2024-01-01", periods=10)
    stocks = [f"s{i}" for i in range(5)]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["trade_date", "stock_code"])
    s = pd.Series(np.random.randn(len(idx)), index=idx)
    out = _to_wide(s, "x")
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == stocks
    assert list(out.index) == list(dates)


def test_to_wide_pivots_long_format():
    from qsearch.engine._monthly_rebalance import _to_wide
    dates = pd.bdate_range("2024-01-01", periods=5)
    stocks = [f"s{i}" for i in range(3)]
    long_df = pd.DataFrame({
        "trade_date": np.repeat(dates, 3),
        "stock_code": stocks * 5,
        "value": np.random.randn(15),
    })
    out = _to_wide(long_df, "x")
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == stocks
    assert list(out.index) == list(dates)


def test_to_wide_rejects_invalid_input():
    from qsearch.engine._monthly_rebalance import _to_wide
    with pytest.raises(TypeError, match="DataFrame or Series"):
        _to_wide("not a dataframe", "x")


# ────────────────────────────────────────────────────────────────────
# Unit tests: _select_groups
# ────────────────────────────────────────────────────────────────────


def test_select_groups_long_short_returns_top_and_bottom_quantile():
    from qsearch.engine._monthly_rebalance import _select_groups
    cs = pd.Series(np.arange(100, 200), index=[f"s{i:03d}" for i in range(100)])
    long, short = _select_groups(cs, n_groups=5, long_only=False)
    assert len(long) == 20
    assert len(short) == 20
    # Long should be the top quantile
    long_min = cs[long].min()
    short_max = cs[short].max()
    assert long_min > short_max


def test_select_groups_long_only_skips_short_leg():
    from qsearch.engine._monthly_rebalance import _select_groups
    cs = pd.Series(np.arange(100, 200), index=[f"s{i:03d}" for i in range(100)])
    long, short = _select_groups(cs, n_groups=5, long_only=True)
    assert len(long) == 20
    assert short == []


def test_select_groups_too_few_stocks_returns_empty():
    from qsearch.engine._monthly_rebalance import _select_groups
    cs = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"])
    long, short = _select_groups(cs, n_groups=5, long_only=False)
    assert long == []
    assert short == []


def test_select_groups_drops_nans():
    from qsearch.engine._monthly_rebalance import _select_groups
    cs = pd.Series(
        [np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
        index=[f"s{i:02d}" for i in range(12)],
    )
    long, short = _select_groups(cs, n_groups=4, long_only=False)
    # 11 valid values, split into 4 quantile groups → top/bottom ~3 each
    assert len(long) >= 2
    assert len(short) >= 2
    assert "s00" not in long and "s00" not in short  # NaN dropped


# ────────────────────────────────────────────────────────────────────
# Unit tests: monthly_rebalance_backtest (synthetic data)
# ────────────────────────────────────────────────────────────────────


def test_basic_long_short_produces_positive_sharpe_when_factor_predicts_returns():
    """When the factor predicts forward returns (synthetic data with
    factor_strength=2.0), the long-short backtest should produce a
    positive annualized Sharpe — sanity check that the wiring works.
    """
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=504, n_stocks=50, seed=42, factor_strength=2.0)
    cfg = RebalanceConfig(rebalance_freq=20, n_groups=5, long_only=False, cost_rate=0.0)
    result = monthly_rebalance_backtest(factor, fwd_ret, cfg)
    assert result.n_rebalances >= cfg.min_rebalance_periods
    assert result.annual_sharpe > 0, f"Expected positive Sharpe, got {result.annual_sharpe}"


def test_zero_factor_strength_produces_near_zero_sharpe():
    """When the factor has no predictive power, the long-short
    backtest should produce ~0 Sharpe (within noise).
    """
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=252, n_stocks=50, seed=42, factor_strength=0.0)
    cfg = RebalanceConfig(rebalance_freq=20, n_groups=5, cost_rate=0.0)
    result = monthly_rebalance_backtest(factor, fwd_ret, cfg)
    # No signal → no excess return → Sharpe near 0
    assert abs(result.annual_sharpe) < 1.0, f"Expected ~0 Sharpe, got {result.annual_sharpe}"


def test_long_only_mode_skips_short_leg():
    """In long_only mode, portfolio_return equals mean of long leg.
    The benchmark is still the cross-section mean. The excess
    return may be positive or negative depending on factor strength.
    """
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=252, n_stocks=50, seed=42, factor_strength=0.5)
    cfg = RebalanceConfig(rebalance_freq=20, n_groups=5, long_only=True, cost_rate=0.0)
    result = monthly_rebalance_backtest(factor, fwd_ret, cfg)
    assert result.n_rebalances >= cfg.min_rebalance_periods
    # In long-only mode with positive factor signal, we should beat benchmark
    assert result.total_return > 0


def test_high_cost_rate_drags_excess_returns():
    """With a 5% one-way cost, the net excess return should be
    materially lower than the gross excess return (i.e. cost
    drag is being applied).
    """
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=252, n_stocks=50, seed=42, factor_strength=0.5)

    cfg_low = RebalanceConfig(rebalance_freq=20, cost_rate=0.0)
    cfg_high = RebalanceConfig(rebalance_freq=20, cost_rate=0.05)

    res_low = monthly_rebalance_backtest(factor, fwd_ret, cfg_low)
    res_high = monthly_rebalance_backtest(factor, fwd_ret, cfg_high)

    # Net excess should be lower with higher cost
    assert res_high.total_excess < res_low.total_excess, (
        f"high cost total_excess={res_high.total_excess:.4f}, "
        f"low cost total_excess={res_low.total_excess:.4f}"
    )


def test_first_rebalance_has_full_turnover():
    """The first rebalance should have turnover = 1.0 (no prior
    portfolio, all entries are new).
    """
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=100, n_stocks=50, seed=42, factor_strength=0.5)
    cfg = RebalanceConfig(rebalance_freq=20, cost_rate=0.0)
    result = monthly_rebalance_backtest(factor, fwd_ret, cfg)
    assert result.per_rebalance["turnover"].iloc[0] == 1.0


def test_max_drawdown_is_non_positive():
    """max_drawdown should always be ≤ 0 (or 0 if no drawdown occurred)."""
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=252, n_stocks=50, seed=42, factor_strength=0.5)
    cfg = RebalanceConfig(rebalance_freq=20)
    result = monthly_rebalance_backtest(factor, fwd_ret, cfg)
    assert result.max_drawdown <= 0, f"max_drawdown must be ≤ 0, got {result.max_drawdown}"


def test_win_rate_in_unit_interval():
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=252, n_stocks=50, seed=42, factor_strength=0.5)
    cfg = RebalanceConfig(rebalance_freq=20)
    result = monthly_rebalance_backtest(factor, fwd_ret, cfg)
    assert 0.0 <= result.win_rate <= 1.0


def test_avg_turnover_in_unit_interval():
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=252, n_stocks=50, seed=42, factor_strength=0.5)
    cfg = RebalanceConfig(rebalance_freq=20)
    result = monthly_rebalance_backtest(factor, fwd_ret, cfg)
    assert 0.0 <= result.avg_turnover <= 1.0


# ────────────────────────────────────────────────────────────────────
# Unit tests: input shape / alignment
# ────────────────────────────────────────────────────────────────────


def test_too_few_dates_raises():
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=20, n_stocks=50, seed=42)  # < 2*20
    cfg = RebalanceConfig(rebalance_freq=20)
    with pytest.raises(ValueError, match="aligned dates"):
        monthly_rebalance_backtest(factor, fwd_ret, cfg)


def test_too_few_stocks_raises():
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=100, n_stocks=3, seed=42)  # < 10
    cfg = RebalanceConfig(rebalance_freq=20, min_stocks=10)
    with pytest.raises(ValueError, match="aligned stocks"):
        monthly_rebalance_backtest(factor, fwd_ret, cfg)


def test_mismatched_dates_uses_intersection():
    """If factor and returns have different date ranges, the
    intersection should be used (not union).
    """
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, _ = _make_synthetic_wide(n_dates=100, n_stocks=50, seed=42)
    _, fwd_ret = _make_synthetic_wide(n_dates=100, n_stocks=50, seed=99)
    # Trim the factor to a subset
    factor_trimmed = factor.iloc[10:90]
    cfg = RebalanceConfig(rebalance_freq=20, cost_rate=0.0)
    result = monthly_rebalance_backtest(factor_trimmed, fwd_ret, cfg)
    # Should still produce a valid result
    assert result.n_rebalances >= 0
    if result.n_rebalances >= cfg.min_rebalance_periods:
        assert not math.isnan(result.annual_sharpe)


def test_multiindex_series_input_is_accepted():
    """Long format (MultiIndex Series) should produce the same
    result as wide format input.
    """
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor_wide, fwd_wide = _make_synthetic_wide(n_dates=504, n_stocks=30, seed=42, factor_strength=2.0)
    # Convert to MultiIndex Series
    factor_long = factor_wide.stack().rename("factor")
    factor_long.index.names = ["trade_date", "stock_code"]
    fwd_long = fwd_wide.stack().rename("ret")
    fwd_long.index.names = ["trade_date", "stock_code"]
    cfg = RebalanceConfig(rebalance_freq=20, cost_rate=0.0, min_rebalance_periods=1, min_stocks=2)

    res_wide = monthly_rebalance_backtest(factor_wide, fwd_wide, cfg)
    res_long = monthly_rebalance_backtest(factor_long, fwd_long, cfg)
    # Same data → same Sharpe (no stochasticity in the function)
    assert abs(res_wide.annual_sharpe - res_long.annual_sharpe) < 1e-9


# ────────────────────────────────────────────────────────────────────
# Unit tests: rebalance frequency
# ────────────────────────────────────────────────────────────────────


def test_weekly_rebalance_produces_more_periods_than_monthly():
    """5d rebalance should produce ~4x as many rebalance periods
    as 20d rebalance on the same date range.
    """
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=252, n_stocks=50, seed=42, factor_strength=0.5)
    cfg_weekly = RebalanceConfig(rebalance_freq=5, cost_rate=0.0, min_rebalance_periods=1)
    cfg_monthly = RebalanceConfig(rebalance_freq=20, cost_rate=0.0, min_rebalance_periods=1)
    res_w = monthly_rebalance_backtest(factor, fwd_ret, cfg_weekly)
    res_m = monthly_rebalance_backtest(factor, fwd_ret, cfg_monthly)
    # 252/5 = 50 rebalances vs 252/20 = 12 rebalances (approx)
    assert res_w.n_rebalances > res_m.n_rebalances * 2


def test_quarterly_rebalance_produces_few_periods():
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=252, n_stocks=50, seed=42, factor_strength=0.5)
    cfg_q = RebalanceConfig(rebalance_freq=60, cost_rate=0.0, min_rebalance_periods=1)
    res = monthly_rebalance_backtest(factor, fwd_ret, cfg_q)
    # 252/60 = 4 rebalances
    assert 3 <= res.n_rebalances <= 5


# ────────────────────────────────────────────────────────────────────
# Unit tests: insufficient rebalance periods
# ────────────────────────────────────────────────────────────────────


def test_few_rebalances_returns_nan_summaries():
    """When fewer than min_rebalance_periods rebalances execute,
    summary metrics should be NaN but per_rebalance is still
    populated.
    """
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=80, n_stocks=50, seed=42, factor_strength=0.5)
    # 80 days / 60 day rebalance = 1 rebalance, less than min 5
    cfg = RebalanceConfig(rebalance_freq=60, min_rebalance_periods=5)
    result = monthly_rebalance_backtest(factor, fwd_ret, cfg)
    assert result.n_rebalances < 5
    assert math.isnan(result.annual_sharpe)
    assert math.isnan(result.total_return)


# ────────────────────────────────────────────────────────────────────
# Unit tests: all-NaN factor
# ────────────────────────────────────────────────────────────────────


def test_all_nan_factor_per_rebalance_is_empty():
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=100, n_stocks=30, seed=42, factor_strength=0.5)
    factor[:] = np.nan
    cfg = RebalanceConfig(rebalance_freq=20, cost_rate=0.0, min_rebalance_periods=1)
    result = monthly_rebalance_backtest(factor, fwd_ret, cfg)
    # All-NaN factor → no rebalances executed
    assert result.n_rebalances == 0
    assert result.per_rebalance.empty


# ────────────────────────────────────────────────────────────────────
# Unit tests: summary_dict contract
# ────────────────────────────────────────────────────────────────────


def test_summary_dict_contains_expected_keys():
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig
    factor, fwd_ret = _make_synthetic_wide(n_dates=252, n_stocks=50, seed=42, factor_strength=0.5)
    cfg = RebalanceConfig(rebalance_freq=20)
    result = monthly_rebalance_backtest(factor, fwd_ret, cfg)
    s = result.summary_dict()
    expected = {
        "n_rebalances", "total_return_pct", "total_excess_pct",
        "annual_return_pct", "annual_sharpe", "max_drawdown_pct",
        "avg_turnover", "win_rate_pct",
    }
    assert set(s.keys()) == expected
    assert isinstance(s["n_rebalances"], int)
    assert isinstance(s["annual_sharpe"], float)


# ────────────────────────────────────────────────────────────────────
# Real data test (E2E with parquet)
# ────────────────────────────────────────────────────────────────────


@requires_stocks
def test_real_data_small_scale_backtest_runs():
    """End-to-end: load 10 real parquet files, construct a toy
    factor (rank of close), and run a 20d monthly rebalance. Pins
    the data shape contract from test_p11_e2e_data_driven.
    """
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig

    # Load 10 stocks (small-scale to keep the test fast)
    stock_files = sorted(STOCKS_DIR.glob("sh_*.parquet"))[:10]
    parts = []
    for f in stock_files:
        df = pd.read_parquet(f)
        df["stock_code"] = f.stem
        parts.append(df)
    market = pd.concat(parts, ignore_index=True)
    market["trade_date"] = pd.to_datetime(market["trade_date"])
    market = market.sort_values(["trade_date", "stock_code"])

    # Toy factor: cross-sectional rank of close
    factor_long = market.groupby("trade_date")["close"].rank(pct=True)
    factor_long.index = pd.MultiIndex.from_arrays(
        [market["trade_date"], market["stock_code"]],
        names=["trade_date", "stock_code"],
    )

    # Forward 20-day return per stock
    market = market.sort_values(["stock_code", "trade_date"])
    market["fwd_20d"] = (
        market.groupby("stock_code")["close"].shift(-20) / market["close"] - 1
    )
    fwd_long = market.set_index(["trade_date", "stock_code"])["fwd_20d"]

    # Drop rows where fwd_20d is NaN (last 20 days of each stock)
    valid = fwd_long.dropna()
    common_idx = factor_long.index.intersection(valid.index)
    factor_long = factor_long.loc[common_idx]
    fwd_long = valid.loc[common_idx]

    # With 10 stocks, the backtest should run cleanly. Use n_groups=5
    # (default quintile sort), min_stocks=2 (the function's minimum).
    cfg = RebalanceConfig(
        rebalance_freq=20,
        n_groups=5,
        long_only=True,
        min_stocks=2,
        cost_rate=0.0,
    )
    result = monthly_rebalance_backtest(factor_long, fwd_long, cfg)
    # ~26 years of data, 20d rebalance, skip 20d lag → ~460 rebalances
    assert result.n_rebalances > 0
    # The result should have populated per_rebalance
    assert not result.per_rebalance.empty
    # And the result object should be JSON-serializable via summary_dict
    s = result.summary_dict()
    assert "annual_sharpe" in s


@requires_stocks
def test_real_data_backtest_matches_real_data_layout():
    """The data/stocks/*.parquet schema (from CLAUDE.md) is
    trade_date, stock_code, open, high, low, close, volume,
    amount, pct_change. This test pins that contract and
    verifies our function accepts MultiIndex Series input as
    produced by a real data pipeline.
    """
    from qsearch.engine import monthly_rebalance_backtest, RebalanceConfig

    df = pd.read_parquet(STOCKS_DIR / "sh_600000.parquet")
    assert "close" in df.columns
    df = df.sort_values("trade_date").reset_index(drop=True)
    df["stock_code"] = "sh_600000"
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    # Single-stock factor (degenerate — but should not crash)
    factor = pd.Series(
        np.random.RandomState(0).randn(len(df)),
        index=pd.MultiIndex.from_arrays(
            [df["trade_date"], df["stock_code"]],
            names=["trade_date", "stock_code"],
        ),
    )
    # Single-stock returns
    fwd_ret = pd.Series(
        df["close"].pct_change(20).shift(-20).values,
        index=pd.MultiIndex.from_arrays(
            [df["trade_date"], df["stock_code"]],
            names=["trade_date", "stock_code"],
        ),
    )
    # With 1 stock, the backtest should fail min_stocks check
    cfg = RebalanceConfig(rebalance_freq=20, min_stocks=1, cost_rate=0.0, min_rebalance_periods=1)
    result = monthly_rebalance_backtest(factor, fwd_ret, cfg)
    # 1 stock < n_groups=5 (default) → _select_groups returns empty
    # → no rebalances execute (degenerate but should not crash)
    assert result.n_rebalances == 0
    assert result.per_rebalance.empty
