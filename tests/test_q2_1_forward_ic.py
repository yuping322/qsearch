"""P-R-Q2.1 — Comprehensive tests for qgrid.engine.forward_ic.

Lifts the per-date Spearman-IC logic from scripts/backtest_v39_forward_ic_fix
and scripts/backtest_v40_forward_60d_ic into a reusable qgrid.engine primitive.
Tests cover:
    1. Perfect rank correlation (IC = 1.0)
    2. Perfect anti-correlation (IC = -1.0)
    3. Random data (IC near 0)
    4. NaN handling (pairwise drop)
    5. Insufficient stocks per date (skip)
    6. Input coercion (wide / MultiIndex / long)
    7. Real data E2E with parquet fixtures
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
# Unit tests: config validation
# ────────────────────────────────────────────────────────────────────


def test_forward_ic_config_rejects_invalid_min_stocks():
    from qsearch.engine import ForwardICConfig
    with pytest.raises(ValueError, match="min_stocks"):
        ForwardICConfig(min_stocks=2)


def test_forward_ic_config_rejects_invalid_nan_policy():
    from qsearch.engine import ForwardICConfig
    with pytest.raises(ValueError, match="nan_policy"):
        ForwardICConfig(nan_policy="invalid")


def test_forward_ic_config_accepts_valid_values():
    from qsearch.engine import ForwardICConfig
    cfg = ForwardICConfig(min_stocks=15)
    assert cfg.min_stocks == 15


# ────────────────────────────────────────────────────────────────────
# Unit tests: forward_ic (perfect correlations)
# ────────────────────────────────────────────────────────────────────


def test_forward_ic_perfect_rank_correlation_returns_one():
    """When factor perfectly predicts forward returns (higher factor
    → higher return), the per-date IC should be 1.0.
    """
    from qsearch.engine import forward_ic, ForwardICConfig
    dates = pd.bdate_range("2024-01-01", periods=20)
    stock_codes = [f"s{i:02d}" for i in range(20)]
    # Factor and returns are identical → perfect correlation
    factor = pd.DataFrame(
        np.tile(np.arange(20), (20, 1)),
        index=dates,
        columns=stock_codes,
    )
    fwd_ret = pd.DataFrame(
        np.tile(np.arange(20), (20, 1)),
        index=dates,
        columns=stock_codes,
    )
    cfg = ForwardICConfig(min_stocks=3)
    result = forward_ic(factor, fwd_ret, cfg)
    assert result.n_dates == 20
    assert abs(result.mean_ic - 1.0) < 1e-9
    assert result.ic_std == 0.0
    # When std == 0, IR is undefined; our code returns 0.0
    assert result.ic_ir == 0.0
    assert result.hit_rate == 1.0


def test_forward_ic_perfect_anti_correlation_returns_minus_one():
    """When factor perfectly anti-predicts returns (higher factor
    → lower return), the per-date IC should be -1.0.
    """
    from qsearch.engine import forward_ic, ForwardICConfig
    dates = pd.bdate_range("2024-01-01", periods=20)
    stock_codes = [f"s{i:02d}" for i in range(20)]
    factor = pd.DataFrame(
        np.tile(np.arange(20), (20, 1)),
        index=dates,
        columns=stock_codes,
    )
    fwd_ret = pd.DataFrame(
        np.tile(np.arange(20)[::-1], (20, 1)),
        index=dates,
        columns=stock_codes,
    )
    cfg = ForwardICConfig(min_stocks=3)
    result = forward_ic(factor, fwd_ret, cfg)
    assert result.n_dates == 20
    assert abs(result.mean_ic - (-1.0)) < 1e-9
    assert result.hit_rate == 0.0


def test_forward_ic_random_data_produces_near_zero_mean():
    """With random independent factor and returns, mean IC should be
    near 0 (within ±0.3 for 100 dates × 50 stocks).
    """
    from qsearch.engine import forward_ic, ForwardICConfig
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=100)
    stock_codes = [f"s{i:03d}" for i in range(50)]
    factor = pd.DataFrame(rng.standard_normal((100, 50)), index=dates, columns=stock_codes)
    fwd_ret = pd.DataFrame(rng.standard_normal((100, 50)), index=dates, columns=stock_codes)
    cfg = ForwardICConfig(min_stocks=10)
    result = forward_ic(factor, fwd_ret, cfg)
    assert result.n_dates == 100
    assert abs(result.mean_ic) < 0.3, f"Expected near-zero mean IC, got {result.mean_ic}"
    assert result.ic_std > 0.05  # Some dispersion expected


# ────────────────────────────────────────────────────────────────────
# Unit tests: NaN handling
# ────────────────────────────────────────────────────────────────────


def test_forward_ic_drops_nan_pairwise():
    """NaN in either factor or returns should be dropped pairwise,
    not row-wise or column-wise.
    """
    from qsearch.engine import forward_ic, ForwardICConfig
    dates = pd.bdate_range("2024-01-01", periods=5)
    stock_codes = [f"s{i:02d}" for i in range(10)]
    factor = pd.DataFrame(
        np.arange(50).reshape(5, 10),
        index=dates,
        columns=stock_codes,
    )
    fwd_ret = pd.DataFrame(
        np.arange(50).reshape(5, 10),
        index=dates,
        columns=stock_codes,
    )
    # Sprinkle NaN in both factor and returns at different positions
    factor.iloc[2, 3] = np.nan
    fwd_ret.iloc[2, 7] = np.nan
    cfg = ForwardICConfig(min_stocks=3)
    result = forward_ic(factor, fwd_ret, cfg)
    # Date 2 should still compute because only 2 NaN (1 in each)
    # → 8 valid pairs remain ≥ min_stocks=3
    assert result.n_dates == 5


def test_forward_ic_skips_date_with_too_few_valid_pairs():
    """If a date has < min_stocks valid pairs after dropping NaN,
    that date is skipped.
    """
    from qsearch.engine import forward_ic, ForwardICConfig
    dates = pd.bdate_range("2024-01-01", periods=5)
    stock_codes = [f"s{i:02d}" for i in range(10)]
    factor = pd.DataFrame(
        np.arange(50).reshape(5, 10),
        index=dates,
        columns=stock_codes,
    )
    fwd_ret = pd.DataFrame(
        np.arange(50).reshape(5, 10),
        index=dates,
        columns=stock_codes,
    )
    # Make date 2 have only 2 valid pairs
    factor.iloc[2, 2:] = np.nan
    fwd_ret.iloc[2, :2] = np.nan
    cfg = ForwardICConfig(min_stocks=5)
    result = forward_ic(factor, fwd_ret, cfg)
    # Date 2: only 2 valid pairs (indices 0 and 1 are both valid)
    # Wait, factor[2:] = NaN means indices 2-9 are NaN in factor
    # fwd_ret[:2] = NaN means indices 0-1 are NaN in returns
    # Valid pairs = indices where both are non-NaN = none (0-1 NaN in ret, 2-9 NaN in factor)
    # So date 2 should be skipped entirely.
    assert result.n_dates == 4  # 5 dates minus 1 skipped


# ────────────────────────────────────────────────────────────────────
# Unit tests: input shape / alignment
# ────────────────────────────────────────────────────────────────────


def test_forward_ic_mismatched_dates_uses_intersection():
    from qsearch.engine import forward_ic, ForwardICConfig
    rng = np.random.default_rng(42)
    f1 = pd.DataFrame(rng.standard_normal((20, 10)), index=pd.bdate_range("2024-01-01", periods=20))
    f2 = pd.DataFrame(rng.standard_normal((20, 10)), index=pd.bdate_range("2024-01-01", periods=20))
    f1_trimmed = f1.iloc[5:15]
    cfg = ForwardICConfig(min_stocks=3)
    result = forward_ic(f1_trimmed, f2, cfg)
    assert result.n_dates == 10


def test_forward_ic_mismatched_stocks_uses_intersection():
    from qsearch.engine import forward_ic, ForwardICConfig
    rng = np.random.default_rng(42)
    f1 = pd.DataFrame(rng.standard_normal((10, 20)), columns=[f"s{i:02d}" for i in range(20)])
    f2 = pd.DataFrame(rng.standard_normal((10, 15)), columns=[f"s{i:02d}" for i in range(15)])
    cfg = ForwardICConfig(min_stocks=3)
    result = forward_ic(f1, f2, cfg)
    # Intersection = first 15 stocks
    assert result.n_dates == 10


def test_forward_ic_multiindex_series_input_is_accepted():
    """Long format (MultiIndex Series) should produce the same
    result as wide format input.
    """
    from qsearch.engine import forward_ic, ForwardICConfig
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=20)
    stocks = [f"s{i:02d}" for i in range(10)]
    factor_wide = pd.DataFrame(rng.standard_normal((20, 10)), index=dates, columns=stocks)
    fwd_wide = pd.DataFrame(rng.standard_normal((20, 10)), index=dates, columns=stocks)

    factor_long = factor_wide.stack().rename("factor")
    factor_long.index.names = ["trade_date", "stock_code"]
    fwd_long = fwd_wide.stack().rename("ret")
    fwd_long.index.names = ["trade_date", "stock_code"]

    cfg = ForwardICConfig(min_stocks=3)
    res_wide = forward_ic(factor_wide, fwd_wide, cfg)
    res_long = forward_ic(factor_long, fwd_long, cfg)
    np.testing.assert_allclose(
        res_wide.per_date_ic.values,
        res_long.per_date_ic.values,
        atol=1e-9,
    )


def test_forward_ic_no_common_dates_raises():
    from qsearch.engine import forward_ic, ForwardICConfig
    f1 = pd.DataFrame(np.random.randn(10, 5), index=pd.bdate_range("2024-01-01", periods=10))
    f2 = pd.DataFrame(np.random.randn(10, 5), index=pd.bdate_range("2024-06-01", periods=10))
    cfg = ForwardICConfig(min_stocks=3)
    with pytest.raises(ValueError, match="common dates"):
        forward_ic(f1, f2, cfg)


def test_forward_ic_too_few_common_stocks_raises():
    from qsearch.engine import forward_ic, ForwardICConfig
    f1 = pd.DataFrame(np.random.randn(10, 2), columns=["a", "b"])
    f2 = pd.DataFrame(np.random.randn(10, 2), columns=["a", "b"])
    cfg = ForwardICConfig(min_stocks=5)
    with pytest.raises(ValueError, match="aligned stocks"):
        forward_ic(f1, f2, cfg)


# ────────────────────────────────────────────────────────────────────
# Unit tests: summary metrics
# ────────────────────────────────────────────────────────────────────


def test_forward_ic_hit_rate_computed_correctly():
    """With perfectly alternating IC (+1, -1, +1, -1), hit_rate = 0.5."""
    from qsearch.engine import forward_ic, ForwardICConfig
    dates = pd.bdate_range("2024-01-01", periods=4)
    stock_codes = [f"s{i:02d}" for i in range(10)]
    factor = pd.DataFrame(np.arange(40).reshape(4, 10), index=dates, columns=stock_codes)
    # Return patterns: +1 correlation on even dates, -1 on odd dates
    fwd_ret = pd.DataFrame(
        np.vstack([
            np.arange(10),
            np.arange(10)[::-1],
            np.arange(10),
            np.arange(10)[::-1],
        ]),
        index=dates,
        columns=stock_codes,
    )
    cfg = ForwardICConfig(min_stocks=3)
    result = forward_ic(factor, fwd_ret, cfg)
    assert result.hit_rate == 0.5


def test_forward_ic_summary_dict_contains_expected_keys():
    from qsearch.engine import forward_ic, ForwardICConfig
    rng = np.random.default_rng(42)
    factor = pd.DataFrame(rng.standard_normal((20, 10)))
    fwd_ret = pd.DataFrame(rng.standard_normal((20, 10)))
    cfg = ForwardICConfig(min_stocks=3)
    result = forward_ic(factor, fwd_ret, cfg)
    s = result.summary_dict()
    expected = {"n_dates", "mean_ic", "ic_std", "ic_ir", "hit_rate"}
    assert set(s.keys()) == expected


# ────────────────────────────────────────────────────────────────────
# Unit tests: edge case — all NaN
# ────────────────────────────────────────────────────────────────────


def test_forward_ic_all_nan_returns_empty():
    """If all factor values are NaN, no dates can compute IC."""
    from qsearch.engine import forward_ic, ForwardICConfig
    factor = pd.DataFrame(np.nan, index=range(10), columns=range(5))
    fwd_ret = pd.DataFrame(np.random.randn(10, 5))
    cfg = ForwardICConfig(min_stocks=3)
    result = forward_ic(factor, fwd_ret, cfg)
    assert result.n_dates == 0
    assert math.isnan(result.mean_ic)


# ────────────────────────────────────────────────────────────────────
# Real data test (E2E with parquet)
# ────────────────────────────────────────────────────────────────────


@requires_stocks
def test_real_data_forward_ic_runs():
    """End-to-end: load 10 real parquet files, construct a toy factor
    (rank of close) and forward 20-day return, compute forward IC.
    """
    from qsearch.engine import forward_ic, ForwardICConfig

    stock_files = sorted(STOCKS_DIR.glob("sh_*.parquet"))[:10]
    parts = []
    for f in stock_files:
        df = pd.read_parquet(f)
        df["stock_code"] = f.stem
        parts.append(df)
    market = pd.concat(parts, ignore_index=True)
    market["trade_date"] = pd.to_datetime(market["trade_date"])
    market = market.sort_values(["stock_code", "trade_date"])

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

    valid = fwd_long.dropna()
    common_idx = factor_long.index.intersection(valid.index)
    factor_long = factor_long.loc[common_idx]
    fwd_long = valid.loc[common_idx]

    cfg = ForwardICConfig(min_stocks=5)
    result = forward_ic(factor_long, fwd_long, cfg)
    assert result.n_dates > 100
    # Mean IC should be a real number (not NaN)
    assert not math.isnan(result.mean_ic)
    assert isinstance(result.summary_dict()["mean_ic"], float)
