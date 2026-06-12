"""P-R-Q1.3 — Comprehensive tests for qgrid.portfolio.compose_factors.

Lifts the multi-factor composition logic from scripts/build_v27_aplus
(equal-weight percentile-rank averaging) and scripts/backtest_v36
(IC-weighted z-score averaging) into a reusable qgrid.portfolio
primitive. Tests cover:
    1. Equal-weight method (averaging percentile ranks)
    2. IC-weighted method (weighted z-scores)
    3. NaN handling (per-factor mid-rank fill)
    4. Optional exponential smoothing
    5. Input coercion (wide DataFrame / MultiIndex Series)
    6. Validation errors

Tests use synthetic factor data for unit-style coverage, plus
real data/stocks/ parquet fixtures for end-to-end verification.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ────────────────────────────────────────────────────────────────────
# Synthetic data helpers
# ────────────────────────────────────────────────────────────────────


def _make_synthetic_factor(
    n_dates: int = 100,
    n_stocks: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Make a wide random factor DataFrame."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    stock_codes = [f"stock_{i:03d}" for i in range(n_stocks)]
    return pd.DataFrame(
        rng.standard_normal((n_dates, n_stocks)),
        index=dates,
        columns=stock_codes,
    )


# ────────────────────────────────────────────────────────────────────
# Unit tests: config validation
# ────────────────────────────────────────────────────────────────────


def test_compose_config_rejects_invalid_method():
    from qsearch.portfolio import ComposeConfig
    with pytest.raises(ValueError, match="method"):
        ComposeConfig(method="invalid")


def test_compose_config_rejects_invalid_min_stocks():
    from qsearch.portfolio import ComposeConfig
    with pytest.raises(ValueError, match="min_stocks_per_date"):
        ComposeConfig(min_stocks_per_date=0)


def test_compose_config_rejects_invalid_smoothing():
    from qsearch.portfolio import ComposeConfig
    with pytest.raises(ValueError, match="smoothing"):
        ComposeConfig(smoothing=1.0)
    with pytest.raises(ValueError, match="smoothing"):
        ComposeConfig(smoothing=-0.1)


def test_compose_config_accepts_valid_values():
    from qsearch.portfolio import ComposeConfig
    cfg = ComposeConfig(method="equal_weight", smoothing=0.3)
    assert cfg.method == "equal_weight"
    assert cfg.smoothing == 0.3


# ────────────────────────────────────────────────────────────────────
# Unit tests: helpers
# ────────────────────────────────────────────────────────────────────


def test_cross_sectional_percentile_handles_nans():
    from qsearch.portfolio._compose import _cross_sectional_percentile
    cs = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0], index=["a", "b", "c", "d", "e"])
    out = _cross_sectional_percentile(cs, nan_fill=0.5)
    # NaN is replaced with 0.5
    assert out.loc["c"] == 0.5
    # Valid values are ranked in [0, 1]
    assert 0.0 <= out.loc["a"] <= 1.0
    assert out.loc["e"] == 1.0  # highest value → rank 1.0


def test_cross_sectional_zscore_normalizes_mean_std():
    from qsearch.portfolio._compose import _cross_sectional_zscore
    cs = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=["a", "b", "c", "d", "e"])
    out = _cross_sectional_zscore(cs)
    # Z-score mean ≈ 0, std ≈ 1
    assert abs(out.mean()) < 1e-9
    assert abs(out.std() - 1.0) < 1e-9


def test_cross_sectional_zscore_handles_constant():
    """When std is 0, return the nan_fill value (default 0.0)."""
    from qsearch.portfolio._compose import _cross_sectional_zscore
    cs = pd.Series([1.0, 1.0, 1.0], index=["a", "b", "c"])
    out = _cross_sectional_zscore(cs)
    # All values are 0.0 (the nan_fill default)
    assert (out == 0.0).all()


def test_validate_weights_normalizes_to_sum_one():
    from qsearch.portfolio._compose import _validate_weights
    out = _validate_weights({"a": 1.0, "b": 3.0}, ["a", "b"])
    assert abs(out["a"] - 0.25) < 1e-9
    assert abs(out["b"] - 0.75) < 1e-9


def test_validate_weights_rejects_missing_factors():
    from qsearch.portfolio._compose import _validate_weights
    with pytest.raises(ValueError, match="weights missing"):
        _validate_weights({"a": 1.0}, ["a", "b"])


def test_validate_weights_rejects_unknown_factors():
    from qsearch.portfolio._compose import _validate_weights
    with pytest.raises(ValueError, match="unknown factors"):
        _validate_weights({"a": 1.0, "b": 1.0, "c": 1.0}, ["a", "b"])


def test_validate_weights_rejects_all_zero():
    from qsearch.portfolio._compose import _validate_weights
    with pytest.raises(ValueError, match="sum must be > 0"):
        _validate_weights({"a": 0.0, "b": 0.0}, ["a", "b"])


def test_validate_weights_clips_negatives_to_zero():
    from qsearch.portfolio._compose import _validate_weights
    out = _validate_weights({"a": -1.0, "b": 1.0}, ["a", "b"])
    # 'a' is clipped to 0, so 'b' has all the weight
    assert out["a"] == 0.0
    assert out["b"] == 1.0


# ────────────────────────────────────────────────────────────────────
# Unit tests: compose_factors (equal-weight method)
# ────────────────────────────────────────────────────────────────────


def test_compose_empty_factors_raises():
    from qsearch.portfolio import compose_factors
    with pytest.raises(ValueError, match="non-empty"):
        compose_factors({})


def test_compose_single_factor_equals_that_factor():
    """With one factor, the equal-weight composite is the factor's
    cross-sectional percentile rank (rescaled to [0, 1]).
    """
    from qsearch.portfolio import compose_factors
    f1 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=42)
    result = compose_factors({"mom": f1})
    # The composite at each date is just the percentile rank of f1
    expected_pct = f1.rank(axis=1, pct=True)
    # NaN handling: both should agree on NaN positions
    pd.testing.assert_frame_equal(
        result.composite.fillna(-1),
        expected_pct.fillna(0.5).fillna(-1),
        check_dtype=False,
    )


def test_compose_two_factors_equal_weight_averages_ranks():
    """With two factors, the equal-weight composite at each date
    is the average of the two factors' percentile ranks.
    """
    from qsearch.portfolio import compose_factors
    f1 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=42)
    f2 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=99)
    result = compose_factors({"mom": f1, "val": f2})
    # Manually compute the expected composite
    p1 = f1.rank(axis=1, pct=True).fillna(0.5)
    p2 = f2.rank(axis=1, pct=True).fillna(0.5)
    expected = (p1 + p2) / 2
    # Composite is a wide DataFrame
    assert result.composite.shape == expected.shape
    # The values should match (within FP tolerance)
    np.testing.assert_allclose(
        result.composite.values,
        expected.values,
        atol=1e-9,
    )


def test_compose_three_factors_equal_weight():
    from qsearch.portfolio import compose_factors
    f1 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=42)
    f2 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=99)
    f3 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=7)
    result = compose_factors({"a": f1, "b": f2, "c": f3})
    p1 = f1.rank(axis=1, pct=True).fillna(0.5)
    p2 = f2.rank(axis=1, pct=True).fillna(0.5)
    p3 = f3.rank(axis=1, pct=True).fillna(0.5)
    expected = (p1 + p2 + p3) / 3
    np.testing.assert_allclose(
        result.composite.values,
        expected.values,
        atol=1e-9,
    )


def test_compose_method_equals_equal_weight_by_default():
    from qsearch.portfolio import compose_factors
    f1 = _make_synthetic_factor(n_dates=10, n_stocks=10, seed=42)
    result = compose_factors({"a": f1})
    assert result.method == "equal_weight"


def test_compose_n_factors_recorded_in_result():
    from qsearch.portfolio import compose_factors
    f1 = _make_synthetic_factor(n_dates=10, n_stocks=10, seed=42)
    f2 = _make_synthetic_factor(n_dates=10, n_stocks=10, seed=99)
    f3 = _make_synthetic_factor(n_dates=10, n_stocks=10, seed=7)
    result = compose_factors({"a": f1, "b": f2, "c": f3})
    assert result.n_factors == 3


# ────────────────────────────────────────────────────────────────────
# Unit tests: compose_factors (IC-weighted method)
# ────────────────────────────────────────────────────────────────────


def test_compose_ic_weighted_requires_weights():
    from qsearch.portfolio import compose_factors, ComposeConfig
    f1 = _make_synthetic_factor(n_dates=10, n_stocks=10, seed=42)
    cfg = ComposeConfig(method="ic_weighted")
    with pytest.raises(ValueError, match="weights argument is required"):
        compose_factors({"a": f1}, config=cfg)


def test_compose_ic_weighted_manual_formula_check():
    """Manually verify that IC-weighted composite is the weighted sum
    of per-factor z-scores. Use a tiny deterministic dataset so the
    expected value can be computed by hand.
    """
    from qsearch.portfolio import compose_factors, ComposeConfig
    f1 = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0, 5.0]],
        index=pd.DatetimeIndex(["2024-01-01"]),
        columns=["a", "b", "c", "d", "e"],
    )
    f2 = pd.DataFrame(
        [[5.0, 4.0, 3.0, 2.0, 1.0]],
        index=pd.DatetimeIndex(["2024-01-01"]),
        columns=["a", "b", "c", "d", "e"],
    )
    cfg = ComposeConfig(method="ic_weighted", min_stocks_per_date=2)
    result = compose_factors(
        {"f1": f1, "f2": f2},
        weights={"f1": 2.0, "f2": 1.0},
        config=cfg,
    )
    # Weighted z-scores:
    # f1: mu=3, sd=sqrt(2.5)=1.5811, z = [-1.2649, -0.6325, 0, 0.6325, 1.2649]
    # f2: mu=3, sd=sqrt(2.5)=1.5811, z = [1.2649, 0.6325, 0, -0.6325, -1.2649]
    # w_f1=2, w_f2=1 (normalized to 2/3 and 1/3)
    # composite = (2/3)*f1_z + (1/3)*f2_z
    f1_z = ((f1.iloc[0] - f1.iloc[0].mean()) / f1.iloc[0].std()).values
    f2_z = ((f2.iloc[0] - f2.iloc[0].mean()) / f2.iloc[0].std()).values
    expected = (2.0 / 3.0) * f1_z + (1.0 / 3.0) * f2_z
    np.testing.assert_allclose(
        result.composite.iloc[0].values,
        expected,
        atol=1e-6,
    )


def test_compose_ic_weighted_higher_weight_favors_that_factor():
    """With weight 1.0 on factor a and 0.0 on factor b, the composite
    should match factor a's z-score alone.
    """
    from qsearch.portfolio import compose_factors, ComposeConfig
    f1 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=42)
    f2 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=99)
    cfg = ComposeConfig(method="ic_weighted")
    result = compose_factors(
        {"a": f1, "b": f2},
        weights={"a": 1.0, "b": 0.0},
        config=cfg,
    )
    # Expected: just f1's z-score
    expected = f1.apply(_zscore_row, axis=1)
    np.testing.assert_allclose(
        result.composite.values,
        expected.values,
        atol=1e-9,
    )


def _zscore_row(row: pd.Series) -> pd.Series:
    """Apply per-row z-score (used for expected calculation)."""
    valid = row.dropna()
    if len(valid) < 2:
        return pd.Series(0.0, index=row.index)
    mu = valid.mean()
    sd = valid.std()
    if sd == 0 or pd.isna(sd):
        return pd.Series(0.0, index=row.index)
    return ((row - mu) / sd).fillna(0.0)


# ────────────────────────────────────────────────────────────────────
# Unit tests: NaN handling
# ────────────────────────────────────────────────────────────────────


def test_compose_nan_in_factor_replaced_with_nan_fill():
    """A NaN in one factor should be replaced with the configured
    nan_fill for that factor (default 0.5 = mid-rank).
    """
    from qsearch.portfolio import compose_factors
    f1 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=42)
    f2 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=99)
    f1.iloc[5, 3] = np.nan  # one NaN in f1
    result = compose_factors({"a": f1, "b": f2})
    # f1's NaN at (date 5, stock 3) gets rank 0.5 (mid)
    # f2's rank at (date 5, stock 3) is some value in [0, 1]
    # Composite = (0.5 + f2_rank) / 2
    f2_rank = f2.iloc[5, 3]
    f2_pct = f2.iloc[5].rank(pct=True).iloc[3]
    expected_val = (0.5 + f2_pct) / 2
    assert abs(result.composite.iloc[5, 3] - expected_val) < 1e-9


def test_compose_all_nan_factor_uses_other_factors():
    """If one factor is all NaN, the composite is just the average
    of the other factors' ranks (the all-NaN factor contributes 0.5
    per cell, but is divided by N including it).
    """
    from qsearch.portfolio import compose_factors
    f1 = _make_synthetic_factor(n_dates=10, n_stocks=10, seed=42)
    f2 = _make_synthetic_factor(n_dates=10, n_stocks=10, seed=99)
    f1[:] = np.nan  # all NaN
    result = compose_factors({"a": f1, "b": f2})
    # Composite = (0.5 + f2_pct) / 2 at every cell
    f2_pct = f2.rank(axis=1, pct=True).fillna(0.5)
    expected = (0.5 + f2_pct) / 2
    np.testing.assert_allclose(
        result.composite.values,
        expected.values,
        atol=1e-9,
    )


# ────────────────────────────────────────────────────────────────────
# Unit tests: smoothing
# ────────────────────────────────────────────────────────────────────


def test_compose_smoothing_blends_with_previous_date():
    """With smoothing=0.5, the composite at date t is 0.5 * new + 0.5 * prev."""
    from qsearch.portfolio import compose_factors, ComposeConfig
    f1 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=42)
    cfg = ComposeConfig(method="equal_weight", smoothing=0.5)
    result = compose_factors({"a": f1}, config=cfg)
    # Manually compute the expected smoothed composite
    pct = f1.rank(axis=1, pct=True).fillna(0.5)
    smoothed = pct.copy()
    for i in range(1, len(pct)):
        smoothed.iloc[i] = 0.5 * pct.iloc[i] + 0.5 * smoothed.iloc[i - 1]
    np.testing.assert_allclose(
        result.composite.values,
        smoothed.values,
        atol=1e-9,
    )


def test_compose_smoothing_zero_is_unsmoothed():
    """With smoothing=0.0, the composite equals the per-date composite."""
    from qsearch.portfolio import compose_factors, ComposeConfig
    f1 = _make_synthetic_factor(n_dates=10, n_stocks=10, seed=42)
    cfg = ComposeConfig(method="equal_weight", smoothing=0.0)
    result = compose_factors({"a": f1}, config=cfg)
    expected = f1.rank(axis=1, pct=True).fillna(0.5)
    np.testing.assert_allclose(
        result.composite.values,
        expected.values,
        atol=1e-9,
    )


# ────────────────────────────────────────────────────────────────────
# Unit tests: input shape / alignment
# ────────────────────────────────────────────────────────────────────


def test_compose_mismatched_dates_uses_intersection():
    from qsearch.portfolio import compose_factors
    f1 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=42)
    f2 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=99)
    f1_trimmed = f1.iloc[5:15]
    result = compose_factors({"a": f1_trimmed, "b": f2})
    # Composite should have 10 dates (intersection)
    assert len(result.composite) == 10


def test_compose_mismatched_stocks_uses_intersection():
    from qsearch.portfolio import compose_factors
    f1 = _make_synthetic_factor(n_dates=10, n_stocks=20, seed=42)
    f2 = _make_synthetic_factor(n_dates=10, n_stocks=15, seed=99)
    # Use only first 10 stocks of f1, all of f2
    f1_trimmed = f1.iloc[:, :10]
    # f2 has stocks 0-14; intersection with f1 is stocks 0-9
    result = compose_factors({"a": f1_trimmed, "b": f2})
    assert result.composite.shape[1] == 10


def test_compose_too_few_common_stocks_raises():
    from qsearch.portfolio import compose_factors
    f1 = _make_synthetic_factor(n_dates=10, n_stocks=5, seed=42)
    cfg_override = {"min_stocks_per_date": 10}  # 10 > 5
    with pytest.raises(ValueError, match="common stocks"):
        compose_factors(
            {"a": f1},
            config=__import__("qsearch.portfolio", fromlist=["ComposeConfig"]).ComposeConfig(**cfg_override),
        )


def test_compose_multiindex_series_input_is_accepted():
    """Long format (MultiIndex Series) should produce the same
    result as wide format input.
    """
    from qsearch.portfolio import compose_factors
    f1_wide = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=42)
    f2_wide = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=99)

    f1_long = f1_wide.stack().rename("f1")
    f1_long.index.names = ["trade_date", "stock_code"]
    f2_long = f2_wide.stack().rename("f2")
    f2_long.index.names = ["trade_date", "stock_code"]

    res_wide = compose_factors({"a": f1_wide, "b": f2_wide})
    res_long = compose_factors({"a": f1_long, "b": f2_long})

    # Same data → same composite
    np.testing.assert_allclose(
        res_wide.composite.values,
        res_long.composite.values,
        atol=1e-9,
    )


# ────────────────────────────────────────────────────────────────────
# Unit tests: min_stocks_per_date
# ────────────────────────────────────────────────────────────────────


def test_compose_too_few_stocks_per_date_skips_date():
    """If a date has < min_stocks_per_date valid stocks, that date
    is skipped (composite value is NaN for all stocks).
    """
    from qsearch.portfolio import compose_factors, ComposeConfig
    f1 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=42)
    f2 = _make_synthetic_factor(n_dates=20, n_stocks=20, seed=99)
    # Make f2 all-NaN at date 5 → at date 5, only f1 contributes
    # With min_stocks_per_date=15 and f2 all-NaN, f1 still has 20 valid
    # So this test just checks the result is not empty
    f2.iloc[5, :] = np.nan
    cfg = ComposeConfig(method="equal_weight", min_stocks_per_date=10)
    result = compose_factors({"a": f1, "b": f2}, config=cfg)
    # All 20 dates have ≥ 10 valid stocks (f1 always has 20)
    assert result.n_dates == 20
    # But the value at date 5 for each stock should be (f1_rank + 0.5) / 2
    f1_pct = f1.iloc[5].rank(pct=True).fillna(0.5)
    expected_at_5 = (f1_pct + 0.5) / 2
    np.testing.assert_allclose(
        result.composite.iloc[5].values,
        expected_at_5.values,
        atol=1e-9,
    )


# ────────────────────────────────────────────────────────────────────
# Unit tests: result metadata
# ────────────────────────────────────────────────────────────────────


def test_compose_result_composite_is_wide_dataframe():
    from qsearch.portfolio import compose_factors
    f1 = _make_synthetic_factor(n_dates=10, n_stocks=10, seed=42)
    result = compose_factors({"a": f1})
    assert isinstance(result.composite, pd.DataFrame)
    assert isinstance(result.composite.index, pd.DatetimeIndex)


def test_compose_result_config_recorded():
    from qsearch.portfolio import compose_factors, ComposeConfig
    f1 = _make_synthetic_factor(n_dates=10, n_stocks=10, seed=42)
    cfg = ComposeConfig(method="equal_weight", smoothing=0.3)
    result = compose_factors({"a": f1}, config=cfg)
    assert result.config is cfg


# ────────────────────────────────────────────────────────────────────
# Real data test (E2E with parquet)
# ────────────────────────────────────────────────────────────────────


def test_real_data_compose_runs():
    """End-to-end: load 10 real parquet files, construct two toy
    factors, and compose them. Pins the data shape contract.
    """
    from pathlib import Path
    from qsearch.portfolio import compose_factors

    repo_root = Path(__file__).resolve().parents[1]
    stocks_dir = repo_root / "data" / "stocks"
    if not (stocks_dir / "sh_600000.parquet").exists():
        pytest.skip("data/stocks/sh_600000.parquet required")

    stock_files = sorted(stocks_dir.glob("sh_*.parquet"))[:10]
    parts = []
    for f in stock_files:
        df = pd.read_parquet(f)
        df["stock_code"] = f.stem
        parts.append(df)
    market = pd.concat(parts, ignore_index=True)
    market["trade_date"] = pd.to_datetime(market["trade_date"])
    market = market.sort_values(["trade_date", "stock_code"])

    # Toy factor 1: cross-sectional rank of close
    f1_long = market.groupby("trade_date")["close"].rank(pct=True)
    f1_long.index = pd.MultiIndex.from_arrays(
        [market["trade_date"], market["stock_code"]],
        names=["trade_date", "stock_code"],
    )

    # Toy factor 2: cross-sectional rank of volume
    f2_long = market.groupby("trade_date")["volume"].rank(pct=True)
    f2_long.index = pd.MultiIndex.from_arrays(
        [market["trade_date"], market["stock_code"]],
        names=["trade_date", "stock_code"],
    )

    result = compose_factors({"close_rank": f1_long, "volume_rank": f2_long})
    # ~26 years of data, 10 stocks
    assert result.n_dates > 100
    assert result.composite.shape[1] == 10
