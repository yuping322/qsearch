"""P-R-Q4.4 — Tests for qgrid.engine.neutralize.

Covers industry_neutralize, cap_neutralize, and the unified neutralize
wrapper with synthetic cross-sectional data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ── Helpers ─────────────────────────────────────────────────────────


def _make_multiindex() -> pd.MultiIndex:
    return pd.MultiIndex.from_tuples(
        [
            ("2024-01-01", "A"),
            ("2024-01-01", "B"),
            ("2024-01-01", "C"),
            ("2024-01-01", "D"),
            ("2024-01-02", "A"),
            ("2024-01-02", "B"),
            ("2024-01-02", "C"),
            ("2024-01-02", "D"),
        ],
        names=["trade_date", "stock_code"],
    )


# ── industry_neutralize: demean ────────────────────────────────────


def test_industry_demean_basic():
    from qsearch.engine import industry_neutralize

    idx = _make_multiindex()
    fv = pd.Series([1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0], index=idx)
    ind = pd.Series(["Tech", "Tech", "Fin", "Fin"] * 2, index=idx)

    result = industry_neutralize(fv, ind, method="demean")

    # Tech mean day1 = 1.5, day2 = 2.5
    assert abs(result.loc[("2024-01-01", "A")] - (-0.5)) < 1e-9
    assert abs(result.loc[("2024-01-01", "B")] - (0.5)) < 1e-9
    # Fin mean day1 = 3.5, day2 = 4.5
    assert abs(result.loc[("2024-01-01", "C")] - (-0.5)) < 1e-9
    assert abs(result.loc[("2024-01-01", "D")] - (0.5)) < 1e-9


def test_industry_demean_single_group():
    """When all stocks share one industry on a single date, the demeaned
    group should have mean ~0 (industry mean subtracted from every value)."""
    from qsearch.engine import industry_neutralize

    idx = pd.MultiIndex.from_tuples(
        [("2024-01-01", "A"), ("2024-01-01", "B"), ("2024-01-01", "C"), ("2024-01-01", "D")],
        names=["trade_date", "stock_code"],
    )
    fv = pd.Series([1.0, 2.0, 3.0, 4.0], index=idx)
    ind = pd.Series(["All", "All", "All", "All"], index=idx)

    result = industry_neutralize(fv, ind, method="demean")
    # After industry-mean subtraction, the group mean should be ~0
    assert abs(result.mean()) < 1e-9
    # All stocks get the same shift (industry mean = 2.5)
    expected = pd.Series([-1.5, -0.5, 0.5, 1.5], index=idx)
    assert np.allclose(result.values, expected.values, atol=1e-9)


def test_industry_demean_mismatched_length_raises():
    from qsearch.engine import industry_neutralize

    with pytest.raises(ValueError, match="same length"):
        industry_neutralize(pd.Series([1.0, 2.0]), pd.Series(["A"]))


# ── industry_neutralize: zscore ────────────────────────────────────


def test_industry_zscore_basic():
    from qsearch.engine import industry_neutralize

    # 6 stocks: Tech=(1,2,3) Fin=(4,5,6); each industry has 3 → std sample = 1
    idx = pd.MultiIndex.from_tuples(
        [
            ("2024-01-01", "A"), ("2024-01-01", "B"), ("2024-01-01", "C"),
            ("2024-01-01", "D"), ("2024-01-01", "E"), ("2024-01-01", "F"),
        ],
        names=["trade_date", "stock_code"],
    )
    fv = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=idx)
    ind = pd.Series(["Tech", "Tech", "Tech", "Fin", "Fin", "Fin"], index=idx)

    result = industry_neutralize(fv, ind, method="zscore")
    # Tech: mean=2, std=1 (sample) -> [-1, 0, 1]
    assert abs(result.loc[("2024-01-01", "A")] - (-1.0)) < 1e-9
    assert abs(result.loc[("2024-01-01", "B")] - 0.0) < 1e-9
    assert abs(result.loc[("2024-01-01", "C")] - 1.0) < 1e-9
    # Fin: mean=5, std=1 -> [-1, 0, 1]
    assert abs(result.loc[("2024-01-01", "D")] - (-1.0)) < 1e-9
    assert abs(result.loc[("2024-01-01", "E")] - 0.0) < 1e-9
    assert abs(result.loc[("2024-01-01", "F")] - 1.0) < 1e-9


def test_industry_zscore_small_group_zero_fallback():
    """Groups smaller than min_group_size get zero with fallback='zero'."""
    from qsearch.engine import industry_neutralize

    idx = _make_multiindex()
    fv = pd.Series(np.arange(1.0, 9.0), index=idx)
    ind = pd.Series(["Solo", "Tech", "Tech", "Fin", "Solo", "Tech", "Tech", "Fin"], index=idx)

    result = industry_neutralize(fv, ind, method="zscore", min_group_size=3)
    assert result.loc[("2024-01-01", "A")] == 0.0
    assert result.loc[("2024-01-02", "A")] == 0.0


def test_industry_zscore_small_group_global_fallback():
    """Groups smaller than min_group_size get global z-score with fallback='global'."""
    from qsearch.engine import industry_neutralize

    idx = pd.MultiIndex.from_tuples(
        [("2024-01-01", "A"), ("2024-01-01", "B"), ("2024-01-01", "C")],
        names=["trade_date", "stock_code"],
    )
    fv = pd.Series([1.0, 2.0, 3.0], index=idx)
    ind = pd.Series(["Solo", "Tech", "Tech"], index=idx)

    result = industry_neutralize(fv, ind, method="zscore", min_group_size=3, fallback="global")
    # Solo gets global z-score: mean=2, std=1 -> -1
    assert abs(result.loc[("2024-01-01", "A")] - (-1.0)) < 1e-9


# ── industry_neutralize: regression ────────────────────────────────


def test_industry_regression_basic():
    from qsearch.engine import industry_neutralize

    idx = _make_multiindex()
    fv = pd.Series([1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0], index=idx)
    ind = pd.Series(["Tech", "Tech", "Fin", "Fin"] * 2, index=idx)

    result = industry_neutralize(fv, ind, method="regression")
    # Residuals should be demeaned within each dummy group
    assert np.isfinite(result).all()


# ── cap_neutralize ──────────────────────────────────────────────────


def test_cap_neutralize_basic():
    from qsearch.engine import cap_neutralize

    # 6 stocks; factor perfectly linear in log(cap) -> residual ~ 0
    idx = pd.MultiIndex.from_tuples(
        [
            ("2024-01-01", "A"), ("2024-01-01", "B"), ("2024-01-01", "C"),
            ("2024-01-01", "D"), ("2024-01-01", "E"), ("2024-01-01", "F"),
        ],
        names=["trade_date", "stock_code"],
    )
    cap = pd.Series([1.0, 10.0, 100.0, 1000.0, 50.0, 500.0], index=idx)
    log_cap = np.log(cap + 1)
    fv = 2.0 + 3.0 * log_cap

    result = cap_neutralize(fv, cap)
    assert np.allclose(result.values, 0.0, atol=1e-6)


def test_cap_neutralize_not_enough_obs():
    from qsearch.engine import cap_neutralize

    idx = pd.MultiIndex.from_tuples(
        [("2024-01-01", "A"), ("2024-01-01", "B")],
        names=["trade_date", "stock_code"],
    )
    fv = pd.Series([1.0, 2.0], index=idx)
    cap = pd.Series([10.0, 20.0], index=idx)

    result = cap_neutralize(fv, cap, min_obs=5)
    # Should return original values unchanged
    assert np.allclose(result.values, fv.values)


def test_cap_neutralize_mismatched_length_raises():
    from qsearch.engine import cap_neutralize

    with pytest.raises(ValueError, match="same length"):
        cap_neutralize(pd.Series([1.0, 2.0]), pd.Series([1.0]))


# ── unified neutralize wrapper ──────────────────────────────────────


def test_neutralize_skips_when_no_cols():
    from qsearch.engine import neutralize

    fv = pd.Series([1.0, 2.0, 3.0])
    df = pd.DataFrame({"trade_date": ["2024-01-01"] * 3, "stock_code": ["A", "B", "C"]})

    result = neutralize(fv, df)
    assert np.allclose(result.values, fv.values)


def test_neutralize_industry_via_df():
    from qsearch.engine import neutralize

    idx = _make_multiindex()
    fv = pd.Series([1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0], index=idx)
    df = pd.DataFrame(
        {
            "trade_date": idx.get_level_values("trade_date"),
            "stock_code": idx.get_level_values("stock_code"),
            "industry": ["Tech", "Tech", "Fin", "Fin"] * 2,
        },
        index=idx,
    )

    result = neutralize(fv, df, industry_col="industry", method="demean")
    assert abs(result.loc[("2024-01-01", "A")] - (-0.5)) < 1e-9


def test_neutralize_cap_via_df():
    from qsearch.engine import neutralize

    idx = pd.MultiIndex.from_tuples(
        [
            ("2024-01-01", "A"), ("2024-01-01", "B"), ("2024-01-01", "C"),
            ("2024-01-01", "D"), ("2024-01-01", "E"), ("2024-01-01", "F"),
        ],
        names=["trade_date", "stock_code"],
    )
    cap = pd.Series([1.0, 10.0, 100.0, 1000.0, 50.0, 500.0], index=idx)
    log_cap = np.log(cap + 1)
    fv = 2.0 + 3.0 * log_cap
    df = pd.DataFrame(
        {
            "trade_date": idx.get_level_values("trade_date"),
            "stock_code": idx.get_level_values("stock_code"),
            "market_cap": cap.values,
        },
        index=idx,
    )

    result = neutralize(fv, df, cap_col="market_cap")
    assert np.allclose(result.values, 0.0, atol=1e-6)


def test_neutralize_both():
    from qsearch.engine import neutralize

    idx = _make_multiindex()
    fv = pd.Series([1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0], index=idx)
    cap = pd.Series([1.0, 10.0, 100.0, 1000.0] * 2, index=idx)
    df = pd.DataFrame(
        {
            "trade_date": idx.get_level_values("trade_date"),
            "stock_code": idx.get_level_values("stock_code"),
            "industry": ["Tech", "Tech", "Fin", "Fin"] * 2,
            "market_cap": cap.values,
        },
        index=idx,
    )

    result = neutralize(fv, df, industry_col="industry", cap_col="market_cap")
    assert np.isfinite(result).all()


def test_neutralize_length_mismatch_raises():
    from qsearch.engine import neutralize

    # Mismatched index should raise (cannot reindex)
    fv = pd.Series([1.0, 2.0, 3.0], index=["x", "y", "z"])
    df = pd.DataFrame({"trade_date": ["2024"], "stock_code": ["A"]}, index=["missing"])
    with pytest.raises((ValueError, KeyError)):
        neutralize(fv, df, industry_col="industry")
