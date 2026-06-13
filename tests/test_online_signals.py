"""Tests for qsearch.services.online.signals — factor signal computation.

Covers:
  1. FactorSignal dataclass
  2. strip_outer_rank
  3. safe_apply_factor
  4. compute_factor_signals (with synthetic data)
  5. Edge cases: empty data, single date, NaN values
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qsearch.services.online.signals import (
    FactorSignal,
    compute_factor_signals,
    safe_apply_factor,
    strip_outer_rank,
    sanitize_for_json,
)


# ══════════════════════════════════════════════════════════════════
# FactorSignal dataclass
# ══════════════════════════════════════════════════════════════════


class TestFactorSignal:
    def test_defaults(self):
        """FactorSignal should accept all fields."""
        fs = FactorSignal(
            factor_id="f1",
            factor_name="Test",
            category="trend",
            signal_description="desc",
            direction="转强",
            dispersion="中等",
            top_stocks=[("a", 1.0)],
            bottom_stocks=[("b", 0.0)],
            today_mean=0.5,
            yesterday_mean=0.4,
            pct_above_median=60.0,
            top10_pct_change=0.01,
            percentile_20d=75.0,
            zscore_20d=1.5,
            signal_strength=2,
        )
        assert fs.factor_id == "f1"
        assert fs.direction == "转强"
        assert fs.signal_strength == 2

    def test_direction_zh_values(self):
        """Direction should accept Chinese values."""
        for d in ["转强", "转弱", "持平"]:
            fs = FactorSignal(
                factor_id="f1", factor_name="T", category="trend",
                signal_description="", direction=d, dispersion="中等",
                top_stocks=[], bottom_stocks=[], today_mean=0.0,
                yesterday_mean=0.0, pct_above_median=50.0,
                top10_pct_change=0.0, percentile_20d=50.0,
                zscore_20d=0.0, signal_strength=0,
            )
            assert fs.direction == d


# ══════════════════════════════════════════════════════════════════
# strip_outer_rank
# ══════════════════════════════════════════════════════════════════


class TestStripOuterRank:
    def test_simple_rank(self):
        assert strip_outer_rank("rank(close)") == "close"

    def test_rank_with_expression(self):
        assert strip_outer_rank("rank(close / open)") == "close / open"

    def test_rank_with_nested_parens(self):
        result = strip_outer_rank("rank(ts_mean(close, 20))")
        assert result == "ts_mean(close, 20)"

    def test_no_rank(self):
        expr = "close / open"
        assert strip_outer_rank(expr) == expr

    def test_rank_not_outer(self):
        """rank() as part of larger expression should not be stripped."""
        expr = "rank(close) - rank(open)"
        assert strip_outer_rank(expr) == expr

    def test_rank_with_negation(self):
        assert strip_outer_rank("rank(-1 * close)") == "-1 * close"

    def test_empty_string(self):
        assert strip_outer_rank("") == ""

    def test_whitespace_handling(self):
        assert strip_outer_rank("  rank(close)  ") == "close"


# ══════════════════════════════════════════════════════════════════
# safe_apply_factor
# ══════════════════════════════════════════════════════════════════


class TestSafeApplyFactor:
    def test_successful_apply(self):
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        result = safe_apply_factor(df, lambda x: x["a"] * 2)
        assert isinstance(result, pd.Series)
        assert result.tolist() == [2.0, 4.0, 6.0]

    def test_error_returns_nan(self):
        df = pd.DataFrame({"a": [1.0, 2.0]})

        def bad_func(x):
            raise ValueError("test error")

        result = safe_apply_factor(df, bad_func)
        assert result.isna().all()

    def test_series_index_preserved(self):
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=[10, 20, 30])
        result = safe_apply_factor(df, lambda x: x["a"] * 2)
        assert list(result.index) == [10, 20, 30]


# ══════════════════════════════════════════════════════════════════
# sanitize_for_json
# ══════════════════════════════════════════════════════════════════


class TestSanitizeForJson:
    def test_nan_to_none(self):
        assert sanitize_for_json(float("nan")) is None

    def test_inf_to_none(self):
        assert sanitize_for_json(float("inf")) is None

    def test_normal_float(self):
        assert sanitize_for_json(3.14) == 3.14

    def test_dict_with_nan(self):
        result = sanitize_for_json({"a": float("nan"), "b": 1.0})
        assert result["a"] is None
        assert result["b"] == 1.0

    def test_list_with_nan(self):
        result = sanitize_for_json([1.0, float("nan"), 3.0])
        assert result[0] == 1.0
        assert result[1] is None
        assert result[2] == 3.0


# ══════════════════════════════════════════════════════════════════
# compute_factor_signals
# ══════════════════════════════════════════════════════════════════


@pytest.fixture
def sample_market_df():
    """Create synthetic market data with 100 stocks over 100 days."""
    np.random.seed(42)
    n_stocks = 100
    n_days = 100
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    records = []
    for i in range(n_stocks):
        code = f"sh.{600000 + i:06d}"
        price = 10.0 + i * 0.5
        for d in dates:
            price *= 1 + np.random.normal(0.0005, 0.02)
            records.append({
                "trade_date": d,
                "stock_code": code,
                "open": price * (1 + np.random.normal(0, 0.005)),
                "high": price * (1 + abs(np.random.normal(0, 0.01))),
                "low": price * (1 - abs(np.random.normal(0, 0.01))),
                "close": price,
                "volume": max(1, int(np.random.lognormal(15, 1))),
                "amount": np.random.lognormal(18, 1),
                "pct_change": np.random.normal(0, 2),
                "turnover_rate": np.random.uniform(0, 0.1),
            })
    df = pd.DataFrame(records)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    df["returns"] = df.groupby("stock_code")["close"].pct_change()
    return df


class TestComputeFactorSignals:
    def test_basic_signals(self, sample_market_df):
        """Compute signals for basic templates."""
        templates = [
            {"id": "mom", "name": "Momentum", "category": "trend",
             "expression": "rank(close / ts_mean(close, 20))",
             "signal_description": "Price momentum"},
            {"id": "vol", "name": "Volume", "category": "liquidity",
             "expression": "rank(volume / ts_mean(volume, 20))",
             "signal_description": "Volume ratio"},
        ]
        signals = compute_factor_signals(sample_market_df, templates)
        assert len(signals) == 2
        for s in signals:
            assert s.factor_id in ["mom", "vol"]
            assert s.direction in ["转强", "转弱", "持平"]
            assert s.dispersion in ["高分化", "中等", "低分化"]
            assert -2 <= s.signal_strength <= 2

    def test_empty_templates(self, sample_market_df):
        signals = compute_factor_signals(sample_market_df, [])
        assert signals == []

    def test_insufficient_data(self):
        """Less than 2 dates should return empty."""
        df = pd.DataFrame({
            "trade_date": pd.to_datetime(["2024-01-01"]),
            "stock_code": ["sh.600000"],
            "close": [10.0],
            "volume": [1000],
        })
        templates = [{"id": "t1", "name": "T1", "category": "trend",
                       "expression": "rank(close)", "signal_description": ""}]
        signals = compute_factor_signals(df, templates)
        assert signals == []

    def test_single_stock(self, sample_market_df):
        """Should work with a single stock."""
        single = sample_market_df[sample_market_df["stock_code"] == sample_market_df["stock_code"].iloc[0]].copy()
        templates = [{"id": "t1", "name": "T1", "category": "trend",
                       "expression": "rank(close)", "signal_description": ""}]
        signals = compute_factor_signals(single, templates)
        # With single stock, cross-sectional rank is always 1.0
        # Signal should still compute
        assert len(signals) <= 1

    def test_with_returns_column(self, sample_market_df):
        """Should handle returns column for volatility computation."""
        templates = [{"id": "vol", "name": "Vol", "category": "volatility",
                       "expression": "rank(ts_std(returns, 20))",
                       "signal_description": ""}]
        signals = compute_factor_signals(sample_market_df, templates)
        assert len(signals) == 1
        assert signals[0].category == "volatility"

    def test_strip_rank_inside_signal(self, sample_market_df):
        """Signal computation should strip outer rank for raw values."""
        templates = [
            {"id": "raw", "name": "Raw", "category": "trend",
             "expression": "rank(close / ts_mean(close, 20))",
             "signal_description": ""},
        ]
        signals = compute_factor_signals(sample_market_df, templates)
        assert len(signals) == 1
        # Today mean should not be exactly 0.5 (which rank would produce)
        assert signals[0].today_mean != 0.5
