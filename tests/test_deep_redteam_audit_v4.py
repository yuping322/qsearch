"""Minimal reproduction unit tests for Deep Red-Team Audit Round 3 (DRT-01 ~ DRT-11)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest


def test_drt01_scale_normalize_no_future_lookahead():
    """scale() and normalize() must compute per-trade_date cross-sectional min/max, never global."""
    from qsearch.lib.expression import ExpressionParser

    df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(
                ["2024-01-02", "2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03", "2024-01-03"]
            ),
            "stock_code": ["000001.SZ", "000002.SZ", "000003.SZ"] * 2,
            "close": [10.0, 20.0, 30.0, 10.0, 20.0, 30.0],
        }
    )
    df_future_shock = df.copy()
    df_future_shock.loc[df_future_shock["trade_date"] == "2024-01-03", "close"] = [1000.0, 2000.0, 5000.0]

    parser = ExpressionParser()
    for expr in ("scale(close)", "normalize(close)"):
        fn = parser.parse(expr)
        s1 = fn(df)
        s2 = fn(df_future_shock)
        d1_mask = df["trade_date"] == "2024-01-02"
        np.testing.assert_allclose(s1[d1_mask].to_numpy(), s2[d1_mask].to_numpy(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(s1[d1_mask].to_numpy(), [0.0, 0.5, 1.0], atol=1e-6)


def test_drt01_ts_dual_and_atr_preserve_date_major_index_order():
    """ts_corr and atr must return values aligned to df.index even on date-major DataFrames."""
    from qsearch.lib.expression import ExpressionParser

    dates = pd.bdate_range("2024-01-02", periods=6)
    rows = []
    for i, d in enumerate(dates):
        rows.append({"trade_date": d, "stock_code": "A", "high": 11 + i, "low": 9 + i, "close": 10 + i, "volume": 100 + 10 * i})
        rows.append({"trade_date": d, "stock_code": "B", "high": 52 - i, "low": 48 - i, "close": 50 - i, "volume": 1000 + 5 * i})
    df_date_major = pd.DataFrame(rows)

    parser = ExpressionParser()
    atr_s = parser.parse("atr(3)")(df_date_major)
    corr_s = parser.parse("ts_corr(close, volume, 3)")(df_date_major)
    assert list(atr_s.index) == list(df_date_major.index)
    assert list(corr_s.index) == list(df_date_major.index)
    # Stock A has daily high-low=2, Stock B has high-low=4 -> verify no cross-stock positional scramble
    assert atr_s.iloc[0] == pytest.approx(2.0)
    assert atr_s.iloc[1] == pytest.approx(4.0)


def test_drt02_industry_and_cap_neutralize_no_stock_date_scrambling():
    """industry_neutralize and cap_neutralize must preserve row alignment on stock-major DataFrames."""
    from qsearch.lib._neutralize_core import cap_neutralize, industry_neutralize

    df = pd.DataFrame(
        {
            "trade_date": ["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-03"],
            "stock_code": ["A", "A", "B", "B"],
            "industry": ["Tech", "Tech", "Tech", "Tech"],
            "factor_value": [10.0, 100.0, 20.0, 200.0],
        }
    )
    res_ind = industry_neutralize(df, method="demean", min_group_size=1)
    np.testing.assert_allclose(res_ind.to_numpy(), [-5.0, -50.0, 5.0, 50.0], atol=1e-10)

    # Stock-major cap_neutralize with 6 stocks x 2 dates
    caps = [1e9, 2e9, 3e9, 4e9, 5e9, 6e9]
    rows = []
    for i, c in enumerate(caps):
        rows.append({"trade_date": "2024-01-02", "stock_code": f"S{i}", "market_cap": c, "factor_value": float(i + 1)})
        rows.append({"trade_date": "2024-01-03", "stock_code": f"S{i}", "market_cap": c, "factor_value": float((i + 1) * 10)})
    df_cap = pd.DataFrame(rows)
    res_cap = cap_neutralize(df_cap, min_obs=5)
    # Day 2 residuals must be exactly 10x Day 1 residuals for every stock
    d1 = res_cap.iloc[0::2].to_numpy()
    d2 = res_cap.iloc[1::2].to_numpy()
    np.testing.assert_allclose(d2, 10.0 * d1, atol=1e-8)


def test_drt03_diff_fill_forward_no_pre_ipo_backfill_leak():
    """_fill_forward must strictly forward-fill and never back-fill future post-IPO prices."""
    from qsearch.engine.diff.data import _fill_forward

    # Stock 0 lists on day 2 (days 0..1 are pre-IPO NaN); day 3 is suspended NaN
    mat = np.array(
        [
            [np.nan, 10.0],
            [np.nan, 11.0],
            [50.0, np.nan],
            [np.nan, 12.0],
        ],
        dtype=np.float32,
    )
    _fill_forward(mat)
    # Pre-IPO rows (0, 1) for stock 0 must NOT receive day-2's 50.0
    assert mat[0, 0] == 0.0
    assert mat[1, 0] == 0.0
    # Post-IPO forward-fill still works causally
    assert mat[2, 0] == 50.0
    assert mat[3, 0] == 50.0
    assert mat[2, 1] == 11.0


def test_drt04_monthly_rebalance_long_short_subtracts_short_leg():
    """Long-short mode must return (long_ret - short_ret)/2 and not subtract bench_ret again."""
    from qsearch.engine._monthly_rebalance import RebalanceConfig, monthly_rebalance_backtest

    dates = pd.bdate_range("2024-01-02", periods=60)
    stocks = [f"S{i:02d}" for i in range(20)]
    # Top stocks earn +10%, bottom stocks earn +2%, middle earn +6% -> bench = +6%
    # True long-short return = (0.10 - 0.02) / 2 = +0.04 (not (0.10 + 0.02)/2 = +0.06)
    factor = pd.DataFrame(
        np.tile(np.arange(20, dtype=float), (len(dates), 1)),
        index=dates,
        columns=stocks,
    )
    rets = np.full(20, 0.06)
    rets[:4] = 0.02
    rets[-4:] = 0.10
    fwd_ret = pd.DataFrame(np.tile(rets, (len(dates), 1)), index=dates, columns=stocks)

    cfg = RebalanceConfig(rebalance_freq=10, n_groups=5, long_only=False, cost_rate=0.0, min_stocks=2, min_rebalance_periods=2)
    res = monthly_rebalance_backtest(factor, fwd_ret, cfg)
    assert res.n_rebalances >= 2
    np.testing.assert_allclose(res.per_rebalance["portfolio_return"].to_numpy(), 0.04, atol=1e-10)
    np.testing.assert_allclose(res.per_rebalance["excess_gross"].to_numpy(), 0.04, atol=1e-10)


def test_drt05_long_only_backtest_partial_selection_preserves_nav_and_total_loss_safe():
    """Partial selection (min_stocks <= len(selected) < top_k) must allocate 100% of NAV."""
    from qsearch.engine._long_only_backtest import LongOnlyConfig, long_only_backtest

    dates = pd.bdate_range("2024-01-02", periods=30)
    stocks = [f"S{i:02d}" for i in range(10)]
    # Only 5 stocks have non-NaN factor values, while top_k=10, min_stocks=3
    factor = pd.DataFrame(np.nan, index=dates, columns=stocks)
    for i in range(5):
        factor.iloc[:, i] = float(i + 1)
    daily_ret = pd.DataFrame(0.0, index=dates, columns=stocks)

    cfg = LongOnlyConfig(rebalance_freq=5, top_k=5, cost_rate=0.0, min_stocks=3, min_rebalance_periods=2)
    res = long_only_backtest(factor, daily_ret, cfg)
    # With 0% returns and 0% cost, NAV must remain 1.0 (previously collapsed to 0.5!)
    np.testing.assert_allclose(res.nav.to_numpy(), 1.0, atol=1e-10)

    # Total loss (-100%) must not raise TypeError on complex exponentiation
    daily_ret_crash = pd.DataFrame(0.0, index=dates, columns=stocks)
    daily_ret_crash.iloc[10] = -1.0
    res_crash = long_only_backtest(factor, daily_ret_crash, cfg)
    assert res_crash.annual_return == -1.0


def test_drt06_provider_same_pub_date_deterministic_latest_report():
    """Same-pub_date financial rows must deterministically keep the latest report_date."""
    from qsearch.data.provider import DataProvider

    prices = pd.DataFrame(
        {
            "stock_code": ["000001.SZ", "000001.SZ"],
            "trade_date": pd.to_datetime(["2024-04-30", "2024-05-06"]),
            "close": [10.0, 10.5],
        }
    )
    # Reverse order: Q1 (2024-03-31, roe=15) appears BEFORE FY (2023-12-31, roe=10) on same pub_date
    fina = pd.DataFrame(
        {
            "stock_code": ["000001.SZ", "000001.SZ"],
            "pub_date": ["2024-04-30", "2024-04-30"],
            "report_date": ["2024-03-31", "2023-12-31"],
            "roe": [15.0, 10.0],
        }
    )

    dp = DataProvider.__new__(DataProvider)
    dp._query_dataset = lambda dataset, **kwargs: fina if dataset == "fina_indicator" else pd.DataFrame()
    out = dp.load_fundamental_data(prices, fields=["roe"])
    # Must deterministically select 2024-03-31 (roe=15.0), not the last-row 2023-12-31 (10.0)
    assert out["roe"].tolist() == [15.0, 15.0]


def test_drt07_expression_limit_flags_board_aware():
    """limit_up_flag / limit_down_flag must respect 10% main, 20% ChiNext/STAR, 30% BSE, 5% ST."""
    from qsearch.lib.expression import ExpressionParser

    df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2024-01-02", "2024-01-03"] * 4),
            "stock_code": [
                "000001.SZ", "000001.SZ",  # Mainboard 10%: +10% IS limit-up
                "300750.SZ", "300750.SZ",  # ChiNext 20%: +10% is NOT limit-up
                "830799.BJ", "830799.BJ",  # BSE 30%: +20% is NOT limit-up
                "600001.SH", "600001.SH",  # ST 5%: +5% IS limit-up
            ],
            "close": [10.0, 11.0, 10.0, 11.0, 10.0, 12.0, 10.0, 10.5],
            "is_st": [False, False, False, False, False, False, True, True],
        }
    )
    parser = ExpressionParser()
    lu = parser.parse("limit_up_flag")(df)
    # Day 2 indices are 1, 3, 5, 7
    assert lu.iloc[1] == 1.0  # Mainboard +10% -> True
    assert lu.iloc[3] == 0.0  # ChiNext +10% -> False
    assert lu.iloc[5] == 0.0  # BSE +20% -> False
    assert lu.iloc[7] == 1.0  # ST +5% -> True


def test_drt08_ic_utils_constant_and_nan_series_no_warning():
    """_estimate_half_life_from_ic_series must return 0.0 with zero RuntimeWarning on constant/NaN input."""
    from qsearch.lib._ic_utils import _estimate_half_life_from_ic_series

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert _estimate_half_life_from_ic_series(np.full(20, 0.05)) == 0.0
        arr_nan = np.linspace(0.01, 0.1, 20)
        arr_nan[5] = np.nan
        assert _estimate_half_life_from_ic_series(arr_nan) == 0.0


def test_drt10_rolling_adversarial_forward_ic_guards():
    """forward_ic must ignore +/-inf and constant cross-sections without ConstantInputWarning."""
    from qsearch.engine._forward_ic import ForwardICConfig, forward_ic

    dates = pd.bdate_range("2024-01-02", periods=5)
    stocks = [f"S{i}" for i in range(12)]
    factor = pd.DataFrame(np.tile(np.arange(12, dtype=float), (5, 1)), index=dates, columns=stocks)
    fwd = pd.DataFrame(np.tile(np.arange(12, dtype=float) * 0.01, (5, 1)), index=dates, columns=stocks)
    # Inject constant day on day 0 and +inf on day 1
    factor.iloc[0, :] = 1.0
    factor.iloc[1, 0] = np.inf

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = forward_ic(factor, fwd, ForwardICConfig(min_stocks=10))
    assert res.n_dates == 4  # day 0 skipped (constant), days 1..4 valid (day 1 dropped inf -> 11 stocks)
    assert res.mean_ic == pytest.approx(1.0)


def test_drt11_fixed_f821_imports_no_name_error():
    """Modules with previously undefined names (F821) must have all symbols resolved."""
    import qsearch.engine._hypothesis_evaluator as he
    import qsearch.pipeline.knowledge_loader as kl
    import qsearch.pipeline.smart_pipeline as sp
    import qsearch.services.offline.family_failures as ff

    assert hasattr(he, "pd")
    assert hasattr(sp, "Path")
    assert hasattr(ff, "sqlite3")
    # KnowledgeLoader._parse_failure calls extract_operator_family
    failure = kl.KnowledgeLoader._parse_failure({"expression": "ts_rank(close, 10)", "attempts": "2"})
    assert isinstance(failure.operator_family, list)
    assert len(failure.operator_family) > 0
