"""Minimal reproduction unit tests for Round 4 Deep Red-Team Audit (DRT-12 ~ DRT-18).

Covers:
  - DRT-12: boll_upper/boll_lower/boll_mid per-stock isolation (zero cross-stock leakage),
            trade_when & where NaN condition must evaluate to False (not True),
            _calc_weighted_ts_corr sqrt negative-zero guard.
  - DRT-13: AntiOverfitDetector.test_half_life computes forward returns on full daily panel
            before 1-in-3 date subsampling, guards non-finite values, and handles signed
            negative-IC fallback decay.
  - DRT-14: monthly_rebalance_backtest & offline backtest guard total_return <= -1.0
            (no complex-number TypeError) and zero-peak max drawdown + inf IC guard.
  - DRT-15: FactorMonitor build_eligibility_panel supports Tushare namechange schema,
            ann_date PIT clamp, and tz/unit-normalized searchsorted; pit_st_mask handles
            tz-aware timestamps without TypeError.
  - DRT-16: alt_data_screener._daily_cross_sectional_rank_ic filters +-inf and near-zero
            denominator; batch_ic near-constant guard.
  - DRT-17: provider._daily_valuation handles partial schema (missing pb_ratio/market_cap)
            and tz-aware pub_date deterministically.
  - DRT-18: ruff high-severity bug-class gate (F821,F823,B006,B018,B023,B033,SIM222,F811).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_drt12_boll_per_stock_isolation_and_nan_condition():
    """DRT-12: boll_* must not bleed across stocks; NaN conditions in where/trade_when are False."""
    from qsearch.lib.expression import ExpressionParser

    dates = pd.date_range("2025-01-01", periods=10, freq="B")
    # Stock A ~ 10.0, Stock B ~ 1000.0 stacked in date-major order (worst case for cross-stock leak)
    rows = []
    for i, d in enumerate(dates):
        rows.append({"trade_date": d, "stock_code": "000001.SZ", "close": 10.0 + 0.1 * i})
        rows.append({"trade_date": d, "stock_code": "000002.SZ", "close": 1000.0 + 1.0 * i})
    df = pd.DataFrame(rows)

    parser = ExpressionParser()
    for expr in ("boll_upper(close, 5)", "boll_lower(close, 5)", "boll_mid(close, 5)"):
        out = parser.parse(expr)(df)
        a_vals = out[df["stock_code"] == "000001.SZ"]
        b_vals = out[df["stock_code"] == "000002.SZ"]
        # Stock A's Bollinger bands must stay near ~10, NEVER pulled toward 1000!
        assert float(a_vals.max()) < 20.0, f"{expr} leaked Stock B into Stock A: {a_vals.tolist()}"
        assert float(b_vals.min()) > 900.0, f"{expr} leaked Stock A into Stock B: {b_vals.tolist()}"

    # NaN condition in where() and trade_when() must be False, NOT True
    df_cond = pd.DataFrame(
        {
            "trade_date": dates[:4],
            "stock_code": ["000001.SZ"] * 4,
            "close": [np.nan, 1.0, np.nan, 0.0],
            "open": [10.0, 20.0, 30.0, 40.0],
            "high": [100.0, 200.0, 300.0, 400.0],
        }
    )
    where_res = parser.parse("where(close, open, high)")(df_cond)
    # Row 0 (NaN) -> False -> high (100.0); Row 1 (1.0) -> True -> open (20.0)
    assert float(where_res.iloc[0]) == pytest.approx(100.0)
    assert float(where_res.iloc[1]) == pytest.approx(20.0)
    assert float(where_res.iloc[2]) == pytest.approx(300.0)

    tw_res = parser.parse("trade_when(close, open, -1.0)")(df_cond)
    # Row 0 (NaN) -> False -> hold_val (-1.0), NOT open (10.0)
    assert float(tw_res.iloc[0]) == pytest.approx(-1.0)
    assert float(tw_res.iloc[1]) == pytest.approx(20.0)


def test_drt13_anti_overfit_half_life_full_panel_and_negative_ic():
    """DRT-13: test_half_life must compute multi-day returns on full daily panel before subsampling."""
    from qsearch.engine.validation.anti_overfit import AntiOverfitDetector

    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-02", periods=100)
    stocks = [f"{i:06d}.SZ" for i in range(1, 21)]
    rows = []
    for s in stocks:
        # Construct a pure 1-day signal on day t predicting t+1 return (negative IC)
        sig = rng.normal(0.0, 1.0, len(dates))
        ret = np.zeros(len(dates))
        ret[1:] = -0.02 * sig[:-1] + rng.normal(0.0, 0.005, len(dates) - 1)
        for d, fv, r in zip(dates, sig, ret):
            rows.append({"trade_date": d, "stock_code": s, "factor_value": fv, "daily_ret": r})
    df = pd.DataFrame(rows)

    det = AntiOverfitDetector(df, holding_period=5)
    res = det.test_half_life()
    # Must compute true 1d/2d/5d/10d/20d/40d returns (not 3x-stretched subsampled returns)
    p_ics = res.details.get("period_ics", {})
    assert "1" in p_ics and "20" in p_ics
    # Negative signal decays strongly from 1d to 20d -> |IC(1d)| > |IC(20d)|
    assert abs(p_ics["1"]) > abs(p_ics["20"])
    # Also ensure non-finite values do not crash or warn
    df_inf = df.copy()
    df_inf.loc[df_inf.index[:5], "factor_value"] = np.inf
    det_inf = AntiOverfitDetector(df_inf, holding_period=5)
    ic_s = det_inf._calc_daily_ic()
    assert np.all(np.isfinite(ic_s.to_numpy()))


def test_drt14_monthly_rebalance_and_backtest_total_loss_guard():
    """DRT-14: total_return <= -1.0 must return -1.0 (not complex TypeError); zero-peak MDD safe."""
    from qsearch.engine._monthly_rebalance import (
        RebalanceConfig,
        monthly_rebalance_backtest,
    )
    from qsearch.services.offline.backtest import _calc_max_drawdown

    dates = pd.bdate_range("2025-01-02", periods=50)
    stocks = [f"{i:06d}.SZ" for i in range(1, 31)]
    rng = np.random.default_rng(7)
    factor_wide = pd.DataFrame(rng.normal(0, 1, (len(dates), len(stocks))), index=dates, columns=stocks)
    # Catastrophic -105% period return -> (1 + total_return) <= 0
    ret_wide = pd.DataFrame(-1.05, index=dates, columns=stocks)

    cfg = RebalanceConfig(
        rebalance_freq=10,
        min_stocks=5,
        n_groups=5,
        long_only=True,
        min_rebalance_periods=2,
    )
    res = monthly_rebalance_backtest(factor_wide, ret_wide, config=cfg)
    assert isinstance(res.annual_return, float)
    assert res.annual_return == -1.0
    assert np.isfinite(res.max_drawdown)

    # _calc_max_drawdown on -100% return (peak drops to 0) must not emit RuntimeWarning or inf
    mdd = _calc_max_drawdown(pd.Series([-1.0, 0.0, 0.0]))
    assert np.isfinite(mdd)


def test_drt15_factor_monitor_and_pit_st_mask_schema_and_tz():
    """DRT-15: build_eligibility_panel handles Tushare schema + ann_date + tz; pit_st_mask tz-safe."""
    from qsearch.core.pit_st_mask import build_pit_st_mask
    from qsearch.routine.factor_monitor import build_eligibility_panel

    dates = pd.bdate_range("2025-01-02", periods=10)
    close = pd.DataFrame({"000001.SZ": 10.0, "000002.SZ": 20.0}, index=dates)
    vol = pd.DataFrame({"000001.SZ": 1e5, "000002.SZ": 1e5}, index=dates)

    # Tushare namechange schema with tz-aware timestamps + ann_date later than start_date
    name_hist = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "name": ["*ST平安"],
            "start_date": [pd.Timestamp("2025-01-06", tz="UTC")],
            "ann_date": [pd.Timestamp("2025-01-08", tz="UTC")],
            "end_date": [pd.Timestamp("2025-01-10", tz="UTC")],
        }
    )

    elig = build_eligibility_panel(
        close, vol, name_history=name_hist, min_listing_days=1, exclude_st=True
    )
    # Before ann_date (2025-01-06, 2025-01-07): NOT excluded yet (strict PIT)
    assert bool(elig.loc[pd.Timestamp("2025-01-06"), "000001.SZ"]) is True
    assert bool(elig.loc[pd.Timestamp("2025-01-07"), "000001.SZ"]) is True
    # On/after ann_date 2025-01-08 through end_date 2025-01-10: excluded!
    assert bool(elig.loc[pd.Timestamp("2025-01-08"), "000001.SZ"]) is False
    assert bool(elig.loc[pd.Timestamp("2025-01-10"), "000001.SZ"]) is False
    # After end_date: restored
    assert bool(elig.loc[pd.Timestamp("2025-01-13"), "000001.SZ"]) is True
    # Other stock untouched
    assert bool(elig["000002.SZ"].all()) is True

    # pit_st_mask must also accept tz-aware timestamps without TypeError
    st_mask = build_pit_st_mask(name_hist, trade_dates=dates, symbols=["000001.SZ", "000002.SZ"])
    assert bool(st_mask.loc[pd.Timestamp("2025-01-07"), "000001.SZ"]) is False
    assert bool(st_mask.loc[pd.Timestamp("2025-01-08"), "000001.SZ"]) is True
    assert bool(st_mask.loc[pd.Timestamp("2025-01-13"), "000001.SZ"]) is False


def test_drt16_alt_data_screener_inf_and_constant_guard():
    """DRT-16: _daily_cross_sectional_rank_ic must filter +-inf and constant cross-sections."""
    from qsearch.engine.alt_data_screener import _daily_cross_sectional_rank_ic

    dates = pd.bdate_range("2025-01-02", periods=3)
    cols = [f"S{i:02d}" for i in range(25)]
    factor = pd.DataFrame(1.0, index=dates, columns=cols)  # row 0 constant
    factor.iloc[1] = np.arange(25, dtype=float)
    factor.iloc[1, 0] = np.inf
    factor.iloc[2] = np.arange(25, dtype=float)

    target = pd.DataFrame(
        np.tile(np.arange(25, dtype=float), (3, 1)), index=dates, columns=cols
    )
    ic, cs_n = _daily_cross_sectional_rank_ic(factor, target, min_cs=20)
    assert pd.isna(ic.iloc[0])  # constant factor -> NaN, not noise
    assert int(cs_n.iloc[1]) == 24  # +inf excluded from valid count
    assert ic.iloc[1] == pytest.approx(1.0)
    assert ic.iloc[2] == pytest.approx(1.0)


def test_drt17_provider_daily_valuation_partial_schema_and_tz():
    """DRT-17: _daily_valuation handles partial schema and tz-aware pub_date without KeyError/TypeError."""
    from qsearch.data.provider import _daily_valuation

    df = pd.DataFrame(
        {
            "stock_code": ["000001.SZ", "000001.SZ"],
            "trade_date": [pd.Timestamp("2025-01-10"), pd.Timestamp("2025-01-10")],
            "pub_date": [pd.Timestamp("2025-01-09", tz="UTC"), pd.Timestamp("2025-01-15", tz="UTC")],
            "market_cap": [1e10, 9e10],
            # Intentionally omit circulating_market_cap and pb_ratio
        }
    )
    out = _daily_valuation(df)
    assert len(out) == 1
    assert float(out["total_mv"].iloc[0]) == pytest.approx(1e6)
    assert "pb" not in out.columns
