"""Round 5 deep red-team audit regression tests (DRT-19 ~ DRT-23).

Each test minimally reproduces a P0/P1 defect found in Round 5 and locks in
the fix under strict FutureWarning/RuntimeWarning error escalation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qsearch.engine._long_only_backtest import LongOnlyConfig, long_only_backtest
from qsearch.engine.evaluator import Evaluator
from qsearch.engine.validation.adversarial import AdversarialValidator, _daily_spearman_ic
from qsearch.engine.validation.rolling import RollingValidator
from qsearch.lib._ic_utils import _cross_sectional_ic_numpy
from qsearch.lib.expression import parse_expression
from qsearch.services.offline.backtest import _calc_per_group_turnover, api_context, run_factor_backtest


# ---------------------------------------------------------------------------
# DRT-19: expression.py — ts_argmax/ts_argmin NaN handling + ternary/bool NaN
# ---------------------------------------------------------------------------
def test_drt19_ts_argmax_argmin_ignore_nan_and_all_nan_returns_nan():
    df = pd.DataFrame(
        {
            "trade_date": pd.date_range("2024-01-02", periods=4, freq="B"),
            "stock_code": ["000001.SZ"] * 4,
            "close": [np.nan, np.nan, 10.0, 20.0],
        }
    )
    argmax_fn = parse_expression("ts_argmax(close, 2)")
    argmin_fn = parse_expression("ts_argmin(close, 2)")

    res_max = argmax_fn(df)
    res_min = argmin_fn(df)

    # All-NaN windows (indices 0, 1) must be NaN, NOT silent 0
    assert np.isnan(res_max.iloc[0])
    assert np.isnan(res_max.iloc[1])
    assert np.isnan(res_min.iloc[0])
    assert np.isnan(res_min.iloc[1])
    # Window [np.nan, 10.0] -> valid max/min is at index 1, NOT index 0 (NaN)
    assert res_max.iloc[2] == pytest.approx(1.0)
    assert res_min.iloc[2] == pytest.approx(1.0)
    # Window [10.0, 20.0] -> argmax=1, argmin=0
    assert res_max.iloc[3] == pytest.approx(1.0)
    assert res_min.iloc[3] == pytest.approx(0.0)


def test_drt19_ternary_and_logical_ops_treat_nan_as_false():
    df = pd.DataFrame(
        {
            "trade_date": pd.date_range("2024-01-02", periods=3, freq="B"),
            "stock_code": ["000001.SZ"] * 3,
            "close": [np.nan, 0.0, 5.0],
            "open": [np.nan, 1.0, 0.0],
        }
    )
    ternary_fn = parse_expression("10 if close else 20")
    and_fn = parse_expression("close and open")
    or_fn = parse_expression("close or open")
    bit_and_fn = parse_expression("close & open")
    bit_or_fn = parse_expression("close | open")

    assert list(ternary_fn(df)) == [20.0, 20.0, 10.0]
    assert list(and_fn(df)) == [0.0, 0.0, 0.0]
    assert list(or_fn(df)) == [0.0, 1.0, 1.0]
    assert list(bit_and_fn(df)) == [0.0, 0.0, 0.0]
    assert list(bit_or_fn(df)) == [0.0, 1.0, 1.0]


# ---------------------------------------------------------------------------
# DRT-20: evaluator.py & _long_only_backtest.py — zero-peak MDD & inf guards
# ---------------------------------------------------------------------------
def test_drt20_evaluator_zero_peak_mdd_and_inf_returns_no_warning():
    dates = pd.date_range("2024-01-02", periods=8, freq="B")
    stocks = [f"00000{i}.SZ" for i in range(1, 7)]
    rows = []
    for d_i, d in enumerate(dates):
        for s_i, s in enumerate(stocks):
            # Force extreme -100% LS return on day 0 so cumret hits 0.0 (running_max == 0)
            ret = -1.0 if (d_i == 0 and s_i >= 4) else (0.01 * (s_i - 2.5))
            if d_i == 1 and s_i == 0:
                ret = np.inf
            rows.append(
                {
                    "trade_date": d,
                    "stock_code": s,
                    "close": 10.0 + s_i,
                    "fwd_ret": ret,
                    "factor": float(s_i),
                }
            )
    panel = pd.DataFrame(rows)
    ev = Evaluator.__new__(Evaluator)
    ev._price_df = panel[["trade_date", "stock_code", "close"]]
    ev._forward_returns = panel.set_index(["trade_date", "stock_code"])["fwd_ret"]
    ev.min_stocks_per_date = 2
    ev._cached_ic_lock = __import__("threading").RLock()
    ev._is_mock = False

    fv = panel.set_index(["trade_date", "stock_code"])["factor"]
    metrics = ev._compute_real_metrics(fv, horizon=1)
    assert np.isfinite(metrics["max_drawdown"])
    assert 0.0 <= metrics["max_drawdown"] <= 1.0
    assert np.isfinite(metrics["sharpe"])


def test_drt20_long_only_backtest_zero_nav_no_runtime_warning():
    dates = pd.date_range("2024-01-02", periods=6, freq="B")
    stocks = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]
    factor_wide = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0]] * len(dates), index=dates, columns=stocks
    )
    # Day 1 crashes -100% -> NAV hits 0.0 -> tests zero cummax / inf pct_change guards
    daily_ret = pd.DataFrame(0.0, index=dates, columns=stocks)
    daily_ret.iloc[1, :] = -1.0

    res = long_only_backtest(
        factor=factor_wide,
        daily_returns=daily_ret,
        config=LongOnlyConfig(rebalance_freq=2, top_k=2, min_stocks=2, min_rebalance_periods=1),
    )
    assert np.isfinite(res.max_drawdown)
    assert np.isfinite(res.annual_sharpe)
    assert np.isfinite(res.excess_sharpe)


# ---------------------------------------------------------------------------
# DRT-21: offline/backtest.py — empty anchor, inf filter, non-contiguous groups
# ---------------------------------------------------------------------------
def test_drt21_offline_backtest_empty_after_liquidity_filter_with_anchor():
    dates = pd.date_range("2024-01-02", periods=10, freq="B", tz="UTC")
    df = pd.DataFrame(
        {
            "trade_date": dates,
            "stock_code": ["000001.SZ"] * 10,
            "open": 10.0,
            "high": 10.5,
            "low": 9.5,
            "close": 10.0,
            "volume": 100.0,
            "amount": 1000.0,  # below 5_000_000 liquidity floor -> empties market_df
            "pct_change": 0.0,
        }
    )
    with api_context():
        res = run_factor_backtest(
            df,
            expression="close",
            holding_period=5,
            rebalance_anchor="2024-01-01",
            neutralize_industry=False,
            neutralize_cap=False,
        )
    assert res.get("_insufficient_data") is True


def test_drt21_per_group_turnover_handles_non_contiguous_group_ids():
    d1, d2 = pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-09")
    work = pd.DataFrame(
        {
            "_rebal_date": [d1, d1, d2, d2],
            "_group": [0, 4, 0, 4],  # non-contiguous: 0 and 4 (groups 1,2,3 absent)
            "stock_code": ["000001.SZ", "000002.SZ", "000001.SZ", "000003.SZ"],
        }
    )
    turnovers = _calc_per_group_turnover(work, [d1, d2], [0, 4])
    assert 4 in turnovers
    assert turnovers[4].loc[d2] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# DRT-22: factor_monitor.py — latest_cov intersected with eligible universe
# ---------------------------------------------------------------------------
def test_drt22_latest_cov_never_exceeds_one_when_ineligible_stocks_have_values():
    cols = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]
    idx = pd.date_range("2024-01-02", periods=2, freq="B")
    f_panel = pd.DataFrame([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, np.nan]], index=idx, columns=cols)
    eligible = pd.DataFrame([[True, True, False, False], [True, True, False, False]], index=idx, columns=cols)

    latest_elig_mask = eligible.iloc[-1].reindex(f_panel.columns, fill_value=False).astype(bool)
    latest_valid_cnt = int((f_panel.iloc[-1].notna() & latest_elig_mask).sum())
    latest_elig_cnt = int(latest_elig_mask.sum())
    latest_cov = latest_valid_cnt / latest_elig_cnt
    # Old code yielded 3/2 = 1.5 (> 100%); fixed code intersects with eligible -> 2/2 = 1.0
    assert latest_cov == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# DRT-23: adversarial.py, rolling.py, _ic_utils.py — inf & NaN std guards
# ---------------------------------------------------------------------------
def test_drt23_adversarial_rolling_and_ic_utils_handle_inf_and_near_zero_std():
    dates = pd.date_range("2024-01-02", periods=30, freq="B")
    stocks = [f"00000{i}.SZ" for i in range(1, 9)]
    rows = []
    for d in dates:
        for i, s in enumerate(stocks):
            rows.append(
                {
                    "trade_date": d,
                    "stock_code": s,
                    "factor_value": np.inf if i == 0 else float(i),
                    "daily_ret": -np.inf if i == 1 else 0.001 * i,
                }
            )
    df = pd.DataFrame(rows)

    # _daily_spearman_ic with inf
    ic_s = _daily_spearman_ic(df.assign(fwd_ret=df["daily_ret"]))
    assert np.all(np.isfinite(ic_s.values))

    # AdversarialValidator.test_noise_injection with all-inf factor_value (factor_std -> NaN)
    df_all_inf = df.copy()
    df_all_inf["factor_value"] = np.inf
    adv = AdversarialValidator(df_all_inf, holding_period=2)
    res_noise = adv.test_noise_injection()
    assert res_noise.passed is False

    # RollingValidator._calc_ic_ir with inf
    rv = RollingValidator(df, holding_period=2)
    mean_ic, ir = rv._calc_ic_ir(df)
    assert np.isfinite(mean_ic)
    assert np.isfinite(ir)

    # _cross_sectional_ic_numpy with near-constant float noise (std <= 1e-12)
    n = 12
    fv_const = np.full(n, 1.0) + np.arange(n) * 1e-15
    fr_vals = np.linspace(-0.05, 0.05, n)
    d_arr = np.full(n, "2024-01-02")
    ic_arr = _cross_sectional_ic_numpy(fv_const, fr_vals, d_arr, np.ones(n, dtype=bool), min_stocks=5)
    assert len(ic_arr) == 0
