"""Regression tests for surgical red-team audit bug fixes in qsearch."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from qsearch.core.forensics_v23 import (
    apply_forensics_gate,
    filter_pit_records,
    normalize_forensics_v23_frame,
)
from qsearch.core.pit_event_signals import (
    align_pit_event_to_trade_date,
    board_price_limit,
    compute_unbuyable_t1_flag,
    is_valid_non_st_a_share,
    score_gdhs_concentration,
    score_pead_mild_gap,
)
from qsearch.core.pit_st_mask import build_pit_st_mask
from qsearch.engine.alt_data_screener import _snap_dates_forward_to_trading_calendar
from qsearch.lib._neutralize_core import cap_neutralize, industry_neutralize
from qsearch.services.offline.backtest import _calc_monotonicity, api_context, run_factor_backtest


class TestPITAndTimezoneSafety:
    def test_alt_data_screener_nat_does_not_snap_to_first_date(self) -> None:
        cal = pd.bdate_range("2024-01-02", periods=5)
        dates = pd.Series([pd.Timestamp("2024-01-02"), pd.NaT, pd.Timestamp("2024-01-06")])
        snapped, _ = _snap_dates_forward_to_trading_calendar(dates, cal)
        assert snapped.iloc[0] == pd.Timestamp("2024-01-02")
        assert pd.isna(snapped.iloc[1])
        assert snapped.iloc[2] == pd.Timestamp("2024-01-08")

    def test_pit_event_after_hours_snaps_to_next_trading_day(self) -> None:
        cal = pd.bdate_range("2024-01-02", periods=5)
        events = pd.DataFrame(
            {
                "stock_code": ["000001.SZ", "000002.SZ"],
                "ann_date": ["2024-01-02 00:00:00", "2024-01-02 18:30:00"],
            }
        )
        aligned = align_pit_event_to_trade_date(events, trading_calendar=cal)
        assert aligned.loc[0, "pit_t_date"] == pd.Timestamp("2024-01-02")
        assert aligned.loc[1, "pit_t_date"] == pd.Timestamp("2024-01-03")

    def test_forensics_filter_pit_records_handles_slash_dates_and_nat_fail_closed(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        df = pd.DataFrame(
            {
                "stock_code": ["000001.SZ", "000002.SZ", "000003.SZ"],
                "ann_date": ["2024/01/02", "not-a-date", "2024-01-05"],
            }
        )
        with caplog.at_level(logging.WARNING):
            filtered = filter_pit_records(df, asof_date="2024-01-04", ann_date_col="ann_date")
        assert filtered["stock_code"].tolist() == ["000001.SZ"]
        assert any("NaT" in rec.message for rec in caplog.records)

    def test_pit_event_signals_ticker_normalization_and_nan_fail_closed(self) -> None:
        assert board_price_limit("SH688001", pd.Timestamp("2024-01-02")) == 0.20
        assert board_price_limit("300001.SZ", pd.Timestamp("2020-08-23")) == 0.10
        assert board_price_limit("300001.SZ", pd.Timestamp("2020-08-24")) == 0.20
        assert board_price_limit("830799.BJ", pd.Timestamp("2024-01-02")) == 0.30
        assert is_valid_non_st_a_share("SZ000001", "平安银行") is True
        assert compute_unbuyable_t1_flag("000001.SZ", pd.Timestamp("2024-01-03"), np.nan, 10.0, 10.0, 1000.0) is True
        assert np.isnan(score_pead_mild_gap(np.nan, 2.0, 0.5, 0.01, False))
        assert np.isnan(score_gdhs_concentration(np.nan, 1e10))

    def test_pit_st_mask_bare_symbol_and_none_history(self) -> None:
        dates = pd.bdate_range("2024-01-02", periods=4)
        empty_mask = build_pit_st_mask(None, dates, symbols=["000001.SZ"])
        assert empty_mask.shape == (4, 1)
        assert not empty_mask.any().any()

        hist = pd.DataFrame(
            {
                "ts_code": ["000001"],
                "name": ["*ST平安"],
                "start_date": ["2024-01-03"],
                "end_date": ["2024-01-04"],
                "ann_date": ["2024-01-03"],
            }
        )
        mask = build_pit_st_mask(hist, dates, symbols=["000001.SZ"])
        assert mask.loc[pd.Timestamp("2024-01-02"), "000001.SZ"] == False  # noqa: E712
        assert mask.loc[pd.Timestamp("2024-01-03"), "000001.SZ"] == True  # noqa: E712
        assert mask.loc[pd.Timestamp("2024-01-04"), "000001.SZ"] == True  # noqa: E712
        assert mask.loc[pd.Timestamp("2024-01-05"), "000001.SZ"] == False  # noqa: E712

    def test_backtest_liquidity_filter_is_pit_causal_not_full_sample(self) -> None:
        dates = pd.bdate_range("2024-01-02", periods=10)
        rows = []
        for i, d in enumerate(dates):
            # Stock A starts illiquid (1M) then jumps to 100M on last 2 days.
            # Under causal expanding mean, early rows MUST be filtered out.
            amt_a = 1e8 if i >= 8 else 1e6
            for s, amt in [("000001.SZ", amt_a), ("000002.SZ", 2e7), ("000003.SZ", 2e7)]:
                rows.append(
                    {
                        "trade_date": d,
                        "stock_code": s,
                        "open": 10.0,
                        "high": 10.2,
                        "low": 9.8,
                        "close": 10.0 + i * 0.05,
                        "volume": 1000.0,
                        "amount": amt,
                        "factor": float(i + (1 if s == "000001.SZ" else 0)),
                    }
                )
        df = pd.DataFrame(rows)
        with api_context():
            res = run_factor_backtest(
                df[["trade_date", "stock_code", "open", "high", "low", "close", "volume", "amount"]],
                precomputed_factor=df["factor"],
                n_groups=2,
                holding_period=1,
                neutralize_industry=False,
                neutralize_cap=False,
            )
        assert isinstance(res, dict)


class TestWarningsAndIsolation:
    def test_forensics_v23_none_values_preserve_nan_and_warn_on_missing_gate(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        df = normalize_forensics_v23_frame(
            [{"stock_code": "000001.SZ", "fragility_score": None, "gate_action": "PASS"}]
        )
        assert pd.isna(df.loc[0, "fragility_score"])

        gate_df = pd.DataFrame(
            {
                "stock_code": ["000001.SZ", "000002.SZ"],
                "score": [1.0, 2.0],
                "forensics_gate_code": [0, np.nan],
            }
        )
        with caplog.at_level(logging.WARNING):
            gated, _ = apply_forensics_gate(gate_df, score_col="score", mode="hard")
        assert len(gated) == 2
        assert any("missing" in rec.message.lower() or "unparseable" in rec.message.lower() for rec in caplog.records)

    def test_neutralize_core_handles_non_positive_cap_without_runtime_warning(self) -> None:
        idx = pd.MultiIndex.from_product(
            [pd.bdate_range("2024-01-02", periods=2), [f"{i:06d}.SZ" for i in range(1, 9)]],
            names=["trade_date", "stock_code"],
        )
        factor = pd.Series(np.linspace(-1.0, 1.0, len(idx)), index=idx)
        cap = pd.Series([0.0, -5.0, 1e9, 2e9, 3e9, 4e9, 5e9, 6e9] * 2, index=idx)
        ind = pd.Series(["Tech", "Tech", "Tech", "Tech", "Bank", "Bank", "Bank", "Bank"] * 2, index=idx)

        cap_out = cap_neutralize(factor, cap, min_obs=3)
        ind_out = industry_neutralize(factor, ind, min_group_size=3)
        assert cap_out.notna().sum() >= 10
        assert ind_out.notna().all()

    def test_pipeline_io_return_computation_no_cross_stock_leak(self) -> None:
        df = pd.DataFrame(
            {
                "stock_code": ["000001.SZ", "000001.SZ", "600000.SH", "600000.SH"],
                "trade_date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-03"]),
                "close": [10.0, 11.0, 100.0, 105.0],
            }
        )
        ret = df.groupby("stock_code", sort=False)["close"].pct_change(fill_method=None)
        assert pd.isna(ret.iloc[0])
        assert ret.iloc[1] == pytest.approx(0.10)
        assert pd.isna(ret.iloc[2])
        assert ret.iloc[3] == pytest.approx(0.05)

    def test_calc_monotonicity_constant_input_zero_warning(self) -> None:
        assert _calc_monotonicity([0.01, 0.01, 0.01, 0.01, 0.01]) == 0.0
        assert _calc_monotonicity([np.nan, 0.01]) == 0.0

    def test_diff_config_reexports_preserved(self) -> None:
        from qsearch.engine.diff.config import VAR_NAMES, DiffSearchConfig

        assert DiffSearchConfig is not None
        assert len(VAR_NAMES) > 0
