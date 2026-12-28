"""Strict PIT (Point-in-Time) Event-Driven Signal Alignment & Executability Gate.

Aligns A-share earnings forecasts (yjyg), formal/express earnings (yjbb/yjkb),
and shareholder count disclosures (gdhs) strictly by verified public announcement
date (`ann_date` / 实际披露), NEVER report period `end_date`.

Key guarantees:
1. Causality: An event announced on `ann_date` is mapped to reaction bar
   `T = first_trade_date >= ann_date`, evaluated strictly after `T` close, and
   executed at `T+1` OPEN.
2. Restatement protection: Rejects rows where `ann_date` violates statutory
   filing windows relative to `end_date` (prevents EastMoney `最新公告日期`
   retroactive overwrite bugs).
3. Executability: Flags one-word limit-ups (`open == high` near +10%/+20% board
   limit), near-limit opens, ST names, and suspended bars as unbuyable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEASONAL_EVENT_MONTHS: frozenset[int] = frozenset({1, 4, 7, 8, 10})


def _clean_a_share_code(stock_code: str) -> str:
    """Normalize A-share ticker (strip .SH/.SZ/.BJ suffix or sh/sz/bj prefix) to 6 digits."""
    s = str(stock_code or "").strip().upper()
    if "." in s:
        s = s.split(".")[0]
    for prefix in ("SH", "SZ", "BJ"):
        if s.startswith(prefix) and len(s) > 2 and s[2:].isdigit():
            s = s[2:]
            break
    return s.zfill(6) if s.isdigit() else s


def board_price_limit(stock_code: str, trade_date: pd.Timestamp) -> float:
    """Return statutory A-share daily price limit (0.10, 0.20, or 0.30)."""
    code = _clean_a_share_code(stock_code)
    if code.startswith("688"):
        return 0.20
    if code.startswith(("300", "301")) and pd.Timestamp(trade_date) >= pd.Timestamp("2020-08-24"):
        return 0.20
    if code.startswith(("8", "4", "92")):
        return 0.30
    return 0.10


def is_valid_non_st_a_share(stock_code: str, stock_name: str = "") -> bool:
    """Filter out BSE/NEEQ tickers and ST/*ST/delisting stocks."""
    code = _clean_a_share_code(stock_code)
    name = str(stock_name).strip().upper()
    if not code.startswith(("600", "601", "603", "605", "000", "001", "002", "003", "300", "301", "688")):
        return False
    if any(tag in name for tag in ("ST", "退", "PT")):
        return False
    return True


def validate_pit_ann_date(
    ann_date: pd.Timestamp,
    end_date: pd.Timestamp | None = None,
    report_period: str | None = None,
) -> bool:
    """Verify `ann_date` is valid and not retroactively overwritten by a later restatement."""
    if pd.isna(ann_date):
        return False
    if end_date is not None and not pd.isna(end_date):
        lag = (pd.Timestamp(ann_date) - pd.Timestamp(end_date)).days
        if lag < -30:
            # Forecasts can precede end_date slightly; formal reports cannot
            return False
        if report_period is not None:
            q_md = str(report_period)[-4:]
            max_lag = 130 if q_md == "1231" else (70 if q_md == "0630" else 40)
            if lag > max_lag:
                return False
    return True


def compute_unbuyable_t1_flag(
    stock_code: str,
    t1_date: pd.Timestamp,
    t_close: float,
    t1_open: float,
    t1_high: float,
    t1_volume: float,
) -> bool:
    """Return True if stock cannot be executed live at T+1 OPEN (suspended, NaN, or limit-up)."""
    if not (
        np.isfinite(t_close)
        and np.isfinite(t1_open)
        and np.isfinite(t1_high)
        and np.isfinite(t1_volume)
    ):
        return True
    if t_close <= 0 or t1_open <= 0 or t1_volume <= 0:
        return True
    lim = board_price_limit(stock_code, t1_date)
    open_ret = t1_open / t_close - 1.0
    one_word_limit_up = (t1_open >= t1_high * 0.9999) and (open_ret >= lim - 0.015)
    near_limit_open = open_ret >= (lim - 0.005)
    return bool(one_word_limit_up or near_limit_open)


def align_pit_event_to_trade_date(
    events: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    ann_date_col: str = "ann_date",
) -> pd.DataFrame:
    """Strictly map each event's `ann_date` to reaction bar `T` and entry bar `T+1`.

    Raises ValueError if `ann_date_col` is missing (refuses fallback to `end_date`).
    """
    if ann_date_col not in events.columns:
        raise ValueError(
            f"Strict PIT violation: required column '{ann_date_col}' missing. "
            "Never substitute report period 'end_date'."
        )
    cal_raw = pd.DatetimeIndex(pd.to_datetime(trading_calendar))
    if cal_raw.tz is not None:
        cal_raw = cal_raw.tz_localize(None)
    cal = pd.DatetimeIndex(sorted(cal_raw.normalize().unique()))
    cal_arr = cal.to_numpy(dtype="datetime64[ns]")

    df = events.copy()
    if df.empty or len(cal_arr) < 2:
        df["pit_t_date"] = pd.Series(dtype="datetime64[ns]")
        df["pit_t1_date"] = pd.Series(dtype="datetime64[ns]")
        df["pit_seasonal_window_flag"] = pd.Series(dtype="int64")
        return df.iloc[0:0].copy()

    parsed_ann = pd.to_datetime(df[ann_date_col], errors="coerce")
    if getattr(parsed_ann.dt, "tz", None) is not None:
        parsed_ann = parsed_ann.dt.tz_localize(None)
    df[ann_date_col] = parsed_ann
    df = df.dropna(subset=[ann_date_col])

    t_dates, t1_dates = [], []
    valid_mask = []
    for dt in df[ann_date_col]:
        # Timestamps after midnight (e.g. after-close 18:30 on day D) exceed midnight
        # cal_arr[D], so searchsorted strictly maps them to the next trading day.
        pos = int(np.searchsorted(cal_arr, np.datetime64(dt.to_datetime64())))
        if pos < len(cal_arr) - 1:
            t_dates.append(cal[pos])
            t1_dates.append(cal[pos + 1])
            valid_mask.append(True)
        else:
            t_dates.append(pd.NaT)
            t1_dates.append(pd.NaT)
            valid_mask.append(False)

    df["pit_t_date"] = t_dates
    df["pit_t1_date"] = t1_dates
    df = df[valid_mask].copy()
    df["pit_seasonal_window_flag"] = df["pit_t_date"].dt.month.isin(SEASONAL_EVENT_MONTHS).astype(int)
    return df


def score_pead_mild_gap(
    open_gap: float,
    vol_ratio: float,
    growth_pct: float,
    close_vs_open: float,
    is_t_limit_up: bool,
    min_gap: float = 0.015,
    max_gap: float = 0.075,
    min_vol_ratio: float = 1.3,
) -> float:
    """Compute surviving PEAD / Forecast MildGap composite score (NaN if rejected)."""
    if is_t_limit_up or not (
        np.isfinite(open_gap)
        and np.isfinite(vol_ratio)
        and np.isfinite(growth_pct)
        and np.isfinite(close_vs_open)
    ):
        return float("nan")
    if not (min_gap <= open_gap <= max_gap):
        return float("nan")
    if vol_ratio < min_vol_ratio or close_vs_open < -0.01:
        return float("nan")
    return float(
        open_gap * 10.0
        + np.log1p(min(max(vol_ratio, 1.0), 10.0))
        + np.log1p(min(max(growth_pct, 0.0), 500.0) / 100.0)
    )


def score_gdhs_concentration(
    gdhs_chg_pct: float,
    total_mcap: float,
    max_chg_pct: float = -18.0,
    min_mcap: float = 5e9,
) -> float:
    """Compute surviving GDHS H=10d concentration drop score (NaN if rejected)."""
    if not (np.isfinite(gdhs_chg_pct) and np.isfinite(total_mcap)):
        return float("nan")
    if gdhs_chg_pct > max_chg_pct or total_mcap < min_mcap:
        return float("nan")
    return float(-max(gdhs_chg_pct, -60.0))
