"""Point-in-time (PIT) daily ST / *ST / delisting mask builder from name_history.

Consumes `meta/name_history.parquet` (Tushare `namechange` schema: `ts_code`,
`name`/`stock_name`, `start_date`, `end_date`, optional `ann_date`) and builds a
strictly causal `(trade_date x ts_code)` boolean DataFrame without lookahead.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

_ST_NAME_RE = re.compile(r"(?:^|\*)(?:S\*?ST|ST|PT)|退市|退$", flags=re.IGNORECASE)


def is_st_name(name: object) -> bool:
    """Return True if a stock name indicates ST, *ST, S*ST, SST, or delisting."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return False
    text = str(name).strip()
    if not text:
        return False
    return bool(_ST_NAME_RE.search(text))


def _resolve_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")


def build_pit_st_mask(
    name_history: pd.DataFrame,
    trade_dates: Iterable[pd.Timestamp | str],
    symbols: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Build a daily PIT boolean mask (True = ST/*ST/delisting on trade_date).

    Causality rule:
    - A name-change interval is effective on `d` iff `effective_start <= d` and
      (`end_date` is null or `d <= end_date`), where `effective_start = max(start_date, ann_date)`
      when `ann_date` is present and valid (never using unannounced future changes).
    """
    dates_raw = pd.DatetimeIndex(pd.to_datetime(list(trade_dates)))
    if dates_raw.tz is not None:
        dates_raw = dates_raw.tz_localize(None)
    dates = dates_raw.normalize().astype("datetime64[ns]").sort_values().unique()
    if name_history is None or name_history.empty or len(dates) == 0:
        cols = pd.Index(sorted(set(symbols)) if symbols is not None else [], name="ts_code")
        return pd.DataFrame(False, index=dates, columns=cols, dtype=bool)

    code_col = _resolve_col(name_history, ("ts_code", "stock_code", "symbol", "code"))
    name_col = _resolve_col(name_history, ("name", "stock_name", "sec_name"))
    start_col = _resolve_col(name_history, ("start_date", "begin_date"))
    end_col = "end_date" if "end_date" in name_history.columns else None
    ann_col = "ann_date" if "ann_date" in name_history.columns else None

    df = name_history.copy()
    df["_is_st"] = df[name_col].map(is_st_name)
    st_rows = df[df["_is_st"]].copy()

    if symbols is None:
        all_syms = sorted(df[code_col].dropna().astype(str).unique())
    else:
        all_syms = sorted(set(str(s) for s in symbols))

    mask = pd.DataFrame(False, index=dates, columns=pd.Index(all_syms, name="ts_code"), dtype=bool)
    if st_rows.empty or len(all_syms) == 0:
        return mask

    sym_to_idx = {s: i for i, s in enumerate(all_syms)}
    bare_to_idx = {s.split(".")[0]: i for i, s in enumerate(all_syms)}
    arr = mask.to_numpy(copy=True)
    date_ns = dates.asi8

    def _to_naive_ns(s: pd.Series) -> pd.Series:
        dt_s = pd.to_datetime(s, errors="coerce")
        if getattr(dt_s.dt, "tz", None) is not None:
            dt_s = dt_s.dt.tz_localize(None)
        return dt_s.astype("datetime64[ns]")

    starts = _to_naive_ns(st_rows[start_col])
    if ann_col is not None:
        anns = _to_naive_ns(st_rows[ann_col])
        starts = pd.concat([starts, anns], axis=1).max(axis=1).astype("datetime64[ns]")
    ends = (
        _to_naive_ns(st_rows[end_col])
        if end_col is not None
        else pd.Series(pd.NaT, index=st_rows.index, dtype="datetime64[ns]")
    )

    for code, s_dt, e_dt in zip(st_rows[code_col].astype(str), starts, ends):
        c_s = code.strip()
        col_idx = sym_to_idx.get(c_s)
        if col_idx is None:
            col_idx = bare_to_idx.get(c_s.split(".")[0])
        if col_idx is None or pd.isna(s_dt):
            continue
        s_ns = int(pd.Timestamp(s_dt).as_unit("ns").value)
        left = int(np.searchsorted(date_ns, s_ns, side="left"))
        if pd.isna(e_dt):
            right = len(date_ns)
        else:
            e_ns = int(pd.Timestamp(e_dt).as_unit("ns").value)
            right = int(np.searchsorted(date_ns, e_ns, side="right"))
        if left < right:
            arr[left:right, col_idx] = True

    return pd.DataFrame(arr, index=dates, columns=mask.columns, dtype=bool)


def load_pit_st_mask(
    parquet_path: str | Path,
    trade_dates: Iterable[pd.Timestamp | str],
    symbols: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Load `meta/name_history.parquet` and return its daily PIT ST boolean mask."""
    df = pd.read_parquet(parquet_path)
    return build_pit_st_mask(df, trade_dates=trade_dates, symbols=symbols)
