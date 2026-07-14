"""PIT (Point-in-Time) ST flag reconstruction from tushare namechange data.

Usage
-----
    st_flags = build_pit_st_flags(root, codes)
    # st_flags has columns [stock_code, trade_date, is_st_pit]
    # For each stock and trade date, is_st_pit=True if the stock's name
    # at that time contained "ST" or "*ST".

Data source
-----------
Tushare ``namechange`` API, stored as per-stock parquet files:
    data/tushare/namechange/{exchange}.{code}.parquet

Each file must contain at minimum:
    - stock_code (str, e.g. "sz.000001")
    - name (str, the registered name at that time)
    - ann_date (str or datetime, announcement date)
    - start_date (str or datetime, effective start date)
    - end_date (str or datetime, effective end date)

If end_date is NaT / null, the name change is assumed current.

Fallback
--------
If namechange data is missing, falls back to static ST snapshot
(''is_st_static'') and emits a WARN.

Reference
---------
See data/tushare/namechange/README.md for data download instructions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .data import stock_code as normalize_stock_code


_ST_PATTERN = r"ST|\*ST"


def _is_st_name(name: str) -> bool:
    """Check if a security name contains an ST flag."""
    import re
    return bool(re.search(_ST_PATTERN, str(name)))


def _load_namechange_stock(path: Path) -> pd.DataFrame | None:
    """Load namechange history for one stock from a parquet file.

    Returns None if the file is missing.
    """
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if df.empty:
            return None
        required = {"name", "start_date", "end_date"}
        if not required.issubset(df.columns):
            return None
        df["stock_code"] = normalize_stock_code(path.stem)
        df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
        df["end_date"] = pd.to_datetime(df["end_date"], errors="coerce")
        df["is_st_pit_raw"] = df["name"].astype(str).apply(_is_st_name)
        return df[["stock_code", "start_date", "end_date", "is_st_pit_raw"]]
    except Exception:
        return None


def build_pit_st_flags(
    root: Path,
    codes: Iterable[str],
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Build daily PIT ST flags for the given stock codes.

    Parameters
    ----------
    root : Path
        Project root (used to locate ``data/tushare/namechange/``).
    codes : iterable of str
        Stock codes to include (e.g. ``['sz.000001', 'sh.600000']``).
    start, end : str, optional
        Date range for the trade calendar. If omitted, uses the union
        of all available namechange periods.

    Returns
    -------
    pd.DataFrame
        Columns: ``['stock_code', 'trade_date', 'is_st_pit']``.
        ``is_st_pit`` is True when the stock name contained ST/*ST.
        Missing namechange data falls back to the static snapshot.
    """
    namechange_dir = root / "data" / "tushare" / "namechange"
    codes_set = set(codes)
    records: list[pd.DataFrame] = []
    missing_codes: list[str] = []

    for code in codes_set:
        exchange = code.split(".")[0]
        path = namechange_dir / f"{exchange}_{code.split('.')[1]}.parquet"
        df = _load_namechange_stock(path)
        if df is not None:
            records.append(df)
        else:
            missing_codes.append(code)

    if not records:
        # Fall back to static ST if no namechange data is available
        return _fallback_static_st(root, codes_set, start, end)

    # Build continuous timeline per stock
    chg = pd.concat(records, ignore_index=True)

    # For each stock, create daily ST flag by expanding (start_date, end_date) ranges
    rows = []
    for (code,), group in chg.groupby("stock_code", sort=False):
        group = group.sort_values("start_date")
        for _, row in group.iterrows():
            s = row["start_date"]
            e = row["end_date"]
            if pd.isna(e):
                e = pd.Timestamp("2100-01-01")
            if pd.isna(s):
                continue
            rows.append({
                "stock_code": code,
                "start": s,
                "end": e,
                "is_st_pit": bool(row["is_st_pit_raw"]),
            })

    if not rows:
        return _fallback_static_st(root, codes_set, start, end)

    st_periods = pd.DataFrame(rows)

    # Generate daily calendar
    all_dates = pd.date_range(
        start or st_periods["start"].min(),
        end or st_periods["end"].max(),
        freq="B",
    )

    # Cross join: for each stock, for each date, check if in an ST period
    result_rows = []
    for code in codes_set:
        stock_periods = st_periods[st_periods["stock_code"] == code]
        if stock_periods.empty:
            # No namechange data for this stock; use static fallback
            continue
        for d in all_dates:
            dts = pd.Timestamp(d)
            in_st = ((stock_periods["start"] <= dts) & (stock_periods["end"] >= dts))
            result_rows.append({
                "stock_code": code,
                "trade_date": dts,
                "is_st_pit": bool(in_st.any()),
            })

    if result_rows:
        result = pd.DataFrame(result_rows)
    else:
        result = _fallback_static_st(root, codes_set, start, end)
        result["trade_date"] = result.get("trade_date") or pd.NaT
        return result

    # Merge in missing codes from static fallback
    existing_codes = set(result["stock_code"].unique())
    missing = codes_set - existing_codes
    if missing:
        static_part = _fallback_static_st(root, missing, start, end)
        if static_part is not None and not static_part.empty:
            if "trade_date" not in static_part.columns or static_part["trade_date"].isna().all():
                # Static fallback has no dates; expand to trade calendar
                trade_dates_result = result["trade_date"].drop_duplicates().sort_values()
                expanded = []
                for code in missing:
                    for d in trade_dates_result:
                        expanded.append({
                            "stock_code": code,
                            "trade_date": d,
                            "is_st_pit": bool(static_part.loc[
                                static_part["stock_code"] == code, "is_st_static"
                            ].iloc[0]) if code in static_part["stock_code"].values else False,
                        })
                static_with_dates = pd.DataFrame(expanded)
                result = pd.concat([result, static_with_dates], ignore_index=True)
            else:
                static_part = static_part.rename(columns={"is_st_static": "is_st_pit"})
                result = pd.concat([result, static_part], ignore_index=True)

    result = result.drop_duplicates(["stock_code", "trade_date"]).sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    return result[["stock_code", "trade_date", "is_st_pit"]]


def _fallback_static_st(
    root: Path,
    codes: set[str],
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Fallback to static ST snapshot when PIT data is unavailable."""
    from .data import static_st_flags
    return static_st_flags(root, codes)
