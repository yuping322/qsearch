#!/usr/bin/env python3
"""Download tushare stk_holdernumber (股东户数) data for all A-share stocks.

Produces a single rebuilt parquet file ``data/tushare/gdhs_daily_rebuilt.parquet``
with forward-filled quarterly shareholder count data for use by
the GDHS factor computation module (``gdhs_factors.py``).

The rebuild process:
1. Download raw ``stk_holdernumber`` data via tushare pro for each stock.
2. Forward-fill to daily frequency using the trade calendar.
3. Preserve top10 holder columns from existing data where available.
4. Write the combined parquet.

API caveat (2026-07):
  tushare ``stk_holdernumber`` returns only 4 columns:
    ts_code, ann_date, end_date, holder_num
  No ``change_pct``, ``top10_*``, or ``holder_avg`` fields are available.
  - ``change_pct`` is computed as (current/prev-1)*100 from sequential end_dates.
  - Top10 columns are preserved from any existing parquet, or left as NaN.

Rate limiting: tushare free tier = 500 calls/minute. For 5400 stocks this takes
~11 minutes minimum. The script adds 0.12s sleep between calls to stay under
the rate limit (~500/min).

Usage
-----
    PYTHONPATH=src TUSHARE_TOKEN=xxx .venv/bin/python pull_gdhs_data.py

Requires a valid tushare API token set via environment variable
``TUSHARE_TOKEN``.
"""

from __future__ import annotations

import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from short_alpha_admission.market_data.local_tushare import normalize_stock_code


RATE_LIMIT_SLEEP = 0.13  # ~460 calls/min, safe for 500/min limit


def _load_stock_basic(root: Path) -> pd.DataFrame:
    path = root / "data" / "tushare" / "stock_basic" / "static.parquet"
    if not path.exists():
        print(f"ERROR: stock_basic not found at {path}")
        sys.exit(1)
    df = pd.read_parquet(path, columns=["stock_code"])
    df["stock_code"] = df["stock_code"].map(normalize_stock_code)
    return df.dropna(subset=["stock_code"])


def _load_trade_calendar(root: Path) -> pd.DataFrame:
    from short_alpha_admission.market_data.local_tushare import LocalTushareProvider
    from short_alpha_admission.market_data.contracts import DataRequest
    provider = LocalTushareProvider(root, strict=False)
    cal = provider.read("trade_calendar", DataRequest.build())
    if cal.empty:
        print("WARNING: trade calendar is empty, using all calendar days")
        return pd.DataFrame()
    trading = cal[cal["is_open"] == 1]["trade_date"].drop_duplicates().sort_values()
    return pd.DataFrame({"trade_date": trading})


def _load_existing_data(root: Path) -> pd.DataFrame:
    """Load existing parquet to preserve top10_* columns if available."""
    path = root / "data" / "tushare" / "gdhs_daily_rebuilt.parquet"
    if path.exists():
        df = pd.read_parquet(path)
        top10_cols = [c for c in df.columns if c.startswith("top10_")]
        if top10_cols:
            print(f"Found existing data with {len(top10_cols)} top10 columns: {top10_cols}")
            keep = ["stock_code", "trade_date"] + top10_cols
            return df[keep].copy()
    return pd.DataFrame()


def _compute_change_pct(raw: pd.DataFrame) -> pd.DataFrame:
    """Compute gdhs_change_pct from holder_num changes between end_dates per stock."""
    raw = raw.sort_values(["stock_code", "end_date"]).copy()
    raw["prev_holder_num"] = raw.groupby("stock_code")["holder_num"].shift(1)
    raw["gdhs_change_pct"] = np.where(
        raw["prev_holder_num"].notna() & (raw["prev_holder_num"] > 0),
        (raw["holder_num"] / raw["prev_holder_num"] - 1) * 100.0,
        np.nan,
    )
    return raw.drop(columns=["prev_holder_num"])


def _download_all_stocks(pro, codes: list[str], output_path: Path) -> pd.DataFrame:
    total = len(codes)
    all_frames: list[pd.DataFrame] = []
    downloaded = 0
    skipped = 0
    last_report = 0

    for i, code in enumerate(codes, 1):
        parts = code.split(".")
        if len(parts) != 2:
            skipped += 1
            continue
        ts_code = f"{parts[1].upper()}.{parts[0].upper()}"

        # Rate limiting: sleep every call
        if i > 1:
            time.sleep(RATE_LIMIT_SLEEP)

        try:
            df = pro.stk_holdernumber(
                ts_code=ts_code,
                fields="ts_code,ann_date,end_date,holder_num",
            )
        except Exception as exc:
            print(f"  [{i}/{total}] {code} — ERROR: {exc}")
            skipped += 1
            # On rate limit, sleep extra
            if "频率超限" in str(exc):
                print("  Rate limited, sleeping 3s...")
                time.sleep(3.0)
            continue

        if df is None or df.empty:
            skipped += 1
            if i % 500 == 0:
                print(f"  [{i}/{total}] {code} — no data")
            continue

        # Keep only rows with actual holder_num
        df = df[df["holder_num"].notna()].copy()
        if df.empty:
            skipped += 1
            continue

        df["stock_code"] = code
        all_frames.append(df[["stock_code", "end_date", "holder_num"]].copy())
        downloaded += 1

        if i - last_report >= 100 or downloaded == 1:
            print(f"  [{i}/{total}] {code} — downloaded ({downloaded} total, skipped {skipped})")
            last_report = i

    print(f"\nDownload complete: {downloaded} stocks with data, {skipped} skipped/empty")
    if not all_frames:
        print("ERROR: no GDHS data downloaded. Check API access.")
        sys.exit(1)

    raw = pd.concat(all_frames, ignore_index=True)
    raw["end_date"] = pd.to_datetime(raw["end_date"], errors="coerce")
    raw["holder_num"] = pd.to_numeric(raw["holder_num"], errors="coerce")

    # Rename to match admission naming
    raw = raw.rename(columns={
        "holder_num": "gdhs_count_current",
    })

    return raw


def _forward_fill_daily(raw: pd.DataFrame, all_dates: pd.DataFrame, existing: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill GDHS data to daily frequency per stock."""
    # Compute change_pct from sequential disclosures
    raw = _compute_change_pct(raw)

    daily_rows: list[pd.DataFrame] = []
    stocks = raw["stock_code"].unique()
    for idx, stock_code in enumerate(stocks):
        group = raw[raw["stock_code"] == stock_code].sort_values("end_date")

        gdhs_cols = ["end_date", "gdhs_count_current", "gdhs_change_pct"]
        gdhs = group[gdhs_cols].copy().rename(columns={"end_date": "trade_date"})

        # Merge with all trading dates and forward-fill
        merged = all_dates.merge(gdhs, on="trade_date", how="left")
        merged["gdhs_count_current"] = merged["gdhs_count_current"].ffill()
        # change_pct is 0 on non-disclosure days
        merged["gdhs_change_pct"] = merged["gdhs_change_pct"].fillna(0.0)
        merged["stock_code"] = stock_code

        # Add holder_number_1q = gdhs_count_current (placeholder for now)
        merged["holder_number_1q"] = merged["gdhs_count_current"]

        daily_rows.append(merged)

        if (idx + 1) % 1000 == 0:
            print(f"  Forward-fill: {idx + 1}/{len(stocks)} stocks")

    daily = pd.concat(daily_rows, ignore_index=True)
    daily = daily.dropna(subset=["gdhs_count_current"])
    daily = daily.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # Merge top10 columns from existing data
    if not existing.empty:
        existing["trade_date"] = pd.to_datetime(existing["trade_date"], errors="coerce")
        daily = daily.merge(
            existing,
            on=["stock_code", "trade_date"],
            how="left",
            validate="one_to_one",
        )

    return daily


def main() -> int:
    root = Path(__file__).resolve().parent  # project root (short_alpha_admission_system/)
    output_path = root.parent / "data" / "tushare" / "gdhs_daily_rebuilt.parquet"

    import tushare

    try:
        pro = tushare.pro_api()
    except Exception as exc:
        print(f"ERROR: failed to init tushare API: {exc}")
        print("Set TUSHARE_TOKEN environment variable or configure tushare.")
        return 1

    # Check existing data first
    existing = _load_existing_data(root.parent)  # data is at ../data (qsearch/data)
    if not existing.empty:
        print(f"Preserving top10 columns from existing data: {len(existing):,} rows")
    else:
        print("No existing top10 data found. Top10 columns will be NaN.")

    stocks = _load_stock_basic(root.parent)  # stock_basic is at ../data/tushare/stock_basic/
    codes = sorted(stocks["stock_code"].unique())
    print(f"Downloading GDHS data for {len(codes)} stocks to {output_path}")

    raw = _download_all_stocks(pro, codes, output_path)

    # Load trading calendar
    all_dates = _load_trade_calendar(root.parent)
    if all_dates.empty:
        min_date = raw["end_date"].min()
        max_date = raw["end_date"].max()
        all_dates = pd.date_range(min_date, max_date, freq="D")
        all_dates = pd.DataFrame({"trade_date": all_dates})
    else:
        min_date = min(all_dates["trade_date"].min(), raw["end_date"].min())
        all_dates = all_dates[all_dates["trade_date"] >= min_date]

    print(f"Forward-filling to daily...")
    daily = _forward_fill_daily(raw, all_dates, existing)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(output_path, index=False)

    print(f"\nDone.")
    print(f"Final daily panel: {len(daily):,} rows, "
          f"{daily['stock_code'].nunique()} stocks, "
          f"{daily['trade_date'].nunique()} trading days")
    print(f"Date range: {daily['trade_date'].min()} -> {daily['trade_date'].max()}")
    print(f"Columns: {list(daily.columns)}")
    print(f"Output: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
