#!/usr/bin/env python3
"""
Refresh the Tushare moneyflow parquet cache to include all fields.

The existing per-stock parquet files at data/tushare/moneyflow/ are missing:
  buy_sm_vol, sell_sm_vol, buy_md_vol, sell_md_vol, trade_count

This script re-fetches all historical moneyflow data (by month, for rate-limit
safety) and merges into the existing per-stock parquet files so the schema
is extended with the missing fields.

Usage:
  export TUSHARE_TOKEN=your_token
  python scripts/refresh_moneyflow_cache.py [--start 2000-01-01] [--end 2026-06-23]
"""

from __future__ import annotations

import logging
import os
import sys
import time
from argparse import ArgumentParser
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("refresh_moneyflow")

_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "tushare" / "moneyflow"

# All fields available from pro.moneyflow()
ALL_FIELDS = [
    "ts_code", "trade_date",
    "buy_lg_vol", "sell_lg_vol", "buy_lg_amount", "sell_lg_amount",
    "buy_elg_vol", "sell_elg_vol",
    "buy_sm_vol", "sell_sm_vol",
    "buy_md_vol", "sell_md_vol",
    "net_mf_vol", "net_mf_amount",
    "trade_count",
]


def _quantgpt_code(ts_code: str) -> str:
    """Convert 000001.SZ -> sz_000001."""
    code, market = ts_code.split(".")
    market_map = {"SZ": "sz", "SH": "sh", "BJ": "bj"}
    m = market_map.get(market.upper(), market.lower())
    return f"{m}_{code}"


def _month_ranges(start_date: str, end_date: str):
    """Yield (month_start, month_end) tuples covering [start_date, end_date]."""
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    cursor = start.replace(day=1)
    while cursor <= end:
        month_end = cursor + pd.offsets.MonthEnd(1)
        yield (cursor.strftime("%Y%m%d"), min(month_end, end).strftime("%Y%m%d"))
        cursor = month_end + timedelta(days=1)


def fetch_month(pro, start: str, end: str) -> pd.DataFrame:
    """Fetch moneyflow data for a single month range."""
    try:
        df = pro.moneyflow(
            start_date=start,
            end_date=end,
            fields=",".join(ALL_FIELDS),
        )
        if df is not None and not df.empty:
            return df
    except Exception as e:
        logger.warning(f"Fetch {start}~{end} failed: {e}")
    return pd.DataFrame()


def save_stock_cache(df: pd.DataFrame):
    """Merge a chunk of market-wide data into per-stock parquet caches."""
    if df.empty:
        return
    df = df.rename(columns={"ts_code": "stock_code"})
    df["stock_code"] = df["stock_code"].apply(_quantgpt_code)
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    grouped = df.groupby("stock_code")
    for stock_code, group in grouped:
        path = _CACHE_DIR / f"{stock_code}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)

        if path.exists():
            try:
                existing = pd.read_parquet(path)
                if "trade_date" in existing.columns:
                    existing["trade_date"] = pd.to_datetime(existing["trade_date"])
                # Normalise stock_code format: old cache uses sh.600000, new uses sh_600000
                if "stock_code" in existing.columns:
                    existing["stock_code"] = existing["stock_code"].astype(str).str.replace(".", "_", 1)
                merged = pd.concat([existing, group], ignore_index=True)
            except Exception as e:
                logger.warning(f"Corrupt cache, overwriting: {e}")
                merged = group
        else:
            merged = group
        if "trade_date" in merged.columns:
            merged = merged.drop_duplicates(
                subset="trade_date", keep="last"
            ).sort_values("trade_date")

        merged.to_parquet(path, index=False)


def main():
    parser = ArgumentParser(description="Refresh moneyflow parquet cache with all fields")
    parser.add_argument("--start", default="2000-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"), help="End date (YYYY-MM-DD)")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between API calls (seconds)")
    parser.add_argument("--dry-run", action="store_true", help="Print months without fetching")
    args = parser.parse_args()

    import tushare as ts

    token = (
        os.environ.get("TUSHARE_TOKEN")
        or os.environ.get("ANALYSIS_TUSHARE_TOKEN")
        or os.environ.get("QUANTGPT_TUSHARE_TOKEN")
    )
    if not token:
        logger.error("TUSHARE_TOKEN not set. Export it or set in .env")
        sys.exit(1)
    ts.set_token(token)
    pro = ts.pro_api()

    month_count = 0
    total_rows = 0
    for m_start, m_end in _month_ranges(args.start, args.end):
        if args.dry_run:
            logger.info(f"[DRY RUN] Would fetch {m_start} ~ {m_end}")
            month_count += 1
            continue

        logger.info(f"Fetching {m_start} ~ {m_end} ...")
        df = fetch_month(pro, m_start, m_end)
        if df.empty:
            logger.info(f"  -> No data for {m_start} ~ {m_end}")
            time.sleep(args.delay)
            continue

        logger.info(f"  -> {len(df)} rows, {df.ts_code.nunique()} stocks")
        save_stock_cache(df)
        total_rows += len(df)
        month_count += 1
        time.sleep(args.delay)

    logger.info(f"Done. Fetched {total_rows} rows across {month_count} months.")


if __name__ == "__main__":
    main()
