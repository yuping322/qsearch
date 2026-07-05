#!/usr/bin/env python3
"""
Refetch all moneyflow data using per-stock API (not market-wide).

The market-wide API only returns 2 dates per month per stock.
The per-stock API returns ALL trading days.

Uses comma-separated ts_code batch to reduce API calls.
Saves with correct stock_code format (sh.600000 dot-format) matching price data.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("refetch_moneyflow")

_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "tushare" / "moneyflow"

ALL_FIELDS = [
    "ts_code", "trade_date",
    "buy_lg_vol", "sell_lg_vol", "buy_lg_amount", "sell_lg_amount",
    "buy_elg_vol", "sell_elg_vol",
    "buy_sm_vol", "sell_sm_vol",
    "buy_md_vol", "sell_md_vol",
    "net_mf_vol", "net_mf_amount",
    "trade_count",
]

BATCH_SIZE = 10  # Tushare supports comma-separated ts_code


def from_ts_code(ts_code: str) -> str:
    """Convert 600000.SH -> sh.600000 (dot format, matching price data)."""
    if "." not in ts_code:
        return ts_code
    num, suffix = ts_code.split(".")
    return f"sh.{num}" if suffix.upper() == "SH" else f"sz.{num}"


def get_stock_codes() -> list[str]:
    """Get comprehensive A-share stock list from csiall universe."""
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    pdf = dp.load_price_data(universe='csiall', start_date='2024-01-01', end_date='2024-12-31')
    codes = sorted(pdf['stock_code'].unique().tolist())
    logger.info(f"Got {len(codes)} stock codes from csiall universe")
    return codes


def to_ts_code(bs_code: str) -> str:
    """Convert sh.600000 -> 600000.SH"""
    if "." not in bs_code:
        if bs_code.startswith("6"):
            return f"{bs_code}.SH"
        return f"{bs_code}.SZ"
    prefix, num = bs_code.split(".")
    return f"{num}.SH" if prefix.lower() == "sh" else f"{num}.SZ"


def fetch_batch(pro, ts_codes: list[str], start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch moneyflow for a batch of stocks using comma-separated ts_code."""
    codes = ",".join(ts_codes)
    start = start_date.replace("-", "")
    end = end_date.replace("-", "")
    try:
        df = pro.moneyflow(
            ts_code=codes,
            start_date=start,
            end_date=end,
            fields=",".join(ALL_FIELDS),
        )
        if df is not None and not df.empty:
            df = df.rename(columns={"ts_code": "stock_code"})
            df["stock_code"] = df["stock_code"].apply(from_ts_code)
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            return df
    except Exception as e:
        logger.warning(f"Batch {codes[:50]}... failed: {e}")
    return pd.DataFrame()


def save_results(df: pd.DataFrame):
    """Save per-stock results to individual parquet files."""
    if df.empty:
        return
    for stock_code, group in df.groupby("stock_code"):
        path = _CACHE_DIR / f"{stock_code}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        group.to_parquet(path, index=False)


def main():
    parser = ArgumentParser(description="Refetch moneyflow data per-stock")
    parser.add_argument("--start", default="2010-01-01", help="Start date")
    parser.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"), help="End date")
    parser.add_argument("--delay", type=float, default=0.1, help="Delay between batches (seconds)")
    parser.add_argument("--max-stocks", type=int, default=0, help="Max stocks to process (0=all)")
    args = parser.parse_args()

    import tushare as ts

    token = os.environ.get("TUSHARE_TOKEN") or os.environ.get("ANALYSIS_TUSHARE_TOKEN")
    if not token:
        logger.error("TUSHARE_TOKEN not set")
        sys.exit(1)
    ts.set_token(token)
    pro = ts.pro_api()

    stock_codes = get_stock_codes()
    if args.max_stocks > 0:
        stock_codes = stock_codes[:args.max_stocks]
    
    logger.info(f"Will process {len(stock_codes)} stocks in batches of {BATCH_SIZE}")
    
    ts_codes = [to_ts_code(c) for c in stock_codes]
    total_rows = 0
    total_batches = 0
    
    for i in range(0, len(ts_codes), BATCH_SIZE):
        batch = ts_codes[i:i + BATCH_SIZE]
        df = fetch_batch(pro, batch, args.start, args.end)
        if not df.empty:
            save_results(df)
            total_rows += len(df)
        
        total_batches += 1
        if total_batches % 50 == 0:
            logger.info(f"Progress: {min(i+BATCH_SIZE, len(ts_codes))}/{len(ts_codes)} stocks, "
                        f"{total_rows} rows so far")
        
        time.sleep(args.delay)
    
    logger.info(f"Done. {total_rows} rows saved in {_CACHE_DIR}")


if __name__ == "__main__":
    main()
