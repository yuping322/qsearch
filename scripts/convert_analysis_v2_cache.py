#!/usr/bin/env python3
"""Convert analysis_v2 cache (partition-by-date) → local_tushare per-stock format.

Reads from ``analysis_v2/data_cache/market_data/daily/stock_daily/`` and writes
per-stock parquet files to ``{target}/stocks/{code}.parquet``, compatible with
the ``LocalTushareProvider``.

Also creates necessary stub files for other data sources so the E5c strategy
can generate signals on real data.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# --- Configuration ---
QSEARCH = Path(__file__).resolve().parents[1]
ANALYSIS_V2 = QSEARCH.parent / "analysis_v2"
STOCK_DAILY_SRC = ANALYSIS_V2 / "data_cache" / "market_data" / "daily" / "stock_daily"
# The provider resolves to project_root/../data = qsearch/../data = ../data from qsearch
TARGET = QSEARCH.parent / "data"

STOCKS_DIR = TARGET / "stocks"
TUSHARE_DIR = TARGET / "tushare"
UNIVERSE_DIR = TARGET / "universe"
BENCHMARK_DIR = TARGET / "benchmark"

def normalize_symbol(symbol: str) -> str:
    """Convert sh.600008 → sh_600008"""
    return symbol.replace(".", "_")

def convert_stock_daily() -> None:
    """Convert partition-by-date stock_daily → per-stock parquet files."""
    STOCKS_DIR.mkdir(parents=True, exist_ok=True)
    dates = sorted([p for p in STOCK_DAILY_SRC.iterdir() if p.name.startswith("date=")])
    print(f"Converting {len(dates)} date partitions...")

    # Accumulate per-stock data
    stock_data: dict[str, list[pd.DataFrame]] = {}
    t0 = time.time()
    n_dates = 0

    for date_dir in dates:
        parquet_file = date_dir / "data.parquet"
        if not parquet_file.exists():
            continue
        trade_date = date_dir.name.replace("date=", "")
        df = pd.read_parquet(parquet_file)
        df["stock_code"] = df["symbol"].map(normalize_symbol)
        df["trade_date"] = pd.Timestamp(trade_date)
        # Keep raw columns — provider does unit conversion
        keep = ["stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount"]
        df = df[[c for c in keep if c in df.columns]].dropna(subset=["stock_code", "trade_date"])
        if df.empty:
            continue
        for _, row in df.iterrows():
            code = row["stock_code"]
            if code not in stock_data:
                stock_data[code] = []
            stock_data[code].append(row.to_frame().T)
        n_dates += 1
        if n_dates % 500 == 0:
            print(f"  {n_dates}/{len(dates)} dates processed, {len(stock_data)} unique stocks so far...")

    print(f"  Read {n_dates} dates, {len(stock_data)} unique stocks in {time.time()-t0:.1f}s")

    # Write per-stock parquet files
    t1 = time.time()
    written = 0
    for code, frames in stock_data.items():
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values("trade_date").drop_duplicates(
            subset=["stock_code", "trade_date"], keep="last"
        )
        out_path = STOCKS_DIR / f"{code}.parquet"
        combined.to_parquet(out_path, index=False)
        written += 1
        if written % 500 == 0:
            print(f"  Wrote {written}/{len(stock_data)} stock files...")

    print(f"  Wrote {written} stock files in {time.time()-t1:.1f}s")
    print(f"  Total rows written: {sum(len(v) for v in stock_data.values())}")

def create_stub_files() -> None:
    """Create minimal stub files for required data sources."""
    print("Creating stub files...")

    # stock_basic — minimal static parquet
    stock_basic_dir = TUSHARE_DIR / "stock_basic"
    stock_basic_dir.mkdir(parents=True, exist_ok=True)
    stub_basic = pd.DataFrame({
        "stock_code": ["sh_600000", "sz_000001"],
        "name": ["stub", "stub"],
        "list_date": ["2000-01-01", "2000-01-01"],
        "delist_date": [None, None],
        "is_st_static": [False, False],
    })
    stub_basic.to_parquet(stock_basic_dir / "static.parquet", index=False)
    print("  stock_basic/static.parquet created (stub)")

    namechange_dir = TUSHARE_DIR / "namechange"
    namechange_dir.mkdir(parents=True, exist_ok=True)
    stub_nc = pd.DataFrame(columns=["stock_code", "change_date", "name", "new_name"])
    stub_nc.to_parquet(namechange_dir / "stub.parquet", index=False)
    print("  namechange/stub.parquet created (empty)")

    # trade_cal
    trade_cal_dir = TUSHARE_DIR / "trade_cal"
    trade_cal_dir.mkdir(parents=True, exist_ok=True)
    # Create a basic calendar for 2021-2026
    all_dates = pd.date_range("2021-01-01", "2026-07-10", freq="B")
    cal = pd.DataFrame({
        "exchange": "SSE",
        "trade_date": all_dates,
        "is_open": 1,
        "pretrade_date": all_dates,
    })
    cal.to_parquet(trade_cal_dir / "all.parquet", index=False)
    print(f"  trade_cal/all.parquet created ({len(cal)} trading days)")

    # stk_limit — empty stub (execution won't work without real data)
    stk_limit_dir = TUSHARE_DIR / "stk_limit"
    stk_limit_dir.mkdir(parents=True, exist_ok=True)
    stub_limit = pd.DataFrame(columns=["stock_code", "trade_date", "up_limit", "down_limit", "pre_close"])
    stub_limit.to_parquet(stk_limit_dir / "stub.parquet", index=False)
    print("  stk_limit/stub.parquet created (empty — execution will be limited)")

    # industry_pit — empty stub
    industry_pit_dir = TARGET / "industry_pit"
    industry_pit_dir.mkdir(parents=True, exist_ok=True)
    stub_industry = pd.DataFrame(columns=["trade_date", "stock_code", "ts_code", "industry", "l2_name"])
    stub_industry.to_parquet(industry_pit_dir / "sw2021_membership_daily.parquet", index=False)
    print("  industry_pit/sw2021_membership_daily.parquet created (empty stub)")

    # benchmark
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    bench = pd.DataFrame({
        "trade_date": pd.date_range("2021-01-01", "2026-07-10", freq="B"),
        "daily_return": 0.0,
    })
    bench.to_parquet(BENCHMARK_DIR / "benchmark_csi1000.parquet", index=False)
    print("  benchmark/benchmark_csi1000.parquet created (zero stub)")


def create_universe_stubs() -> None:
    """Create CSI1000 universe stub from available stock_daily symbols."""
    UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
    # Collect unique symbols from the first few date partitions
    symbols = set()
    dates = sorted([p for p in STOCK_DAILY_SRC.iterdir() if p.name.startswith("date=")])
    for date_dir in dates[:20]:  # Sample a few partitioned dates
        f = date_dir / "data.parquet"
        if f.exists():
            df = pq.read_table(f).to_pandas()
            symbols.update(df["symbol"].unique())
    # Write first 1000 symbols as a mock CSI1000
    code_list = sorted(symbols)[:1000]
    uni_path = UNIVERSE_DIR / "csi1000_2021-01.txt"
    uni_path.write_text("\n".join(code_list), encoding="utf-8")
    print(f"  universe/csi1000_2021-01.txt created ({len(code_list)} codes)")


def main() -> int:
    print("=== Convert analysis_v2 cache → local_tushare provider ===")
    print(f"Source: {STOCK_DAILY_SRC}")
    print(f"Target: {TARGET}")

    t_start = time.time()
    convert_stock_daily()
    create_stub_files()
    create_universe_stubs()
    elapsed = time.time() - t_start
    print(f"\nDone in {elapsed:.0f}s")
    disk_usage = sum(f.stat().st_size for f in STOCKS_DIR.rglob("*.parquet"))
    print(f"Stock data: {disk_usage / 1024 / 1024:.0f} MB in {len(list(STOCKS_DIR.glob('*.parquet')))} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
