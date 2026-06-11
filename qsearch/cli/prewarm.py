#!/usr/bin/env python3
"""
Pre-warm all data caches for QuantGPT.

Usage:
    python -m qsearch.cli.prewarm [--universe all|hs300|csi500|csi1000|csi2000]
                               [--start 2000-01-01] [--end YYYY-MM-DD]
                               [--skip-market] [--skip-fundamentals] [--skip-dividends]
                               [--dry-run] [--force-remote]

Run on server:
    nohup python -m qsearch.cli.prewarm > /tmp/prewarm.log 2>&1 &
"""

import argparse
import logging
import os
from pathlib import Path
from datetime import datetime

from qsearch.core.logging import setup_logging

setup_logging()
logger = logging.getLogger("prewarm")

START_DATE = "2000-01-01"
END_DATE = datetime.now().strftime("%Y-%m-%d")

UNIVERSES = ["hs300", "csi500", "csi1000", "csi2000"]
BENCHMARKS = ["hs300", "zz500", "csi1000"]
DRY_RUN = False


def prewarm_universe_lists():
    """Cache universe constituent lists for current month."""
    from qsearch.data.market import get_universe
    for name in UNIVERSES:
        try:
            codes = get_universe(name)
            logger.info(f"Universe {name}: {len(codes)} stocks cached")
        except Exception as e:
            logger.error(f"Universe {name} failed: {e}")


def prewarm_benchmarks():
    """Cache benchmark return series."""
    if DRY_RUN:
        logger.info("  Skipped (dry-run)")
        return
    from qsearch.data.market import fetch_benchmark_returns
    for bm in BENCHMARKS:
        try:
            ret = fetch_benchmark_returns(bm, START_DATE, END_DATE)
            if ret is not None:
                logger.info(f"Benchmark {bm}: {len(ret)} days cached")
            else:
                logger.warning(f"Benchmark {bm}: no data returned")
        except Exception as e:
            logger.error(f"Benchmark {bm} failed: {e}")


def prewarm_market_data(stock_codes: list, batch_size: int = 500):
    """Cache OHLCV data for all stocks in batches."""
    import pandas as pd
    from qsearch.data.market import MarketDataFetcher
    fetcher = MarketDataFetcher()
    total = len(stock_codes)
    logger.info(f"Pre-warming market data for {total} stocks ({START_DATE} ~ {END_DATE})")

    req_start = pd.Timestamp(START_DATE)
    req_end = pd.Timestamp(END_DATE)
    complete = 0
    for code in stock_codes:
        cached = fetcher._load_cache(code)
        if cached is not None and len(cached) > 0:
            cache_min = cached["trade_date"].min()
            cache_max = cached["trade_date"].max()
            if cache_min <= req_start + pd.Timedelta(days=5) and cache_max >= req_end - pd.Timedelta(days=5):
                complete += 1
    logger.info(f"  Cache status: {complete}/{total} complete, {total - complete} need fetch")
    if DRY_RUN:
        return

    for i in range(0, total, batch_size):
        batch = stock_codes[i:i + batch_size]
        try:
            df = fetcher.fetch_stocks(batch, START_DATE, END_DATE)
            n = df["stock_code"].nunique() if df is not None else 0
            logger.info(f"Market data batch {i//batch_size + 1}: {n}/{len(batch)} stocks loaded ({i+len(batch)}/{total} total)")
        except Exception as e:
            logger.error(f"Market data batch {i//batch_size + 1} failed: {e}")


def prewarm_fundamentals(stock_codes: list, batch_size: int = 200):
    """Cache fundamental data for all stocks."""
    import pandas as pd
    from qsearch.data.fundamentals import FundamentalDataFetcher, ALL_FUNDAMENTAL_NAMES
    fetcher = FundamentalDataFetcher()
    total = len(stock_codes)
    needed_vars = set(ALL_FUNDAMENTAL_NAMES) - {"dividend_yield"}
    logger.info(f"Pre-warming fundamentals for {total} stocks ({len(needed_vars)} vars)")

    req_start = pd.Timestamp(START_DATE) - pd.Timedelta(days=365)
    req_end = pd.Timestamp(END_DATE)
    complete = 0
    for code in stock_codes:
        cached = fetcher._load_cache(code)
        if cached is not None and len(cached) > 0:
            cache_min = cached["stat_date"].min()
            cache_max = cached["stat_date"].max()
            if cache_min <= req_start + pd.Timedelta(days=100) and cache_max >= req_end - pd.Timedelta(days=100):
                complete += 1
    logger.info(f"  Cache status: {complete}/{total} complete, {total - complete} need fetch")
    if DRY_RUN:
        return

    for i in range(0, total, batch_size):
        batch = stock_codes[i:i + batch_size]
        try:
            df = fetcher.fetch_fundamentals(batch, START_DATE, END_DATE, needed_vars)
            n = df["stock_code"].nunique() if df is not None else 0
            logger.info(f"Fundamentals batch {i//batch_size + 1}: {n}/{len(batch)} stocks ({i+len(batch)}/{total} total)")
        except Exception as e:
            logger.error(f"Fundamentals batch {i//batch_size + 1} failed: {e}")


def prewarm_dividends(stock_codes: list, batch_size: int = 200):
    """Cache dividend data for all stocks."""
    from qsearch.data.fundamentals import FundamentalDataFetcher
    fetcher = FundamentalDataFetcher()
    total = len(stock_codes)
    logger.info(f"Pre-warming dividends for {total} stocks")

    complete = 0
    for code in stock_codes:
        cached = fetcher._load_dividend_cache(code)
        if cached is not None and len(cached) > 0:
            complete += 1
    logger.info(f"  Cache status: {complete}/{total} complete, {total - complete} need fetch")
    if DRY_RUN:
        return

    for i in range(0, total, batch_size):
        batch = stock_codes[i:i + batch_size]
        try:
            df = fetcher.fetch_dividend_data(batch, START_DATE, END_DATE)
            n = df["stock_code"].nunique() if df is not None else 0
            logger.info(f"Dividends batch {i//batch_size + 1}: {n}/{len(batch)} stocks ({i+len(batch)}/{total} total)")
        except Exception as e:
            logger.error(f"Dividends batch {i//batch_size + 1} failed: {e}")


def main():
    global START_DATE, END_DATE
    parser = argparse.ArgumentParser(description="Pre-warm QuantGPT data caches")
    parser.add_argument("--universe", default="all", help="Universe to warm: all|hs300|csi500|csi1000|csi2000")
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--end", default=END_DATE)
    parser.add_argument("--skip-market", action="store_true")
    parser.add_argument("--skip-fundamentals", action="store_true")
    parser.add_argument("--skip-dividends", action="store_true")
    parser.add_argument("--skip-factors", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Only check cache completeness, no download")
    parser.add_argument("--force-remote", action="store_true", help="Override LOCAL_FIRST and force remote fetch")
    args = parser.parse_args()

    START_DATE = args.start
    END_DATE = args.end
    global DRY_RUN
    DRY_RUN = args.dry_run

    if args.force_remote:
        os.environ["QUANTGPT_LOCAL_FIRST"] = "false"
        os.environ["QUANTGPT_CACHE_ONLY"] = "false"
        logger.info("--force-remote: disabled LOCAL_FIRST and CACHE_ONLY")

    # Load .env
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

    logger.info(f"=== QuantGPT Data Pre-warm ===")
    logger.info(f"Date range: {START_DATE} ~ {END_DATE}")

    # Step 1: Cache universe lists
    logger.info("--- Step 1: Universe constituent lists ---")
    prewarm_universe_lists()

    # Step 2: Collect all stock codes
    logger.info("--- Step 2: Collecting all stock codes ---")
    from qsearch.data.market import get_universe
    all_codes = set()
    universes_to_warm = UNIVERSES if args.universe == "all" else [args.universe]
    for name in universes_to_warm:
        try:
            codes = get_universe(name)
            all_codes.update(codes)
            logger.info(f"  {name}: {len(codes)} stocks")
        except Exception as e:
            logger.error(f"  {name} failed: {e}")
    stock_codes = sorted(all_codes)
    logger.info(f"Total unique stocks: {len(stock_codes)}")

    # Step 3: Benchmark data
    logger.info("--- Step 3: Benchmark data ---")
    prewarm_benchmarks()

    # Step 4: Market OHLCV data
    if not args.skip_market:
        logger.info("--- Step 4: Market OHLCV data ---")
        prewarm_market_data(stock_codes)
    else:
        logger.info("--- Step 4: Market OHLCV data (SKIPPED) ---")

    # Step 5: Fundamental data (baostock quarterly)
    if not args.skip_fundamentals:
        logger.info("--- Step 5: Fundamental data (baostock) ---")
        prewarm_fundamentals(stock_codes)
    else:
        logger.info("--- Step 5: Fundamental data (SKIPPED) ---")

    # Step 6: Dividend data (baostock)
    if not args.skip_dividends:
        logger.info("--- Step 6: Dividend data (baostock) ---")
        prewarm_dividends(stock_codes)
    else:
        logger.info("--- Step 6: Dividend data (SKIPPED) ---")

    # Step 7: rqdatac daily factors (ROE, PE, PB, etc.) — uses Tushare separately
    if not args.skip_factors and not DRY_RUN:
        logger.info("--- Step 7: rqdatac daily factors ---")
        try:
            from qsearch.data.fundamentals import prewarm_factors_rq
            from qsearch.data.market import enable_rqdatac
            with enable_rqdatac():
                prewarm_factors_rq(stock_codes, START_DATE, END_DATE)
        except Exception as e:
            logger.error(f"Factor prewarm failed: {e} (use generate_tushare_factors.py instead)")
    elif DRY_RUN:
        logger.info("--- Step 7: rqdatac daily factors (SKIPPED — use generate_tushare_factors.py) ---")

    if not DRY_RUN:
        verify_data()
    logger.info("=== Pre-warm complete ===")


def verify_data():
    """Scan data directories and report cache statistics."""
    import pandas as pd
    data_root = Path(__file__).resolve().parent.parent.parent / "data"
    logger.info("=== Data Cache Verification ===")
    checks = [
        ("Stocks (OHLCV)", "stocks", "trade_date"),
        ("Factors (PE/PB/PS)", "factors", "trade_date"),
        ("Benchmarks", "benchmark", "trade_date"),
        ("Fundamentals", "fundamentals", "stat_date"),
        ("Dividends", "dividends", "trade_date"),
        ("Universe lists", "universe", None),
    ]
    for label, subdir, date_col in checks:
        directory = data_root / subdir
        if not directory.exists():
            logger.info(f"  {label}: directory missing")
            continue
        files = sorted(directory.iterdir())
        if not files:
            logger.info(f"  {label}: 0 files")
            continue
        if subdir == "universe":
            logger.info(f"  {label}: {len(files)} files")
            continue
        sample = files[:min(50, len(files))]
        min_dates, max_dates = [], []
        for f in sample:
            try:
                if f.suffix == ".parquet":
                    df = pd.read_parquet(f, columns=[date_col])
                    if date_col in df.columns:
                        min_dates.append(df[date_col].min())
                        max_dates.append(df[date_col].max())
            except Exception:
                pass
        if min_dates:
            logger.info(f"  {label}: {len(files)} files, {min(min_dates)} ~ {max(max_dates)}")
        else:
            logger.info(f"  {label}: {len(files)} files")


if __name__ == "__main__":
    main()
