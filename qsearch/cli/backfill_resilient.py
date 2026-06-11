#!/usr/bin/env python3
"""
Resilient backfill for QuantGPT market data.
Fetches stock OHLCV from baostock with per-stock SIGALRM timeout.
Skips stocks that cause timeouts/errors and continues.

Usage:
    python -m qsearch.cli.backfill_resilient
"""

import argparse
import logging
import os
import signal
import time
from pathlib import Path

from qsearch.core.logging import setup_logging

setup_logging()
logger = logging.getLogger("backfill_resilient")

START_DATE = "2000-01-01"
END_DATE = "2026-05-27"
STOCK_TIMEOUT = 15


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("baostock call timed out")


def fetch_stock_with_timeout(fetcher, code, start, end, timeout=STOCK_TIMEOUT):
    """Fetch single stock from baostock with SIGALRM timeout on the API call only."""
    import pandas as pd

    logged_in = False
    try:
        from qsearch.data.market import _baostock_login

        _baostock_login()
        logged_in = True

        # Only alarm during the actual baostock API call
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout)
        try:
            df = fetcher._fetch_remote_bs(code, start, end, already_logged_in=True)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

        if df is not None and len(df) > 0:
            existing = fetcher._load_cache(code)
            if existing is not None:
                df = pd.concat([existing, df]).drop_duplicates("trade_date", keep="last").sort_values("trade_date")
            fetcher._save_cache(code, df)
            return len(df), True
        return 0, False

    except TimeoutError:
        logger.warning(f"  {code}: TIMEOUT after {timeout}s")
        return 0, False
    except Exception as e:
        logger.warning(f"  {code}: error: {e}")
        return 0, False
    finally:
        signal.alarm(0)
        if logged_in:
            from qsearch.data.market import _baostock_logout
            try:
                _baostock_logout()
            except Exception:
                pass


def main():
    global START_DATE, END_DATE
    parser = argparse.ArgumentParser(description="Resilient backfill")
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--end", default=END_DATE)
    parser.add_argument("--skip-market", action="store_true")
    parser.add_argument("--skip-fundamentals", action="store_true")
    parser.add_argument("--skip-dividends", action="store_true")
    args = parser.parse_args()

    START_DATE = args.start
    END_DATE = args.end
    os.environ["QUANTGPT_LOCAL_FIRST"] = "false"
    os.environ["QUANTGPT_CACHE_ONLY"] = "false"

    import pandas as pd
    from qsearch.data.market import get_universe, MarketDataFetcher

    logger.info(f"=== Resilient Backfill: {START_DATE} ~ {END_DATE} ===")

    # --- Stock list ---
    universes = ["hs300", "csi500", "csi1000", "csi2000"]
    all_codes = set()
    for name in universes:
        try:
            codes = get_universe(name)
            all_codes.update(codes)
            logger.info(f"  {name}: {len(codes)} stocks")
        except Exception as e:
            logger.error(f"  {name} failed: {e}")
    stock_codes = sorted(all_codes)
    logger.info(f"Total unique stocks: {len(stock_codes)}")

    # --- Market data ---
    if not args.skip_market:
        start_ts = time.time()
        fetcher = MarketDataFetcher()
        req_start = pd.Timestamp(START_DATE)
        req_end = pd.Timestamp(END_DATE)

        needs_fetch = []
        for code in stock_codes:
            cached = fetcher._load_cache(code)
            if cached is not None and len(cached) > 0:
                cache_min = cached["trade_date"].min()
                cache_max = cached["trade_date"].max()
                if cache_min <= req_start + pd.Timedelta(days=5) and cache_max >= req_end - pd.Timedelta(days=5):
                    continue
            needs_fetch.append(code)

        logger.info(f"Market: {len(stock_codes)-len(needs_fetch)} cached, {len(needs_fetch)} to fetch")
        ok, empty, errs = 0, 0, 0
        for i, code in enumerate(needs_fetch):
            rows, success = fetch_stock_with_timeout(fetcher, code, START_DATE, END_DATE)
            if success:
                ok += 1
            else:
                empty += 1
            if (i + 1) % 100 == 0:
                elapsed = time.time() - start_ts
                rate = (i + 1) / elapsed * 60
                logger.info(f"  [{i+1}/{len(needs_fetch)}] {ok} ok, {empty} empty, rate {rate:.0f}/min")
        elapsed = time.time() - start_ts
        logger.info(f"Market done: {ok} saved in {elapsed/60:.1f} min")

    # --- Fundamentals ---
    if not args.skip_fundamentals:
        logger.info("Fundamentals...")
        from qsearch.data.fundamentals import FundamentalDataFetcher, ALL_FUNDAMENTAL_NAMES
        ff = FundamentalDataFetcher()
        needed = set(ALL_FUNDAMENTAL_NAMES) - {"dividend_yield"}
        for i in range(0, len(stock_codes), 100):
            batch = stock_codes[i:i+100]
            try:
                df = ff.fetch_fundamentals(batch, START_DATE, END_DATE, needed)
                n = df["stock_code"].nunique() if df is not None else 0
                logger.info(f"  Batch {i//100+1}: {n}/{len(batch)}")
            except Exception as e:
                logger.error(f"  Batch {i//100+1}: {e}")

    # --- Dividends ---
    if not args.skip_dividends:
        logger.info("Dividends...")
        from qsearch.data.fundamentals import FundamentalDataFetcher
        dfetcher = FundamentalDataFetcher()
        for i in range(0, len(stock_codes), 100):
            batch = stock_codes[i:i+100]
            try:
                df = dfetcher.fetch_dividend_data(batch, START_DATE, END_DATE)
                n = df["stock_code"].nunique() if df is not None else 0
                logger.info(f"  Batch {i//100+1}: {n}/{len(batch)}")
            except Exception as e:
                logger.error(f"  Batch {i//100+1}: {e}")

    # --- Verify ---
    logger.info("=== Verify ===")
    data_root = Path(__file__).resolve().parent.parent.parent / "data"
    for label, subdir, dc in [
        ("Stocks", "stocks", "trade_date"),
        ("Factors", "factors", "trade_date"),
        ("Fundamentals", "fundamentals", "stat_date"),
        ("Dividends", "dividends", "trade_date"),
        ("Benchmark", "benchmark", "trade_date"),
    ]:
        d = data_root / subdir
        if not d.exists():
            logger.info(f"  {label}: missing")
            continue
        files = list(d.glob("*.parquet"))
        if not files:
            logger.info(f"  {label}: 0 files")
            continue
        sample = files[:50]
        dates = []
        for f in sample:
            try:
                df = pd.read_parquet(f, columns=[dc])
                dates.append((df[dc].min(), df[dc].max()))
            except Exception:
                pass
        if dates:
            logger.info(f"  {label}: {len(files)} files, {min(d[0] for d in dates)} ~ {max(d[1] for d in dates)}")
        else:
            logger.info(f"  {label}: {len(files)} files")

    logger.info("=== Done ===")


if __name__ == "__main__":
    main()
