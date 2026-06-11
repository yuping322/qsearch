#!/usr/bin/env python3
"""Download fundamentals and dividends from baostock with small batches and delays.

Usage:
    python -m qsearch.cli.backfill_gentle
"""
import logging
import os
import time
from pathlib import Path

from qsearch.core.logging import setup_logging


def main():
    setup_logging()
    logger = logging.getLogger("gentle_backfill")

    START = "2000-01-01"
    END = "2026-05-27"
    BATCH_SIZE = 20
    BATCH_DELAY = 5

    os.environ["QUANTGPT_LOCAL_FIRST"] = "false"
    os.environ["QUANTGPT_CACHE_ONLY"] = "false"

    from qsearch.data.market import get_universe, _baostock_login, _baostock_logout

    codes = sorted(set(get_universe("hs300")) | set(get_universe("csi500")) | set(get_universe("csi1000")) | set(get_universe("csi2000")))
    logger.info(f"Total stocks: {len(codes)}")

    # --- Fundamentals ---
    logger.info("=== Fundamentals ===")
    from qsearch.data.fundamentals import FundamentalDataFetcher, ALL_FUNDAMENTAL_NAMES
    ff = FundamentalDataFetcher()
    needed = set(ALL_FUNDAMENTAL_NAMES) - {"dividend_yield"}

    done = 0
    for i in range(0, len(codes), BATCH_SIZE):
        batch = codes[i:i+BATCH_SIZE]
        try:
            df = ff.fetch_fundamentals(batch, START, END, needed)
            n = df["stock_code"].nunique() if df is not None else 0
            done += n
            logger.info(f"  Batch {i//BATCH_SIZE+1}: {n}/{len(batch)} ({done}/{len(codes)} total)")
        except Exception as e:
            logger.warning(f"  Batch {i//BATCH_SIZE+1} failed: {e}")
        time.sleep(BATCH_DELAY)

    logger.info(f"Fundamentals done: {done}/{len(codes)}")

    # --- Dividends ---
    logger.info("=== Dividends ===")
    from qsearch.data.fundamentals import FundamentalDataFetcher
    dfetcher = FundamentalDataFetcher()
    done = 0
    for i in range(0, len(codes), BATCH_SIZE):
        batch = codes[i:i+BATCH_SIZE]
        try:
            df = dfetcher.fetch_dividend_data(batch, START, END)
            n = df["stock_code"].nunique() if df is not None else 0
            done += n
            logger.info(f"  Batch {i//BATCH_SIZE+1}: {n}/{len(batch)} ({done}/{len(codes)} total)")
        except Exception as e:
            logger.warning(f"  Batch {i//BATCH_SIZE+1} failed: {e}")
        time.sleep(BATCH_DELAY)

    logger.info(f"Dividends done: {done}/{len(codes)}")
    logger.info("=== All done ===")


if __name__ == "__main__":
    main()
