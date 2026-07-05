#!/usr/bin/env python3
"""Batch download ALL registered Tushare Pro APIs into local parquet cache.

Downloads from all 38 registered APIs (10 native + 28 extended):
  - Per-stock APIs: iterates through ~5543 stocks with incremental cache
  - Date-range APIs: fetches full date range once
  - Static APIs: fetches list once

Usage:
  TUSHARE_TOKEN=xxx python batch_download_all_tushare.py
  python batch_download_all_tushare.py --concurrent 1   # single API at a time
  python batch_download_all_tushare.py --apis daily_basic,moneyflow  # specific APIs
  python batch_download_all_tushare.py --max-stocks 100  # limit per API (for testing)
"""

from __future__ import annotations

import argparse
import logging
import pandas as pd
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("batch_download")


# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════

DEFAULT_START_DATE = "2000-01-01"
DEFAULT_END_DATE = "2030-01-01"  # far future so incremental works for years
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_STOCKS_DIR = PROJECT_ROOT / "data" / "stocks"


# ─── API Categories (determined by fetcher type) ──────────────────

PER_STOCK_NATIVE = [
    "daily_basic", "stk_limit", "moneyflow", "stk_factor_pro",
    "fina_indicator", "dividend", "stk_holdernumber",
    "top10_holders", "top10_floatholders", "margin_detail",
]

PER_STOCK_EXT = [
    "forecast", "express", "income", "balancesheet", "cashflow",
    "stk_holdertrade", "share_float", "namechange",
    "stk_managers", "stk_rewards",
    "adj_factor", "stk_company", "pledge_stat", "pledge_detail",
]

# Note: "lhb" and "moneysupply" are kept in list but will be skipped
# (they returned "请指定正确的接口名" in tushare v1.4.29)
DATE_RANGE_EXT = [
    "index_daily", "index_weight", "lhb", "lhb_detail",
    "hsgt", "hsgt_top10", "margin", "repurchase",
    "shibor", "moneysupply", "stk_account", "trade_cal",
    "new_share", "daily", "block_trade", "limit_list_d",
]

STATIC_EXT = [
    "stock_basic", "index_basic", "ths_index", "ths_member",
    "index_classify", "opt_basic", "fut_basic", "fund_basic", "etf_basic",
]

ALL_APIS = PER_STOCK_NATIVE + PER_STOCK_EXT + DATE_RANGE_EXT + STATIC_EXT


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def get_stock_codes(max_stocks: int | None = None) -> list[str]:
    """Get stock codes from local parquet cache (data/stocks/*.parquet).

    Returns QuantGPT-format codes: sh.600000, sz.000001, etc.
    """
    if not DATA_STOCKS_DIR.exists():
        logger.warning("Stock data directory not found: %s", DATA_STOCKS_DIR)
        return []

    files = sorted(DATA_STOCKS_DIR.glob("*.parquet"))
    codes = []
    for f in files:
        # sh_600000.parquet -> sh.600000
        stem = f.stem.replace("_", ".", 1)
        codes.append(stem)
        if max_stocks and len(codes) >= max_stocks:
            break

    logger.info("Found %d stock codes (max=%s)", len(codes), max_stocks or "all")
    return codes


def _import_fetcher_module():
    """Import the tushare_fetcher module to trigger auto-registration of extended APIs."""
    from qsearch.data import tushare_fetcher as tf
    return tf


def get_static_api_names() -> set[str]:
    """Return the set of API names that are static-list type (fetch_static)."""
    return set(STATIC_EXT)


def get_date_range_api_names() -> set[str]:
    """Return the set of API names that are date-range type (TushareDateRangeFetcher)."""
    return set(DATE_RANGE_EXT)


# ═══════════════════════════════════════════════════════════════════
# Main Download Logic
# ═══════════════════════════════════════════════════════════════════

def download_api(
    api_name: str,
    stock_codes: list[str],
    start_date: str,
    end_date: str,
    force_refresh: bool = False,
) -> bool:
    """Download data for a single Tushare API.

    Returns True if download succeeded (or data already cached).
    """
    try:
        tf = _import_fetcher_module()
        fetcher = tf.get_fetcher(api_name)
    except Exception as e:
        logger.error("[%s] Failed to get fetcher: %s", api_name, e)
        return False

    # Set cache dir
    fetcher.CACHE_DIR = PROJECT_ROOT / "data" / "tushare"

    api_dir = fetcher.CACHE_DIR / api_name
    api_dir.mkdir(parents=True, exist_ok=True)

    # Determine fetcher type and call appropriate method
    from qsearch.data.tushare_fetcher_ext import (
        TushareDateRangeFetcher,
        TushareStaticListFetcher,
    )

    is_date_range = isinstance(fetcher, TushareDateRangeFetcher)
    is_static = isinstance(fetcher, TushareStaticListFetcher)

    try:
        if is_static:
            # Static list — just fetch once
            cache_path = api_dir / "static.parquet"
            if not force_refresh and cache_path.exists():
                logger.info("[%s] Static data already cached at %s, skipping", api_name, cache_path)
                return True

            logger.info("[%s] Fetching static list...", api_name)
            df = fetcher.fetch_static()
            if df is not None and len(df) > 0:
                logger.info("[%s] Got %d rows for static list", api_name, len(df))
            else:
                logger.warning("[%s] Static list returned empty", api_name)
            return True

        elif is_date_range:
            # Date-range — fetch full range once
            cache_path = api_dir / "all.parquet"
            if not force_refresh and cache_path.exists():
                logger.info("[%s] Date-range cache exists, checking coverage...", api_name)
                rng = fetcher._get_cache_range(cache_path)
                if rng and rng[0] <= pd.Timestamp(start_date):
                    logger.info("[%s] Cache covers %s to %s, skipping",
                                api_name, rng[0].date(), rng[1].date())
                    return True

            logger.info("[%s] Fetching date range %s -> %s...", api_name, start_date, end_date)
            df = fetcher.fetch(
                start_date=start_date,
                end_date=end_date,
                force_refresh=force_refresh,
            )
            if df is not None and len(df) > 0:
                logger.info("[%s] Got %d rows", api_name, len(df))
            else:
                logger.warning("[%s] Date-range fetch returned empty", api_name)
            return True

        else:
            # Per-stock — iterate through all stock codes
            return _download_per_stock_api(fetcher, api_name, stock_codes, start_date, end_date, force_refresh)

    except Exception as e:
        logger.error("[%s] Download failed: %s: %s", api_name, type(e).__name__, e)
        return False


def _download_per_stock_api(
    fetcher,
    api_name: str,
    stock_codes: list[str],
    start_date: str,
    end_date: str,
    force_refresh: bool = False,
) -> bool:
    """Download per-stock data, skipping stocks that already have full cache coverage."""
    import pandas as pd

    api_dir = fetcher.CACHE_DIR / api_name
    api_dir.mkdir(parents=True, exist_ok=True)

    # Count how many stocks are fully cached already
    cached = 0
    to_fetch = 0
    need_fetch_codes = []

    logger.info("[%s] Checking cache for %d stocks...", api_name, len(stock_codes))

    for code in stock_codes:
        cache_path = api_dir / f"{safe_filename(code)}.parquet"
        if not force_refresh and cache_path.exists():
            rng = fetcher._get_cache_range(cache_path)
            if rng and rng[0] <= pd.Timestamp(start_date) and rng[1] >= pd.Timestamp(DEFAULT_END_DATE[:4] + "-12-31"):
                cached += 1
                continue
        need_fetch_codes.append(code)
        to_fetch += 1

    logger.info("[%s] Cache status: %d covered, %d need fetch",
                api_name, cached, to_fetch)

    if not need_fetch_codes:
        return True

    # Actually fetch the data using the native fetch method
    # which handles batching, delay, cache saving internally
    logger.info("[%s] Fetching %d stocks (start=%s, end=%s)...",
                api_name, len(need_fetch_codes), start_date, end_date)
    t0 = time.time()

    df = fetcher.fetch(
        stock_codes=need_fetch_codes,
        start_date=start_date,
        end_date=end_date,
        force_refresh=force_refresh,
    )

    elapsed = time.time() - t0
    if df is not None and len(df) > 0:
        n_stocks = df["stock_code"].nunique() if "stock_code" in df.columns else "?"
        logger.info("[%s] Fetched %d rows (%s stocks) in %.1fs (%.1f stock/s)",
                    api_name, len(df), n_stocks, elapsed,
                    len(need_fetch_codes) / elapsed if elapsed > 0 else 0)
    else:
        logger.warning("[%s] Fetch returned empty result (%.1fs)", api_name, elapsed)

    return True


def safe_filename(code: str) -> str:
    """Convert code to safe filename: sh.600000 → sh_600000"""
    return code.replace(".", "_")


def safe_date_filename() -> str:
    """Return a date string for use in filenames."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ═══════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Batch download all Tushare Pro data")
    parser.add_argument(
        "--apis",
        type=str,
        default=None,
        help="Comma-separated API names to download (default: all 38 APIs)",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=DEFAULT_START_DATE,
        help=f"Start date for data fetch (default: {DEFAULT_START_DATE})",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=datetime.now().strftime("%Y%m%d"),
        help="End date for data fetch (default: today)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Force re-fetch even if cache exists",
    )
    parser.add_argument(
        "--max-stocks",
        type=int,
        default=None,
        help="Limit number of stocks per per-stock API (for testing)",
    )
    parser.add_argument(
        "--list-apis",
        action="store_true",
        help="List all registered APIs and exit",
    )
    parser.add_argument(
        "--concurrent",
        type=int,
        default=1,
        help="Number of APIs to download concurrently (default: 1, only 1 supported now)",
    )

    args = parser.parse_args()
    end_date = args.end_date
    if end_date.isdigit() and len(end_date) == 8:
        end_date = f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}"

    # Set Tushare token from .env if not already set
    dotenv_path = PROJECT_ROOT / ".env"
    if not os.environ.get("TUSHARE_TOKEN") and dotenv_path.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(dotenv_path)
        except ImportError:
            # Fallback: parse .env manually
            with open(dotenv_path) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("TUSHARE_TOKEN="):
                        os.environ.setdefault("TUSHARE_TOKEN", line.split("=", 1)[1])
                        break

    if not os.environ.get("TUSHARE_TOKEN"):
        logger.error("TUSHARE_TOKEN not set. Set it in .env or as environment variable.")
        sys.exit(1)

    # Import main module (triggers auto-registration)
    _import_fetcher_module()
    from qsearch.data.tushare_fetcher import list_available_apis, get_fetcher

    all_apis = list_available_apis()

    if args.list_apis:
        print(f"\n{'='*60}")
        print(f"All registered Tushare Pro APIs ({len(all_apis)} total)")
        print(f"{'='*60}")
        for name, desc in sorted(all_apis.items()):
            note = ""
            if name in get_static_api_names():
                note = " [STATIC]"
            elif name in get_date_range_api_names():
                note = " [DATE-RANGE]"
            else:
                note = " [PER-STOCK]"
            print(f"  {name:20s} - {desc}{note}")
        print(f"{'='*60}")
        return

    # Resolve which APIs to download
    if args.apis:
        api_names = [a.strip() for a in args.apis.split(",")]
        unknown = [a for a in api_names if a not in all_apis]
        if unknown:
            logger.error("Unknown APIs: %s", unknown)
            sys.exit(1)
    else:
        api_names = list(all_apis.keys())

    # Get stock codes
    stock_codes = get_stock_codes(max_stocks=args.max_stocks)
    logger.info("Will use %d stock codes for per-stock APIs", len(stock_codes))

    # Categorize APIs
    static_names = get_static_api_names()
    date_range_names = get_date_range_api_names()

    per_stock = [n for n in api_names if n not in static_names and n not in date_range_names]
    date_range = [n for n in api_names if n in date_range_names]
    static_list = [n for n in api_names if n in static_names]

    logger.info("APIs to download: %d per-stock, %d date-range, %d static",
                len(per_stock), len(date_range), len(static_list))

    start_date = args.start_date

    # Download static APIs first (fastest)
    if static_list:
        logger.info(f"\n{'='*60}")
        logger.info("Phase 1: Static list APIs (%d)", len(static_list))
        for api_name in sorted(static_list):
            download_api(api_name, stock_codes, start_date, end_date, args.force_refresh)
        logger.info("Phase 1 complete\n")

    # Date-range APIs
    if date_range:
        logger.info(f"\n{'='*60}")
        logger.info("Phase 2: Date-range APIs (%d)", len(date_range))
        for api_name in sorted(date_range):
            download_api(api_name, stock_codes, start_date, end_date, args.force_refresh)
        logger.info("Phase 2 complete\n")

    # Per-stock APIs (slowest)
    if per_stock:
        logger.info(f"\n{'='*60}")
        logger.info("Phase 3: Per-stock APIs (%d)", len(per_stock))
        for i, api_name in enumerate(sorted(per_stock), 1):
            logger.info(f"\n{'─'*60}")
            logger.info("[%d/%d] Downloading %s...", i, len(per_stock), api_name)
            t0 = time.time()
            ok = download_api(api_name, stock_codes, start_date, end_date, args.force_refresh)
            elapsed = time.time() - t0
            status = "✅" if ok else "❌"
            logger.info("[%d/%d] %s %s (%.1fs)", i, len(per_stock), status, api_name, elapsed)

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("Download complete!")
    logger.info("Check data in: %s", PROJECT_ROOT / "data" / "tushare")

    # Show cache sizes
    ts_dir = PROJECT_ROOT / "data" / "tushare"
    if ts_dir.exists():
        total_size = 0
        for api_dir in sorted(ts_dir.iterdir()):
            if api_dir.is_dir():
                n_files = len(list(api_dir.glob("*.parquet")))
                size = sum(f.stat().st_size for f in api_dir.glob("*.parquet"))
                total_size += size
                if size > 0:
                    logger.info("  %-20s %5d files  %s", api_dir.name, n_files, _fmt_size(size))
        logger.info("  %-20s %s", "TOTAL", _fmt_size(total_size))


def _fmt_size(size_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f}{unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f}TB"


if __name__ == "__main__":
    main()
