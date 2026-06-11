#!/usr/bin/env python3
"""Generate daily market data (OHLCV) from Tushare and save to QuantGPT cache.

Usage:
    python -m qsearch.cli.market --start 2024-01-01 --end 2025-12-31 --universe csi500

Requires TUSHARE_TOKEN environment variable or config.
"""

import argparse
import logging
import os
import time
from pathlib import Path

# Auto-load .env files
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
for env_path in [PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.local"]:
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip('"\'')
                    if key not in os.environ:
                        os.environ[key] = value

import pandas as pd
import numpy as np
from tqdm import tqdm

from qsearch.core.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

# QuantGPT paths
STOCK_CACHE_DIR = PROJECT_ROOT / "data" / "stocks"
STOCK_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def normalize_ts_code(code: str) -> str:
    """Convert QuantGPT code (sh.600519) to Tushare code (600519.SH)."""
    code = code.strip()
    if "." in code:
        exchange, symbol = code.split(".", 1)
        exchange = exchange.lower()
        if exchange == "sh":
            return f"{symbol}.SH"
        elif exchange == "sz":
            return f"{symbol}.SZ"
        else:
            return f"{symbol}.SZ"
    elif code.startswith("6") or code.startswith("9"):
        return f"{code}.SH"
    else:
        return f"{code}.SZ"


def denormalize_ts_code(ts_code: str) -> str:
    """Convert Tushare code (600519.SH) to QuantGPT code (sh.600519)."""
    if "." in ts_code:
        symbol, exchange = ts_code.split(".", 1)
        exchange = exchange.upper()
        if exchange == "SH":
            return f"sh.{symbol}"
        else:
            return f"sz.{symbol}"
    return ts_code.lower()


def _stock_cache_path(stock_code: str) -> Path:
    """Per-stock cache file path (matches QuantGPT convention)."""
    normalized = stock_code.replace(".", "_")
    return STOCK_CACHE_DIR / f"{normalized}.parquet"


def _load_existing_stock(stock_code: str) -> pd.DataFrame | None:
    """Load existing stock cache for a stock."""
    path = _stock_cache_path(stock_code)
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        return df
    except Exception as e:
        logger.warning(f"Load existing cache failed for {stock_code}: {e}")
        return None


def _save_stock_cache(stock_code: str, df: pd.DataFrame):
    """Save stock data to per-stock Parquet cache, merging with existing data."""
    if df is None or len(df) == 0:
        return
    path = _stock_cache_path(stock_code)
    try:
        if path.exists():
            existing = pd.read_parquet(path)
            existing["trade_date"] = pd.to_datetime(existing["trade_date"])
            df = pd.concat([existing, df]).drop_duplicates("trade_date", keep="last").sort_values("trade_date")
        df.to_parquet(path, index=False)
        logger.info(f"Saved {len(df)} rows to {path.name}")
    except Exception as e:
        logger.warning(f"Stock cache save failed for {stock_code}: {e}")


def _has_full_coverage(stock_code: str, start_date: str, end_date: str) -> bool:
    """Check if existing cache already covers the full date range."""
    path = _stock_cache_path(stock_code)
    if not path.exists():
        return False
    try:
        df = pd.read_parquet(path)
        if df.empty:
            return False
        dates = pd.to_datetime(df["trade_date"])
        return dates.min() <= pd.Timestamp(start_date) and dates.max() >= pd.Timestamp(end_date)
    except Exception:
        return False


def fetch_stock_from_tushare(
    ts_code: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame | None:
    """Fetch daily OHLCV data from Tushare for a single stock."""
    try:
        import tushare as ts
    except ImportError:
        logger.error("tushare not installed. Run: pip install tushare")
        return None

    token = (
        os.environ.get("TUSHARE_TOKEN")
        or os.environ.get("ANALYSIS_TUSHARE_TOKEN")
        or os.environ.get("QUANTGPT_TUSHARE_TOKEN")
    )
    if not token:
        logger.error("TUSHARE_TOKEN environment variable not set")
        return None

    ts.set_token(token)
    pro = ts.pro_api(timeout=60)

    try:
        # Use pro_bar to get adjusted data
        df = ts.pro_bar(
            ts_code=ts_code,
            start_date=start_date.replace("-", ""),
            end_date=end_date.replace("-", ""),
            adj='qfq',  # 前复权
        )
        if df is None or df.empty:
            return None

        # Convert to QuantGPT format
        result = pd.DataFrame()
        result["trade_date"] = pd.to_datetime(df["trade_date"])
        result["stock_code"] = denormalize_ts_code(ts_code)
        result["open"] = df["open"].astype(float)
        result["high"] = df["high"].astype(float)
        result["low"] = df["low"].astype(float)
        result["close"] = df["close"].astype(float)
        result["volume"] = df["vol"].astype(float)
        result["amount"] = df["amount"].astype(float)
        result["pct_change"] = df["pct_chg"].astype(float)

        return result.sort_values("trade_date").reset_index(drop=True)
    except Exception as e:
        logger.warning(f"Failed to fetch {ts_code}: {e}")
        return None


def get_index_constituents_tushare(index_name: str) -> list[str]:
    """Get index constituents from Tushare."""
    try:
        import tushare as ts
    except ImportError:
        return []

    token = (
        os.environ.get("TUSHARE_TOKEN")
        or os.environ.get("ANALYSIS_TUSHARE_TOKEN")
        or os.environ.get("QUANTGPT_TUSHARE_TOKEN")
    )
    if not token:
        return []

    ts.set_token(token)
    pro = ts.pro_api(timeout=60)

    # Index code mapping
    index_map = {
        "hs300": "000300.SH",
        "csi500": "000905.SH",
        "csi1000": "000852.SH",
        "csi2000": "000985.SH",
        "zz500": "000905.SH",
    }

    ts_index = index_map.get(index_name.lower())
    if not ts_index:
        logger.warning(f"Unknown index: {index_name}")
        return []

    try:
        df = pro.index_weight(index_code=ts_index)
        if df is None or df.empty:
            return []
        codes = df["con_code"].unique().tolist()
        ts_codes = []
        for code in codes:
            if code.startswith("6"):
                ts_codes.append(f"{code}.SH")
            else:
                ts_codes.append(f"{code}.SZ")
        logger.info(f"Got {len(ts_codes)} constituents for {index_name}")
        return ts_codes
    except Exception as e:
        logger.warning(f"Failed to get index constituents for {index_name}: {e}")
        return []


def get_all_stocks_tushare() -> list[str]:
    """Get all A-share stock codes from Tushare."""
    try:
        import tushare as ts
    except ImportError:
        return []

    token = (
        os.environ.get("TUSHARE_TOKEN")
        or os.environ.get("ANALYSIS_TUSHARE_TOKEN")
        or os.environ.get("QUANTGPT_TUSHARE_TOKEN")
    )
    if not token:
        return []

    ts.set_token(token)
    pro = ts.pro_api(timeout=60)

    try:
        df = pro.stock_basic(
            ts_code="",
            list_status="",  # empty = all stocks including delisted
            fields="ts_code",
        )
        if df is None or df.empty:
            return []
        codes = df["ts_code"].unique().tolist()
        logger.info(f"Got {len(codes)} listed stocks from Tushare")
        return codes
    except Exception as e:
        logger.warning(f"Failed to get all stocks: {e}")
        return []


def process_stocks(stock_codes: list[str], start_date: str, end_date: str, batch_size: int = 50, delay: float = 1.0):
    """Process stocks in batches, fetch and save market data."""
    total_saved = 0
    total_updated = 0
    total_failed = 0
    total_skipped = 0

    # Convert to Tushare codes
    ts_codes = [normalize_ts_code(code) for code in stock_codes]

    pbar = tqdm(total=len(ts_codes), desc="Fetching stocks", unit="stock")
    for i in range(0, len(ts_codes), batch_size):
        batch_ts = ts_codes[i:i+batch_size]
        batch_og = stock_codes[i:i+batch_size]

        for j, (ts_code, stock_code) in enumerate(zip(batch_ts, batch_og)):
            try:
                # Skip if already fully covered
                if _has_full_coverage(stock_code, start_date, end_date):
                    total_skipped += 1
                    pbar.update(1)
                    pbar.set_postfix(saved=total_saved, skipped=total_skipped, failed=total_failed)
                    continue

                df = fetch_stock_from_tushare(ts_code, start_date, end_date)
                if df is not None and not df.empty:
                    existing = _load_existing_stock(stock_code)
                    old_len = len(existing) if existing is not None and not existing.empty else 0
                    _save_stock_cache(stock_code, df)
                    total_saved += 1
                    if old_len > 0:
                        total_updated += 1
                else:
                    total_failed += 1

                # Rate limiting
                if j < len(batch_ts) - 1:
                    time.sleep(delay)

            except Exception as e:
                logger.warning(f"Failed to process {stock_code}: {e}")
                total_failed += 1
                continue

            pbar.update(1)
            pbar.set_postfix(saved=total_saved, skipped=total_skipped, failed=total_failed)

    pbar.close()
    logger.info(f"Done! Saved {total_saved} stocks ({total_updated} updated, {total_failed} failed, {total_skipped} skipped)")
    return total_saved


def main():
    parser = argparse.ArgumentParser(description="Generate Tushare market data for QuantGPT")
    parser.add_argument("--start", default="2024-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2025-12-31", help="End date (YYYY-MM-DD)")
    parser.add_argument("--universe", default="csi500", help="Universe: hs300, csi500, csi1000, all")
    parser.add_argument("--stocks", nargs="*", help="Specific stock codes (sh.600519 sz.000001)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (default 1 due to rate limit)")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of stocks (for testing)")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between requests (seconds)")

    args = parser.parse_args()

    # Determine stock list
    stock_codes = []
    if args.stocks:
        stock_codes = args.stocks
    elif args.universe.lower() == "all":
        logger.info("Fetching all A-share stocks from Tushare...")
        all_ts = get_all_stocks_tushare()
        stock_codes = [denormalize_ts_code(code) for code in all_ts]
    else:
        logger.info(f"Fetching {args.universe} constituents from Tushare...")
        ts_codes = get_index_constituents_tushare(args.universe)
        stock_codes = [denormalize_ts_code(code) for code in ts_codes]

    if args.limit > 0:
        stock_codes = stock_codes[:args.limit]

    logger.info(f"Processing {len(stock_codes)} stocks from {args.start} to {args.end}")

    if not stock_codes:
        logger.error("No stocks to process")
        return

    process_stocks(stock_codes, args.start, args.end, args.batch_size, args.delay)

    # Print summary
    files = list(STOCK_CACHE_DIR.glob("*.parquet"))
    logger.info(f"Total stock files: {len(files)}")


if __name__ == "__main__":
    main()
