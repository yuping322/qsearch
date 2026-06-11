#!/usr/bin/env python3
"""Generate daily valuation factor data (PE/PB/PS) from Tushare and save to QuantGPT cache.

Usage:
    python -m qsearch.cli.factors --start 2024-01-01 --end 2025-12-31 --universe csi500

Requires TUSHARE_TOKEN environment variable or config.
"""

import argparse
import logging
import os
from pathlib import Path

# Auto-load .env files
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
for env_path in [PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.local",
                 Path.home() / ".claude" / "projects" / "QuantGPT" / ".env"]:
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

from qsearch.core.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

# QuantGPT paths
FACTOR_CACHE_DIR = PROJECT_ROOT / "data" / "factors"
FACTOR_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Tushare symbol normalization
def normalize_ts_code(code: str) -> str:
    """Convert QuantGPT code (sh.600519) to Tushare code (600519.SH)."""
    code = code.strip()
    if "." in code:
        exchange, symbol = code.split(".", 1)  # Note: exchange first, symbol second
        exchange = exchange.lower()
        if exchange == "sh":
            return f"{symbol}.SH"
        elif exchange == "sz":
            return f"{symbol}.SZ"
        else:
            return f"{symbol}.SZ"  # fallback
    elif code.startswith("6") or code.startswith("9"):
        return f"{code}.SH"
    else:
        return f"{code}.SZ"

def denormalize_ts_code(ts_code: str) -> str:
    """Convert Tushare code (600519.SH) to QuantGPT code (sh.600519)."""
    if "." in ts_code:
        symbol, exchange = ts_code.split(".", 1)
        exchange_map = {"SH": "sh", "SZ": "sz"}
        exchange = exchange_map.get(exchange.upper(), exchange.lower())
        return f"{exchange}.{symbol}"
    return ts_code.lower()

def _factor_cache_path(stock_code: str) -> Path:
    """Per-stock factor cache file path (matches QuantGPT convention)."""
    normalized = stock_code.replace(".", "_")
    return FACTOR_CACHE_DIR / f"{normalized}.parquet"

def _load_existing_factor(stock_code: str) -> pd.DataFrame | None:
    """Load existing factor cache for a stock."""
    path = _factor_cache_path(stock_code)
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        return df
    except Exception as e:
        logger.warning(f"Load existing cache failed for {stock_code}: {e}")
        return None

def _save_factor_cache(stock_code: str, df: pd.DataFrame):
    """Save factor data to per-stock Parquet cache, merging with existing data."""
    if df is None or len(df) == 0:
        return
    path = _factor_cache_path(stock_code)
    try:
        if path.exists():
            existing = pd.read_parquet(path)
            existing["trade_date"] = pd.to_datetime(existing["trade_date"])
            df = pd.concat([existing, df]).drop_duplicates("trade_date", keep="last").sort_values("trade_date")
        df.to_parquet(path, index=False)
        logger.info(f"Saved {len(df)} rows to {path.name}")
    except Exception as e:
        logger.warning(f"Factor cache save failed for {stock_code}: {e}")

def fetch_valuation_from_tushare(
    ts_codes: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Fetch daily valuation (PE/PB/PS) from Tushare for multiple stocks."""
    try:
        import tushare as ts
    except ImportError:
        logger.error("tushare not installed. Run: pip install tushare")
        return pd.DataFrame()

    # Try multiple env var names
    token = (
        os.environ.get("TUSHARE_TOKEN")
        or os.environ.get("ANALYSIS_TUSHARE_TOKEN")
        or os.environ.get("QUANTGPT_TUSHARE_TOKEN")
    )
    if not token:
        logger.error("TUSHARE_TOKEN environment variable not set")
        logger.error("Please set TUSHARE_TOKEN or ANALYSIS_TUSHARE_TOKEN")
        return pd.DataFrame()

    ts.set_token(token)
    pro = ts.pro_api(timeout=60)

    all_data = []
    for ts_code in ts_codes:
        try:
            df = pro.daily_basic(
                ts_code=ts_code,
                start_date=start_date.replace("-", ""),
                end_date=end_date.replace("-", ""),
                fields="trade_date,ts_code,pe,pe_ttm,pb,ps,ps_ttm,total_mv,circ_mv",
            )
            if df is not None and not df.empty:
                all_data.append(df)
                logger.info(f"Fetched {len(df)} rows for {ts_code}")
        except Exception as e:
            logger.warning(f"Failed to fetch {ts_code}: {e}")
            continue

    if not all_data:
        return pd.DataFrame()

    # Combine all stocks
    combined = pd.concat(all_data, ignore_index=True)
    combined = combined.rename(
        columns={
            "ts_code": "stock_code",
            "trade_date": "trade_date",
        }
    )

    # Convert trade_date to datetime
    combined["trade_date"] = pd.to_datetime(combined["trade_date"])
    combined["trade_date"] = combined["trade_date"].dt.floor("D")

    # Convert to QuantGPT code format
    combined["stock_code"] = combined["stock_code"].apply(denormalize_ts_code)

    # Rename valuation columns to QuantGPT names
    # QuantGPT uses: pe, pb, ps (directly)
    # tushare: pe (LYR), pe_ttm (TTM), pb, ps (LYR), ps_ttm (TTM)
    combined = combined.rename(
        columns={
            "pe": "pe_static",       # Keep LYR PE as separate field
            "pe_ttm": "pe",           # TTM PE is the standard
            "pb": "pb",
            "ps": "ps_static",        # Keep LYR PS as separate field
            "ps_ttm": "ps",           # TTM PS is the standard
        }
    )

    # Keep only the columns we need
    keep_cols = ["stock_code", "trade_date", "pe", "pb", "ps", "pe_static", "ps_static"]
    keep_cols = [c for c in keep_cols if c in combined.columns]
    combined = combined[keep_cols]

    return combined.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)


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
        "zz500": "000905.SH",  # Same as CSI 500
    }

    ts_index = index_map.get(index_name.lower())
    if not ts_index:
        logger.warning(f"Unknown index: {index_name}")
        return []

    try:
        df = pro.index_weight(index_code=ts_index)
        if df is None or df.empty:
            return []
        # Get unique stock codes
        codes = df["con_code"].unique().tolist()
        # Convert to Tushare format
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
            list_status="L",  # Listed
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


def process_stocks(stock_codes: list[str], start_date: str, end_date: str, batch_size: int = 50):
    """Process stocks in batches, fetch and save valuation data."""
    total_saved = 0
    total_updated = 0

    # Convert to Tushare codes
    ts_codes = [normalize_ts_code(code) for code in stock_codes]

    for i in range(0, len(ts_codes), batch_size):
        batch_ts = ts_codes[i:i+batch_size]
        batch_og = stock_codes[i:i+batch_size]
        logger.info(f"Processing batch {i//batch_size + 1}: {len(batch_ts)} stocks")

        try:
            df = fetch_valuation_from_tushare(batch_ts, start_date, end_date)
            if df is None or (hasattr(df, 'empty') and df.empty):
                continue

            # Save each stock's data
            for stock_code in batch_og:
                stock_df = df[df["stock_code"] == stock_code]
                if len(stock_df) > 0:
                    existing = _load_existing_factor(stock_code)
                    old_len = len(existing) if existing is not None and not existing.empty else 0
                    _save_factor_cache(stock_code, stock_df)
                    total_saved += 1
                    if old_len > 0:
                        total_updated += 1

        except Exception as e:
            import traceback
            logger.error(f"Batch {i//batch_size + 1} failed: {e}")
            traceback.print_exc()
            continue

    logger.info(f"Done! Saved {total_saved} stocks ({total_updated} updated)")
    return total_saved


def main():
    parser = argparse.ArgumentParser(description="Generate Tushare valuation factors for QuantGPT")
    parser.add_argument("--start", default="2020-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2025-12-31", help="End date (YYYY-MM-DD)")
    parser.add_argument("--universe", default="csi500", help="Universe: hs300, csi500, csi1000, all")
    parser.add_argument("--stocks", nargs="*", help="Specific stock codes (sh.600519 sz.000001)")
    parser.add_argument("--batch-size", type=int, default=50, help="Batch size for API calls")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of stocks (for testing)")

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

    process_stocks(stock_codes, args.start, args.end, args.batch_size)

    # Print summary
    files = list(FACTOR_CACHE_DIR.glob("*.parquet"))
    logger.info(f"Total factor files: {len(files)}")


if __name__ == "__main__":
    main()
