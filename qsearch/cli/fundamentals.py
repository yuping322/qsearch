#!/usr/bin/env python3
"""Download fundamental financial indicators and dividends from Tushare.

Usage:
    python -m qsearch.cli.fundamentals --universe all --start 2000-01-01
"""

import argparse
import logging
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

for env_path in [PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.local"]:
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip().strip('"\''))

import pandas as pd

from qsearch.core.logging import setup_logging

setup_logging()
logger = logging.getLogger("tushare_fundamentals")

FUNDAMENTAL_CACHE_DIR = PROJECT_ROOT / "data" / "fundamentals"
DIVIDEND_CACHE_DIR = PROJECT_ROOT / "data" / "dividends"
BATCH_SIZE = 100
API_DELAY = 0.3


def _fundamental_cache_path(stock_code: str) -> Path:
    safe = stock_code.replace(".", "_")
    return FUNDAMENTAL_CACHE_DIR / f"{safe}.parquet"


def _dividend_cache_path(stock_code: str) -> Path:
    safe = stock_code.replace(".", "_")
    return DIVIDEND_CACHE_DIR / f"{safe}.parquet"


def _has_full_coverage(path: Path, start_date: str, end_date: str, date_col: str) -> bool:
    if not path.exists():
        return False
    try:
        df = pd.read_parquet(path)
        if df.empty:
            return False
        dates = pd.to_datetime(df[date_col])
        return dates.min() <= pd.Timestamp(start_date) and dates.max() >= pd.Timestamp(end_date)
    except Exception:
        return False


def _save_cache(path: Path, df, dedup_col="stat_date"):
    if df is None or len(df) == 0:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            existing = pd.read_parquet(path)
            df = pd.concat([existing, df]).drop_duplicates(dedup_col, keep="last").sort_values(dedup_col)
        df.to_parquet(path, index=False)
    except Exception as e:
        logger.warning(f"Save failed for {path.name}: {e}")


def normalize_ts_code(code: str) -> str:
    """Convert QuantGPT code (sh.600000) to Tushare code (600000.SH)."""
    code = code.strip()
    if code.startswith("sh."):
        return code[3:] + ".SH"
    elif code.startswith("sz."):
        return code[3:] + ".SZ"
    if "." in code:
        sym, exch = code.split(".")
        return f"{exch}.{sym.upper()}"
    return code


def denormalize_ts_code(ts_code: str) -> str:
    """Convert Tushare code (600000.SH) to QuantGPT code (sh.600000)."""
    parts = ts_code.split(".")
    suffix = parts[1].lower()
    if suffix == "sh":
        return f"sh.{parts[0]}"
    elif suffix == "sz":
        return f"sz.{parts[0]}"
    return f"{parts[1].lower()}.{parts[0]}"


def get_stock_codes(universe: str) -> list[str]:
    """Get stock codes for the given universe."""
    from qsearch.data.market import get_universe
    if universe == "all":
        universes = ["hs300", "csi500", "csi1000", "csi2000"]
    else:
        universes = [universe]
    codes = set()
    for name in universes:
        try:
            codes.update(get_universe(name))
        except Exception as e:
            logger.error(f"  {name} failed: {e}")
    return sorted(codes)


def fetch_fundamentals_from_tushare(ts_codes: list[str], start_date: str, end_date: str):
    """Fetch financial indicators from Tushare fina_indicator API (quarterly)."""
    import tushare as ts

    token = os.environ.get("TUSHARE_TOKEN")
    if not token:
        logger.error("TUSHARE_TOKEN not set")
        return pd.DataFrame()

    ts.set_token(token)
    pro = ts.pro_api(timeout=60)

    all_data = []
    start = start_date.replace("-", "")
    end = end_date.replace("-", "")

    for ts_code in ts_codes:
        try:
            df = pro.fina_indicator(
                ts_code=ts_code,
                start_date=start,
                end_date=end,
                fields=(
                    "ts_code,ann_date,end_date,"
                    "roe,roe_waa,netprofit_margin,grossprofit_margin,"
                    "eps,basic_eps,dt_eps,"
                    "netprofit_yoy,equity_yoy,assets_yoy,dt_netprofit_yoy,"
                    "current_ratio,debt_to_assets,assets_to_eqt,"
                    "assets_turn,inv_turn,"
                    "roa,bps,ocf_to_profit,ocfps"
                ),
            )
            if df is not None and not df.empty:
                all_data.append(df)
                logger.info(f"  Fetched {len(df)} quarters for {ts_code}")
        except Exception as e:
            logger.warning(f"  Failed {ts_code}: {e}")
        time.sleep(API_DELAY)

    if not all_data:
        return pd.DataFrame()

    combined = pd.concat(all_data, ignore_index=True)
    combined = combined.rename(columns={"ts_code": "stock_code", "ann_date": "pub_date", "end_date": "stat_date"})
    combined["stock_code"] = combined["stock_code"].apply(denormalize_ts_code)
    combined["pub_date"] = pd.to_datetime(combined["pub_date"])
    combined["stat_date"] = pd.to_datetime(combined["stat_date"])
    return combined


def fetch_dividends_from_tushare(ts_codes: list[str], start_date: str, end_date: str):
    """Fetch dividend data from Tushare dividend API (without date params, filter in Python)."""
    import tushare as ts

    token = os.environ.get("TUSHARE_TOKEN")
    if not token:
        logger.error("TUSHARE_TOKEN not set")
        return pd.DataFrame()

    ts.set_token(token)
    pro = ts.pro_api(timeout=60)

    req_start = pd.Timestamp(start_date)
    req_end = pd.Timestamp(end_date)
    all_data = []

    for ts_code in ts_codes:
        try:
            df = pro.dividend(
                ts_code=ts_code,
                fields="ts_code,ex_date,cash_div,cash_div_tax,stk_div,stk_bo_rate,stk_co_rate",
            )
            if df is not None and not df.empty:
                df["ex_date"] = pd.to_datetime(df["ex_date"])
                df = df[(df["ex_date"] >= req_start) & (df["ex_date"] <= req_end)]
                if not df.empty:
                    all_data.append(df)
                    logger.info(f"  Fetched {len(df)} dividends for {ts_code}")
        except Exception as e:
            logger.warning(f"  Failed {ts_code}: {e}")
        time.sleep(API_DELAY)

    if not all_data:
        return pd.DataFrame()

    combined = pd.concat(all_data, ignore_index=True)
    combined = combined.rename(columns={"ts_code": "stock_code"})
    combined["stock_code"] = combined["stock_code"].apply(denormalize_ts_code)
    return combined


def main():
    parser = argparse.ArgumentParser(description="Generate Tushare fundamentals for QuantGPT")
    parser.add_argument("--universe", default="all", help="Universe: hs300, csi500, csi1000, csi2000, all")
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--end", default="2026-05-27")
    parser.add_argument("--batch-size", type=int, default=100, help="Batch size for API calls")
    parser.add_argument("--skip-fundamentals", action="store_true")
    parser.add_argument("--skip-dividends", action="store_true")
    parser.add_argument("--delay", type=float, default=0.3, help="Delay between API calls (seconds)")
    args = parser.parse_args()

    global BATCH_SIZE, API_DELAY
    BATCH_SIZE = args.batch_size
    API_DELAY = args.delay

    import pandas as pd

    stock_codes = get_stock_codes(args.universe)
    logger.info(f"Processing {len(stock_codes)} stocks from {args.start} to {args.end}")

    # --- Fundamentals ---
    if not args.skip_fundamentals:
        FUNDAMENTAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        logger.info("=== Fundamentals (fina_indicator) ===")
        needs_fetch = []
        for code in stock_codes:
            if not _has_full_coverage(_fundamental_cache_path(code), args.start, args.end, "stat_date"):
                needs_fetch.append(code)

        logger.info(f"  {len(stock_codes) - len(needs_fetch)} cached, {len(needs_fetch)} to fetch")
        if needs_fetch:
            for i in range(0, len(needs_fetch), BATCH_SIZE):
                batch = needs_fetch[i:i+BATCH_SIZE]
                ts_codes = [normalize_ts_code(c) for c in batch]
                logger.info(f"  Batch {i//BATCH_SIZE+1}/{len(needs_fetch)//BATCH_SIZE+1}")
                df = fetch_fundamentals_from_tushare(ts_codes, args.start, args.end)
                if df is not None and not df.empty:
                    for code in batch:
                        stock_df = df[df["stock_code"] == code]
                        if len(stock_df) > 0:
                            path = _fundamental_cache_path(code)
                            _save_cache(path, stock_df)
                # Rate limit: Tushare free = 200/min
                time.sleep(1)

    # --- Dividends ---
    if not args.skip_dividends:
        DIVIDEND_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        logger.info("=== Dividends ===")
        needs_fetch = []
        for code in stock_codes:
            if not _has_full_coverage(_dividend_cache_path(code), args.start, args.end, "ex_date"):
                needs_fetch.append(code)

        logger.info(f"  {len(stock_codes) - len(needs_fetch)} cached, {len(needs_fetch)} to fetch")
        if needs_fetch:
            for i in range(0, len(needs_fetch), BATCH_SIZE):
                batch = needs_fetch[i:i+BATCH_SIZE]
                ts_codes = [normalize_ts_code(c) for c in batch]
                logger.info(f"  Batch {i//BATCH_SIZE+1}/{len(needs_fetch)//BATCH_SIZE+1}")
                df = fetch_dividends_from_tushare(ts_codes, args.start, args.end)
                if df is not None and not df.empty:
                    for code in batch:
                        stock_df = df[df["stock_code"] == code]
                        if len(stock_df) > 0:
                            path = _dividend_cache_path(code)
                            _save_cache(path, stock_df)
                time.sleep(1)

    # --- Summary ---
    logger.info("=== Summary ===")
    n_fund = len(list(FUNDAMENTAL_CACHE_DIR.glob("*.parquet")))
    n_div = len(list(DIVIDEND_CACHE_DIR.glob("*.parquet")))
    logger.info(f"  Fundamentals: {n_fund} files")
    logger.info(f"  Dividends: {n_div} files")
    sample = list(FUNDAMENTAL_CACHE_DIR.glob("*.parquet"))[:5]
    for f in sample:
        try:
            df = pd.read_parquet(f)
            logger.info(f"    {f.name}: {len(df)} rows, {df['stat_date'].min()} ~ {df['stat_date'].max()}")
        except Exception:
            pass
    logger.info("=== Done ===")


if __name__ == "__main__":
    main()
