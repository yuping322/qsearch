#!/usr/bin/env python3
"""Download remaining OHLCV stocks that were missed (BJ stocks + any other gaps).

The original OHLCV download used Tushare daily API but mapped
sz.92xxxx → 920000.SZ (Shenzhen), which is incorrect. Beijing Stock
Exchange stocks need 920000.BJ (Beijing).

This script:
  1. Finds all stocks missing from data/stocks/*.parquet
  2. Uses correct Tushare code mapping (SZ/SH/BJ)
  3. Downloads via Tushare daily API with 4 workers

Usage:
    screen -dmS remaining_ohlcv bash -c '
        .venv/bin/python3 -u scripts/download_remaining_stocks.py 2>&1 | tee /tmp/remaining_ohlcv.log
    '

Monitor:
    tail -f /tmp/remaining_ohlcv.log
"""

import logging
import os
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

START_DATE = "20000101"        # tushare YYYYMMDD
END_DATE = "20260613"
NUM_WORKERS = 4
WORKER_DELAY = 1.2             # seconds between requests per worker

STOCK_CACHE_DIR = PROJECT_ROOT / "data" / "stocks"

_log_lock = threading.Lock()
_counter_lock = threading.Lock()
_T0 = time.time()
_success = _skipped = _failed = 0


def bs_to_ts(bs_code: str) -> str:
    """Convert QGPT code (sh.600000, sz.000001, sz.920000) to Tushare code."""
    if "." not in bs_code:
        return bs_code
    prefix, num = bs_code.split(".")
    if num.startswith("92"):
        return f"{num}.BJ"
    return f"{num}.SH" if prefix == "sh" else f"{num}.SZ"


def ts_to_bs(ts_code: str) -> str:
    """Convert Tushare code back to QGPT code."""
    num, suffix = ts_code.split(".")
    sfx = suffix.upper()
    if sfx == "SH":
        return f"sh.{num}"
    elif sfx == "BJ":
        return f"sz.{num}"
    else:
        return f"sz.{num}"


def safe_filename(code: str) -> str:
    return code.replace(".", "_")


def get_missing_stocks() -> list[str]:
    """Find stocks from universe that don't have parquet files."""
    universe_path = PROJECT_ROOT / "data" / "universe" / "all_a_2026-06.txt"
    if not universe_path.exists():
        print("ERROR: Universe file not found", flush=True)
        return []
    codes = [c.strip() for c in universe_path.read_text().strip().split("\n") if c.strip()]
    missing = []
    for c in codes:
        p = STOCK_CACHE_DIR / f"{safe_filename(c)}.parquet"
        if not p.exists():
            missing.append(c)
    return missing


def has_recent_cache(bs_code: str) -> bool:
    path = STOCK_CACHE_DIR / f"{safe_filename(bs_code)}.parquet"
    if not path.exists():
        return False
    try:
        df = pd.read_parquet(path)
        if df.empty:
            return False
        max_date = pd.to_datetime(df["trade_date"]).max()
        return max_date >= pd.Timestamp(END_DATE) - pd.Timedelta(days=10)
    except Exception:
        return False


def save_parquet(bs_code: str, df: pd.DataFrame) -> bool:
    """Save Tushare daily OHLCV data as parquet."""
    if df is None or df.empty:
        return False
    path = STOCK_CACHE_DIR / f"{safe_filename(bs_code)}.parquet"
    df = df.rename(columns={"ts_code": "stock_code", "vol": "volume"})
    df["stock_code"] = df["stock_code"].apply(ts_to_bs)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date").reset_index(drop=True)
    raw_vol = df["volume"].replace(0, np.nan)
    df["vwap"] = df["amount"] / raw_vol
    std_cols = ["trade_date", "stock_code", "open", "high", "low", "close",
                "volume", "amount", "pct_chg", "vwap"]
    available = [c for c in std_cols if c in df.columns]
    df = df[available].rename(columns={"pct_chg": "pct_change"})
    try:
        if path.exists():
            existing = pd.read_parquet(path)
            existing["trade_date"] = pd.to_datetime(existing["trade_date"])
            df = pd.concat([existing, df]).drop_duplicates("trade_date", keep="last").sort_values("trade_date")
        df.to_parquet(path, index=False)
        return True
    except Exception as e:
        print(f"[SAVE ERROR] {bs_code}: {e}", flush=True)
        return False


def download_single_stock(bs_code: str, pro_api_obj) -> bool:
    global _success, _skipped, _failed
    if has_recent_cache(bs_code):
        with _counter_lock:
            _skipped += 1
        return True
    ts_code = bs_to_ts(bs_code)
    try:
        df = pro_api_obj.daily(
            ts_code=ts_code,
            start_date=START_DATE,
            end_date=END_DATE,
            fields="ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount",
        )
        ok = save_parquet(bs_code, df) if df is not None and not df.empty else False
    except Exception as e:
        print(f"[FAIL] {bs_code} ({ts_code}): {e}", flush=True)
        ok = False
    with _counter_lock:
        if ok:
            _success += 1
        else:
            _failed += 1
    return ok


def worker_thread(worker_id: int, bs_codes: list[str]):
    import tushare as ts
    token = os.environ.get("TUSHARE_TOKEN", "")
    env_path = PROJECT_ROOT / ".env"
    if not token and env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                if k.strip() == "TUSHARE_TOKEN":
                    token = v.strip().strip("'\"")
                    break
    ts.set_token(token)
    pro = ts.pro_api(timeout=60)

    for idx, bs_code in enumerate(bs_codes):
        ok = download_single_stock(bs_code, pro)
        time.sleep(WORKER_DELAY)
        if (idx + 1) % 20 == 0 or idx == len(bs_codes) - 1:
            elapsed = time.time() - _T0
            with _counter_lock:
                print(
                    f"[W{worker_id}] {idx+1}/{len(bs_codes)} "
                    f"(ok={_success} skip={_skipped} fail={_failed}) "
                    f"elapsed={elapsed/60:.1f}m",
                    flush=True,
                )


def main():
    global _T0

    token = os.environ.get("TUSHARE_TOKEN", "")
    env_path = PROJECT_ROOT / ".env"
    if not token and env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                if k.strip() == "TUSHARE_TOKEN":
                    token = v.strip().strip("'\"")
                    break
    if not token:
        print("ERROR: TUSHARE_TOKEN not found", flush=True)
        sys.exit(1)
    os.environ["TUSHARE_TOKEN"] = token

    missing = get_missing_stocks()
    n_missing = len(missing)
    print(f"[main] 需要下载: {n_missing} 只股票", flush=True)
    if not missing:
        print("[main] 全部已缓存!", flush=True)
        return

    bj_stocks = [c for c in missing if c.split(".")[1].startswith("92")]
    other_stocks = [c for c in missing if not c.split(".")[1].startswith("92")]
    print(f"[main] BJ (北交所): {len(bj_stocks)}, 其它: {len(other_stocks)}", flush=True)

    import random
    random.shuffle(missing)
    chunks = np.array_split(missing, NUM_WORKERS)
    chunk_lists = [chunk.tolist() for chunk in chunks if len(chunk) > 0]

    print(f"[main] {NUM_WORKERS} workers, each ~{len(chunk_lists[0]) if chunk_lists else 0}", flush=True)

    threads = []
    for i, chunk in enumerate(chunk_lists):
        t = threading.Thread(target=worker_thread, args=(i + 1, chunk), daemon=True)
        t.start()
        threads.append(t)
        time.sleep(0.5)

    for t in threads:
        t.join()

    elapsed = time.time() - _T0
    total = len(list(STOCK_CACHE_DIR.glob("*.parquet")))
    print(f"\n{'='*60}", flush=True)
    print(f"[main] OHLCV 补下载完成!", flush=True)
    print(f"[main] ok={_success} skip={_skipped} fail={_failed}", flush=True)
    print(f"[main] 最终覆盖: {total} 只股票", flush=True)
    print(f"[main] 用时: {elapsed/60:.1f} 分钟", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
