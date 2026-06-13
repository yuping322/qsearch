#!/usr/bin/env python3
"""Concurrent OHLCV download via Tushare daily API (4 workers, rate-limited).

Usage:
    screen -dmS tushare_ohlcv bash -c '
        .venv/bin/python3 -u scripts/download_ohlcv_concurrent.py 2>&1 | tee /tmp/tushare_ohlcv.log
    '

Monitor:
    ls -la data/stocks/*.parquet | wc -l          # file count
    ls -la data/stocks/*.parquet | wc -c           # total bytes
    tail -f /tmp/tushare_ohlcv.log                 # progress
"""

import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Config ─────────────────────────────────────────────────────────

TOKEN = os.environ.get("TUSHARE_TOKEN", "")
if not TOKEN:
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                if k.strip() == "TUSHARE_TOKEN":
                    TOKEN = v.strip().strip("'\"")
                    break
if not TOKEN:
    print("ERROR: TUSHARE_TOKEN not found")
    sys.exit(1)

START_DATE = "20000101"       # tushare YYYYMMDD
END_DATE = "20260613"
NUM_WORKERS = 4               # 4 concurrent → ~200 req/min
WORKER_DELAY = 1.2            # seconds between requests per worker
STOCK_CACHE_DIR = PROJECT_ROOT / "data" / "stocks"
STOCK_CACHE_DIR.mkdir(parents=True, exist_ok=True)

_log_lock = threading.Lock()
_T0 = time.time()
_success = 0
_skipped = 0
_failed = 0
_counter_lock = threading.Lock()


def bs_to_ts(bs_code: str) -> str:
    if "." not in bs_code:
        return bs_code
    prefix, num = bs_code.split(".")
    return f"{num}.SH" if prefix == "sh" else f"{num}.SZ"


def ts_to_bs(ts_code: str) -> str:
    num, suffix = ts_code.split(".")
    return f"sh.{num}" if suffix == "SH" else f"sz.{num}"


def get_all_stock_codes() -> list[str]:
    universe_dir = PROJECT_ROOT / "data" / "universe"
    codes = []
    all_path = universe_dir / "all_a_2026-06.txt"
    if all_path.exists():
        raw = all_path.read_text().strip().split("\n")
        codes = [c.strip() for c in raw if c.strip()]
    if not codes:
        for f in sorted(universe_dir.glob("*.txt")):
            raw = f.read_text().strip().split("\n")
            for c in raw:
                c = c.strip()
                if c and c not in codes:
                    codes.append(c)
    return sorted(codes)


def cached_parquet_path(bs_code: str) -> Path:
    safe = bs_code.replace(".", "_")
    return STOCK_CACHE_DIR / f"{safe}.parquet"


def has_recent_cache(bs_code: str) -> bool:
    path = cached_parquet_path(bs_code)
    if not path.exists():
        return False
    try:
        df = pd.read_parquet(path)
        if df.empty:
            return False
        dates = pd.to_datetime(df["trade_date"])
        max_date = dates.max()
        req_end = pd.Timestamp(END_DATE)
        return max_date >= req_end - pd.Timedelta(days=10)
    except Exception:
        return False


def save_parquet(bs_code: str, df: pd.DataFrame) -> bool:
    if df is None or df.empty:
        return False
    path = cached_parquet_path(bs_code)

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
        print(f"[ERROR] save {bs_code}: {e}", flush=True)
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
        if df is not None and not df.empty:
            ok = save_parquet(bs_code, df)
        else:
            ok = False
    except Exception as e:
        print(f"[FAIL] {bs_code}: {e}", flush=True)
        ok = False

    with _counter_lock:
        if ok:
            _success += 1
        else:
            _failed += 1
    return ok


def worker_thread(worker_id: int, bs_codes: list[str]):
    import tushare as ts
    ts.set_token(TOKEN)
    pro = ts.pro_api(timeout=60)

    for idx, bs_code in enumerate(bs_codes):
        ok = download_single_stock(bs_code, pro)
        time.sleep(WORKER_DELAY)

        if (idx + 1) % 20 == 0:
            elapsed = time.time() - _T0
            with _counter_lock:
                print(
                    f"[W{worker_id}] {idx+1}/{len(bs_codes)} done "
                    f"(ok={_success} skip={_skipped} fail={_failed}) | "
                    f"elapsed={elapsed/60:.0f}m",
                    flush=True,
                )


def main():
    global _T0

    all_codes = get_all_stock_codes()
    total = len(all_codes)
    print(f"[main] 总股票数: {total}", flush=True)
    print(f"[main] 日期范围: {START_DATE} ~ {END_DATE}", flush=True)
    print(f"[main] 并发数: {NUM_WORKERS}, 每个 worker 间隔 {WORKER_DELAY}s", flush=True)

    cached = sum(1 for c in all_codes if has_recent_cache(c))
    print(f"[main] 缓存状态: {cached}/{total} 已完成", flush=True)

    if cached >= total:
        print("[main] 全部已缓存!", flush=True)
        return

    to_download = [c for c in all_codes if not has_recent_cache(c)]
    print(f"[main] 需要下载: {len(to_download)} 只股票", flush=True)

    import random
    random.shuffle(to_download)

    chunks = np.array_split(to_download, NUM_WORKERS)
    chunk_lists = [chunk.tolist() for chunk in chunks if len(chunk) > 0]

    print(f"[main] 分 {len(chunk_lists)} 个 worker, 每个 ~{len(chunk_lists[0]) if chunk_lists else 0} 只", flush=True)

    threads = []
    for i, chunk in enumerate(chunk_lists):
        t = threading.Thread(target=worker_thread, args=(i + 1, chunk), daemon=True)
        t.start()
        threads.append(t)
        time.sleep(0.5)

    for t in threads:
        t.join()

    elapsed = time.time() - _T0
    final_cached = sum(1 for c in all_codes if has_recent_cache(c))
    print(f"\n{'='*60}", flush=True)
    print(f"[main] 完成!", flush=True)
    print(f"[main] 成功={_success} 跳过={_skipped} 失败={_failed}", flush=True)
    print(f"[main] 最终覆盖: {final_cached}/{total}", flush=True)
    print(f"[main] 用时: {elapsed/60:.1f} 分钟 ({elapsed:.0f} 秒)", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
