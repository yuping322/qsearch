#!/usr/bin/env python3
"""Download remaining Tushare APIs — runs 4 APIs concurrently.

APIs to download:
  1. margin_detail — 融资融券明细
  2. stk_holdernumber — 股东人数
  3. top10_holders — 前十大股东
  4. top10_floatholders — 前十大流通股东

Each API runs in its own thread with rate limiting (0.3s between requests).
Uses per-stock parquet caching with incremental skip.

Usage:
    screen -dmS remain_ts bash -c '
        .venv/bin/python3 -u scripts/download_remaining_tushare.py 2>&1 | tee /tmp/tushare_remaining.log
    '

Monitor:
    tail -f /tmp/tushare_remaining.log
"""

import logging
import os
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import tushare as ts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from qsearch.core.logging import setup_logging
setup_logging()
logger = logging.getLogger("dl_remaining")

START_DATE = "2000-01-01"
END_DATE = "2026-06-13"

PER_THREAD_INTERVAL = 0.30

# ── Globals ───────────────────────────────────────────────────────

_t0 = time.time()

_TOKEN = os.environ.get("TUSHARE_TOKEN")
if not _TOKEN:
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().strip().split("\n"):
            if line.startswith("TUSHARE_TOKEN="):
                _TOKEN = line.split("=", 1)[1].strip()
                os.environ["TUSHARE_TOKEN"] = _TOKEN
                break

if not _TOKEN:
    print("""TUSHARE_TOKEN not found. Set it in .env or environment.""")
    sys.exit(1)

print(f"""TUSHARE_TOKEN found: {_TOKEN[:8]}...{_TOKEN[-4:]}""")
ts.set_token(_TOKEN)


def get_universe() -> list[str]:
    path = PROJECT_ROOT / "data" / "universe" / "all_a_2026-06.txt"
    if path.exists():
        codes = path.read_text().strip().split("\n")
        return [c.strip() for c in codes if c.strip()]
    return []


def bs_to_ts(bs_code: str) -> str:
    prefix, num = bs_code.split(".")
    if num.startswith("92"):
        return f"{num}.BJ"
    return f"{num}.SH" if prefix == "sh" else f"{num}.SZ"


def safe_filename(code: str) -> str:
    return code.replace(".", "_")


# ── API wrappers ──────────────────────────────────────────────────

def fetch_margin_detail(all_codes: list[str]):
    pro = ts.pro_api(timeout=60)
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "margin_detail"
    cache_dir.mkdir(parents=True, exist_ok=True)

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        ts_code = bs_to_ts(bs_code)
        safe = safe_filename(bs_code)
        cache_path = cache_dir / f"{safe}.parquet"

        if cache_path.exists() and cache_path.stat().st_size > 100:
            try:
                df = pd.read_parquet(cache_path)
                if "trade_date" in df.columns:
                    max_date = pd.to_datetime(df["trade_date"]).max()
                    if max_date >= pd.Timestamp(END_DATE) - pd.Timedelta(days=10):
                        success += 1
                        if (idx + 1) % 100 == 0:
                            print(f"[margin_detail] {idx+1}/{len(all_codes)} ok={success} fail={fail}", flush=True)
                        continue
            except Exception:
                pass

        time.sleep(PER_THREAD_INTERVAL)
        try:
            df = pro.margin_detail(
                ts_code=ts_code,
                start_date=START_DATE.replace("-", ""),
                end_date=END_DATE.replace("-", ""),
                fields="ts_code,trade_date,rzye,rzmre",
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(
                    lambda tc: f"sh.{tc.split('.')[0]}" if tc.endswith(('.SH', '.BJ')) and tc.split('.')[0].startswith(('6','92'))
                    else f"sz.{tc.split('.')[0]}"
                )
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
            if fail <= 3:
                print(f"[margin_detail] {bs_code}: {type(e).__name__}", flush=True)
        if (idx + 1) % 100 == 0:
            print(f"[margin_detail] {idx+1}/{len(all_codes)} ok={success} fail={fail}", flush=True)

    print(f"[margin_detail] DONE: {success} ok, {fail} fail", flush=True)


def fetch_stk_holdernumber(all_codes: list[str]):
    pro = ts.pro_api(timeout=60)
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "stk_holdernumber"
    cache_dir.mkdir(parents=True, exist_ok=True)

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        ts_code = bs_to_ts(bs_code)
        safe = safe_filename(bs_code)
        cache_path = cache_dir / f"{safe}.parquet"

        if cache_path.exists() and cache_path.stat().st_size > 100:
            try:
                df = pd.read_parquet(cache_path)
                if "trade_date" in df.columns:
                    max_date = pd.to_datetime(df["trade_date"]).max()
                    if max_date >= pd.Timestamp(END_DATE) - pd.Timedelta(days=90):
                        success += 1
                        if (idx + 1) % 100 == 0:
                            print(f"[stk_holdernumber] {idx+1}/{len(all_codes)} ok={success} fail={fail}", flush=True)
                        continue
            except Exception:
                pass

        time.sleep(PER_THREAD_INTERVAL)
        try:
            df = pro.stk_holdernumber(
                ts_code=ts_code,
                start_date=START_DATE.replace("-", ""),
                end_date=END_DATE.replace("-", ""),
                fields="ts_code,end_date,holder_number,holder_change",
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code", "end_date": "trade_date"})
                df["stock_code"] = df["stock_code"].apply(
                    lambda tc: f"sh.{tc.split('.')[0]}" if tc.endswith(('.SH', '.BJ')) and tc.split('.')[0].startswith(('6','92'))
                    else f"sz.{tc.split('.')[0]}"
                )
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
            if fail <= 3:
                print(f"[stk_holdernumber] {bs_code}: {type(e).__name__}", flush=True)
        if (idx + 1) % 100 == 0:
            print(f"[stk_holdernumber] {idx+1}/{len(all_codes)} ok={success} fail={fail}", flush=True)

    print(f"[stk_holdernumber] DONE: {success} ok, {fail} fail", flush=True)


def fetch_top10_holders(all_codes: list[str]):
    pro = ts.pro_api(timeout=60)
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "top10_holders"
    cache_dir.mkdir(parents=True, exist_ok=True)

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        ts_code = bs_to_ts(bs_code)
        safe = safe_filename(bs_code)
        cache_path = cache_dir / f"{safe}.parquet"

        if cache_path.exists() and cache_path.stat().st_size > 100:
            try:
                df = pd.read_parquet(cache_path)
                if "end_date" in df.columns:
                    max_date = pd.to_datetime(df["end_date"]).max()
                    if max_date >= pd.Timestamp(END_DATE) - pd.Timedelta(days=180):
                        success += 1
                        if (idx + 1) % 100 == 0:
                            print(f"[top10_holders] {idx+1}/{len(all_codes)} ok={success} fail={fail}", flush=True)
                        continue
            except Exception:
                pass

        time.sleep(PER_THREAD_INTERVAL)
        try:
            df = pro.top10_holders(
                ts_code=ts_code,
                start_date=START_DATE.replace("-", ""),
                end_date=END_DATE.replace("-", ""),
                fields="ts_code,end_date,holder_name,hold_amount,hold_ratio",
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(
                    lambda tc: f"sh.{tc.split('.')[0]}" if tc.endswith(('.SH', '.BJ')) and tc.split('.')[0].startswith(('6','92'))
                    else f"sz.{tc.split('.')[0]}"
                )
                df["end_date"] = pd.to_datetime(df["end_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
            if fail <= 3:
                print(f"[top10_holders] {bs_code}: {type(e).__name__}", flush=True)
        if (idx + 1) % 100 == 0:
            print(f"[top10_holders] {idx+1}/{len(all_codes)} ok={success} fail={fail}", flush=True)

    print(f"[top10_holders] DONE: {success} ok, {fail} fail", flush=True)


def fetch_top10_floatholders(all_codes: list[str]):
    pro = ts.pro_api(timeout=60)
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "top10_floatholders"
    cache_dir.mkdir(parents=True, exist_ok=True)

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        ts_code = bs_to_ts(bs_code)
        safe = safe_filename(bs_code)
        cache_path = cache_dir / f"{safe}.parquet"

        if cache_path.exists() and cache_path.stat().st_size > 100:
            try:
                df = pd.read_parquet(cache_path)
                if "end_date" in df.columns:
                    max_date = pd.to_datetime(df["end_date"]).max()
                    if max_date >= pd.Timestamp(END_DATE) - pd.Timedelta(days=180):
                        success += 1
                        if (idx + 1) % 100 == 0:
                            print(f"[top10_floatholders] {idx+1}/{len(all_codes)} ok={success} fail={fail}", flush=True)
                        continue
            except Exception:
                pass

        time.sleep(PER_THREAD_INTERVAL)
        try:
            df = pro.top10_floatholders(
                ts_code=ts_code,
                start_date=START_DATE.replace("-", ""),
                end_date=END_DATE.replace("-", ""),
                fields="ts_code,end_date,holder_name,hold_amount,hold_ratio",
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(
                    lambda tc: f"sh.{tc.split('.')[0]}" if tc.endswith(('.SH', '.BJ')) and tc.split('.')[0].startswith(('6','92'))
                    else f"sz.{tc.split('.')[0]}"
                )
                df["end_date"] = pd.to_datetime(df["end_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
            if fail <= 3:
                print(f"[top10_floatholders] {bs_code}: {type(e).__name__}", flush=True)
        if (idx + 1) % 100 == 0:
            print(f"[top10_floatholders] {idx+1}/{len(all_codes)} ok={success} fail={fail}", flush=True)

    print(f"[top10_floatholders] DONE: {success} ok, {fail} fail", flush=True)


# ── Main ──────────────────────────────────────────────────────────

def main():
    print(f"{'='*60}")
    print(f"  Tushare Remaining APIs - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")

    all_codes = get_universe()
    print(f"  全A: {len(all_codes)} stocks")

    ts.set_token(_TOKEN)
    threads = [
        threading.Thread(target=fetch_margin_detail, args=(all_codes,), daemon=True),
        threading.Thread(target=fetch_stk_holdernumber, args=(all_codes,), daemon=True),
        threading.Thread(target=fetch_top10_holders, args=(all_codes,), daemon=True),
        threading.Thread(target=fetch_top10_floatholders, args=(all_codes,), daemon=True),
    ]

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print(f"\n{'='*60}")
    print(f"  全部数据下载完成")
    print(f"{'='*60}")

    for name in ["margin_detail", "stk_holdernumber", "top10_holders", "top10_floatholders"]:
        d = PROJECT_ROOT / "data" / "tushare" / name
        n = len(list(d.glob("*.parquet"))) if d.exists() else 0
        size = sum(f.stat().st_size for f in d.glob("*.parquet")) / 1024 / 1024 if d.exists() else 0
        print(f"  {name:<25}: {n} files, {size:.1f} MB")


if __name__ == "__main__":
    main()
