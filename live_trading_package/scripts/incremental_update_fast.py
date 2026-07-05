#!/usr/bin/env python3
"""Fast incremental update with rate-limited concurrent workers.

Fetches only the missing dates for each stock. Uses separate sequential
phases for each data source (OHLCV, Moneyflow, Margin, Daily Basic) to
respect independent tushare endpoint rate limits (500 req/min each).

Usage:
    TUSHARE_TOKEN=xxx ./scripts/incremental_update_fast.py
"""

import logging
import os
import sys
import time
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from qsearch.core.logging import setup_logging
    setup_logging()
except ImportError:
    pass

# ── Config ────────────────────────────────────────────────────────
import argparse
_arg_parser = argparse.ArgumentParser(description="Incremental data update")
_arg_parser.add_argument("--apis", default="all", help="Comma-separated: margin,daily,all")
_arg_parser.add_argument("--end-date", default=None, help="Override END_DATE (YYYY-MM-DD)")
_args, _ = _arg_parser.parse_known_args()

END_DATE_STR = _args.end_date or os.getenv("END_DATE", "2026-06-23")
END_DATE_TS = END_DATE_STR.replace("-", "")

API_FILTER = set() if _args.apis == "all" else set(_args.apis.split(","))

WORKERS = 2                     # per-phase workers
MIN_DELAY = 0.40                # seconds between API calls per worker
RATE_LIMIT_SLEEP = 65           # seconds to sleep on rate limit error
MAX_RETRIES = 10                # max retries per stock per phase


_progress_lock = threading.Lock()


def bs_to_ts(bs_code):
    parts = bs_code.split(".")
    if len(parts) != 2:
        return bs_code
    m = {"SZ": "SZ", "SH": "SH", "BJ": "BJ", "SSE": "SH", "SZSE": "SZ", "BSE": "BJ"}
    return f"{parts[0]}.{m.get(parts[1], parts[1])}"


def ts_to_bs(ts_code):
    parts = ts_code.split(".")
    if len(parts) != 2:
        return ts_code
    m = {"SZ": "SZ", "SH": "SH", "BJ": "BJ", "SSE": "SH", "SZSE": "SZ", "BSE": "BJ"}
    return f"{parts[0]}.{m.get(parts[1], parts[1])}"


def _last_trade_date(df):
    """Get the last trade_date from a DataFrame as YYYYMMDD."""
    if df is None or df.empty:
        return "00000000"
    dates = pd.to_datetime(df["trade_date"])
    return dates.max().strftime("%Y%m%d")


def rate_limited_call(pro, api_func, label, code, **kwargs):
    """Call a tushare API with rate limit retry logic."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = api_func(**kwargs)
            return result
        except Exception as e:
            msg = str(e)
            if "频率超限" in msg:
                wait = RATE_LIMIT_SLEEP * attempt
                print(f"[RLIMIT {label}] {code}: hit rate limit, sleeping {wait}s "
                      f"(attempt {attempt}/{MAX_RETRIES})", flush=True)
                time.sleep(wait)
            else:
                print(f"[{label} FAIL] {code}: {msg}", flush=True)
                time.sleep(2)
                return None
    return None


# ── OHLCV ─────────────────────────────────────────────────────────

def update_ohlcv(pro, bs_code):
    safe = bs_code.replace(".", "_")
    path = PROJECT_ROOT / "data" / "stocks" / f"{safe}.parquet"
    if not path.exists():
        return "skip"
    try:
        existing = pd.read_parquet(path)
        max_date = _last_trade_date(existing)
        if max_date >= END_DATE_TS:
            return "skip"
    except Exception:
        return "skip"

    df = rate_limited_call(pro, pro.daily, "OHLCV", bs_code,
                           ts_code=bs_to_ts(bs_code),
                           start_date=max_date,
                           end_date=END_DATE_TS,
                           fields="ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount")
    if df is None or df.empty:
        return "ok"  # no new data available
    df = df[df["trade_date"] != max_date]
    if df.empty:
        return "ok"

    df = df.rename(columns={"ts_code": "stock_code", "vol": "volume"})
    df["stock_code"] = df["stock_code"].apply(ts_to_bs)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    raw_vol = df["volume"].replace(0, np.nan)
    df["vwap"] = df["amount"] / raw_vol
    std_cols = ["trade_date", "stock_code", "open", "high", "low", "close",
                "volume", "amount", "pct_chg", "vwap"]
    df = df[[c for c in std_cols if c in df.columns]].rename(columns={"pct_chg": "pct_change"})
    combined = pd.concat([existing, df]).drop_duplicates("trade_date", keep="last").sort_values("trade_date")
    combined.to_parquet(path, index=False)
    return "ok"


# ── Moneyflow ─────────────────────────────────────────────────────

def save_mf(new_rows, bs_code):
    d = PROJECT_ROOT / "data" / "tushare" / "moneyflow"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{bs_code.replace('.','_')}.parquet"
    new_rows["trade_date"] = pd.to_datetime(new_rows["trade_date"])
    if path.exists():
        existing = pd.read_parquet(path)
        existing["trade_date"] = pd.to_datetime(existing["trade_date"])
        new_rows = pd.concat([existing, new_rows]).drop_duplicates("trade_date", keep="last")
    new_rows.to_parquet(path, index=False)


def update_moneyflow(pro, bs_code):
    safe = bs_code.replace(".", "_")
    path = PROJECT_ROOT / "data" / "tushare" / "moneyflow" / f"{safe}.parquet"
    if not path.exists():
        return "skip"
    try:
        existing = pd.read_parquet(path)
        max_date = _last_trade_date(existing)
        if max_date >= END_DATE_TS:
            return "skip"
    except Exception:
        return "skip"

    df = rate_limited_call(pro, pro.moneyflow, "MF", bs_code,
                           ts_code=bs_to_ts(bs_code),
                           start_date=max_date,
                           end_date=END_DATE_TS)
    if df is None or df.empty:
        return "ok"
    df = df[df["trade_date"] != max_date]
    if df.empty:
        return "ok"
    save_mf(df, bs_code)
    return "ok"


# ── Margin Detail ─────────────────────────────────────────────────

def save_md(new_rows, bs_code):
    d = PROJECT_ROOT / "data" / "tushare" / "margin_detail"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{bs_code.replace('.','_')}.parquet"
    new_rows["trade_date"] = pd.to_datetime(new_rows["trade_date"])
    if path.exists():
        existing = pd.read_parquet(path)
        existing["trade_date"] = pd.to_datetime(existing["trade_date"])
        new_rows = pd.concat([existing, new_rows]).drop_duplicates("trade_date", keep="last")
    new_rows.to_parquet(path, index=False)


def update_margin(pro, bs_code):
    safe = bs_code.replace(".", "_")
    path = PROJECT_ROOT / "data" / "tushare" / "margin_detail" / f"{safe}.parquet"
    if not path.exists():
        return "skip"
    try:
        existing = pd.read_parquet(path)
        max_date = _last_trade_date(existing)
        if max_date >= END_DATE_TS:
            return "skip"
    except Exception:
        return "skip"

    df = rate_limited_call(pro, pro.margin_detail, "MD", bs_code,
                           ts_code=bs_to_ts(bs_code),
                           start_date=max_date,
                           end_date=END_DATE_TS)
    if df is None or df.empty:
        return "ok"
    df = df[df["trade_date"] != max_date]
    if df.empty:
        return "ok"
    save_md(df, bs_code)
    return "ok"


# ── Daily Basic ───────────────────────────────────────────────────

def update_daily_basic(pro):
    print("\n[DailyBasic] Updating...", flush=True)
    out_dir = PROJECT_ROOT / "data" / "tushare" / "daily_basic"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "all_daily_basic.parquet"
    if path.exists():
        existing = pd.read_parquet(path)
        existing["trade_date"] = pd.to_datetime(existing["trade_date"])
        start_from = (existing["trade_date"].max() + timedelta(days=1)).strftime("%Y%m%d")
    else:
        existing = pd.DataFrame()
        start_from = "20250101"

    if start_from >= END_DATE_TS:
        print(f"[DailyBasic] Already up to date", flush=True)
        return

    all_new = []
    cur = datetime.strptime(start_from, "%Y%m%d")
    while cur <= datetime.strptime(END_DATE_TS, "%Y%m%d"):
        ds = cur.strftime("%Y%m%d")
        df = rate_limited_call(pro, pro.daily_basic, "DailyBasic", ds,
                               ts_code="",
                               trade_date=ds,
                               fields="ts_code,trade_date,close,pct_chg,turnover_rate,volume_ratio,pe,pe_ttm,pb,ps,ps_ttm,total_mv,circ_mv")
        if df is not None and not df.empty:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            all_new.append(df)
            print(f"[DailyBasic] {ds}: {len(df)} stocks", flush=True)
        cur += timedelta(days=1)

    if all_new:
        combined = pd.concat([existing] + all_new, ignore_index=True)
        combined = combined.drop_duplicates(["ts_code", "trade_date"], keep="last")
        combined.to_parquet(path, index=False)
        print(f"[DailyBasic] Done: {len(all_new)} new days, {len(combined)} total rows", flush=True)


# ── Phase Runner ──────────────────────────────────────────────────

def run_phase(pro, codes, worker_fn, label):
    n = len(codes)
    stats = {"ok": 0, "skip": 0, "fail": 0, "done": 0}
    t0 = time.time()
    print(f"\n[{label}] {n} items, {WORKERS} workers...", flush=True)

    last_report = [0]

    def wrapped(code):
        result = "fail"
        try:
            result = worker_fn(pro, code)
        except Exception as e:
            print(f"[{label} ERROR] {code}: {e}", flush=True)
        with _progress_lock:
            stats[result if result in ("ok", "skip") else "fail"] += 1
            stats["done"] += 1
            if stats["done"] - last_report[0] >= 200 or stats["done"] == n:
                last_report[0] = stats["done"]
                elapsed = time.time() - t0
                rate = stats["done"] / max(1, elapsed / 60)
                eta = (n - stats["done"]) / max(0.1, rate)
                print(f"[{label}] {stats['done']}/{n} "
                      f"ok={stats['ok']} skip={stats['skip']} fail={stats['fail']} "
                      f"{rate:.0f}/min ETA={eta:.0f}m", flush=True)
        time.sleep(MIN_DELAY + random.uniform(0, 0.05))

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(wrapped, c) for c in codes]
        for f in as_completed(futures):
            pass

    print(f"[{label}] Done: {stats['ok']}+{stats['skip']}+{stats['fail']} "
          f"in {time.time()-t0:.0f}s", flush=True)
    return stats


# ── Main ──────────────────────────────────────────────────────────

def main():
    import tushare as ts
    token = os.environ.get("TUSHARE_TOKEN", "")
    if not token:
        env_path = PROJECT_ROOT / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    if k.strip() == "TUSHARE_TOKEN":
                        token = v.strip().strip("'\"")
                        break
    if not token:
        print("ERROR: TUSHARE_TOKEN not found")
        sys.exit(1)
    ts.set_token(token)
    pro = ts.pro_api()
    print(f"[main] Incremental update to {END_DATE_STR} | Token OK", flush=True)

    PHASES = {
        "all": [("OHLCV", "data/stocks", update_ohlcv),
                ("Moneyflow", "data/tushare/moneyflow", update_moneyflow),
                ("Margin", "data/tushare/margin_detail", update_margin)],
        "margin": [("Margin", "data/tushare/margin_detail", update_margin)],
        "daily": [("DailyBasic", "data/tushare/daily_basic", update_daily_basic)],
    }
    selected = PHASES.get("all") if "all" in API_FILTER or not API_FILTER else []
    if "margin" in API_FILTER or "all" in API_FILTER or not API_FILTER:
        selected.extend(PHASES["margin"])
    if "daily" in API_FILTER or "all" in API_FILTER or not API_FILTER:
        selected.append(("DailyBasic_extra", None, update_daily_basic))

    for phase_name, dir_rel, worker_fn in selected:
        if dir_rel is None:
            worker_fn(pro)
            continue
        d = PROJECT_ROOT / dir_rel
        if d.exists():
            codes = sorted([p.stem.replace("_", ".") for p in d.glob("*.parquet")])
            run_phase(pro, codes, worker_fn, phase_name)
        else:
            print(f"[{phase_name}] Directory not found: {d}", flush=True)
    print(f"\n[main] All updates complete!", flush=True)


if __name__ == "__main__":
    main()
