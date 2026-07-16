#!/usr/bin/env python3
"""Incremental update: only fetch dates NOT already cached.

Efficiently fills gaps in existing parquet files rather than re-downloading
26 years of data. Designed to run after the main download scripts when
UPDATE_MODE=incremental.

Usage:
    TUSHARE_TOKEN=xxx .venv/bin/python3 scripts/incremental_update.py

What it does:
    1. OHLCV: for each stock in data/stocks/, fetches only dates after max_date
    2. Moneyflow: for each stock in data/tushare/moneyflow/, does same
    3. Margin detail: same
    4. Daily basic: fetches latest batch (full replacement, lightweight)
"""

import logging
import os
import sys
import time
import threading
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from qsearch.core.logging import setup_logging
    setup_logging()
except ImportError:
    pass
logger = logging.getLogger("dl_inc")

# ── Config ────────────────────────────────────────────────────────
END_DATE = "2026-07-15"   # YYYY-MM-DD
END_DATE_TS = END_DATE.replace("-", "")  # YYYYMMDD for tushare API
TODAY_TS = datetime.now().strftime("%Y%m%d")

# ── Helpers ───────────────────────────────────────────────────────

def bs_to_ts(bs_code: str) -> str:
    """Convert bullion-board code to tushare code."""
    parts = bs_code.split(".")
    if len(parts) != 2:
        return bs_code
    exch_map = {"SZ": "SZ", "SH": "SH", "BJ": "BJ"}
    stock_code = parts[1]
    exchange = parts[0].upper()
    return f"{stock_code}.{exch_map.get(exchange, exchange)}"

def ts_to_bs(ts_code: str) -> str:
    parts = ts_code.split(".")
    if len(parts) != 2:
        return ts_code
    exch_map = {"SZ": "SZ", "SH": "SH", "BJ": "BJ", "SSE": "SH", "SZSE": "SZ", "BSE": "BJ"}
    return f"{parts[0]}.{exch_map.get(parts[1], parts[1])}"

_log_lock = threading.Lock()
_progress = {"ok": 0, "skip": 0, "fail": 0}

def log_progress(name, idx, total):
    if (idx + 1) % 50 == 0 or idx == total - 1:
        p = _progress
        with _log_lock:
            print(f"[{name:<14}] {idx+1}/{total} ok={p['ok']} skip={p['skip']} fail={p['fail']}", flush=True)

DOWNLOAD_DELAY = 0.35  # per-thread delay

# ── OHLCV Incremental ─────────────────────────────────────────────

def incremental_ohlcv(pro, bs_code: str) -> bool:
    """Download OHLCV for dates after max cached date."""
    safe = bs_code.replace(".", "_")
    path = PROJECT_ROOT / "data" / "stocks" / f"{safe}.parquet"
    if not path.exists():
        return False  # will be handled by full download

    try:
        existing = pd.read_parquet(path)
        if existing.empty:
            return False
        existing["trade_date"] = pd.to_datetime(existing["trade_date"])
        max_date = existing["trade_date"].max().strftime("%Y%m%d")
        if max_date >= END_DATE_TS:
            _progress["skip"] += 1
            return True  # already up to date
    except Exception:
        return False

    # Only fetch missing dates
    ts_code = bs_to_ts(bs_code)
    try:
        df = pro.daily(
            ts_code=ts_code,
            start_date=max_date,
            end_date=END_DATE_TS,
            fields="ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount",
        )
        if df is not None and not df.empty:
            # Remove the duplicate row (max_date is inclusive in tushare)
            df = df[df["trade_date"] != max_date]
            if df.empty:
                _progress["skip"] += 1
                return True
            df = df.rename(columns={"ts_code": "stock_code", "vol": "volume"})
            df["stock_code"] = df["stock_code"].apply(ts_to_bs)
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            raw_vol = df["volume"].replace(0, np.nan)
            df["vwap"] = df["amount"] / raw_vol
            std_cols = ["trade_date", "stock_code", "open", "high", "low", "close",
                        "volume", "amount", "pct_chg", "vwap"]
            available = [c for c in std_cols if c in df.columns]
            df = df[available].rename(columns={"pct_chg": "pct_change"})
            df = df.sort_values("trade_date")

            # Merge
            combined = pd.concat([existing, df]).drop_duplicates("trade_date", keep="last").sort_values("trade_date")
            combined.to_parquet(path, index=False)
            _progress["ok"] += 1
            return True
        else:
            _progress["skip"] += 1
            return True
    except Exception as e:
        print(f"[FAIL] OHLCV {bs_code}: {e}", flush=True)
        _progress["fail"] += 1
        return False

# ── Moneyflow Incremental ─────────────────────────────────────────

def save_moneyflow_df(new_rows: pd.DataFrame, bs_code: str):
    """Append new moneyflow rows to existing parquet."""
    dir_path = PROJECT_ROOT / "data" / "tushare" / "moneyflow"
    dir_path.mkdir(parents=True, exist_ok=True)
    safe = bs_code.replace(".", "_")
    path = dir_path / f"{safe}.parquet"

    new_rows["trade_date"] = pd.to_datetime(new_rows["trade_date"])
    new_rows = new_rows.sort_values("trade_date")

    if path.exists():
        existing = pd.read_parquet(path)
        existing["trade_date"] = pd.to_datetime(existing["trade_date"])
        combined = pd.concat([existing, new_rows]).drop_duplicates("trade_date", keep="last").sort_values("trade_date")
    else:
        combined = new_rows
    combined.to_parquet(path, index=False)


def incremental_moneyflow(pro, bs_code: str) -> bool:
    safe = bs_code.replace(".", "_")
    path = PROJECT_ROOT / "data" / "tushare" / "moneyflow" / f"{safe}.parquet"
    if not path.exists():
        return False

    try:
        existing = pd.read_parquet(path)
        if existing.empty:
            return False
        existing["trade_date"] = pd.to_datetime(existing["trade_date"])
        max_date = existing["trade_date"].max().strftime("%Y%m%d")
        if max_date >= END_DATE_TS:
            _progress["skip"] += 1
            return True
    except Exception:
        return False

    ts_code = bs_to_ts(bs_code)
    try:
        df = pro.moneyflow(
            ts_code=ts_code,
            start_date=max_date,
            end_date=END_DATE_TS,
        )
        if df is not None and not df.empty:
            df = df[df["trade_date"] != max_date]
            if df.empty:
                _progress["skip"] += 1
                return True
            save_moneyflow_df(df, bs_code)
            _progress["ok"] += 1
        else:
            _progress["skip"] += 1
        return True
    except Exception as e:
        print(f"[FAIL] MF {bs_code}: {e}", flush=True)
        _progress["fail"] += 1
        return False

# ── Margin Detail Incremental ─────────────────────────────────────

def save_margin_detail_df(new_rows: pd.DataFrame, bs_code: str):
    dir_path = PROJECT_ROOT / "data" / "tushare" / "margin_detail"
    dir_path.mkdir(parents=True, exist_ok=True)
    safe = bs_code.replace(".", "_")
    path = dir_path / f"{safe}.parquet"

    new_rows["trade_date"] = pd.to_datetime(new_rows["trade_date"])
    new_rows = new_rows.sort_values("trade_date")

    if path.exists():
        existing = pd.read_parquet(path)
        existing["trade_date"] = pd.to_datetime(existing["trade_date"])
        combined = pd.concat([existing, new_rows]).drop_duplicates("trade_date", keep="last").sort_values("trade_date")
    else:
        combined = new_rows
    combined.to_parquet(path, index=False)


def incremental_margin(pro, bs_code: str) -> bool:
    safe = bs_code.replace(".", "_")
    path = PROJECT_ROOT / "data" / "tushare" / "margin_detail" / f"{safe}.parquet"
    if not path.exists():
        return False

    try:
        existing = pd.read_parquet(path)
        if existing.empty:
            return False
        existing["trade_date"] = pd.to_datetime(existing["trade_date"])
        max_date = existing["trade_date"].max().strftime("%Y%m%d")
        if max_date >= END_DATE_TS:
            _progress["skip"] += 1
            return True
    except Exception:
        return False

    ts_code = bs_to_ts(bs_code)
    try:
        df = pro.margin_detail(
            ts_code=ts_code,
            start_date=max_date,
            end_date=END_DATE_TS,
        )
        if df is not None and not df.empty:
            df = df[df["trade_date"] != max_date]
            if df.empty:
                _progress["skip"] += 1
                return True
            save_margin_detail_df(df, bs_code)
            _progress["ok"] += 1
        else:
            _progress["skip"] += 1
        return True
    except Exception as e:
        print(f"[FAIL] MD {bs_code}: {e}", flush=True)
        _progress["fail"] += 1
        return False

# ── Daily Basic (bulk) ────────────────────────────────────────────

def update_daily_basic(pro):
    """Fetch latest daily_basic data (bulk per trade date)."""
    print("\n[DailyBasic] Updating daily_basic...", flush=True)
    out_dir = PROJECT_ROOT / "data" / "tushare" / "daily_basic"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Get existing dates
    existing_path = out_dir / "all_daily_basic.parquet"
    if existing_path.exists():
        existing = pd.read_parquet(existing_path)
        existing["trade_date"] = pd.to_datetime(existing["trade_date"])
        max_existing = existing["trade_date"].max()
        start_from = (max_existing + timedelta(days=1)).strftime("%Y%m%d")
    else:
        existing = pd.DataFrame()
        start_from = "20210101"

    if start_from >= END_DATE_TS:
        print(f"[DailyBasic] Already up to date (latest: {max_existing.strftime('%Y-%m-%d')})", flush=True)
        return

    all_new = []
    current = start_from
    while current <= END_DATE_TS:
        try:
            df = pro.daily_basic(
                ts_code="",
                trade_date=current,
                fields="ts_code,trade_date,close,pct_chg,turnover_rate,volume_ratio,pe,pe_ttm,pb,ps,ps_ttm,total_mv,circ_mv,free_share,ma20_vlr",
            )
            if df is not None and not df.empty:
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                all_new.append(df)
                print(f"[DailyBasic] {current}: {len(df)} stocks", flush=True)
            dt = datetime.strptime(current, "%Y%m%d")
            dt += timedelta(days=1)
            current = dt.strftime("%Y%m%d")
        except Exception as e:
            print(f"[DailyBasic] {current}: {e}", flush=True)
            dt = datetime.strptime(current, "%Y%m%d")
            dt += timedelta(days=1)
            current = dt.strftime("%Y%m%d")

    if all_new:
        combined = pd.concat([existing] + all_new, ignore_index=True)
        combined = combined.drop_duplicates(["ts_code", "trade_date"], keep="last").sort_values(["ts_code", "trade_date"])
        combined.to_parquet(existing_path, index=False)
        print(f"[DailyBasic] Updated: {len(all_new)} new days → {len(combined)} total rows", flush=True)
    else:
        print("[DailyBasic] No new data", flush=True)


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

    print(f"[main] Incremental update to {END_DATE}", flush=True)
    print(f"[main] Token OK", flush=True)

    # ── 1. OHLCV incremental ──
    stock_dir = PROJECT_ROOT / "data" / "stocks"
    if stock_dir.exists():
        codes = sorted([p.stem.replace("_", ".") for p in stock_dir.glob("*.parquet")])
        print(f"\n[OHLCV] Scanning {len(codes)} stocks for incremental update...", flush=True)
        ok = skip = fail = 0
        t0 = time.time()
        for i, code in enumerate(codes):
            incremental_ohlcv(pro, code)
            if (i + 1) % 200 == 0:
                p = _progress
                print(f"[OHLCV] {i+1}/{len(codes)} ok={p['ok']} skip={p['skip']} fail={p['fail']} "
                      f"{time.time()-t0:.0f}s", flush=True)
            time.sleep(DOWNLOAD_DELAY)
        p = _progress
        print(f"[OHLCV] Done: {len(codes)} stocks, "
              f"ok={p['ok']} skip={p['skip']} fail={p['fail']} ({time.time()-t0:.0f}s)", flush=True)

    # ── 2. Moneyflow incremental ──
    _progress.update({"ok": 0, "skip": 0, "fail": 0})
    mf_dir = PROJECT_ROOT / "data" / "tushare" / "moneyflow"
    if mf_dir.exists():
        codes = sorted([p.stem.replace("_", ".") for p in mf_dir.glob("*.parquet")])
        print(f"\n[Moneyflow] Scanning {len(codes)} stocks...", flush=True)
        t0 = time.time()
        for i, code in enumerate(codes):
            incremental_moneyflow(pro, code)
            if (i + 1) % 100 == 0:
                p = _progress
                print(f"[Moneyflow] {i+1}/{len(codes)} ok={p['ok']} skip={p['skip']} fail={p['fail']} "
                      f"{time.time()-t0:.0f}s", flush=True)
            time.sleep(DOWNLOAD_DELAY)
        p = _progress
        print(f"[Moneyflow] Done: {len(codes)} stocks, "
              f"ok={p['ok']} skip={p['skip']} fail={p['fail']} ({time.time()-t0:.0f}s)", flush=True)

    # ── 3. Margin Detail incremental ──
    _progress.update({"ok": 0, "skip": 0, "fail": 0})
    md_dir = PROJECT_ROOT / "data" / "tushare" / "margin_detail"
    if md_dir.exists():
        codes = sorted([p.stem.replace("_", ".") for p in md_dir.glob("*.parquet")])
        print(f"\n[MarginDetail] Scanning {len(codes)} stocks...", flush=True)
        t0 = time.time()
        for i, code in enumerate(codes):
            incremental_margin(pro, code)
            if (i + 1) % 100 == 0:
                p = _progress
                print(f"[MarginDetail] {i+1}/{len(codes)} ok={p['ok']} skip={p['skip']} fail={p['fail']} "
                      f"{time.time()-t0:.0f}s", flush=True)
            time.sleep(DOWNLOAD_DELAY)
        p = _progress
        print(f"[MarginDetail] Done: {len(codes)} stocks, "
              f"ok={p['ok']} skip={p['skip']} fail={p['fail']} ({time.time()-t0:.0f}s)", flush=True)

    # ── 4. Daily Basic ──
    update_daily_basic(pro)

    print(f"\n[main] All incremental updates complete!", flush=True)


if __name__ == "__main__":
    main()
