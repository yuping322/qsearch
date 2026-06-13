#!/usr/bin/env python3
"""重试下载失败的 OHLCV 股票（单线程，带重试逻辑）

使用 tushare 重新尝试下载失败的 340 只股票。
与 download_tushare_extended.py 同时运行（使用不同的 API endpoint）。

Usage:
    screen -dmS retry_ohlcv bash -c '
        .venv/bin/python3 -u scripts/retry_failed_ohlcv.py 2>&1 | tee /tmp/retry_ohlcv.log
    '

Monitor:
    tail -f /tmp/retry_ohlcv.log
"""

import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ─── Config ──────────────────────────────────────────────────────
START_DATE = "2000-01-01"
END_DATE = "2026-06-13"
RETRY_INTERVAL = 2.5       # seconds between retries (<= 24 req/min, safe)
MAX_RETRIES = 3
STOCKS_DIR = PROJECT_ROOT / "data" / "stocks"
STOCKS_DIR.mkdir(parents=True, exist_ok=True)


# ─── Helpers ─────────────────────────────────────────────────────

def bs_to_ts(bs_code: str) -> str:
    """sh.600000 → 600000.SH"""
    if "." not in bs_code:
        return bs_code
    prefix, num = bs_code.split(".")
    return f"{num}.SH" if prefix == "sh" else f"{num}.SZ"


def ts_to_bs(ts_code: str) -> str:
    """600000.SH → sh.600000"""
    num, suffix = ts_code.split(".")
    return f"sh.{num}" if suffix == "SH" else f"sz.{num}"


def safe_filename(code: str) -> str:
    """sh.600000 → sh_600000"""
    return code.replace(".", "_")


def get_failed_stocks() -> list[str]:
    """Return all stocks from universe that don't have a parquet file."""
    universe_dir = PROJECT_ROOT / "data" / "universe"
    all_path = universe_dir / "all_a_2026-06.txt"
    if not all_path.exists():
        print(f"ERROR: Universe file not found: {all_path}")
        return []

    codes = [c.strip() for c in all_path.read_text().strip().split("\n") if c.strip()]
    failed = []
    for c in codes:
        p = STOCKS_DIR / f"{safe_filename(c)}.parquet"
        if not p.exists():
            failed.append(c)

    return failed


def download_with_retry(bs_code: str, pro_api) -> bool:
    """Download a single stock with retries."""
    ts_code = bs_to_ts(bs_code)
    for attempt in range(MAX_RETRIES):
        try:
            df = pro_api.daily(
                ts_code=ts_code,
                start_date=START_DATE,
                end_date=END_DATE,
                fields="ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount",
            )
            if df is not None and not df.empty:
                return save_parquet(bs_code, df)
            # Empty result — stock might not exist in tushare
            return False
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait = (attempt + 1) * 5
                print(f"  Retry {attempt+1}/{MAX_RETRIES} for {bs_code}: {e} (wait {wait}s)")
                time.sleep(wait)
            else:
                print(f"  FAILED after {MAX_RETRIES} attempts: {bs_code}: {e}")
    return False


def save_parquet(bs_code: str, df: pd.DataFrame) -> bool:
    """Save DataFrame as parquet in the same format as the original download."""
    if df is None or df.empty:
        return False

    path = STOCKS_DIR / f"{safe_filename(bs_code)}.parquet"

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
            combined = pd.concat([existing, df], ignore_index=True)
            combined = combined.drop_duplicates("trade_date", keep="last").sort_values("trade_date").reset_index(drop=True)
            combined.to_parquet(path, index=False)
        else:
            df.to_parquet(path, index=False)
        return True
    except Exception as e:
        print(f"  SAVE ERROR for {bs_code}: {e}")
        return False


# ─── Main ────────────────────────────────────────────────────────

def main():
    t0 = time.time()

    # Load token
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
        print("ERROR: TUSHARE_TOKEN not found")
        sys.exit(1)

    os.environ["TUSHARE_TOKEN"] = token

    # Get failed stocks
    failed = get_failed_stocks()
    print(f"[retry] 需要重试: {len(failed)} 只股票")

    if not failed:
        print("[retry] 没有需要重试的股票")
        return

    # Initialize tushare
    import tushare as ts
    ts.set_token(token)
    pro = ts.pro_api(timeout=60)

    # Retry
    ok = 0
    fail = 0

    print(f"[retry] 开始重试 {len(failed)} 只股票 (间隔 {RETRY_INTERVAL}s)...")
    print(f"[retry] 时间窗口: {START_DATE} ~ {END_DATE}")

    for i, code in enumerate(failed):
        if download_with_retry(code, pro):
            ok += 1
        else:
            fail += 1

        if (i + 1) % 10 == 0 or i == len(failed) - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / (elapsed / 60)
            print(
                f"[retry] ({i+1}/{len(failed)}) "
                f"ok={ok} fail={fail} "
                f"({ok/max(1,i+1)*100:.0f}% success) "
                f"rate={rate:.0f}stk/min "
                f"elapsed={elapsed/60:.1f}m"
            )

        time.sleep(RETRY_INTERVAL)

    elapsed = time.time() - t0
    print(f"\n[retry] 完成!")
    print(f"  OK: {ok}/{len(failed)} ({ok/len(failed)*100:.1f}%)")
    print(f"  FAIL: {fail}/{len(failed)} ({fail/len(failed)*100:.1f}%)")
    print(f"  耗时: {elapsed/60:.1f} min")


if __name__ == "__main__":
    main()
