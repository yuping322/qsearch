#!/usr/bin/env python3
"""使用 Baostock 重试下载失败的 OHLCV 股票

Baostock 对退市/历史股票覆盖比 tushare 更好。
独立于 tushare 扩展下载，不会冲突。

Usage:
    screen -dmS retry_bs bash -c '
        .venv/bin/python3 -u scripts/retry_baostock_ohlcv.py 2>&1 | tee /tmp/retry_baostock.log
    '

Monitor:
    tail -f /tmp/retry_baostock.log
"""

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

START_DATE = "2000-01-01"
END_DATE = (datetime.now() + timedelta(days=2)).strftime("%Y-%m-%d")
BAOSTOCK_INTERVAL = 1.0   # seconds between baostock queries (baostock supports faster rate)
STOCKS_DIR = PROJECT_ROOT / "data" / "stocks"


def safe_filename(code: str) -> str:
    return code.replace(".", "_")


def get_failed_stocks() -> list[str]:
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


def save_parquet(bs_code: str, df: pd.DataFrame) -> bool:
    """Save OHLCV data from baostock as parquet. Same format as tushare version."""
    if df is None or df.empty:
        return False

    path = STOCKS_DIR / f"{safe_filename(bs_code)}.parquet"

    # Baostock columns: date,open,high,low,close,volume,amount
    df = df.rename(columns={"date": "trade_date", "volume": "vol"})
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["stock_code"] = bs_code
    df = df.sort_values("trade_date").reset_index(drop=True)

    # Compute VWAP
    raw_vol = df["vol"].replace(0, np.nan)
    df["vwap"] = df["amount"] / raw_vol

    # Compute pct_change if close and pre_close available
    df["pct_change"] = df["close"].pct_change() * 100

    # Standardize columns to match tushare format
    std_cols = ["trade_date", "stock_code", "open", "high", "low", "close",
                "vol", "amount", "pct_change", "vwap"]
    available = [c for c in std_cols if c in df.columns]
    df = df[available]

    # Rename vol -> volume for consistency with tushare data
    df = df.rename(columns={"vol": "volume"})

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


def main():
    t0 = time.time()

    import baostock as bs

    failed = get_failed_stocks()
    print(f"[retry_bs] 需要重试: {len(failed)} 只股票 (使用 Baostock)")

    if not failed:
        print("[retry_bs] 没有需要重试的股票")
        return

    # Login to baostock
    lg = bs.login()
    if lg.error_code != "0":
        print(f"[retry_bs] Baostock login failed: {lg.error_msg}")
        sys.exit(1)
    print(f"[retry_bs] Baostock 登录成功")

    ok = 0
    fail = 0

    print(f"[retry_bs] 开始下载 {len(failed)} 只股票 (间隔 {BAOSTOCK_INTERVAL}s)...")

    for i, bs_code in enumerate(failed):
        try:
            rs = bs.query_history_k_data_plus(
                bs_code,
                "date,open,high,low,close,volume,amount",
                 start_date=START_DATE,
                 end_date=END_DATE,
                frequency="d",
                adjustflag="2",
            )
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())

            if rows:
                df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "amount"])
                for col in ["open", "high", "low", "close", "volume", "amount"]:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df.dropna(subset=["close"])

                if save_parquet(bs_code, df):
                    ok += 1
                else:
                    fail += 1
            else:
                fail += 1

        except Exception as e:
            fail += 1
            if fail <= 5:
                print(f"  ERROR {bs_code}: {e}")

        if (i + 1) % 20 == 0 or i == len(failed) - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / (elapsed / 60)
            print(
                f"[retry_bs] ({i+1}/{len(failed)}) "
                f"ok={ok} fail={fail} ({ok/max(1,i+1)*100:.0f}%) "
                f"rate={rate:.0f}stk/min elapsed={elapsed/60:.1f}m"
            )

        time.sleep(BAOSTOCK_INTERVAL)

    bs.logout()

    elapsed = time.time() - t0
    print(f"\n[retry_bs] 完成!")
    print(f"  OK: {ok}/{len(failed)} ({ok/len(failed)*100:.1f}%)")
    print(f"  FAIL: {fail}/{len(failed)} ({fail/len(failed)*100:.1f}%)")
    print(f"  耗时: {elapsed/60:.1f} min")

    # Summary
    total_ok = len(list(STOCKS_DIR.glob("*.parquet")))
    print(f"\n  总 OHLCV 覆盖: {total_ok} 只股票 ({total_ok/(len(failed)+total_ok-ok)*100:.1f}%)")


if __name__ == "__main__":
    main()
