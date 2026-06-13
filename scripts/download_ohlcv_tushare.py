#!/usr/bin/env python3
"""使用 tushare daily API 快速下载全部 OHLCV 数据，保存为 data/stocks/*.parquet"""

import logging
import os
import sys
import time as time_module
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TUSHARE_TOKEN", "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537")
sys.path.insert(0, str(PROJECT_ROOT))
from qsearch.core.logging import setup_logging
setup_logging()
logger = logging.getLogger("dl_ohlcv")

STOCK_CACHE_DIR = PROJECT_ROOT / "data" / "stocks"
STOCK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
START_DATE = "2000-01-01"
END_DATE = "2026-06-13"
RATE_LIMIT_SLEEP = 0.35  # ~180 req/min (tushare free tier limit)

_T0 = time_module.time()  # start time


import pandas as pd


def get_all_stock_codes():
    universe_dir = PROJECT_ROOT / "data" / "universe"
    codes = set()
    for f in sorted(universe_dir.glob("*.txt")):
        raw = f.read_text().strip().split("\n")
        for c in raw:
            c = c.strip()
            if c:
                codes.add(c)
    return sorted(codes)


def bs_to_ts(bs_code):
    if "." not in bs_code:
        return bs_code
    prefix, num = bs_code.split(".")
    return f"{num}.SH" if prefix == "sh" else f"{num}.SZ"


def ts_to_bs(ts_code):
    num, suffix = ts_code.split(".")
    return f"sh.{num}" if suffix == "SH" else f"sz.{num}"


def save_parquet(bs_code, df):
    if df is None or df.empty:
        return False
    safe = bs_code.replace(".", "_")
    path = STOCK_CACHE_DIR / f"{safe}.parquet"

    df = df.rename(columns={"ts_code": "stock_code", "vol": "volume"})
    df["stock_code"] = df["stock_code"].apply(ts_to_bs)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date").reset_index(drop=True)

    # vwap
    raw_vol = df["volume"].replace(0, float("nan"))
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
        logger.warning("保存 %s 失败: %s", safe, e)
        return False


def has_full_coverage(bs_code, start, end):
    safe = bs_code.replace(".", "_")
    path = STOCK_CACHE_DIR / f"{safe}.parquet"
    if not path.exists():
        return False
    try:
        df = pd.read_parquet(path)
        if df.empty:
            return False
        dates = pd.to_datetime(df["trade_date"])
        return dates.min() <= pd.Timestamp(start) and dates.max() >= pd.Timestamp(end)
    except Exception:
        return False


def main():
    global _T0
    import tushare as ts

    ts.set_token(os.environ["TUSHARE_TOKEN"])
    pro = ts.pro_api(timeout=60)

    all_codes = get_all_stock_codes()
    ts_codes = [bs_to_ts(c) for c in all_codes]
    total = len(all_codes)
    logger.info("开始下载 %d 只股票 OHLCV 数据", total)

    cached = sum(1 for c in all_codes if has_full_coverage(c, START_DATE, END_DATE))
    logger.info("缓存状态: %d/%d 已完成", cached, total)

    success = 0
    failed = 0
    skipped = 0

    BATCH_SIZE = 50
    for i in range(0, total, BATCH_SIZE):
        batch_ts = ts_codes[i:i+BATCH_SIZE]
        batch_bs = all_codes[i:i+BATCH_SIZE]

        for j, (tc, bc) in enumerate(zip(batch_ts, batch_bs)):
            if has_full_coverage(bc, START_DATE, END_DATE):
                skipped += 1
                continue

            try:
                df = pro.daily(
                    ts_code=tc,
                    start_date=START_DATE.replace("-", ""),
                    end_date=END_DATE.replace("-", ""),
                    fields="ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount",
                )
                if df is not None and not df.empty:
                    save_parquet(bc, df)
                    success += 1
                else:
                    failed += 1
            except Exception as e:
                logger.warning("失败 %s: %s", bc, e)
                failed += 1

            time_module.sleep(RATE_LIMIT_SLEEP)

        done = i + len(batch_ts)
        pct = done / total * 100
        elapsed_m = (time_module.time() - _T0) / 60
        rate = success / max(1, elapsed_m) if elapsed_m > 0 else 0
        logger.info("进度: %d/%d (%.1f%%) | 成功 %d 失败 %d 跳过 %d | %.0f 只/分 | 用时 %.0f 分",
                    done, total, pct, success, failed, skipped, rate, elapsed_m)

    elapsed_total = (time_module.time() - _T0) / 60
    final_cached = sum(1 for c in all_codes if has_full_coverage(c, START_DATE, END_DATE))
    logger.info("=== 完成! 成功 %d, 失败 %d, 跳过 %d, 用时 %.0f 分钟 ===",
                success, failed, skipped, elapsed_total)
    logger.info("完整覆盖: %d/%d", final_cached, total)


if __name__ == "__main__":
    main()
