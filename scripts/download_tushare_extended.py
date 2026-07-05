#!/usr/bin/env python3
"""Tushare extended data download — runs 6 APIs concurrently.

Designed to run AFTER the OHLCV download completes.

Each API runs in its own thread with per-thread rate limiting (0.35s between
requests = ~171 req/min). Since tushare's 200 req/min limit is per-endpoint,
6 different APIs can safely run in parallel at full speed.
Total time: ~35 minutes (vs ~2.8 hours sequential).

Usage:
    screen -dmS tushare_ext bash -c '
        .venv/bin/python3 -u scripts/download_tushare_extended.py 2>&1 | tee /tmp/tushare_extended.log
    '

Monitor:
    tail -f /tmp/tushare_extended.log
    ls -la data/tushare/*/ *.parquet | wc -l
"""

import logging
import os
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import tushare as ts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from qsearch.core.logging import setup_logging
setup_logging()
logger = logging.getLogger("dl_ext")

START_DATE = "2000-01-01"
 END_DATE = "2026-06-23"

PER_THREAD_INTERVAL = 0.35  # seconds between requests per thread (~171 req/min)


_progress_lock = threading.Lock()

# ── Shared helpers ────────────────────────────────────────────────

def get_universe() -> list[str]:
    """Load all A-stock codes from universe file."""
    path = PROJECT_ROOT / "data" / "universe" / "all_a_2026-06.txt"
    if path.exists():
        codes = path.read_text().strip().split("\n")
        return [c.strip() for c in codes if c.strip()]
    return []


def log_progress(api_name: str, idx: int, total: int, success: int, fail: int):
    """Print progress once every 30 stocks."""
    if (idx + 1) % 30 == 0:
        pct = (idx + 1) / total * 100
        elapsed = time.time() - _t0
        rate = (idx + 1) / max(1, elapsed / 60)
        eta_m = (total - idx - 1) / max(1, rate)
        with _progress_lock:
            print(
                f"[{api_name:<14}] {idx+1}/{total} ({pct:.0f}%) "
                f"ok={success} fail={fail} "
                f"{rate:.0f}stk/min ETA={eta_m:.0f}m",
                flush=True,
            )


_t0 = time.time()


# ── API wrappers ─────────────────────────────────────────────────

# tushare import is module-level

def fetch_daily_basic(all_codes: list[str]):
    """pro.daily_basic — PE, PB, market cap, turnover rate."""
    ts.set_token(os.environ["TUSHARE_TOKEN"])
    pro = ts.pro_api(timeout=60)

    cache_dir = PROJECT_ROOT / "data" / "tushare" / "daily_basic"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = "ts_code,trade_date,close,pe,pe_ttm,pb,ps,ps_ttm,total_mv,circ_mv,turnover_rate_f,volume_ratio,dy_share,free_share,limit_status"
    ts_fields = fields.split(",")

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        parts = bs_code.split(".")
        ts_code = f"{parts[1]}.{'SH' if parts[0]=='sh' else 'SZ'}"

        safe = bs_code.replace(".", "_")
        cache_path = cache_dir / f"{safe}.parquet"

        # Check cache
        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                if "trade_date" in df.columns:
                    max_date = pd.to_datetime(df["trade_date"]).max()
                    if max_date >= pd.Timestamp(END_DATE) - pd.Timedelta(days=10):
                        success += 1
                        log_progress("daily_basic", idx, len(all_codes), success, fail)
                        continue
            except Exception:
                pass

        time.sleep(PER_THREAD_INTERVAL)
        try:
            df = pro.daily_basic(
                ts_code=ts_code,
                start_date=START_DATE.replace("-", ""),
                end_date=END_DATE.replace("-", ""),
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(
                    lambda tc: f"sh.{tc.split('.')[0]}" if tc.endswith("SH") else f"sz.{tc.split('.')[0]}"
                )
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
        log_progress("daily_basic", idx, len(all_codes), success, fail)

    print(f"[daily_basic] DONE: {success} ok, {fail} fail", flush=True)


# tushare import is module-level

def fetch_stk_limit(all_codes: list[str]):
    """pro.stk_limit — up_limit, down_limit, pre_close."""
    ts.set_token(os.environ["TUSHARE_TOKEN"])
    pro = ts.pro_api(timeout=60)

    cache_dir = PROJECT_ROOT / "data" / "tushare" / "stk_limit"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = "ts_code,trade_date,pre_close,up_limit,down_limit"
    ts_fields = fields.split(",")

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        parts = bs_code.split(".")
        ts_code = f"{parts[1]}.{'SH' if parts[0]=='sh' else 'SZ'}"

        safe = bs_code.replace(".", "_")
        cache_path = cache_dir / f"{safe}.parquet"

        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                if "trade_date" in df.columns:
                    max_date = pd.to_datetime(df["trade_date"]).max()
                    if max_date >= pd.Timestamp(END_DATE) - pd.Timedelta(days=10):
                        success += 1
                        log_progress("stk_limit", idx, len(all_codes), success, fail)
                        continue
            except Exception:
                pass

        time.sleep(PER_THREAD_INTERVAL)
        try:
            df = pro.stk_limit(
                ts_code=ts_code,
                start_date=START_DATE.replace("-", ""),
                end_date=END_DATE.replace("-", ""),
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(
                    lambda tc: f"sh.{tc.split('.')[0]}" if tc.endswith("SH") else f"sz.{tc.split('.')[0]}"
                )
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
        log_progress("stk_limit", idx, len(all_codes), success, fail)

    print(f"[stk_limit] DONE: {success} ok, {fail} fail", flush=True)


# tushare import is module-level

def fetch_moneyflow(all_codes: list[str]):
    """pro.moneyflow — institutional money flow."""
    ts.set_token(os.environ["TUSHARE_TOKEN"])
    pro = ts.pro_api(timeout=60)

    cache_dir = PROJECT_ROOT / "data" / "tushare" / "moneyflow"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = "ts_code,trade_date,buy_lg_vol,sell_lg_vol,buy_lg_amount,sell_lg_amount,buy_elg_vol,sell_elg_vol,net_mf_vol,net_mf_amount"
    ts_fields = fields.split(",")

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        parts = bs_code.split(".")
        ts_code = f"{parts[1]}.{'SH' if parts[0]=='sh' else 'SZ'}"

        safe = bs_code.replace(".", "_")
        cache_path = cache_dir / f"{safe}.parquet"

        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                if "trade_date" in df.columns:
                    max_date = pd.to_datetime(df["trade_date"]).max()
                    if max_date >= pd.Timestamp(END_DATE) - pd.Timedelta(days=10):
                        success += 1
                        log_progress("moneyflow", idx, len(all_codes), success, fail)
                        continue
            except Exception:
                pass

        time.sleep(PER_THREAD_INTERVAL)
        try:
            df = pro.moneyflow(
                ts_code=ts_code,
                start_date=START_DATE.replace("-", ""),
                end_date=END_DATE.replace("-", ""),
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(
                    lambda tc: f"sh.{tc.split('.')[0]}" if tc.endswith("SH") else f"sz.{tc.split('.')[0]}"
                )
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
        log_progress("moneyflow", idx, len(all_codes), success, fail)

    print(f"[moneyflow] DONE: {success} ok, {fail} fail", flush=True)


# tushare import is module-level

def fetch_fina_indicator(all_codes: list[str]):
    """pro.fina_indicator — quarterly financial indicators (fundamentals)."""
    ts.set_token(os.environ["TUSHARE_TOKEN"])
    pro = ts.pro_api(timeout=60)

    cache_dir = PROJECT_ROOT / "data" / "tushare" / "fina_indicator"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = "ts_code,ann_date,end_date,roe,roe_waa,netprofit_margin,grossprofit_margin,eps,basic_eps,dt_eps,netprofit_yoy,equity_yoy,assets_yoy,dt_netprofit_yoy,current_ratio,debt_to_assets,assets_to_eqt,assets_turn,inv_turn,roa,bps,ocf_to_profit,ocfps,revenue,net_profit,total_share,float_share"
    ts_fields = fields.split(",")

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        parts = bs_code.split(".")
        ts_code = f"{parts[1]}.{'SH' if parts[0]=='sh' else 'SZ'}"

        safe = bs_code.replace(".", "_")
        cache_path = cache_dir / f"{safe}.parquet"

        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                if "ann_date" in df.columns or "end_date" in df.columns:
                    # Check if latest data includes recent periods
                    end_dates = pd.to_datetime(df["end_date"]).max() if "end_date" in df.columns else None
                    if end_dates and end_dates >= pd.Timestamp(END_DATE) - pd.Timedelta(days=365):
                        success += 1
                        log_progress("fina_indicator", idx, len(all_codes), success, fail)
                        continue
            except Exception:
                pass

        time.sleep(PER_THREAD_INTERVAL)
        try:
            df = pro.fina_indicator(
                ts_code=ts_code,
                start_date=START_DATE.replace("-", ""),
                end_date=END_DATE.replace("-", ""),
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={
                    "ts_code": "stock_code",
                    "ann_date": "pub_date",
                    "end_date": "stat_date",
                })
                df["stock_code"] = df["stock_code"].apply(
                    lambda tc: f"sh.{tc.split('.')[0]}" if tc.endswith("SH") else f"sz.{tc.split('.')[0]}"
                )
                df["pub_date"] = pd.to_datetime(df["pub_date"])
                df["stat_date"] = pd.to_datetime(df["stat_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
        log_progress("fina_indicator", idx, len(all_codes), success, fail)

    print(f"[fina_indicator] DONE: {success} ok, {fail} fail", flush=True)


# tushare import is module-level

def fetch_dividend(all_codes: list[str]):
    """pro.dividend — dividend records (cash, stock dividend)."""
    ts.set_token(os.environ["TUSHARE_TOKEN"])
    pro = ts.pro_api(timeout=60)

    cache_dir = PROJECT_ROOT / "data" / "tushare" / "dividend"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = "ts_code,ex_date,cash_div,cash_div_tax,stk_div,stk_bo_rate,stk_co_rate"
    ts_fields = fields.split(",")

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        parts = bs_code.split(".")
        ts_code = f"{parts[1]}.{'SH' if parts[0]=='sh' else 'SZ'}"

        safe = bs_code.replace(".", "_")
        cache_path = cache_dir / f"{safe}.parquet"

        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                if df is not None and len(df) > 0:
                    success += 1
                    log_progress("dividend", idx, len(all_codes), success, fail)
                    continue
            except Exception:
                pass

        time.sleep(PER_THREAD_INTERVAL)
        try:
            df = pro.dividend(
                ts_code=ts_code,
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(
                    lambda tc: f"sh.{tc.split('.')[0]}" if tc.endswith("SH") else f"sz.{tc.split('.')[0]}"
                )
                df["ex_date"] = pd.to_datetime(df["ex_date"])
                # filter to date range
                df = df[(df["ex_date"] >= pd.Timestamp(START_DATE)) & (df["ex_date"] <= pd.Timestamp(END_DATE))]
                if len(df) > 0:
                    df.to_parquet(cache_path, index=False)
                    success += 1
                else:
                    fail += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
        log_progress("dividend", idx, len(all_codes), success, fail)

    print(f"[dividend] DONE: {success} ok, {fail} fail", flush=True)


# tushare import is module-level

def fetch_stk_factor_pro(all_codes: list[str]):
    """pro.stk_factor_pro — precomputed factor library."""
    ts.set_token(os.environ["TUSHARE_TOKEN"])
    pro = ts.pro_api(timeout=60)

    cache_dir = PROJECT_ROOT / "data" / "tushare" / "stk_factor_pro"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = "ts_code,trade_date,beta_daily,gross_margin_ttm,kama_10d,kama_20d,mom_1m,mom_3m,mom_6m,mom_12m,net_profit_ttm,oper_profit_ttm,pcf_ttm,qfa_roe,qfa_roe_yoy,qfa_net_profit_yoy,qfa_revenue_yoy,qfa_oper_profit_yoy,roa_ttm,rsi_14d,rsi_20d,sma_5d,sma_10d,sma_20d,std_adj_close_20d,std_adj_close_60d,turnover_20d,turnover_60d,vma_10d,vma_20d,ema_5d,ema_10d,ema_20d,ema_60d,ema_120d"
    ts_fields = fields.split(",")

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        parts = bs_code.split(".")
        ts_code = f"{parts[1]}.{'SH' if parts[0]=='sh' else 'SZ'}"

        safe = bs_code.replace(".", "_")
        cache_path = cache_dir / f"{safe}.parquet"

        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                if "trade_date" in df.columns:
                    max_date = pd.to_datetime(df["trade_date"]).max()
                    if max_date >= pd.Timestamp(END_DATE) - pd.Timedelta(days=10):
                        success += 1
                        log_progress("stk_factor_pro", idx, len(all_codes), success, fail)
                        continue
            except Exception:
                pass

        time.sleep(PER_THREAD_INTERVAL)
        try:
            df = pro.stk_factor_pro(
                ts_code=ts_code,
                start_date=START_DATE.replace("-", ""),
                end_date=END_DATE.replace("-", ""),
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(
                    lambda tc: f"sh.{tc.split('.')[0]}" if tc.endswith("SH") else f"sz.{tc.split('.')[0]}"
                )
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
        log_progress("stk_factor_pro", idx, len(all_codes), success, fail)

    print(f"[stk_factor_pro] DONE: {success} ok, {fail} fail", flush=True)


# tushare import is module-level

def fetch_benchmarks():
    """Download benchmark index daily data via tushare index_daily."""
    ts.set_token(os.environ["TUSHARE_TOKEN"])
    pro = ts.pro_api(timeout=60)

    cache_dir = PROJECT_ROOT / "data" / "benchmark"
    cache_dir.mkdir(parents=True, exist_ok=True)

    indexes = {
        "hs300": "000300.SH",
        "zz500": "000905.SH",
        "csi1000": "000852.SH",
        "sz50": "000016.SH",
    }

    for name, ts_code in indexes.items():
        cache_path = cache_dir / f"benchmark_{name}.parquet"

        # Check cache
        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                max_date = pd.to_datetime(df["trade_date"]).max() if "trade_date" in df.columns else None
                if max_date and max_date >= pd.Timestamp(END_DATE) - pd.Timedelta(days=5):
                    print(f"[benchmark] {name}: already cached up to {max_date.date()}", flush=True)
                    continue
            except Exception:
                pass

        time.sleep(PER_THREAD_INTERVAL)
        try:
            df = pro.index_daily(
                ts_code=ts_code,
                start_date=START_DATE.replace("-", ""),
                end_date=END_DATE.replace("-", ""),
            )
            if df is not None and not df.empty:
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                df["daily_return"] = df["pct_chg"] / 100.0
                df.to_parquet(cache_path, index=False)
                print(f"[benchmark] {name}: {len(df)} days saved", flush=True)
            else:
                print(f"[benchmark] {name}: no data", flush=True)
        except Exception as e:
            print(f"[benchmark] {name} error: {e}", flush=True)


# ── Main ──────────────────────────────────────────────────────────

def main():
    global _t0
    _t0 = time.time()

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

    all_codes = get_universe()
    total = len(all_codes)
    print(f"[main] 总股票数: {total}", flush=True)
    print(f"[main] 日期范围: {START_DATE} ~ {END_DATE}", flush=True)

    # Check if OHLCV download is still running (count stocks in data/stocks/)
    stocks_dir = PROJECT_ROOT / "data" / "stocks"
    n_stocks = len(list(stocks_dir.glob("*.parquet")))
    if n_stocks < total * 0.8:
        print(f"[main] ⚠️ OHLCV 数据还只下载了 {n_stocks}/{total}", flush=True)
        print(f"[main] 建议等待 OHLCV 下载完成后再运行本脚本", flush=True)

    # Run benchmarks first (single API calls, fast)
    print(f"\n[main] === 下载基准指数 ===", flush=True)
    fetch_benchmarks()

    # Run 6 APIs concurrently with shared rate limiter
    apis = [
        ("daily_basic", fetch_daily_basic),
        ("stk_limit", fetch_stk_limit),
        ("moneyflow", fetch_moneyflow),
        ("fina_indicator", fetch_fina_indicator),
        ("dividend", fetch_dividend),
        ("stk_factor_pro", fetch_stk_factor_pro),
    ]

    print(f"\n[main] === 并发下载 {len(apis)} 个 API (每个线程间隔 {PER_THREAD_INTERVAL}s) ===", flush=True)

    threads = []
    for api_name, func in apis:
        print(f"  → 启动 {api_name}...", flush=True)
        t = threading.Thread(target=func, args=(all_codes,), daemon=True)
        t.start()
        threads.append(t)
        time.sleep(0.2)  # stagger starts

    for i, t in enumerate(threads):
        t.join()
        print(f"[main] {apis[i][0]} 完成", flush=True)

    elapsed = time.time() - _t0
    print(f"\n{'='*60}", flush=True)
    print(f"[main] 全部扩展数据下载完成!", flush=True)
    print(f"[main] 用时: {elapsed/60:.1f} 分钟 ({elapsed:.0f} 秒)", flush=True)
    print(f"{'='*60}", flush=True)

    # Show cache sizes
    print(f"\n缓存统计:", flush=True)
    for dir_name in ["stocks", "tushare/daily_basic", "tushare/stk_limit",
                     "tushare/moneyflow", "tushare/fina_indicator",
                     "tushare/dividend", "tushare/stk_factor_pro",
                     "benchmark"]:
        d = PROJECT_ROOT / "data" / dir_name
        if d.exists():
            n = len(list(d.glob("*.parquet")))
            size = sum(f.stat().st_size for f in d.glob("*.parquet")) / (1024 * 1024)
            print(f"  {dir_name:<25} {n:>5} 个文件, {size:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
