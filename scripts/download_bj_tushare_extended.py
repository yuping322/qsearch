#!/usr/bin/env python3
"""Download Tushare extended data for BJ (北京证券交易所) stocks with correct code mapping.

The main tushare_ext download uses sz.92xxxx → 920000.SZ which is wrong.
This script handles BJ stocks properly with 920000.BJ format.

Usage (run AFTER tushare_ext finishes):
    screen -dmS bj_ext bash -c '
        .venv/bin/python3 -u scripts/download_bj_tushare_extended.py 2>&1 | tee /tmp/bj_ext.log
    '

Monitor:
    tail -f /tmp/bj_ext.log
"""

import logging
import os
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

START_DATE = "20000101"
END_DATE = "20260613"
PER_THREAD_INTERVAL = 0.35

_progress_lock = threading.Lock()
_T0 = time.time()


def get_bj_stock_codes() -> list[str]:
    """Get all BJ stocks (sz.92xxxx) from universe file."""
    path = PROJECT_ROOT / "data" / "universe" / "all_a_2026-06.txt"
    codes = [c.strip() for c in path.read_text().strip().split("\n") if c.strip()]
    return [c for c in codes if c.split(".")[1].startswith("92")]


def bs_to_ts(bs_code: str) -> str:
    """Convert QGPT code to Tushare code with BJ support."""
    prefix, num = bs_code.split(".")
    if num.startswith("92"):
        return f"{num}.BJ"
    return f"{num}.SH" if prefix == "sh" else f"{num}.SZ"


def log_progress(api_name: str, idx: int, total: int, success: int, fail: int):
    if (idx + 1) % 10 == 0 or idx == total - 1:
        pct = (idx + 1) / total * 100
        elapsed = time.time() - _T0
        rate = (idx + 1) / max(1, elapsed / 60)
        with _progress_lock:
            print(
                f"[{api_name:<14}] {idx+1}/{total} ({pct:.0f}%) "
                f"ok={success} fail={fail} "
                f"{rate:.0f}stk/min",
                flush=True,
            )


# ── API wrappers ─────────────────────────────────────────────────

def fetch_daily_basic_bj(all_codes: list[str], pro):
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "daily_basic"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = "ts_code,trade_date,close,pe,pe_ttm,pb,ps,ps_ttm,total_mv,circ_mv,turnover_rate_f,volume_ratio,dy_share,free_share,limit_status"
    ts_fields = fields.split(",")

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        safe = bs_code.replace(".", "_")
        cache_path = cache_dir / f"{safe}.parquet"
        if cache_path.exists() and cache_path.stat().st_size > 100:
            success += 1
            log_progress("daily_basic", idx, len(all_codes), success, fail)
            continue
        time.sleep(PER_THREAD_INTERVAL)
        try:
            ts_code = bs_to_ts(bs_code)
            df = pro.daily_basic(
                ts_code=ts_code,
                start_date=START_DATE,
                end_date=END_DATE,
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(lambda tc: bs_code)
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
        log_progress("daily_basic", idx, len(all_codes), success, fail)
    print(f"[daily_basic] BJ DONE: {success} ok, {fail} fail", flush=True)


def fetch_stk_limit_bj(all_codes: list[str], pro):
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "stk_limit"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = "ts_code,trade_date,pre_close,up_limit,down_limit"
    ts_fields = fields.split(",")

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        safe = bs_code.replace(".", "_")
        cache_path = cache_dir / f"{safe}.parquet"
        if cache_path.exists() and cache_path.stat().st_size > 100:
            success += 1
            log_progress("stk_limit", idx, len(all_codes), success, fail)
            continue
        time.sleep(PER_THREAD_INTERVAL)
        try:
            ts_code = bs_to_ts(bs_code)
            df = pro.stk_limit(
                ts_code=ts_code,
                start_date=START_DATE,
                end_date=END_DATE,
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(lambda tc: bs_code)
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
        log_progress("stk_limit", idx, len(all_codes), success, fail)
    print(f"[stk_limit] BJ DONE: {success} ok, {fail} fail", flush=True)


def fetch_moneyflow_bj(all_codes: list[str], pro):
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "moneyflow"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = "ts_code,trade_date,buy_lg_vol,sell_lg_vol,buy_lg_amount,sell_lg_amount,buy_elg_vol,sell_elg_vol,net_mf_vol,net_mf_amount"
    ts_fields = fields.split(",")

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        safe = bs_code.replace(".", "_")
        cache_path = cache_dir / f"{safe}.parquet"
        if cache_path.exists() and cache_path.stat().st_size > 100:
            success += 1
            log_progress("moneyflow", idx, len(all_codes), success, fail)
            continue
        time.sleep(PER_THREAD_INTERVAL)
        try:
            ts_code = bs_to_ts(bs_code)
            df = pro.moneyflow(
                ts_code=ts_code,
                start_date=START_DATE,
                end_date=END_DATE,
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(lambda tc: bs_code)
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
        log_progress("moneyflow", idx, len(all_codes), success, fail)
    print(f"[moneyflow] BJ DONE: {success} ok, {fail} fail", flush=True)


def fetch_fina_indicator_bj(all_codes: list[str], pro):
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "fina_indicator"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = "ts_code,ann_date,end_date,roe,roe_waa,netprofit_margin,grossprofit_margin,eps,basic_eps,dt_eps,netprofit_yoy,equity_yoy,assets_yoy,dt_netprofit_yoy,current_ratio,debt_to_assets,assets_to_eqt,assets_turn,inv_turn,roa,bps,ocf_to_profit,ocfps,revenue,net_profit,total_share,float_share"
    ts_fields = fields.split(",")

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        safe = bs_code.replace(".", "_")
        cache_path = cache_dir / f"{safe}.parquet"
        if cache_path.exists() and cache_path.stat().st_size > 100:
            success += 1
            log_progress("fina_indicator", idx, len(all_codes), success, fail)
            continue
        time.sleep(PER_THREAD_INTERVAL)
        try:
            ts_code = bs_to_ts(bs_code)
            df = pro.fina_indicator(
                ts_code=ts_code,
                start_date=START_DATE,
                end_date=END_DATE,
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={
                    "ts_code": "stock_code",
                    "ann_date": "pub_date",
                    "end_date": "stat_date",
                })
                df["stock_code"] = df["stock_code"].apply(lambda tc: bs_code)
                df["pub_date"] = pd.to_datetime(df["pub_date"])
                df["stat_date"] = pd.to_datetime(df["stat_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
        log_progress("fina_indicator", idx, len(all_codes), success, fail)
    print(f"[fina_indicator] BJ DONE: {success} ok, {fail} fail", flush=True)


def fetch_dividend_bj(all_codes: list[str], pro):
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "dividend"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = "ts_code,ex_date,cash_div,cash_div_tax,stk_div,stk_bo_rate,stk_co_rate"
    ts_fields = fields.split(",")

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        safe = bs_code.replace(".", "_")
        cache_path = cache_dir / f"{safe}.parquet"
        if cache_path.exists() and cache_path.stat().st_size > 100:
            success += 1
            log_progress("dividend", idx, len(all_codes), success, fail)
            continue
        time.sleep(PER_THREAD_INTERVAL)
        try:
            ts_code = bs_to_ts(bs_code)
            df = pro.dividend(
                ts_code=ts_code,
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(lambda tc: bs_code)
                df["ex_date"] = pd.to_datetime(df["ex_date"])
                df = df[(df["ex_date"] >= pd.Timestamp("2000-01-01")) & (df["ex_date"] <= pd.Timestamp(END_DATE))]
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
    print(f"[dividend] BJ DONE: {success} ok, {fail} fail", flush=True)


def fetch_stk_factor_pro_bj(all_codes: list[str], pro):
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "stk_factor_pro"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = "ts_code,trade_date,beta_daily,gross_margin_ttm,kama_10d,kama_20d,mom_1m,mom_3m,mom_6m,mom_12m,net_profit_ttm,oper_profit_ttm,pcf_ttm,qfa_roe,qfa_roe_yoy,qfa_net_profit_yoy,qfa_revenue_yoy,qfa_oper_profit_yoy,roa_ttm,rsi_14d,rsi_20d,sma_5d,sma_10d,sma_20d,std_adj_close_20d,std_adj_close_60d,turnover_20d,turnover_60d,vma_10d,vma_20d,ema_5d,ema_10d,ema_20d,ema_60d,ema_120d"
    ts_fields = fields.split(",")

    success = fail = 0
    for idx, bs_code in enumerate(all_codes):
        safe = bs_code.replace(".", "_")
        cache_path = cache_dir / f"{safe}.parquet"
        if cache_path.exists() and cache_path.stat().st_size > 100:
            success += 1
            log_progress("stk_factor_pro", idx, len(all_codes), success, fail)
            continue
        time.sleep(PER_THREAD_INTERVAL)
        try:
            ts_code = bs_to_ts(bs_code)
            df = pro.stk_factor_pro(
                ts_code=ts_code,
                start_date=START_DATE,
                end_date=END_DATE,
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df = df.rename(columns={"ts_code": "stock_code"})
                df["stock_code"] = df["stock_code"].apply(lambda tc: bs_code)
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                df.to_parquet(cache_path, index=False)
                success += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
        log_progress("stk_factor_pro", idx, len(all_codes), success, fail)
    print(f"[stk_factor_pro] BJ DONE: {success} ok, {fail} fail", flush=True)


# ── Main ──────────────────────────────────────────────────────────

def main():
    global _T0
    _T0 = time.time()

    # Get token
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

    bj_codes = get_bj_stock_codes()
    total = len(bj_codes)
    print(f"[main] BJ 股票数: {total}", flush=True)

    if total == 0:
        print("[main] 没有 BJ 股票需要处理", flush=True)
        return

    import tushare as ts
    ts.set_token(token)
    pro = ts.pro_api(timeout=60)

    # Run 6 APIs sequentially (BJ stocks are only 320)
    apis = [
        ("daily_basic", fetch_daily_basic_bj),
        ("stk_limit", fetch_stk_limit_bj),
        ("moneyflow", fetch_moneyflow_bj),
        ("fina_indicator", fetch_fina_indicator_bj),
        ("dividend", fetch_dividend_bj),
        ("stk_factor_pro", fetch_stk_factor_pro_bj),
    ]

    for api_name, func in apis:
        print(f"\n[main] === {api_name} (BJ) ===", flush=True)
        func(bj_codes, pro)

    elapsed = time.time() - _T0
    print(f"\n{'='*60}", flush=True)
    print(f"[main] BJ 扩展数据下载完成! 用时: {elapsed/60:.1f} 分钟", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
