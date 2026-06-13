#!/usr/bin/env python3
"""并发下载所有数据 — baostock OHLCV + tushare 扩展数据"""

import logging
import os
import subprocess
import sys
import time
from pathlib import Path

# Auto-load .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent
for env_path in [PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.local"]:
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip().strip('"\''))

sys.path.insert(0, str(PROJECT_ROOT))
from qsearch.core.logging import setup_logging

setup_logging()
logger = logging.getLogger("concurrent_dl")

TUSHARE_TOKEN = os.environ.get("TUSHARE_TOKEN", "")
START_DATE = "2000-01-01"
END_DATE = "2026-06-13"


def generate_universe_files():
    """使用 tushare stock_basic 生成全 A 股股票列表。"""
    logger.info("=== 生成股票列表 ===")
    import tushare as ts
    import pandas as pd

    ts.set_token(TUSHARE_TOKEN)
    pro = ts.pro_api(timeout=60)

    # 获取全部股票
    df = pro.stock_basic(exchange='', list_status='L',
                         fields='ts_code,symbol,name,area,industry,list_date')
    ts_codes = df['ts_code'].tolist()
    bs_codes = []
    for tc in ts_codes:
        parts = tc.split('.')
        prefix = 'sh' if parts[1] == 'SH' else 'sz'
        bs_codes.append(f'{prefix}.{parts[0]}')
    logger.info(f"  Tushare 返回 {len(bs_codes)} 只股票")

    # 保存 all_a
    universe_dir = PROJECT_ROOT / "data" / "universe"
    universe_dir.mkdir(parents=True, exist_ok=True)
    all_path = universe_dir / "all_a_2026-06.txt"
    all_path.write_text("\n".join(bs_codes))
    logger.info(f"  已保存 {all_path} ({len(bs_codes)} 只)")

    # 从已有文件加载 hs300/csi500
    hs300 = []
    hs_path = universe_dir / "hs300_2026-06.txt"
    if hs_path.exists():
        hs300 = hs_path.read_text().strip().split("\n")

    csi500 = []
    csi_path = universe_dir / "csi500_2026-06.txt"
    if csi_path.exists():
        csi500 = csi_path.read_text().strip().split("\n")

    hs_set = set(hs300)
    csi_set = set(csi500)

    # 推导 csi1000
    exclude = hs_set | csi_set
    csi1000 = [c for c in bs_codes if c not in exclude][:1000]
    csi1000_path = universe_dir / "csi1000_2026-06.txt"
    csi1000_path.write_text("\n".join(csi1000))
    logger.info(f"  推导 CSI1000: {len(csi1000)} 只")

    # 推导 csi2000
    exclude_all = hs_set | csi_set | set(csi1000)
    csi2000 = [c for c in bs_codes if c not in exclude_all][:2000]
    csi2000_path = universe_dir / "csi2000_2026-06.txt"
    csi2000_path.write_text("\n".join(csi2000))
    logger.info(f"  推导 CSI2000: {len(csi2000)} 只")

    return bs_codes


def test_baostock_kline(stock_code, start, end):
    """测试单只股票是否是正常可下载的。"""
    import baostock as bs
    rs = bs.query_history_k_data_plus(
        stock_code,
        'date,code,open,high,low,close,volume,amount,pctChg',
        start_date=start,
        end_date=end,
        frequency='d',
        adjustflag='2',
    )
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    return len(rows)


def run_baostock_download(all_codes, start, end):
    """在子进程中运行 baostock OHLCV + 基本面 + 分红下载。"""
    import baostock as bs
    import pandas as pd
    from qsearch.data.market import MarketDataFetcher, _baostock_login, _baostock_logout

    fetcher = MarketDataFetcher()
    total = len(all_codes)
    logger.info(f"[baostock] 开始下载 {total} 只股票 OHLCV 数据")

    # Step 1: 检查缓存状态
    completed = 0
    for code in all_codes:
        cached = fetcher._load_cache(code)
        if cached is not None and len(cached) > 0:
            cache_min = cached["trade_date"].min()
            cache_max = cached["trade_date"].max()
            req_start = pd.Timestamp(start)
            req_end = pd.Timestamp(end)
            if cache_min <= req_start + pd.Timedelta(days=5) and cache_max >= req_end - pd.Timedelta(days=5):
                completed += 1
    logger.info(f"[baostock] 缓存状态: {completed}/{total} 已完成, {total - completed} 个需要下载")

    # Step 2: 批量下载 OHLCV
    BATCH_SIZE = 500
    for i in range(0, total, BATCH_SIZE):
        batch = all_codes[i:i + BATCH_SIZE]
        try:
            df = fetcher.fetch_stocks(batch, start, end)
            n = df["stock_code"].nunique() if df is not None and len(df) > 0 else 0
            logger.info(f"[baostock] OHLCV 批次 {i//BATCH_SIZE + 1}/{total//BATCH_SIZE + 1}: {n}/{len(batch)} 只完成 ({min(i + BATCH_SIZE, total)}/{total})")
        except Exception as e:
            logger.error(f"[baostock] OHLCV 批次 {i//BATCH_SIZE + 1} 失败: {e}")

    # Step 3: 下载基准指数
    BENCHMARKS = ["hs300", "zz500", "csi1000"]
    for bm in BENCHMARKS:
        try:
            from qsearch.data.market import fetch_benchmark_returns
            ret = fetch_benchmark_returns(bm, start, end)
            if ret is not None:
                logger.info(f"[baostock] 基准 {bm}: {len(ret)} 天")
        except Exception as e:
            logger.error(f"[baostock] 基准 {bm} 失败: {e}")

    # Step 4: 基本面数据
    BATCH_FUND = 200
    from qsearch.data.fundamentals import FundamentalDataFetcher, ALL_FUNDAMENTAL_NAMES
    fund_fetcher = FundamentalDataFetcher()
    needed_vars = set(ALL_FUNDAMENTAL_NAMES) - {"dividend_yield"}

    for i in range(0, total, BATCH_FUND):
        batch = all_codes[i:i + BATCH_FUND]
        try:
            for code in batch:
                df = fund_fetcher._fetch_remote_bs(code, needed_vars)
                if df is not None and not df.empty:
                    fund_fetcher._save_cache(code, df)
                time.sleep(0.02)  # 限速
        except Exception as e:
            logger.error(f"[baostock] 基本面批次 {i//BATCH_FUND + 1} 失败: {e}")
        if (i + BATCH_FUND) % 1000 == 0:
            logger.info(f"[baostock] 基本面进度: {min(i + BATCH_FUND, total)}/{total}")

    # Step 5: 分红数据
    dividend_dir = PROJECT_ROOT / "data" / "dividends"
    dividend_dir.mkdir(parents=True, exist_ok=True)
    for code in all_codes:
        safe = code.replace(".", "_")
        path = dividend_dir / f"{safe}.parquet"
        if path.exists():
            continue
        try:
            rs = bs.query_dividend_data(
                code,
                year=int(start[:4]),
                yearType="report",
            )
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if rows:
                df = pd.DataFrame(rows[1:], columns=rows[0])
                df.to_parquet(path, index=False)
        except Exception:
            pass
        time.sleep(0.02)

    # Step 6: 重新统计缓存状态
    completed_final = 0
    for code in all_codes:
        cached = fetcher._load_cache(code)
        if cached is not None and len(cached) > 0:
            cache_min = cached["trade_date"].min()
            cache_max = cached["trade_date"].max()
            if cache_min <= pd.Timestamp(start) + pd.Timedelta(days=5) and cache_max >= pd.Timestamp(end) - pd.Timedelta(days=5):
                completed_final += 1
    logger.info(f"[baostock] === 完成! OHLCV: {completed_final}/{total} 只股票覆盖完整 ===")


def run_tushare_downloads(all_codes, start, end):
    """串行运行所有 tushare API 下载（每个 API 内部做并发）。"""
    from qsearch.data.tushare_fetcher import get_fetcher, list_available_apis

    apis = [
        "daily_basic",
        "stk_limit",
        "moneyflow",
        "fina_indicator",
        "dividend",
    ]

    logger.info(f"[tushare] 准备下载 {len(apis)} 个 API 数据")

    for api_name in apis:
        try:
            fetcher = get_fetcher(api_name)
            logger.info(f"[tushare] 开始下载 {api_name}...")
            df = fetcher.fetch(
                stock_codes=all_codes,
                start_date=start,
                end_date=end,
                batch_size=100,
            )
            if df is not None and len(df) > 0:
                n_stocks = df["stock_code"].nunique() if "stock_code" in df.columns else "?"
                logger.info(f"[tushare] {api_name}: {len(df)} 行, {n_stocks} 只股票")
            else:
                logger.warning(f"[tushare] {api_name}: 无数据")
        except Exception as e:
            logger.error(f"[tushare] {api_name} 失败: {e}")

    logger.info("[tushare] === 所有 API 下载完成 ===")


def main():
    logger.info("=== 并发数据下载器启动 ===")
    logger.info(f"日期范围: {START_DATE} ~ {END_DATE}")
    logger.info(f"TUSHARE_TOKEN: {'已设置' if TUSHARE_TOKEN else '未设置'}")

    # Step 1: 生成股票列表
    all_codes = generate_universe_files()
    logger.info(f"总股票数: {len(all_codes)}")

    # Step 2: 并发启动 baostock 和 tushare 下载
    logger.info("--- 启动并发下载: baostock OHLCV || tushare 扩展数据 ---")

    # 启动 baostock 子进程
    bs_env = os.environ.copy()
    bs_env["PYTHONPATH"] = str(PROJECT_ROOT)
    bs_script = f"""
import sys, os
sys.path.insert(0, {repr(str(PROJECT_ROOT))})
os.environ['TUSHARE_TOKEN'] = {repr(TUSHARE_TOKEN)}

from scripts.concurrent_download import run_baostock_download

codes = {repr(all_codes)}
run_baostock_download(codes, {repr(START_DATE)}, {repr(END_DATE)})
"""
    bs_proc = subprocess.Popen(
        [sys.executable, "-c", bs_script],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=bs_env, text=True,
    )

    # 同时启动 tushare 下载
    ts_env = os.environ.copy()
    ts_env["PYTHONPATH"] = str(PROJECT_ROOT)
    ts_script = f"""
import sys, os
sys.path.insert(0, {repr(str(PROJECT_ROOT))})
os.environ['TUSHARE_TOKEN'] = {repr(TUSHARE_TOKEN)}

from scripts.concurrent_download import run_tushare_downloads

codes = {repr(all_codes)}
run_tushare_downloads(codes, {repr(START_DATE)}, {repr(END_DATE)})
"""
    ts_proc = subprocess.Popen(
        [sys.executable, "-c", ts_script],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=ts_env, text=True,
    )

    # 监控输出（非阻塞，会实时读取并打印）
    import selectors

    sel = selectors.DefaultSelector()
    sel.register(bs_proc.stdout, selectors.EVENT_READ)
    sel.register(ts_proc.stdout, selectors.EVENT_READ)

    bs_done = ts_done = False
    while not (bs_done and ts_done):
        for key, _ in sel.select(timeout=1):
            line = key.fileobj.readline()
            if line:
                print(f"[{'BS' if key.fileobj is bs_proc.stdout else 'TS'}] {line}", end="")
            else:
                sel.unregister(key.fileobj)
                if key.fileobj is bs_proc.stdout:
                    bs_done = True
                else:
                    ts_done = True
                break
        if not (bs_done or ts_done):
            if bs_proc.poll() is not None and not bs_done:
                for line in bs_proc.stdout:
                    print(f"[BS] {line}", end="")
                bs_done = True
            if ts_proc.poll() is not None and not ts_done:
                for line in ts_proc.stdout:
                    print(f"[TS] {line}", end="")
                ts_done = True

    bs_proc.wait()
    ts_proc.wait()

    logger.info("=== 并发下载全部完成 ===")


if __name__ == "__main__":
    main()
