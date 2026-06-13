#!/usr/bin/env python3
"""Verify downloaded data completeness and test data loading paths.

Usage:
    .venv/bin/python3 scripts/verify_data.py

Checks:
    1. OHLCV stock coverage — how many stocks, date ranges, completeness
    2. Benchmark data
    3. Tushare extended data (if downloaded)
    4. DataProvider loading
    5. Evaluator loading test
"""

import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.WARNING, format="%(message)s")
logger = logging.getLogger("verify")
logger.setLevel(logging.INFO)

TODAY = datetime.now()
CHECK_DATE = TODAY - timedelta(days=30)  # should have data within last 30 days


def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def subsection(title: str):
    print(f"\n  ── {title} ──")


# ── Helpers ──────────────────────────────────────────────────────

def load_parquet_dir(directory: Path, glob_pattern: str = "*.parquet") -> list[Path]:
    if not directory.exists():
        return []
    return sorted(directory.glob(glob_pattern))


def get_universe_codes() -> dict[str, list[str]]:
    """Load universe files from data/universe/."""
    universe = {}
    universe_dir = PROJECT_ROOT / "data" / "universe"
    for fpath in sorted(universe_dir.glob("*.txt")):
        name = fpath.stem  # e.g., "all_a_2026-06" or "hs300_2026-06"
        codes = [c.strip() for c in fpath.read_text().strip().split("\n") if c.strip()]
        universe[name] = codes
    return universe


# ── Checks ──────────────────────────────────────────────────────

def check_universe():
    section("1. Stock Universe")
    universes = get_universe_codes()
    all_a = universes.get("all_a_2026-06", [])
    print(f"  全A股: {len(all_a):>5} 只股票")
    for name, codes in universes.items():
        if name == "all_a_2026-06":
            continue
        print(f"  {name:<20} {len(codes):>5} 只成分股")
    return all_a


def check_ohlcv(all_codes: list[str]):
    section("2. OHLCV 行情数据")

    stocks_dir = PROJECT_ROOT / "data" / "stocks"
    files = load_parquet_dir(stocks_dir)
    n_files = len(files)

    if n_files == 0:
        print("  ❌ 没有找到 OHLCV 数据文件!")
        return

    print(f"  文件数量: {n_files}")

    # Quick scan: sample some files for date ranges
    sampled = files[:min(100, len(files))]
    sample_dates = []
    rows_total = 0
    has_recent = 0
    has_full = 0  # from 2005+

    for fpath in sampled:
        try:
            df = pd.read_parquet(fpath)
            if df.empty:
                continue
            rows_total += len(df)
            dates = pd.to_datetime(df["trade_date"])
            min_d = dates.min()
            max_d = dates.max()
            sample_dates.append((fpath.stem, min_d, max_d))

            if max_d >= pd.Timestamp(CHECK_DATE):
                has_recent += 1
            if min_d <= pd.Timestamp("2005-01-01"):
                has_full += 1
        except Exception as e:
            print(f"  ⚠️ 无法读取 {fpath.name}: {e}")

    if sample_dates:
        all_min = min(d[1] for d in sample_dates)
        all_max = max(d[2] for d in sample_dates)
        avg_rows = rows_total / len(sample_dates)
        print(f"  抽样 {len(sample_dates)} 个文件:")
        print(f"    最早日期: {all_min.date()}")
        print(f"    最近日期: {all_max.date()}")
        print(f"    平均行数: {avg_rows:.0f}")
        print(f"    有近30天数据: {has_recent}/{len(sample_dates)}")
        print(f"    覆盖2005年前: {has_full}/{len(sample_dates)}")

    # Full check: how many unique stocks from universe have data?
    existing_codes = set()
    for fpath in files:
        code = fpath.stem.replace("_", ".", 1) if "_" in fpath.stem else fpath.stem
        existing_codes.add(code)

    all_set = set(all_codes)
    covered = len(existing_codes & all_set)
    missing = all_set - existing_codes
    extra = existing_codes - all_set

    print(f"\n  覆盖全A股: {covered}/{len(all_codes)} ({covered/len(all_codes)*100:.1f}%)")
    if missing:
        print(f"  缺失股票: {len(missing)} 只")
        if len(missing) <= 20:
            for c in sorted(missing)[:20]:
                print(f"    - {c}")
        else:
            for c in sorted(missing)[:10]:
                print(f"    - {c}")
            print(f"    ... 还有 {len(missing)-10} 只")
    if extra:
        print(f"  多余股票(不在全A): {len(extra)} 只")

    # Size estimate
    total_bytes = sum(f.stat().st_size for f in files)
    print(f"\n  总大小: {total_bytes/1024/1024:.1f} MB")

    return {"n_files": n_files, "covered": covered, "total": len(all_codes), "missing": missing}


def check_benchmarks():
    section("3. 基准指数数据")

    bm_dir = PROJECT_ROOT / "data" / "benchmark"
    files = load_parquet_dir(bm_dir)

    if not files:
        print("  ❌ 没有基准数据!")
        return

    for fpath in files:
        try:
            df = pd.read_parquet(fpath)
            if df.empty:
                print(f"  {fpath.stem:<20} 空文件")
                continue
            dates = pd.to_datetime(df["trade_date"])
            name = fpath.stem.replace("benchmark_", "")
            print(f"  {name:<20} {len(df):>5} 条, "
                  f"{dates.min().date()} ~ {dates.max().date()}")
        except Exception as e:
            print(f"  {fpath.stem:<20} ❌ {e}")


def check_tushare_data():
    section("4. Tushare 扩展数据")

    tushare_dir = PROJECT_ROOT / "data" / "tushare"
    if not tushare_dir.exists():
        print("  ⏳ Tushare 扩展数据目录不存在 (尚未下载)")
        return

    subdirs = sorted(tushare_dir.iterdir())
    if not subdirs:
        print("  ⏳ Tushare 扩展数据目录为空")
        return

    for subdir in subdirs:
        if not subdir.is_dir():
            continue
        files = load_parquet_dir(subdir)
        if not files:
            print(f"  {subdir.name:<25} 空目录")
            continue

        # Sample one file
        total_rows = 0
        sample_file = files[0]
        try:
            sample_df = pd.read_parquet(sample_file)
            total_rows_sample = len(sample_df)
        except Exception:
            total_rows_sample = 0

        # Estimate total rows across all files
        total_size = sum(f.stat().st_size for f in files)
        print(f"  {subdir.name:<25} {len(files):>5} 个文件, "
              f"{total_size/1024/1024:.1f} MB")


def check_fundamentals():
    section("5. 基本面/分红数据")

    # Fundamentals
    fund_dir = PROJECT_ROOT / "data" / "fundamentals"
    files = load_parquet_dir(fund_dir)
    print(f"  基本面缓存: {len(files)} 个文件")
    if files:
        total_size = sum(f.stat().st_size for f in files)
        print(f"  总大小: {total_size/1024/1024:.1f} MB")

    # Dividends
    div_cache_dir = PROJECT_ROOT / "data" / "tushare" / "dividend"
    if div_cache_dir.exists():
        files = load_parquet_dir(div_cache_dir)
        print(f"  分红缓存: {len(files)} 个文件")
        if files:
            total_size = sum(f.stat().st_size for f in files)
            print(f"  总大小: {total_size/1024/1024:.1f} MB")
    else:
        print(f"  分红缓存: 未下载")


def test_dataprovider():
    section("6. DataProvider 加载测试")

    from qsearch.data.provider import DataProvider

    provider = DataProvider()

    # Load price data
    print("  加载行情数据...")
    test_codes = ["sh.600519", "sh.000001", "sz.000001"]
    price_df = provider.load_price_data(
        stock_codes=test_codes,
        start_date="2024-01-01",
        end_date="2024-12-31",
    )
    if price_df.empty:
        print(f"  ❌ 行情数据加载失败 (测试股票: {test_codes})")
    else:
        n_stocks = price_df["stock_code"].nunique()
        n_rows = len(price_df)
        print(f"  ✅ 行情加载成功: {n_rows} 条, {n_stocks} 只股票")
        print(f"     列: {list(price_df.columns)}")

    # Load fundamental data
    print("\n  加载基本面数据 (仅缓存)...")
    fund_df = provider.load_fundamental_data(df=price_df, needed_vars={"roe"})
    if fund_df is not None and not fund_df.empty and "roe" in fund_df.columns:
        print(f"  ✅ 基本面加载成功: {len(fund_df)} 条, ROE 非空: {fund_df['roe'].notna().sum()}")
    else:
        print(f"  ⏳ 基本面数据未缓存或加载结果为空")

    # Load tushare data
    print("\n  加载 Tushare 扩展数据 (仅缓存)...")
    for api_name in ["daily_basic", "stk_limit", "moneyflow", "stk_factor_pro"]:
        try:
            df = provider.load_tushare_data(
                api_name=api_name,
                stock_codes=test_codes,
                start_date="2024-01-01",
                end_date="2024-12-31",
            )
            if df is not None and not df.empty:
                n = len(df)
                cols = list(df.columns[:5])
                print(f"  ✅ {api_name:<14} {n} 条, 列: {cols}...")
            else:
                print(f"  ⏳ {api_name:<14} 无缓存数据")
        except Exception as e:
            print(f"  ❌ {api_name:<14} 错误: {e}")

    return price_df


def test_evaluator():
    section("7. Evaluator 加载测试 (轻量)")

    try:
        from qsearch.engine.evaluator import Evaluator
        ev = Evaluator()

        # Test with a simple expression
        from qsearch.core.factor import Factor

        test_factor = Factor(
            expression="-1 * close",
            name="test_neg_close",
        )

        print(f"  Evaluator 初始化成功")
        print(f"  Factor 类型: {type(test_factor)}")

        # Try a lightweight evaluate
        test_stocks = ["sh.600519", "sz.000001"]
        try:
            result = ev.evaluate(
                test_factor,
                stock_codes=test_stocks,
                start_date="2024-06-01",
                end_date="2024-06-30",
            )
            if result is not None:
                if hasattr(result, 'shape'):
                    print(f"  ✅ 评估成功: shape={result.shape}")
                else:
                    print(f"  ✅ 评估成功: type={type(result)}")
            else:
                print(f"  ⏳ 评估返回 None")
        except Exception as e:
            print(f"  ⏳ 评估测试跳过 (预期内): {e}")

    except Exception as e:
        print(f"  ⏳ Evaluator 加载测试跳过: {e}")


# ── Summary ──────────────────────────────────────────────────────

def print_summary(checks: dict):
    section("📊 数据汇总")

    all_ok = True
    for key, val in checks.items():
        status = "✅" if val.get("ok") else ("⚠️" if val.get("warn") else "❌")
        print(f"  {status} {key:<30} {val.get('msg', '')}")
        if not val.get("ok") and not val.get("warn"):
            all_ok = False


# ── Main ─────────────────────────────────────────────────────────

def main():
    print(f"\n{'='*60}")
    print(f"  数据完整性验证 - {TODAY.strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")

    checks = {}

    # 1. Universe
    all_codes = check_universe()
    checks["universe"] = {"ok": len(all_codes) > 5000, "msg": f"{len(all_codes)} 只全A股"}

    # 2. OHLCV
    ohlcv_info = check_ohlcv(all_codes)
    if ohlcv_info:
        coverage_pct = ohlcv_info["covered"] / max(1, ohlcv_info["total"]) * 100
        checks["ohlcv"] = {
            "ok": coverage_pct > 80,
            "warn": coverage_pct > 50,
            "msg": f"{ohlcv_info['covered']}/{ohlcv_info['total']} ({coverage_pct:.0f}%)",
        }
    else:
        checks["ohlcv"] = {"ok": False, "msg": "无数据"}

    # 3. Benchmarks
    check_benchmarks()
    bm_files = load_parquet_dir(PROJECT_ROOT / "data" / "benchmark")
    checks["benchmarks"] = {"ok": len(bm_files) >= 3, "msg": f"{len(bm_files)} 个指数"}

    # 4. Tushare extended
    check_tushare_data()

    # 5. Fundamentals
    check_fundamentals()

    # 6. DataProvider
    test_dataprovider()

    # 7. Evaluator
    test_evaluator()

    # Summary
    print_summary(checks)

    print(f"\n{'='*60}")
    print(f"  验证完成")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
