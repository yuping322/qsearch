#!/usr/bin/env python3
"""
运行入口 — 滚动IC加权因子融合策略 (F7+F15+F3+F4+F10)

数据加载 → 因子计算 → IC评估 → 加权选股 → 回测 → 输出结果

用法:
  python run.py                          # 默认参数回测
  python run.py --factor-set f7+f15+f3   # 仅3个核心因子
  python run.py --ic-window 45           # 自定义IC窗口

输出:
  results/metrics.json     — 完整回测指标
  results/nav.csv          — 每日NAV序列
  results/trade_records.json  — 交易记录
  results/weight_evolution.json  — 权重演化
"""
import os, sys, time, glob, json, argparse
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import config
from factor_engine import compute_all_factors
from backtest import run_backtest, print_results, save_results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rolling IC Factor Fusion Strategy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python run.py
  python run.py --factor-set f7+f15+f3
  python run.py --ic-window 45 --smooth 0.90
  python run.py --skip-f10
        """
    )
    parser.add_argument("--factor-set", type=str, default="all",
                        help="因子组合: all / f7+f15+f3 (用+分隔)")
    parser.add_argument("--ic-window", type=int, default=None,
                        help="IC窗口(默认: config.IC_WINDOW)")
    parser.add_argument("--smooth", type=float, default=None,
                        help="平滑系数(默认: config.SMOOTH_ALPHA)")
    parser.add_argument("--weight-method", type=str, default=None,
                        help="权重方法(默认: config.WEIGHT_METHOD)")
    parser.add_argument("--skip-f10", action="store_true",
                        help="跳过F10因子")
    parser.add_argument("--quick", action="store_true",
                        help="快速模式(仅100只股票)")
    return parser.parse_args()


def load_data(quick_mode: bool = False):
    """加载全部数据（OHLCV + 资金流）

    Parameters
    ----------
    quick_mode : bool
        快速模式，仅加载100只股票用于调试

    Returns
    -------
    tuple
        (price_df, mf_df) — OHLCV数据和资金流数据
    """
    t0 = time.time()

    # 1. 读取CSI500成分股列表
    universe_path = os.path.join(config.DATA_DIR, "universe", "csi500_2026-06.txt")
    codes = [c.strip() for c in open(universe_path).read().strip().split() if c.strip()]

    if quick_mode:
        codes = codes[:100]
        print(f"[数据] ⚡ 快速模式: {len(codes)} 只")

    print(f"[数据] CSI500 成分股: {len(codes)} 只")

    # 2. 加载OHLCV
    price_list = []
    for code in codes:
        fname = code.replace('.', '_') + '.parquet'
        fpath = os.path.join(config.DATA_DIR, "stocks", fname)
        if not os.path.exists(fpath):
            continue
        try:
            df = pd.read_parquet(fpath)
        except Exception:
            continue
        keep = [c for c in ['trade_date', 'stock_code', 'open', 'high', 'low',
                            'close', 'volume', 'amount', 'pct_change']
                if c in df.columns]
        df = df[keep]
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        price_list.append(df)

    print(f"[数据] OHLCV加载: {len(price_list)} 只")

    price_df = pd.concat(price_list, ignore_index=True)
    price_df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # 3. 加载资金流
    print("[数据] 加载资金流...")
    mf_list = []
    for code in codes:
        fname = code.replace('.', '_') + '.parquet'
        fpath = os.path.join(config.DATA_DIR, "tushare", "moneyflow", fname)
        if not os.path.exists(fpath):
            continue
        try:
            df = pd.read_parquet(fpath)
        except Exception:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        mf_list.append(df)

    print(f"[数据] 资金流加载: {len(mf_list)} 只")

    mf_df = pd.concat(mf_list, ignore_index=True) if mf_list else None
    if mf_df is not None:
        mf_df = mf_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # 4. 截取时间范围
    start = pd.Timestamp(config.START_DATE)
    end = pd.Timestamp(config.END_DATE)

    price_df = price_df[
        (price_df["trade_date"] >= start) & (price_df["trade_date"] <= end)
    ].reset_index(drop=True)

    if mf_df is not None:
        mf_df = mf_df[
            (mf_df["trade_date"] >= start) & (mf_df["trade_date"] <= end)
        ].reset_index(drop=True)

    print(f"[数据] 价格: {len(price_df):,} 行, "
          f"{price_df['stock_code'].nunique()} 只, "
          f"{price_df['trade_date'].nunique()} 日")
    if mf_df is not None:
        print(f"[数据] 资金流: {len(mf_df):,} 行, "
              f"{mf_df['stock_code'].nunique()} 只, "
              f"{mf_df['trade_date'].nunique()} 日")
    print(f"[数据] 加载耗时: {time.time()-t0:.1f}s")

    return price_df, mf_df


def resolve_factor_keys(args) -> list:
    """根据命令行参数解析使用的因子列表"""
    if args.skip_f10:
        return [k for k in config.active_factor_keys()
                if not k.startswith("F10")]

    if args.factor_set and args.factor_set != "all":
        names = [n.strip() for n in args.factor_set.lower().split("+")]
        selected = []
        for k, v in config.FACTOR_DEFS.items():
            if v["name"] in names:
                selected.append(k)
        if not selected:
            print(f"⚠ 未找到匹配因子: {args.factor_set}，使用全部")
            return config.active_factor_keys()
        return selected

    return config.active_factor_keys()


def main():
    t_start = time.time()
    args = parse_args()

    # 解析因子
    factor_keys = resolve_factor_keys(args)
    factor_names = [config.FACTOR_DEFS[k]["name"].lower() for k in factor_keys]

    print(f"\n{'#' * 60}")
    print(f"# {config.STRATEGY_NAME}")
    print(f"# v{config.STRATEGY_VERSION} | {config.GENERATED_AT}")
    print(f"{'#' * 60}")

    config.print_config()
    print(f"\n  命令行: 因子={factor_names}  "
          f"IC窗口={args.ic_window or config.IC_WINDOW}  "
          f"平滑={args.smooth or config.SMOOTH_ALPHA}")

    # 1. 加载数据
    print(f"\n{'=' * 60}")
    print(f"  数据加载")
    print(f"{'=' * 60}")
    df, mf_df = load_data(quick_mode=args.quick)

    # 2. 计算因子
    print(f"\n{'=' * 60}")
    print(f"  因子计算 ({', '.join(factor_names)})")
    print(f"{'=' * 60}")
    df = compute_all_factors(df, moneyflow_df=mf_df, factor_keys=factor_keys)

    # 3. 准备因子列
    factor_raw_cols = [f"{n}_raw" for n in factor_names]
    factor_z_cols = [f"{n}_zscore" for n in factor_names]

    # 4. 运行回测
    results = run_backtest(
        df=df,
        factor_keys=factor_keys,
        factor_raw_cols=factor_raw_cols,
        factor_z_cols=factor_z_cols,
        holding_period=config.FWD_HORIZON,
        top_n=config.TOP_N,
        ic_window=args.ic_window or config.IC_WINDOW,
        ic_min_periods=config.IC_MIN_PERIODS,
        ic_method=config.IC_METHOD,
        weight_method=args.weight_method or config.WEIGHT_METHOD,
        smooth_alpha=args.smooth or config.SMOOTH_ALPHA,
        smooth_enabled=config.SMOOTH_ENABLED,
        cost=config.COST,
        start_test=config.TEST_START,
        vol_filter=True,
        nav_ma_filter=True,
    )

    # 5. 输出结果
    print_results(results)
    save_results(results)

    print(f"\n[完成] 总耗时: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
