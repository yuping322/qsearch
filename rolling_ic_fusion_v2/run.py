#!/usr/bin/env python3
"""运行入口 — 滚动IC加权融合策略 (F7+F15+F3/F4+F10)

数据加载 → 因子计算 → IC评估 → 加权选股 → 回测
"""
import os, sys, time, glob
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import config
from factor_engine import compute_all_factors
from backtest import run_backtest, print_results, save_results


def load_data():
    """加载全部数据：OHLCV + 资金流，返回 (price_df, mf_df)"""
    t0 = time.time()
    
    # 1. 读 CSI500 代码
    universe_path = os.path.join(config.DATA_DIR, "universe", "csi500_2026-06.txt")
    codes = [c.strip() for c in open(universe_path).read().strip().split()
             if c.strip()]
    print(f"[数据] CSI500 成分股: {len(codes)} 只")
    
    # 2. 加载 OHLCV (不合并资金流)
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
        # Keep only needed columns (the ones used by factor_engine)
        keep = [c for c in ['trade_date', 'stock_code', 'open', 'high', 'low',
                            'close', 'volume', 'amount', 'pct_change']
                if c in df.columns]
        df = df[keep]
        price_list.append(df)
    
    print(f"[数据] OHLCV: {len(price_list)} 只加载")
    
    price_df = pd.concat(price_list, ignore_index=True)
    price_df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    price_df["trade_date"] = pd.to_datetime(price_df["trade_date"])
    
    # 3. 加载资金流 (独立 DataFrame，不合并到 price_df)
    print("[数据] 加载资金流...")
    mf_list = []
    for code in codes:
        fname = code.replace('.', '_') + '.parquet'
        fpath = os.path.join(config.DATA_DIR, "tushare", "moneyflow", fname)
        if not os.path.exists(fpath):
            continue
        df = pd.read_parquet(fpath, columns=[
            "stock_code", "trade_date", "buy_lg_vol", "sell_lg_vol"
        ])
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        mf_list.append(df)
    print(f"[数据] 资金流: {len(mf_list)} 只加载")
    
    mf_df = pd.concat(mf_list, ignore_index=True) if mf_list else None
    if mf_df is not None:
        mf_df = mf_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    
    # 4. 截取时间范围
    start = pd.Timestamp(config.START_DATE)
    end = pd.Timestamp(config.END_DATE)
    price_df = price_df[(price_df["trade_date"] >= start) & (price_df["trade_date"] <= end)]
    price_df = price_df.reset_index(drop=True)
    if mf_df is not None:
        mf_df = mf_df[(mf_df["trade_date"] >= start) & (mf_df["trade_date"] <= end)]
        mf_df = mf_df.reset_index(drop=True)
    
    print(f"[数据] 价格: {len(price_df):,} 行, "
          f"{price_df['stock_code'].nunique()} 只, "
          f"{price_df['trade_date'].nunique()} 日")
    if mf_df is not None:
        print(f"[数据] 资金流: {len(mf_df):,} 行, {mf_df['stock_code'].nunique()} 只")
    print(f"[数据] 耗时: {time.time()-t0:.1f}s")
    
    return price_df, mf_df


def main():
    t_start = time.time()
    
    config.print_config()
    
    # 1. 加载数据
    df, mf_df = load_data()
    
    # 2. 计算因子
    print(f"\n{'=' * 60}")
    print(f"  因子计算")
    print(f"{'=' * 60}")
    factor_keys = config.active_factor_keys()
    df = compute_all_factors(df, moneyflow_df=mf_df, factor_keys=factor_keys)
    
    # 3. 准备因子列
    factor_raw_cols = [f"{config.FACTOR_DEFS[k]['name'].lower()}_raw"
                       for k in factor_keys]
    factor_z_cols = [f"{config.FACTOR_DEFS[k]['name'].lower()}_zscore"
                     for k in factor_keys]
    
    # 4. 运行回测
    results = run_backtest(
        df=df,
        factor_keys=factor_keys,
        factor_raw_cols=factor_raw_cols,
        factor_z_cols=factor_z_cols,
        holding_period=config.FWD_HORIZON,
        top_n=config.TOP_N,
        ic_window=config.IC_WINDOW,
        ic_min_periods=config.IC_MIN_PERIODS,
        ic_method=config.IC_METHOD,
        weight_method=config.WEIGHT_METHOD,
        smooth_alpha=config.SMOOTH_ALPHA,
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
