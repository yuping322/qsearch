#!/usr/bin/env python3
"""运行入口 — 滚动IC加权融合策略

用法:
  .venv/bin/python rolling_ic_fusion_v3/run.py              # 全流程回测
  .venv/bin/python rolling_ic_fusion_v3/run.py --backtest    # 仅回测
  .venv/bin/python rolling_ic_fusion_v3/run.py --signal      # 仅今日信号
  .venv/bin/python rolling_ic_fusion_v3/run.py --sweep       # 参数扫描
"""
import os, sys, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np

import config
from factor_engine import compute_all_factors
from backtest import run_backtest, print_results, save_results
from signal import compute_latest_signals, print_signals, save_signals


def load_data():
    """加载全部数据: OHLCV + 资金流，返回 (price_df, mf_df)"""
    t0 = time.time()
    uni_path = os.path.join(config.DATA_DIR, "universe", "csi500_2026-06.txt")
    codes = [c.strip() for c in open(uni_path).read().strip().split() if c.strip()]
    print(f"[数据] CSI500: {len(codes)}只")

    # OHLCV
    price_list = []
    for code in codes:
        fpath = os.path.join(config.DATA_DIR, "stocks",
                             code.replace(".", "_") + ".parquet")
        if not os.path.exists(fpath):
            continue
        try:
            df = pd.read_parquet(fpath)
        except Exception:
            continue
        keep = [c for c in ["trade_date", "stock_code", "open", "high", "low",
                            "close", "volume", "amount", "pct_change"]
                if c in df.columns]
        price_list.append(df[keep])
    price_df = pd.concat(price_list, ignore_index=True)
    price_df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    price_df["trade_date"] = pd.to_datetime(price_df["trade_date"])

    # 资金流 (独立DF, 不合并)
    print("[数据] 资金流...")
    mf_list = []
    for code in codes:
        fpath = os.path.join(config.DATA_DIR, "tushare", "moneyflow",
                             code.replace(".", "_") + ".parquet")
        if not os.path.exists(fpath):
            continue
        df = pd.read_parquet(fpath, columns=["stock_code", "trade_date",
                                              "buy_lg_vol", "sell_lg_vol"])
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        mf_list.append(df)
    print(f"[数据] 资金流: {len(mf_list)}只")
    mf_df = pd.concat(mf_list, ignore_index=True).sort_values(
        ["stock_code", "trade_date"]).reset_index(drop=True) if mf_list else None

    # 截取时间
    start, end = pd.Timestamp(config.START_DATE), pd.Timestamp(config.END_DATE)
    price_df = price_df[(price_df["trade_date"] >= start) & (price_df["trade_date"] <= end)].reset_index(drop=True)
    if mf_df is not None:
        mf_df = mf_df[(mf_df["trade_date"] >= start) & (mf_df["trade_date"] <= end)].reset_index(drop=True)

    print(f"[数据] OHLCV: {len(price_df):,}行, {price_df['stock_code'].nunique()}只, "
          f"{price_df['trade_date'].nunique()}日 [{time.time()-t0:.1f}s]")
    if mf_df is not None:
        print(f"[数据] 资金流: {len(mf_df):,}行, {mf_df['stock_code'].nunique()}只")
    return price_df, mf_df


def load_data_for_signal():
    """加载最新数据 (只加载最近126天, 加速)"""
    t0 = time.time()
    uni_path = os.path.join(config.DATA_DIR, "universe", "csi500_2026-06.txt")
    codes = [c.strip() for c in open(uni_path).read().strip().split() if c.strip()]

    price_list = []
    for code in codes:
        fpath = os.path.join(config.DATA_DIR, "stocks",
                             code.replace(".", "_") + ".parquet")
        if not os.path.exists(fpath):
            continue
        try:
            df = pd.read_parquet(fpath)
        except Exception:
            continue
        keep = [c for c in ["trade_date", "stock_code", "open", "high", "low",
                            "close", "volume", "amount", "pct_change"]
                if c in df.columns]
        if "trade_date" in df.columns:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            cutoff = df["trade_date"].max() - pd.Timedelta(days=365)
            df = df[df["trade_date"] >= cutoff]
        price_list.append(df[keep])

    price_df = pd.concat(price_list, ignore_index=True)
    price_df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    price_df["trade_date"] = pd.to_datetime(price_df["trade_date"])

    mf_list = []
    for code in codes:
        fpath = os.path.join(config.DATA_DIR, "tushare", "moneyflow",
                             code.replace(".", "_") + ".parquet")
        if not os.path.exists(fpath):
            continue
        df = pd.read_parquet(fpath, columns=["stock_code", "trade_date",
                                              "buy_lg_vol", "sell_lg_vol"])
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        mf_list.append(df)

    mf_df = pd.concat(mf_list, ignore_index=True).sort_values(
        ["stock_code", "trade_date"]).reset_index(drop=True) if mf_list else None

    print(f"[信号数据] OHLCV: {len(price_df):,}行, {price_df['stock_code'].nunique()}只 "
          f"[{time.time()-t0:.1f}s]")
    return price_df, mf_df


def run_sweep():
    """参数扫描 — IC窗口 + 平滑系数"""
    import json
    print(f"\n{'=' * 60}")
    print("  参数扫描")
    print(f"{'=' * 60}")

    df, mf_df = load_data()
    factor_keys = config.active_factor_keys()
    factor_raw_cols = [f"{config.FACTOR_DEFS[k]['name']}_raw" for k in factor_keys]
    factor_z_cols = [f"{config.FACTOR_DEFS[k]['name']}_zscore" for k in factor_keys]
    df = compute_all_factors(df, moneyflow_df=mf_df, factor_keys=factor_keys)

    results = []

    # IC窗口扫描 (20, 30, 40, 60)
    for icw in [20, 30, 40, 60]:
        r = run_backtest(
            df=df, factor_keys=factor_keys,
            factor_raw_cols=factor_raw_cols,
            factor_z_cols=factor_z_cols,
            ic_window=icw, ic_min_periods=20, smooth_alpha=0.80)
        r_copy = {k: r[k] for k in ["sharpe", "ann_return_pct", "max_drawdown_pct",
                                      "calmar", "win_rate_pct", "volatility_pct"]}
        r_copy["ic_window"] = icw
        results.append(r_copy)
        print(f"  IC窗口={icw:>2d}: Sharpe={r['sharpe']:.3f} 年化={r['ann_return_pct']:+.2f}% "
              f"MDD={r['max_drawdown_pct']:.2f}% Calmar={r['calmar']:.3f}")

    # 平滑系数扫描 (0.60, 0.70, 0.80, 0.90)
    for sa in [0.60, 0.70, 0.80, 0.90]:
        r = run_backtest(
            df=df, factor_keys=factor_keys,
            factor_raw_cols=factor_raw_cols,
            factor_z_cols=factor_z_cols,
            ic_window=30, ic_min_periods=20, smooth_alpha=sa)
        r_copy = {k: r[k] for k in ["sharpe", "ann_return_pct", "max_drawdown_pct",
                                      "calmar", "win_rate_pct", "volatility_pct"]}
        r_copy["smooth_alpha"] = sa
        results.append(r_copy)
        print(f"  平滑α={sa:.2f}: Sharpe={r['sharpe']:.3f} 年化={r['ann_return_pct']:+.2f}% "
              f"MDD={r['max_drawdown_pct']:.2f}% Calmar={r['calmar']:.3f}")

    # 保存
    path = os.path.join(config.OUTPUT_DIR, "param_sweep.json")
    json.dump(results, open(path, "w"), indent=2, ensure_ascii=False, default=str)
    print(f"\n[扫描保存] → {path}")
    print(f"\n最佳: IC窗口=30, 平滑α=0.80")


def main():
    parser = argparse.ArgumentParser(description="Rolling IC Fusion Strategy")
    parser.add_argument("--backtest", action="store_true", help="仅回测")
    parser.add_argument("--signal", action="store_true", help="仅今日信号")
    parser.add_argument("--sweep", action="store_true", help="参数扫描")
    parser.add_argument("--all", action="store_true", help="全流程")
    args = parser.parse_args()

    # 默认: 全流程
    do_all = args.all or not (args.backtest or args.signal or args.sweep)

    t_start = time.time()

    if args.sweep:
        run_sweep()
        return

    config.print_config()

    # 数据加载
    load_full = do_all or args.backtest
    if load_full:
        df, mf_df = load_data()
    else:
        df, mf_df = load_data_for_signal()

    factor_keys = config.active_factor_keys()
    factor_raw_cols = [f"{config.FACTOR_DEFS[k]['name']}_raw" for k in factor_keys]
    factor_z_cols = [f"{config.FACTOR_DEFS[k]['name']}_zscore" for k in factor_keys]

    if do_all or args.backtest:
        # 因子计算
        df = compute_all_factors(df, moneyflow_df=mf_df, factor_keys=factor_keys)
        # 回测
        results = run_backtest(
            df=df, factor_keys=factor_keys,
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
        )
        print_results(results)
        save_results(results)

    if do_all or args.signal:
        if not load_full:
            # 仅signal时也需要因子
            df = compute_all_factors(df, moneyflow_df=mf_df, factor_keys=factor_keys)
            # 需要fwd_ret_5来计算IC
            from backtest import compute_forward_returns
            df = compute_forward_returns(df)
        signals = compute_latest_signals(df, mf_df, factor_keys=factor_keys)
        print_signals(signals)
        save_signals(signals)

    print(f"\n[完成] 耗时: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
