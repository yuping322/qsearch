#!/usr/bin/env python3
"""
运行入口 - v5 清洁版（单因子F3 + 行业中性化）

数据加载 - F3因子计算 - 行业中性化 - 回测（含分级风控+涨跌停过滤+真基准）-> 输出

用法:
 python run.py                          # 完整回测
 python run.py --quick                  # 快速模式（前100只股票）
 python run.py --no-neutralize          # 跳过行业中性化（对比实验）

输出:
 results/metrics.json     - 完整回测指标
 results/nav.csv          - 每日NAV序列
 results/trade_records.json  - 交易记录
 results/weight_evolution.json  - 权重演化
"""
import os, sys, time, json
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import config
from factor_engine import compute_all_factors
from backtest import run_backtest, print_results, save_results


def parse_args():
   import argparse
   parser = argparse.ArgumentParser(
       description="Rolling IC Factor Fusion v5 - F3+IndNeutral (Clean)",
       formatter_class=argparse.RawDescriptionHelpFormatter,
   )
   parser.add_argument("--quick", action="store_true",
                       help="快速模式（仅100只股票）")
   parser.add_argument("--no-neutralize", action="store_true",
                       help="跳过行业中性化（对比实验）")
   parser.add_argument("--start", type=str, default=None,
                       help="指定模拟开始日期")
   return parser.parse_args()


def load_data(quick_mode=False):
   """加载OHLCV数据 + CSI500指数基准

   v5 清洁版：仅加载OHLCV（F3不需要资金流数据）。
   强制使用 CSI500 指数日收益作为基准（非等权）。

   Returns
   -------
   tuple
       (price_df, bm_df) - OHLCV数据 + CSI500指数基准日收益
   """
   t0 = time.time()

   # 1. 读取CSI500成分股列表
   universe_path = os.path.join(config.DATA_DIR, "universe", "csi500_2026-06.txt")
   codes = [c.strip() for c in open(universe_path).read().strip().split() if c.strip()]

   if quick_mode:
       codes = codes[:100]
       print(f"[数据] 快速模式: {len(codes)} 只")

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

   # 3. 加载CSI500指数基准
   bm_df = load_csi500_benchmark()

   # 4. 截取时间范围
   start = pd.Timestamp(config.START_DATE)
   end = pd.Timestamp(config.END_DATE)

   price_df = price_df[
       (price_df["trade_date"] >= start) & (price_df["trade_date"] <= end)
   ].reset_index(drop=True)

   print(f"[数据] 价格: {len(price_df):,} 行, "
         f"{price_df['stock_code'].nunique()} 只, "
         f"{price_df['trade_date'].nunique()} 日")
   print(f"[数据] 加载耗时: {time.time()-t0:.1f}s")

   return price_df, bm_df


def load_csi500_benchmark():
   """加载 CSI500 指数日收益作为基准"""
   path = os.path.join(config.DATA_DIR, "benchmark", "benchmark_zz500.parquet")
   if not os.path.exists(path):
       print("  [benchmark] CSI500指数数据不存在，回退到等权基准")
       return None
   bm = pd.read_parquet(path)
   bm["trade_date"] = pd.to_datetime(bm["trade_date"])

   start = pd.Timestamp(config.START_DATE)
   end = pd.Timestamp(config.END_DATE)
   bm = bm[(bm["trade_date"] >= start) & (bm["trade_date"] <= end)].reset_index(drop=True)

   print(f"  [benchmark] CSI500指数: {len(bm)} 日, "
         f"{bm['trade_date'].min()} ~ {bm['trade_date'].max()}")
   return bm


def main():
   t_start = time.time()
   args = parse_args()

   factor_keys = config.active_factor_keys()
   factor_names = [config.FACTOR_DEFS[k]["name"].lower() for k in factor_keys]

   print(f"\n{'#' * 60}")
   print(f"# {config.STRATEGY_NAME}")
   print(f"# {config.STRATEGY_VERSION} | {config.GENERATED_AT}")
   print(f"{'#' * 60}")

   if args.no_neutralize:
       import config as cfg
       cfg.NEUTRALIZE_INDUSTRY = False
       print("  [配置] 跳过行业中性化（对比实验）")

   if args.start:
       import config as cfg
       cfg.TEST_START = args.start

   config.print_config()

   # 1. 加载数据
   print(f"\n{'=' * 60}")
   print(f"  数据加载")
   print(f"{'=' * 60}")
   df, bm_df = load_data(quick_mode=args.quick)

   # 2. 计算因子
   print(f"\n{'=' * 60}")
   print(f"  因子计算 (F3 20日低波动)")
   print(f"{'=' * 60}")
   df = compute_all_factors(df, moneyflow_df=None, factor_keys=factor_keys)

   # 3. 准备因子列
   factor_raw_cols = [f"{n}_raw" for n in factor_names]
   factor_z_cols = [f"{n}_zscore" for n in factor_names]

   # 4. 运行回测
   print(f"\n{'=' * 60}")
   print(f"  回测")
   print(f"{'=' * 60}")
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
       limit_filter=config.LIMIT_FILTER,
       bm_df=bm_df,
   )

   # 5. 输出结果
   print_results(results)
   save_results(results)

   # 6. 保存关键诊断信息
   diag_path = os.path.join(config.OUTPUT_DIR, "diagnostic.json")
   ic_summary = results.get("ic_summary", [])
   diag = {
       "strategy": results["strategy"],
       "version": results["version"],
       "sharpe": results["sharpe"],
       "benchmark_sharpe": results["benchmark_sharpe"],
       "excess_sharpe": results["excess_sharpe"],
       "ann_return_pct": results["ann_return_pct"],
       "benchmark_ann_return_pct": results["benchmark_ann_return_pct"],
       "excess_ann_return_pct": results["excess_ann_return_pct"],
       "max_drawdown_pct": results["max_drawdown_pct"],
       "calmar": results["calmar"],
       "total_return_pct": results["total_return_pct"],
       "final_nav": results["final_nav"],
       "final_bm_nav": results["final_bm_nav"],
   }
   # 保存每个因子的IC统计 (通用多因子)
   for r in ic_summary:
       fname = r["factor"]
       diag[f"{fname}_ic"] = r["mean_ic"]
       diag[f"{fname}_ir"] = r["ir"]
       diag[f"{fname}_positive_pct"] = r["positive_pct"]
       diag[f"{fname}_latest_60d_ic"] = r.get("latest_60d", None)
       "industry_neutralized": config.NEUTRALIZE_INDUSTRY,
       "n_periods": results["n_periods"],
   }
   with open(diag_path, "w") as f:
       json.dump(diag, f, indent=2)
   print(f"[保存] -> {diag_path}")

   print(f"\n[完成] 总耗时: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
   main()
