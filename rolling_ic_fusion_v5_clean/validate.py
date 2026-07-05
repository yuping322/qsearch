#!/usr/bin/env python3
"""
Walk-forward OOS 验证 — v5 清洁版

设计:
 滚动6个月再估计，6-fold walk-forward
 Fold 1: Train 2020-01~2023-06, OOS 2023-07~2023-12
 Fold 2: Train 2020-01~2023-12, OOS 2024-01~2024-06
 Fold 3: Train 2020-06~2024-06, OOS 2024-07~2024-12
 Fold 4: Train 2021-01~2024-12, OOS 2025-01~2025-06
 Fold 5: Train 2021-06~2025-06, OOS 2025-07~2025-12
 Fold 6: Train 2022-01~2025-12, OOS 2026-01~2026-06

每折:
 - 训练期: 计算F3的IC统计（IS IC/IR）
 - 测试期: 用训练期参数运行完整回测

输出:
 results/validate_summary.json — OOS聚合指标
 IS Sharpe vs OOS Sharpe 对比
 OOS IC 衰减报告
"""
import os, sys, time, json
import pandas as pd
import numpy as np
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import config
from factor_engine import compute_all_factors
from backtest import run_backtest
from ic_engine import compute_daily_rank_ic, ic_summary_stats


WALK_FORWARD_FOLDS = [
   {"train": ("2020-01-01", "2023-06-30"), "test": ("2023-07-01", "2023-12-31")},
   {"train": ("2020-01-01", "2023-12-31"), "test": ("2024-01-01", "2024-06-30")},
   {"train": ("2020-06-01", "2024-06-30"), "test": ("2024-07-01", "2024-12-31")},
   {"train": ("2021-01-01", "2024-12-31"), "test": ("2025-01-01", "2025-06-30")},
   {"train": ("2021-06-01", "2025-06-30"), "test": ("2025-07-01", "2025-12-31")},
   {"train": ("2022-01-01", "2025-12-31"), "test": ("2026-01-01", "2026-06-22")},
]


def load_full_data(quick_mode=False):
   """加载全量数据（2020-01 至 2026-06）"""
   t0 = time.time()

   universe_path = os.path.join(config.DATA_DIR, "universe", "csi500_2026-06.txt")
   codes = [c.strip() for c in open(universe_path).read().strip().split() if c.strip()]

   if quick_mode:
       codes = codes[:100]
       print(f"[数据] 快速模式: {len(codes)} 只")

   print(f"[数据] 加载 {len(codes)} 只 CSI500...")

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

   price_df = pd.concat(price_list, ignore_index=True)
   price_df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

   # 加载基准
   bm_path = os.path.join(config.DATA_DIR, "benchmark", "benchmark_zz500.parquet")
   bm_df = None
   if os.path.exists(bm_path):
       bm_df = pd.read_parquet(bm_path)
       bm_df["trade_date"] = pd.to_datetime(bm_df["trade_date"])

   print(f"[数据] OHLCV: {len(price_df):,} 行, "
         f"{price_df['trade_date'].nunique()} 日, "
         f"{price_df['stock_code'].nunique()} 只")
   print(f"[数据] 加载耗时: {time.time()-t0:.1f}s")

   return price_df, bm_df


def date_filter(df, col, start, end):
   """按日期范围过滤 DataFrame"""
   s = pd.Timestamp(start)
   e = pd.Timestamp(end)
   return df[(df[col] >= s) & (df[col] <= e)].reset_index(drop=True)


def filter_bm(bm_df, start, end):
   """过滤基准数据到日期范围"""
   if bm_df is None:
       return None
   return date_filter(bm_df, "trade_date", start, end)


def compute_f3_ic(factor_df, f3_raw_col, start, end):
   """计算F3因子在指定日期范围内的IC统计"""
   df_sub = date_filter(factor_df, "trade_date", start, end)
   if len(df_sub) < 1000:
       return None

   daily_ic = compute_daily_rank_ic(
       df_sub, [f3_raw_col], forward_ret_col="fwd_ret_5", min_stocks=30
   )
   if len(daily_ic) < 10:
       return None

   stats = ic_summary_stats(daily_ic)
   return stats


def run_single_fold(df, bm_df, fold, fold_idx, factor_keys, factor_raw_cols, factor_z_cols):
   """运行单折 walk-forward 验证"""
   train_start, train_end = fold["train"]
   test_start, test_end = fold["test"]

   print(f"\n{'=' * 60}")
   print(f"  Fold {fold_idx + 1}/6: 训练 {train_start}~{train_end}  "
         f"| 测试 {test_start}~{test_end}")
   print(f"{'=' * 60}")

   # 1. 训练期: 计算IC（无回测，仅IC诊断）
   print(f"  [训练] IC诊断...")
   ic_stats = compute_f3_ic(df, "f3_raw", train_start, train_end)
   if ic_stats is not None and len(ic_stats) > 0:
       r = ic_stats.iloc[0]
       train_ic = r["mean_ic"]
       train_ir = r["ir"]
       train_pos_pct = r["positive_pct"]
       print(f"  [训练] F3 IC={train_ic:+.5f}  IR={train_ir:.3f}  正IC%={train_pos_pct:.0f}%")
   else:
       train_ic = None
       train_ir = None
       train_pos_pct = None
       print(f"  [训练] IC计算失败（数据不足）")

   # 2. 测试期: 完整回测
   df_test = date_filter(df, "trade_date", test_start, test_end)
   bm_test = filter_bm(bm_df, test_start, test_end)

   if len(df_test) < 1000 or df_test["trade_date"].nunique() < 20:
       print(f"  [测试] 数据不足 ({df_test['trade_date'].nunique()} 日), 跳过")
       return None

   n_stocks = df_test["stock_code"].nunique()
   n_days = df_test["trade_date"].nunique()
   print(f"  [测试] 数据: {len(df_test):,} 行, {n_stocks} 只, {n_days} 日")

   test_results = run_backtest(
       df=df_test,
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
       start_test=str(pd.Timestamp(test_start)),
       vol_filter=True,
       nav_ma_filter=True,
       limit_filter=config.LIMIT_FILTER,
       bm_df=bm_test,
   )

   # 3. 收集结果
   fold_result = {
       "fold": fold_idx + 1,
       "train_period": f"{train_start}~{train_end}",
       "test_period": f"{test_start}~{test_end}",
       "train_f3_ic": train_ic,
       "train_f3_ir": train_ir,
       "train_f3_positive_pct": train_pos_pct,
   }

   if test_results.get("error"):
       print(f"  [测试] 回测失败: {test_results['error']}")
       fold_result["test_error"] = test_results["error"]
   else:
       fold_result.update({
           "test_sharpe": test_results["sharpe"],
           "test_benchmark_sharpe": test_results["benchmark_sharpe"],
           "test_excess_sharpe": test_results["excess_sharpe"],
           "test_ann_return_pct": test_results["ann_return_pct"],
           "test_benchmark_ann_return_pct": test_results["benchmark_ann_return_pct"],
           "test_excess_ann_return_pct": test_results["excess_ann_return_pct"],
           "test_max_drawdown_pct": test_results["max_drawdown_pct"],
           "test_calmar": test_results["calmar"],
           "test_win_rate_pct": test_results["win_rate_pct"],
           "test_total_return_pct": test_results["total_return_pct"],
           "test_final_nav": test_results["final_nav"],
           "test_final_bm_nav": test_results["final_bm_nav"],
           "test_f3_ic": test_results["ic_summary"][0]["mean_ic"]
               if len(test_results.get("ic_summary", [])) > 0 else None,
           "test_f3_ir": test_results["ic_summary"][0]["ir"]
               if len(test_results.get("ic_summary", [])) > 0 else None,
           "test_n_periods": test_results["n_periods"],
       })
       print(f"  [测试] Sharpe={test_results['sharpe']:.3f}  "
             f"基准S={test_results['benchmark_sharpe']:.3f}  "
             f"超额S={test_results['excess_sharpe']:.3f}")
       print(f"  [测试] 年化={test_results['ann_return_pct']:+.2f}%  "
             f"基准={test_results['benchmark_ann_return_pct']:+.2f}%  "
             f"超额={test_results['excess_ann_return_pct']:+.2f}%")

   return fold_result


def main():
   t_start = time.time()
   print(f"\n{'#' * 60}")
   print(f"# Walk-Forward OOS 验证 — v5 Clean")
   print(f"# {config.STRATEGY_VERSION}")
   print(f"{'#' * 60}")
   print(f"\n  6-fold 6个月滚动再估计")
   print(f"  因子: F3 (20日低波动) | 行业中性化: {config.NEUTRALIZE_INDUSTRY}")
   print(f"  选股: Top{config.TOP_N} | 持有{config.FWD_HORIZON}d | 成本{config.COST*100:.2f}%")
   print(f"  分级风控: {config.VOL_TIERS} | 恢复pctile<{config.RECOVERY_PCTILE}")
   print(f"  涨跌停过滤: {config.LIMIT_FILTER} ({config.LIMIT_THRESHOLD*100:.0f}%)")

   # 1. 加载全量数据
   print(f"\n{'=' * 60}")
   print(f"  数据加载")
   print(f"{'=' * 60}")
   df, bm_df = load_full_data()

   # 2. 计算F3因子（一次，复用所有fold）
   print(f"\n{'=' * 60}")
   print(f"  因子计算")
   print(f"{'=' * 60}")
   factor_keys = config.active_factor_keys()
   df = compute_all_factors(df, moneyflow_df=None, factor_keys=factor_keys)

   # 3. 计算全量前向收益
   print(f"  计算前向收益...")
   from backtest import compute_forward_returns
   df = compute_forward_returns(df)

   factor_names = [config.FACTOR_DEFS[k]["name"].lower() for k in factor_keys]
   factor_raw_cols = [f"{n}_raw" for n in factor_names]
   factor_z_cols = [f"{n}_zscore" for n in factor_names]

   # 4. 逐 fold 运行
   print(f"\n{'=' * 60}")
   print(f"  Walk-Forward 验证 ({len(WALK_FORWARD_FOLDS)} folds)")
   print(f"{'=' * 60}")

   fold_results = []
   for i, fold in enumerate(WALK_FORWARD_FOLDS):
       fr = run_single_fold(
           df, bm_df, fold, i,
           factor_keys, factor_raw_cols, factor_z_cols,
       )
       if fr is not None:
           fold_results.append(fr)

   # 5. 聚合结果
   print(f"\n{'=' * 60}")
   print(f"  Walk-Forward 验证汇总")
   print(f"{'=' * 60}")

   valid_results = [r for r in fold_results if "test_error" not in r]

   if len(valid_results) == 0:
       print("\n  [验证] 所有fold都失败，无有效结果")
       return

   print(f"\n  {'Fold':<6s} {'训练IC':>10s} {'训练IR':>8s} {'测试Sharpe':>12s} "
         f"{'测试超额S':>12s} {'测试年化':>10s} {'测试F3_IC':>10s} {'折数':>6s}")
   print(f"  {'-'*66}")

   oos_sharpes = []
   oos_excess_sharpes = []
   oos_ann_rets = []
   oos_ics = []

   for r in valid_results:
       fi = r["fold"]
       ic_str = f"{r.get('train_f3_ic', 0):+.5f}" if r.get("train_f3_ic") is not None else "N/A"
       ir_str = f"{r.get('train_f3_ir', 0):.3f}" if r.get("train_f3_ir") is not None else "N/A"
       sp = r.get("test_sharpe", 0)
       ex = r.get("test_excess_sharpe", 0)
       ar = r.get("test_ann_return_pct", 0)
       ic_s = r.get("test_f3_ic", 0)
       np_ = r.get("test_n_periods", 0)

       print(f"  {fi:<6d} {ic_str:>10s} {ir_str:>8s} "
             f"{sp:>+11.3f} {ex:>+11.3f} "
             f"{ar:>+9.2f}% {ic_s:>+9.5f} {np_:>5d}")

       oos_sharpes.append(sp)
       oos_excess_sharpes.append(ex)
       oos_ann_rets.append(ar)
       if ic_s is not None:
           oos_ics.append(ic_s)

   # 6. OOS 聚合指标
   avg_oos_sharpe = float(np.mean(oos_sharpes))
   avg_oos_excess = float(np.mean(oos_excess_sharpes))
   avg_oos_ann = float(np.mean(oos_ann_rets))
   avg_oos_ic = float(np.mean(oos_ics)) if len(oos_ics) > 0 else None

   print(f"\n  {'='*40}")
   print(f"  OOS 聚合（{len(valid_results)}折有效）")
   print(f"  {'='*40}")
   print(f"  OOS 平均 Sharpe:     {avg_oos_sharpe:>+8.3f}")
   print(f"  OOS 平均超额Sharpe:  {avg_oos_excess:>+8.3f}")
   print(f"  OOS 平均年化收益:    {avg_oos_ann:>+8.2f}%")
   print(f"  OOS 平均F3 IC:       {avg_oos_ic if avg_oos_ic is not None else 'N/A':>+8}")

   # 统计正Sharpe折数
   n_positive = sum(1 for s in oos_sharpes if s > 0)
   print(f"  OOS Sharpe>0:       {n_positive}/{len(oos_sharpes)}折"
         f" ({100*n_positive/len(oos_sharpes):.0f}%)")
   n_pos_excess = sum(1 for s in oos_excess_sharpes if s > 0)
   print(f"  OOS 超额Sharpe>0:   {n_pos_excess}/{len(oos_excess_sharpes)}折"
         f" ({100*n_pos_excess/len(oos_excess_sharpes):.0f}%)")

   print(f"\n  Sharpe稳定性 (std):  {np.std(oos_sharpes):>+.3f}")
   print(f"  Sharpe最大衰减:     {max(oos_sharpes) - min(oos_sharpes):>+.3f}")

   # 7. 与v4对比
   print(f"\n  {'='*40}")
   print(f"  与 v4 对比")
   print(f"  {'='*40}")
   print(f"  v4 (2.2年, 无OOS, 含F7/F15):   Sharpe=0.760  年化=+13.11%")
   print(f"  v5 (6折OOS均值, F3+行业中性):   Sharpe={avg_oos_sharpe:.3f}  年化={avg_oos_ann:+.2f}%")
   print(f"  v5 是否优于 v4? "
         f"{'✅ 是' if avg_oos_sharpe > 0.760 else '❌ 否，但OOS更诚实'}")

   # 8. 保存结果
   summary = {
       "method": "walk_forward_6fold",
       "industry_neutralized": config.NEUTRALIZE_INDUSTRY,
       "fold_results": valid_results,
       "oos_aggregate": {
           "mean_sharpe": round(float(avg_oos_sharpe), 4),
           "mean_excess_sharpe": round(float(avg_oos_excess), 4),
           "mean_ann_return_pct": round(float(avg_oos_ann), 2),
           "mean_f3_ic": round(float(avg_oos_ic), 5) if avg_oos_ic is not None else None,
           "n_positive_sharpe": int(n_positive),
           "n_total": int(len(oos_sharpes)),
           "sharpe_std": round(float(np.std(oos_sharpes)), 4),
       },
       "v4_comparison": {
           "v4_sharpe": 0.760,
           "v4_ann_return_pct": 13.11,
           "v5_oos_sharpe": round(float(avg_oos_sharpe), 4),
           "v5_oos_ann_return_pct": round(float(avg_oos_ann), 2),
       },
   }

   path = os.path.join(config.OUTPUT_DIR, "validate_summary.json")
   with open(path, "w") as f:
       json.dump(summary, f, indent=2)
   print(f"\n[保存] -> {path}")
   print(f"\n[完成] 总耗时: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
   main()
