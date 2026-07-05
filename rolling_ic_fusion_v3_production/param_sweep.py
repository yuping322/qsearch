#!/usr/bin/env python3
"""
参数敏感性扫描 — 验证最优参数的稳健性

扫描维度:
  1. IC窗口 (20/30/40/45/60)
  2. 平滑系数 (0.60/0.70/0.80/0.90)
  3. 权重方法 (positive/softmax)
  4. 因子子集 (all5 / noF10 / noF15 / F7+F3+F4 / F7+F3)

用法:
  python param_sweep.py                   # 全扫描
  python param_sweep.py --quick            # 快速扫描(3只)
"""
import os, sys, time, json, itertools
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import config
from run import load_data
from factor_engine import compute_all_factors
from backtest import run_backtest, print_results, save_results


def run_sweep():
    """执行参数扫描"""
    t_start = time.time()

    # 扫描参数空间
    ic_windows = [20, 30, 40, 45, 60]
    smooth_alphas = [0.60, 0.70, 0.80, 0.90]
    weight_methods = ["positive", "softmax"]

    # 因子子集
    factor_subsets = {
        "all5": ["F7_52w_high", "F15_mf_ratio", "F3_lowvol_20",
                 "F4_lowvol_60", "F10_anti_beta"],
        "nof10": ["F7_52w_high", "F15_mf_ratio", "F3_lowvol_20",
                  "F4_lowvol_60"],
        "nof15": ["F7_52w_high", "F3_lowvol_20", "F4_lowvol_60",
                  "F10_anti_beta"],
        "f7_f3_f4": ["F7_52w_high", "F3_lowvol_20", "F4_lowvol_60"],
        "f7_f3": ["F7_52w_high", "F3_lowvol_20"],
        "f15_f3": ["F15_mf_ratio", "F3_lowvol_20"],
    }

    # 加载数据（一次）
    print("=" * 60)
    print("  参数敏感性扫描")
    print("=" * 60)
    print(f"  因子子集: {len(factor_subsets)} 个")
    print(f"  IC窗口: {ic_windows}")
    print(f"  平滑: {smooth_alphas}")
    print(f"  权重方法: {weight_methods}")
    print(f"  总计组合: {len(factor_subsets)*len(ic_windows)*len(smooth_alphas)*len(weight_methods)}")
    print()

    df, mf_df = load_data(quick_mode=True)

    results = []

    for subset_name, fkeys in factor_subsets.items():
        print(f"\n{'─' * 60}")
        print(f"  因子子集: {subset_name} ({', '.join([config.FACTOR_DEFS[k]['name'] for k in fkeys])})")
        print(f"{'─' * 60}")

        factor_names = [config.FACTOR_DEFS[k]["name"].lower() for k in fkeys]

        # 计算因子（一次）
        df_subset = compute_all_factors(
            df.copy(), moneyflow_df=mf_df, factor_keys=fkeys
        )
        factor_raw_cols = [f"{n}_raw" for n in factor_names]
        factor_z_cols = [f"{n}_zscore" for n in factor_names]

        for ic_w in ic_windows:
            for sm in smooth_alphas:
                for wm in weight_methods:
                    r = run_backtest(
                        df=df_subset,
                        factor_keys=fkeys,
                        factor_raw_cols=factor_raw_cols,
                        factor_z_cols=factor_z_cols,
                        holding_period=config.FWD_HORIZON,
                        top_n=config.TOP_N,
                        ic_window=ic_w,
                        ic_min_periods=config.IC_MIN_PERIODS,
                        ic_method=config.IC_METHOD,
                        weight_method=wm,
                        smooth_alpha=sm,
                        smooth_enabled=config.SMOOTH_ENABLED,
                        cost=config.COST,
                        start_test=config.TEST_START,
                        vol_filter=True,
                        nav_ma_filter=True,
                    )

                    if "error" in r:
                        continue

                    result = {
                        "label": f"{subset_name}_IC{ic_w}_{wm}_sm{sm:.2f}",
                        "factors": subset_name,
                        "n_factors": len(fkeys),
                        "ic_window": ic_w,
                        "smooth_alpha": sm,
                        "weight_method": wm,
                        "sharpe": r["sharpe"],
                        "ann_ret": r["ann_return_pct"],
                        "mdd": r["max_drawdown_pct"],
                        "calmar": r["calmar"],
                        "win_rate": r["win_rate_pct"],
                        "vol": r["volatility_pct"],
                        "excess_sharpe": r.get("excess_sharpe", 0),
                        "excess_ann": r.get("excess_ann_return_pct", 0),
                    }
                    results.append(result)

                    print(f"    {result['label']:<40s} "
                          f"S={result['sharpe']:>.3f}  "
                          f"Ann={result['ann_ret']:>+.2f}%  "
                          f"MDD={result['mdd']:>.2f}%  "
                          f"C={result['calmar']:>.3f}")

    # 排序
    results.sort(key=lambda x: x["sharpe"], reverse=True)

    # 保存结果
    sweep_path = os.path.join(config.OUTPUT_DIR, "param_sweep.json")
    with open(sweep_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    # 打印Top10
    print(f"\n{'=' * 60}")
    print(f"  Top10 最佳参数")
    print(f"{'=' * 60}")
    print(f"  {'排名':>4s} {'label':<42s} {'S':>6s} {'年化%':>7s} {'MDD%':>7s} {'Calmar':>7s}")
    print(f"  {'-' * 75}")
    for i, r in enumerate(results[:10]):
        print(f"  {i+1:>3d}. {r['label']:<40s} "
              f"{r['sharpe']:>+6.3f} "
              f"{r['ann_ret']:>+6.2f}% "
              f"{r['mdd']:>6.2f}% "
              f"{r['calmar']:>6.3f}")

    print(f"\n[保存] → {sweep_path}")
    print(f"[完成] {len(results)} 个组合, 耗时: {time.time()-t_start:.1f}s")

    return results


if __name__ == "__main__":
    run_sweep()
