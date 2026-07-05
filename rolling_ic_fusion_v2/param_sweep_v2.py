#!/usr/bin/env python3
"""增强参数扫描 — 因子子集 + 平滑系数 + IC窗口

一次加载数据+计算因子，多组配置测试。
"""
import os, sys, json, time
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import pandas as pd
import config
from run import load_data
from factor_engine import compute_all_factors
from backtest import run_backtest, print_results
import numpy as np

ALL_FACTOR_KEYS = config.active_factor_keys()


def get_factor_cols(factor_keys):
    raw = [f"{config.FACTOR_DEFS[k]['name'].lower()}_raw" for k in factor_keys]
    z = [f"{config.FACTOR_DEFS[k]['name'].lower()}_zscore" for k in factor_keys]
    return raw, z


def test_core(df, factor_keys, ic_window=30, smooth_alpha=0.70,
              weight_method="positive", start_test="2024-03-01",
              top_n=50, label=""):
    """Run single backtest with pre-computed factor data."""
    raw_cols, z_cols = get_factor_cols(factor_keys)
    
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"  因子: {[config.FACTOR_DEFS[k]['name'] for k in factor_keys]}")
    print(f"  IC={ic_window}d  smooth={smooth_alpha}  weight={weight_method}  Top{top_n}")
    print(f"{'='*70}")
    
    results = run_backtest(
        df=df, factor_keys=factor_keys,
        factor_raw_cols=raw_cols, factor_z_cols=z_cols,
        holding_period=config.FWD_HORIZON, top_n=top_n,
        ic_window=ic_window, ic_min_periods=max(10, ic_window//3),
        ic_method="rolling", weight_method=weight_method,
        smooth_alpha=smooth_alpha, smooth_enabled=True,
        cost=config.COST, start_test=start_test,
        vol_filter=True, nav_ma_filter=True,
    )
    
    m = {
        "label": label,
        "sharpe": results.get("sharpe", 0),
        "ann_ret": results.get("ann_return_pct", 0),
        "mdd": results.get("max_drawdown_pct", 0),
        "calmar": results.get("calmar", 0),
        "excess_sharpe": results.get("excess_sharpe", 0),
        "excess_ann": results.get("excess_ann_return_pct", 0),
        "win_rate": results.get("win_rate_pct", 0),
        "period_win_rate": results.get("period_win_rate_pct", 0),
        "vol": results.get("volatility_pct", 0),
        "n_factors": len(factor_keys),
        "factor_keys": [config.FACTOR_DEFS[k]['name'] for k in factor_keys],
    }
    
    for r in results.get("ic_summary", []):
        m[f"ic_{r['factor']}"] = r["mean_ic"]
        m[f"ir_{r['factor']}"] = r["ir"]
    
    aw = results.get("avg_factor_weights", {})
    for name, w in aw.items():
        m[f"wt_{name}"] = w
    
    print(f"  => Sharpe={m['sharpe']:.3f}  Ann={m['ann_ret']:+.2f}%  "
          f"MDD={m['mdd']:.1f}%  Calmar={m['calmar']:.3f}")
    
    return m


def main():
    t_start = time.time()
    print("=" * 70)
    print("  增强参数扫描 — 因子子集测试")
    print("=" * 70)
    
    # 1. Load data once
    print("\n[数据] 加载...")
    df, mf_df = load_data()
    
    # 2. Compute all 5 factors once
    print("\n[因子] 全量计算 (F7+F15+F3+F4+F10)...")
    df = compute_all_factors(df, moneyflow_df=mf_df,
                              factor_keys=ALL_FACTOR_KEYS)
    
    results_list = []
    
    # === Test Suite ===
    
    # Tests 1-4: Factor subset tests (IC=30, positive, sm=0.7)
    
    results_list.append(test_core(
        df, ALL_FACTOR_KEYS,
        label="01_IC30_all5_pos_sm07",
        ic_window=30,
    ))
    
    results_list.append(test_core(
        df, [k for k in ALL_FACTOR_KEYS if k != "F10_anti_beta"],
        label="02_IC30_noF10_pos_sm07",
        ic_window=30,
    ))
    
    results_list.append(test_core(
        df, [k for k in ALL_FACTOR_KEYS if k != "F15_mf_ratio"],
        label="03_IC30_noF15_pos_sm07",
        ic_window=30,
    ))
    
    # F7+F3+F4 (keep the 3 with positive avg IC)
    results_list.append(test_core(
        df, [k for k in ALL_FACTOR_KEYS
             if k in ("F7_52w_high", "F3_lowvol_20", "F4_lowvol_60")],
        label="04_IC30_F7F3F4_pos_sm07",
        ic_window=30,
    ))
    
    # Tests 5-6: Smooth alpha sensitivity
    for sm in [0.60, 0.80, 0.90]:
        results_list.append(test_core(
            df, ALL_FACTOR_KEYS,
            label=f"05_IC30_all5_pos_sm{sm:.0f}",
            ic_window=30, smooth_alpha=sm,
        ))
    
    # Test 7: Shorter IC window (20d)
    results_list.append(test_core(
        df, ALL_FACTOR_KEYS,
        label="07_IC20_all5_pos_sm07",
        ic_window=20, smooth_alpha=0.70,
    ))
    
    # Test 8: Longer IC window (40d)
    results_list.append(test_core(
        df, ALL_FACTOR_KEYS,
        label="08_IC40_all5_pos_sm07",
        ic_window=40, smooth_alpha=0.70,
    ))
    
    # Test 9: F7+F3 only (remove the r=0.96 redundancy F4)
    results_list.append(test_core(
        df, [k for k in ALL_FACTOR_KEYS
             if k in ("F7_52w_high", "F3_lowvol_20")],
        label="09_IC30_F7F3_only_pos_sm07",
        ic_window=30,
    ))
    
    # Print comparison table
    print(f"\n{'='*85}")
    print(f"  参数扫描 — 完整对比表")
    print(f"{'='*85}")
    print(f"  {'配置':<30s} {'因子':>3s} {'Sharpe':>7s} {'年化%':>7s} "
          f"{'MDD%':>7s} {'Calmar':>7s} {'超额S':>7s} {'胜率%':>6s}")
    print(f"  {'-'*83}")
    
    best = max(results_list, key=lambda x: x['sharpe'])
    
    for r in results_list:
        name = r['label'][:30]
        flag = " ◀最佳" if r is best else ""
        print(f"  {name:<30s} {r['n_factors']:>3d} {r['sharpe']:>7.3f} "
              f"{r['ann_ret']:>+6.2f}% {r['mdd']:>6.1f}% "
              f"{r['calmar']:>7.3f} {r['excess_sharpe']:>7.3f} "
              f"{r['win_rate']:>5.1f}%{flag}")
    
    print(f"\n{'='*85}")
    print(f"  最佳配置: {best['label']}")
    print(f"  Sharpe={best['sharpe']:.3f}  Ann={best['ann_ret']:+.2f}%  "
          f"MDD={best['mdd']:.1f}%  Calmar={best['calmar']:.3f}")
    print(f"  因子: {best['factor_keys']}")
    print(f"{'='*85}")
    
    # Save
    out_path = os.path.join(config.OUTPUT_DIR, "param_sweep_v2.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "best_config": best['label'],
            "best_sharpe": best['sharpe'],
            "results": results_list,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n[保存] → {out_path}")
    print(f"[耗时] {time.time()-t_start:.1f}s")
    
    # Save the best config to config.py for reference
    print(f"\n[提示] 将 config.py 中的参数更新为最佳配置以实现最优结果")


if __name__ == "__main__":
    main()
