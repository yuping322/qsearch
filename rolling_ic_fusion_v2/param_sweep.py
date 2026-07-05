#!/usr/bin/env python3
"""参数敏感性扫描 — 快速寻找最优配置

测试不同 IC窗口 / 因子组合 / 权重方法的组合表现。
"""
import os, sys, json, time
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import config
from run import load_data
from factor_engine import compute_all_factors
from backtest import run_backtest


def get_factor_cols(factor_keys):
    raw = [f"{config.FACTOR_DEFS[k]['name'].lower()}_raw" for k in factor_keys]
    z = [f"{config.FACTOR_DEFS[k]['name'].lower()}_zscore" for k in factor_keys]
    return raw, z


def test_one(**params):
    """Run single test and return metrics dict."""
    print(f"\n{'='*60}")
    print(f"  TEST: {params.get('label', '')}")
    print(f"{'='*60}")
    
    # Override config params
    factor_keys = params.get('factor_keys', config.active_factor_keys())
    ic_window = params.get('ic_window', config.IC_WINDOW)
    smooth_alpha = params.get('smooth_alpha', config.SMOOTH_ALPHA)
    weight_method = params.get('weight_method', config.WEIGHT_METHOD)
    
    # Load data
    df, mf_df = load_data()
    
    # Compute factors
    df = compute_all_factors(df, moneyflow_df=mf_df, factor_keys=factor_keys)
    
    factor_raw_cols, factor_z_cols = get_factor_cols(factor_keys)
    
    # Run backtest
    results = run_backtest(
        df=df,
        factor_keys=factor_keys,
        factor_raw_cols=factor_raw_cols,
        factor_z_cols=factor_z_cols,
        holding_period=config.FWD_HORIZON,
        top_n=config.TOP_N,
        ic_window=ic_window,
        ic_min_periods=max(10, ic_window // 3),
        ic_method="rolling",
        weight_method=weight_method,
        smooth_alpha=smooth_alpha,
        smooth_enabled=True,
        cost=config.COST,
        start_test=config.TEST_START,
        vol_filter=True,
        nav_ma_filter=True,
    )
    
    # Extract key metrics
    metrics = {
        "label": params.get('label', ''),
        "sharpe": results.get("sharpe", 0),
        "ann_ret": results.get("ann_return_pct", 0),
        "mdd": results.get("max_drawdown_pct", 0),
        "calmar": results.get("calmar", 0),
        "excess_sharpe": results.get("excess_sharpe", 0),
        "excess_ann": results.get("excess_ann_return_pct", 0),
        "win_rate": results.get("win_rate_pct", 0),
        "period_win_rate": results.get("period_win_rate_pct", 0),
        "vol": results.get("volatility_pct", 0),
    }
    
    # IC summaries
    ic_s = results.get("ic_summary", [])
    for r in ic_s:
        metrics[f"ic_{r['factor']}"] = r["mean_ic"]
        metrics[f"ir_{r['factor']}"] = r["ir"]
    
    # Average weights
    aw = results.get("avg_factor_weights", {})
    for name, w in aw.items():
        metrics[f"wt_{name}"] = w
    
    print(f"  Sharpe={metrics['sharpe']:.3f}  Ann={metrics['ann_ret']:+.2f}%  "
          f"MDD={metrics['mdd']:.1f}%  Calmar={metrics['calmar']:.3f}")
    
    return metrics


def main():
    results_list = []
    
    # Test 1: Baseline (IC=60, all 5, positive, smooth=0.7) — already done above
    results_list.append(test_one(
        label="baseline_IC60_all5_pos_sm07",
        ic_window=60,
        smooth_alpha=0.70,
        weight_method="positive",
        factor_keys=config.active_factor_keys(),
    ))
    
    # Test 2: IC=30
    results_list.append(test_one(
        label="IC30_all5_pos_sm07",
        ic_window=30,
        smooth_alpha=0.70,
        weight_method="positive",
        factor_keys=config.active_factor_keys(),
    ))
    
    # Test 3: IC=45
    results_list.append(test_one(
        label="IC45_all5_pos_sm07",
        ic_window=45,
        smooth_alpha=0.70,
        weight_method="positive",
        factor_keys=config.active_factor_keys(),
    ))
    
    # Test 4: Remove F10 (negative IC)
    results_list.append(test_one(
        label="IC60_noF10_pos_sm07",
        ic_window=60,
        smooth_alpha=0.70,
        weight_method="positive",
        factor_keys=[k for k in config.active_factor_keys() if k != "F10_anti_beta"],
    ))
    
    # Test 5: Softmax weighting
    results_list.append(test_one(
        label="IC60_all5_softmax_sm07",
        ic_window=60,
        smooth_alpha=0.70,
        weight_method="softmax",
        factor_keys=config.active_factor_keys(),
    ))
    
    # Test 6: Lower smooth
    results_list.append(test_one(
        label="IC60_all5_pos_sm05",
        ic_window=60,
        smooth_alpha=0.50,
        weight_method="positive",
        factor_keys=config.active_factor_keys(),
    ))
    
    # Print comparison table
    print(f"\n{'='*80}")
    print(f"  参数敏感性 — 对比表")
    print(f"{'='*80}")
    print(f"  {'配置':<28s} {'Sharpe':>7s} {'年化%':>7s} {'MDD%':>7s} {'Calmar':>7s} {'超额S':>7s} {'胜率%':>6s}")
    print(f"  {'-'*75}")
    for r in results_list:
        name = r['label'][:28]
        print(f"  {name:<28s} {r['sharpe']:>7.3f} {r['ann_ret']:>+6.2f}% "
              f"{r['mdd']:>6.1f}% {r['calmar']:>7.3f} {r['excess_sharpe']:>7.3f} "
              f"{r['win_rate']:>5.1f}%")
    
    # Save
    path = os.path.join(config.OUTPUT_DIR, "param_sweep.json")
    with open(path, "w") as f:
        json.dump(results_list, f, indent=2)
    print(f"\n[保存] → {path}")
    
    # Best config
    best = max(results_list, key=lambda x: x['sharpe'])
    print(f"\n  最佳: {best['label']} (Sharpe={best['sharpe']:.3f}, Ann={best['ann_ret']:+.2f}%)")


if __name__ == "__main__":
    main()
