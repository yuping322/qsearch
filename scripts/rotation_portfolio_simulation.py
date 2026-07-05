#!/usr/bin/env python3
"""
QSearch Rotation Portfolio Simulation v1.0
基于ca_composite信号在防御/攻击因子之间切换的回测

核心逻辑：
  ca_composite > 0.5  → 恐慌权重：防御因子(低波动) +30%
  ca_composite < -0.5 → 乐观权重：攻击因子(动量/反转) +30%
  其他 → 中性权重：全ensemble满配

比较基准：等权持有所有因子（静态策略）

Usage:
    python scripts/rotation_portfolio_simulation.py
    python scripts/rotation_portfolio_simulation.py --output output/rotation_simulation
"""
import argparse, json, os, sys, time, warnings
from pathlib import Path
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output" / "rotation_simulation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_regime_and_factors() -> tuple:
    """加载regime信号和V11因子日度数据"""
    # Regime信号
    ca = pd.read_parquet(ROOT / "output" / "regime_analysis" / "regime_signal.parquet")
    
    # V11 因子日度IC
    v11_ics = pd.read_parquet(ROOT / "output" / "regime_analysis" / "v11_daily_ics.parquet")
    
    return ca, v11_ics

def build_rotation_portfolio(ca: pd.DataFrame, v11_ics: pd.DataFrame) -> dict:
    """构建轮动组合并回测"""
    results = {}
    
    # ═══ 定义因子集合 ═══
    all_ensembles = [c for c in v11_ics.index if 'ens' in c or 'mega' in c or 'strong' in c]
    defensive_factors = [
        'v11_pure_lowvol20', 'v11_bc_beta_d_if_basis_60_lowvol20',
        'v11_bc_beta_d_pcr_50etf_60_lowvol20', 'v11_nl_if_basis_lowvol20',
        'v11_bzc_beta_z_if_basis_60_lowvol20', 'v11_bzc_beta_z_pcr_50etf_60_lowvol20',
    ]
    offensive_factors = [
        'v11_pure_strev1', 'v11_bc_beta_d_hv_iv_spread_60_strev1',
        'v11_bc_beta_d_qvix_300_60_strev1', 'v11_bc_beta_d_qvix_50_60_strev1',
    ]
    
    # 只保留在数据中存在的因子
    defensive_factors = [f for f in defensive_factors if f in v11_ics.index]
    offensive_factors = [f for f in offensive_factors if f in v11_ics.index]
    
    print(f"  Defensive factors: {len(defensive_factors)}")
    print(f"  Offensive factors: {len(offensive_factors)}")
    print(f"  Ensembles: {len(all_ensembles)}")
    
    # ═══ 合并dates ═══
    dates = sorted(set(ca['trade_date'].values) & set(v11_ics.columns))
    dates = [pd.Timestamp(d) for d in dates]
    print(f"  Trading dates: {len(dates)}")
    
    # ═══ 策略1: 静态等权Ensemble ═══
    print("\n  Strategy 1: Static Ensemble (baseline)")
    static_ics = []
    for dt in dates:
        day_ics = [v11_ics.loc[f, dt] for f in all_ensembles 
                   if f in v11_ics.index and dt in v11_ics.columns 
                   and not pd.isna(v11_ics.loc[f, dt])]
        static_ics.append(np.mean(day_ics) if day_ics else 0)
    static_ics = np.array(static_ics)
    
    ir_static = np.mean(static_ics) / np.std(static_ics) * np.sqrt(252) if np.std(static_ics) > 0 else 0
    results['static_ensemble'] = {
        'mean_ic': round(float(np.mean(static_ics)), 5),
        'std_ic': round(float(np.std(static_ics)), 5),
        'ir': round(float(ir_static), 4),
        'pos_pct': round(float((static_ics > 0).sum() / len(static_ics)), 4),
    }
    
    # ═══ 策略2: 动态权重切换 ═══
    print("  Strategy 2: Regime-Rotation (adaptive weights)")
    rotation_ics = []
    defensive_weight, offensive_weight, ensemble_weight = 0.30, 0.30, 0.40
    
    for dt in dates:
        ca_row = ca[ca['trade_date'] == dt]
        if ca_row.empty:
            rotation_ics.append(0)
            continue
        
        ca_val = ca_row['ca_composite'].values[0]
        regime = ca_row['regime'].values[0]
        
        # 根据ca_composite动态调整权重
        if ca_val > 0.5:  # 深度恐慌 → 偏防御
            dw, ow, ew = defensive_weight + 0.20, offensive_weight - 0.20, ensemble_weight
        elif ca_val < -0.5:  # 深度乐观 → 偏攻击
            dw, ow, ew = defensive_weight - 0.20, offensive_weight + 0.20, ensemble_weight
        elif ca_val > 0.2:  # 轻度恐慌
            dw, ow, ew = defensive_weight + 0.10, offensive_weight - 0.10, ensemble_weight
        elif ca_val < -0.2:  # 轻度乐观
            dw, ow, ew = defensive_weight - 0.10, offensive_weight + 0.10, ensemble_weight
        else:  # 中性
            dw, ow, ew = defensive_weight, offensive_weight, ensemble_weight
        
        # 防御因子IC
        d_vals = [v11_ics.loc[f, dt] for f in defensive_factors 
                  if f in v11_ics.index and not pd.isna(v11_ics.loc[f, dt])]
        o_vals = [v11_ics.loc[f, dt] for f in offensive_factors 
                  if f in v11_ics.index and not pd.isna(v11_ics.loc[f, dt])]
        e_vals = [v11_ics.loc[f, dt] for f in all_ensembles 
                  if f in v11_ics.index and not pd.isna(v11_ics.loc[f, dt])]
        
        d_mean = np.mean(d_vals) if d_vals else 0
        o_mean = np.mean(o_vals) if o_vals else 0
        e_mean = np.mean(e_vals) if e_vals else 0
        
        rotation_ic = dw * d_mean + ow * o_mean + ew * e_mean
        rotation_ics.append(rotation_ic)
    
    rotation_ics = np.array(rotation_ics)
    ir_rotation = np.mean(rotation_ics) / np.std(rotation_ics) * np.sqrt(252) if np.std(rotation_ics) > 0 else 0
    results['rotation_ensemble'] = {
        'mean_ic': round(float(np.mean(rotation_ics)), 5),
        'std_ic': round(float(np.std(rotation_ics)), 5),
        'ir': round(float(ir_rotation), 4),
        'pos_pct': round(float((rotation_ics > 0).sum() / len(rotation_ics)), 4),
    }
    
    # ═══ 策略3: 极端切换（只用防御或攻击因子，不混合ensemble） ═══
    print("  Strategy 3: Pure Rotation (defensive-only or offensive-only)")
    pure_rotation_ics = []
    for dt in dates:
        ca_val = ca[ca['trade_date'] == dt]['ca_composite'].values
        if not ca_val:
            pure_rotation_ics.append(0)
            continue
        ca_val = ca_val[0]
        
        if ca_val > 0.3:
            vals = [v11_ics.loc[f, dt] for f in defensive_factors 
                    if f in v11_ics.index and not pd.isna(v11_ics.loc[f, dt])]
        elif ca_val < -0.3:
            vals = [v11_ics.loc[f, dt] for f in offensive_factors 
                    if f in v11_ics.index and not pd.isna(v11_ics.loc[f, dt])]
        else:
            vals = [v11_ics.loc[f, dt] for f in all_ensembles 
                    if f in v11_ics.index and not pd.isna(v11_ics.loc[f, dt])]
        
        pure_rotation_ics.append(np.mean(vals) if vals else 0)
    
    pure_rotation_ics = np.array(pure_rotation_ics)
    ir_pure = np.mean(pure_rotation_ics) / np.std(pure_rotation_ics) * np.sqrt(252) if np.std(pure_rotation_ics) > 0 else 0
    results['pure_rotation'] = {
        'mean_ic': round(float(np.mean(pure_rotation_ics)), 5),
        'std_ic': round(float(np.std(pure_rotation_ics)), 5),
        'ir': round(float(ir_pure), 4),
        'pos_pct': round(float((pure_rotation_ics > 0).sum() / len(pure_rotation_ics)), 4),
    }
    
    # ═══ 策略4: 仅使用 basis_regime_lowvol ═══
    print("  Strategy 4: basis_regime_lowvol standalone")
    brl = pd.read_csv(ROOT / "output" / "regime_analysis" / "derivatives_regime_analysis.csv")
    brl_row = brl[brl['factor'] == 'basis_regime_lowvol']
    if not brl_row.empty:
        results['basis_regime_lowvol'] = {
            'mean_ic': round(float(brl_row.iloc[0].get('full_ic', 0)), 5),
            'panic_ic': round(float(brl_row.iloc[0].get('panic_ic', 0)), 5),
            'optimism_ic': round(float(brl_row.iloc[0].get('optimism_ic', 0)), 5),
            'ic_flip': round(float(brl_row.iloc[0].get('ic_flip', 0)), 5),
        }
    
    return results

def print_results(results: dict):
    """打印回测结果"""
    print(f"\n{'='*70}")
    print(f"  因子轮动组合模拟结果")
    print(f"{'='*70}")
    
    strategies = ['static_ensemble', 'rotation_ensemble', 'pure_rotation', 'basis_regime_lowvol']
    headers = ['策略', 'Mean IC', 'Std IC', 'IR(年化)', '正IC%']
    print(f"  {'Strategy':30s} {'Mean IC':>8s} {'Std IC':>8s} {'IR':>8s} {'Pos%':>6s}")
    print(f"  {'-'*60}")
    
    for s in strategies:
        if s not in results:
            continue
        r = results[s]
        name_map = {
            'static_ensemble': 'Static Ensemble (baseline)',
            'rotation_ensemble': 'Regime-Rotation Ensemble',
            'pure_rotation': 'Pure Rotation (DEF/OFF/ENS)',
            'basis_regime_lowvol': 'basis_regime_lowvol (standalone)',
        }
        name = name_map.get(s, s)
        
        if 'panic_ic' in r:
            print(f"  {name:30s}  (衍生产品: panic={r['panic_ic']:+.4f}, optim={r['optimism_ic']:+.4f}, flip={r['ic_flip']:.4f})")
        else:
            print(f"  {name:30s} {r['mean_ic']:8.4f} {r['std_ic']:8.4f} {r['ir']:8.2f} {r['pos_pct']:6.0%}")
    
    print(f"\n  {'='*70}")
    print(f"  结论:")
    static = results.get('static_ensemble', {})
    rotation = results.get('rotation_ensemble', {})
    if static and rotation:
        improvement = (rotation['ir'] - static['ir']) / abs(static['ir']) * 100 if static['ir'] != 0 else 0
        print(f"    Rotation IR ({rotation['ir']:.2f}) vs Static IR ({static['ir']:.2f}): {improvement:+.1f}%")
        if improvement > 5:
            print(f"    → 轮动策略有效提升风险调整后收益")
        else:
            print(f"    → 轮动增益有限（可能因为ensemble本身就足够稳健）")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(OUTPUT_DIR))
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    t0 = time.time()
    print("=" * 70)
    print("QSearch Rotation Portfolio Simulation v1.0")
    print("=" * 70)
    
    ca, v11_ics = load_regime_and_factors()
    print(f"\n  Regime data: {len(ca)} days")
    print(f"  V11 IC panel: {v11_ics.shape[0]} factors x {v11_ics.shape[1]} dates")
    
    results = build_rotation_portfolio(ca, v11_ics)
    print_results(results)
    
    # 保存结果
    with open(output_dir / "rotation_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n  Saved: {output_dir / 'rotation_results.json'}")
    print(f"  Time: {time.time()-t0:.1f}s")

if __name__ == '__main__':
    main()
