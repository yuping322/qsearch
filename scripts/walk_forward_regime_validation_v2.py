#!/usr/bin/env python3
"""
QSearch Walk-Forward Regime Validation v2
使用正确的长格式V11日度IC数据，进行跨窗口稳定性验证

Usage:
    python scripts/walk_forward_regime_validation_v2.py
"""
import argparse, os, sys, time, warnings
from datetime import datetime, timedelta
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output" / "regime_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    t0 = time.time()
    print("=" * 70)
    print("QSearch Walk-Forward Regime Validation v2")
    print("=" * 70)
    
    # ─── 1. 加载V11日度IC (长格式) ───
    v11 = pd.read_parquet(OUTPUT_DIR / "v11_daily_ics.parquet")
    v11['trade_date'] = pd.to_datetime(v11['trade_date'])
    print(f"  V11 daily ICs: {len(v11):,} rows, {v11['factor'].nunique():,} factors")
    print(f"  Period: {v11['trade_date'].min().date()} ~ {v11['trade_date'].max().date()}")
    
    # ─── 2. Walk-forward windows ───
    dates = sorted(v11['trade_date'].unique())
    min_date, max_date = dates[0], dates[-1]
    
    windows = []
    for start_yr in range(min_date.year, max_date.year - 1):
        w_start = pd.Timestamp(f'{start_yr}-01-01')
        w_end = pd.Timestamp(f'{start_yr+2}-12-31')
        if w_start >= max_date: break
        windows.append((w_start, w_end))
    
    print(f"  Walk-forward windows: {len(windows)}")
    for s, e in windows:
        print(f"    {s.year}-{e.year}")
    
    # ─── 3. 关注因子列表 ───
    rotation_factors = [
        'v11_pure_lowvol20', 'v11_pure_strev1', 'v11_pure_mom20',
        'v11_ens_sign_all', 'v11_ens_sign20', 'v11_ens_pca1', 'v11_ens_decorr',
        'v11_bc_beta_d_if_basis_60_lowvol20', 'v11_bc_beta_d_hv_iv_spread_60_strev1',
        'v11_bc_beta_d_pcr_50etf_60_lowvol20',
        'v11_bzc_beta_z_pcr_50etf_60_lowvol20', 'v11_bzc_beta_z_if_basis_60_lowvol20',
        'v11_bc_beta_d_qvix_300_60_strev1', 'v11_bc_beta_d_qvix_50_60_strev1',
    ]
    rotation_factors = [f for f in rotation_factors if f in v11['factor'].unique()]
    print(f"  Rotation candidates: {len(rotation_factors)}")
    
    # ─── 4. 每个窗口计算regime-split IC ───
    all_windows = []
    
    for w_idx, (w_start, w_end) in enumerate(windows):
        w_dates = v11[(v11['trade_date'] >= w_start) & (v11['trade_date'] <= w_end)]
        regimes = w_dates[['trade_date', 'regime']].drop_duplicates('trade_date')
        n_panic = (regimes['regime'] == 'panic').sum()
        n_optim = (regimes['regime'] == 'optimism').sum()
        
        print(f"\n  Window {w_idx+1}: {w_start.year}-{w_end.year}  [panic={n_panic}, optim={n_optim}]")
        
        win_data = {'window': f'{w_start.year}-{w_end.year}', 
                     'start': str(w_start.date()), 'end': str(w_end.date()),
                     'panic_days': n_panic, 'optim_days': n_optim}
        
        for fname in rotation_factors:
            f_ics = w_dates[w_dates['factor'] == fname]
            if len(f_ics) < 30:
                continue
            
            for regime_name in ['panic', 'optimism']:
                r_ics = f_ics[f_ics['regime'] == regime_name]['ic'].dropna()
                if len(r_ics) < 10:
                    continue
                key = f'{fname}_{regime_name}'
                win_data[f'{key}_ic'] = r_ics.mean()
                win_data[f'{key}_std'] = r_ics.std()
                win_data[f'{key}_n'] = len(r_ics)
                win_data[f'{key}_pos_pct'] = (r_ics > 0).mean()
        
        all_windows.append(win_data)
    
    result_df = pd.DataFrame(all_windows)
    result_path = OUTPUT_DIR / "walk_forward_validation_v2.csv"
    result_df.to_csv(result_path, index=False)
    print(f"\n  Saved: {result_path}")
    
    # ─── 5. 稳定性分析 ───
    print(f"\n{'='*70}")
    print(f"  因子跨窗口稳定性分析")
    print(f"{'='*70}")
    
    ic_cols = [c for c in result_df.columns if '_ic' in c and c.count('_') >= 2]
    results_list = []
    
    for col in sorted(ic_cols):
        vals = result_df[col].dropna()
        if len(vals) < 2:
            continue
        
        # Extract factor name and regime
        parts = col.rsplit('_', 1)
        if len(parts) != 2:
            continue
        regime = parts[1]  # 'panic' or 'optimism'
        factor = col.replace(f'_{regime}_ic', '').replace(f'_{regime}_ic', '')
        
        mean_ic = vals.mean()
        std_ic = vals.std()
        t_stat = mean_ic / std_ic * np.sqrt(len(vals)) if std_ic > 0 else 0
        sign_stable = (vals > 0).sum() / len(vals)
        
        # Quality assessment
        if abs(mean_ic) > 0.015 and sign_stable > 0.80:
            q = '★★★'
        elif abs(mean_ic) > 0.010 and sign_stable > 0.70:
            q = '★★'
        elif abs(mean_ic) > 0.005 and sign_stable > 0.60:
            q = '★'
        else:
            q = '·'
        
        results_list.append({
            'factor': factor, 'regime': regime,
            'mean_ic': mean_ic, 'std_ic': std_ic,
            't_stat': t_stat, 'sign_stable': sign_stable,
            'quality': q, 'n_windows': len(vals),
        })
    
    stable_df = pd.DataFrame(results_list)
    stable_df = stable_df.sort_values(['regime', 'mean_ic'], ascending=[True, False])
    
    print(f"\n  恐慌期稳定性 Top:")
    for _, r in stable_df[stable_df['regime'] == 'panic'].head(8).iterrows():
        print(f"    {r['quality']} {r['factor']:45s} mean_ic={r['mean_ic']:+.4f} "
              f"sign_stable={r['sign_stable']:.0%} [n={int(r['n_windows'])}]")
    
    print(f"\n  乐观期稳定性 Top:")
    for _, r in stable_df[stable_df['regime'] == 'optimism'].head(8).iterrows():
        print(f"    {r['quality']} {r['factor']:45s} mean_ic={r['mean_ic']:+.4f} "
              f"sign_stable={r['sign_stable']:.0%} [n={int(r['n_windows'])}]")
    
    stable_df.to_csv(OUTPUT_DIR / "walk_forward_factor_stability.csv", index=False)
    print(f"\n  Saved stability: {OUTPUT_DIR / 'walk_forward_factor_stability.csv'}")
    print(f"  Total time: {time.time()-t0:.0f}s")

if __name__ == '__main__':
    main()
