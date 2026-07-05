#!/usr/bin/env python3
"""
QSearch Walk-Forward Regime Validation
验证轮动因子在不同时间窗口下是否稳定：分年度+2年滚动窗口
检查 basis_regime_lowvol 和其他rotation因子的模式切换是否持续存在

Usage:
    python scripts/walk_forward_regime_validation.py
    python scripts/walk_forward_regime_validation.py --window 2 --step 1
"""
import argparse, os, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from datetime import datetime; import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output" / "regime_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--window', type=int, default=2, help='滚动窗口年数')
    parser.add_argument('--step', type=int, default=1, help='滚动步长年数')
    args = parser.parse_args()
    
    t0 = time.time()
    print("=" * 70)
    print("QSearch Walk-Forward Regime Validation")
    print(f"  Window={args.window}yr  Step={args.step}yr")
    print("=" * 70)
    
    # ─── 1. 加载regime信号 ───
    ca = pd.read_parquet(OUTPUT_DIR / "regime_signal.parquet")
    
    # ─── 2. 加载V11因子IC (已有日度IC数据) ───
    v11_ics = pd.read_parquet(OUTPUT_DIR / "v11_daily_ics.parquet")
    
    # ─── 3. 加载core 46因子IC ───
    core_ics = pd.read_parquet(OUTPUT_DIR / "daily_ics_all_factors.parquet")
    
    print(f"  V11 daily ICs: {v11_ics.shape} (factors x dates)")
    print(f"  Core daily ICs: {core_ics.shape} (factors x dates)")
    
    # ─── 4. Walk-forward windows ───
    dates = sorted(ca['trade_date'].unique())
    min_date = pd.Timestamp('2021-01-01')
    max_date = pd.Timestamp('2026-06-18')
    
    windows = []
    current = min_date
    while current + pd.Timedelta(days=int(args.window*365)) <= max_date:
        end = current + pd.Timedelta(days=int(args.window*365))
        windows.append((current, end))
        current += pd.Timedelta(days=int(args.step*365))
    
    # ─── 重点关注因子列表 ───
    # 从已有分析结果中提取的rotation候选因子
    rotation_factors = [
        # 从衍生品分析中选取
        'basis_regime_lowvol',
        'basis_lowvol_ic', 'basis_vol_ic', 'basis_mom_rk_ic',
        'hv_iv_lowvol', 'iv_regime_lowvol',
        'bias_spread_lowvol', 'basis_mom_ic',
        # 从V11中选取
        'v11_ens_sign_all', 'v11_pure_lowvol20', 'v11_pure_strev1',
        'v11_bc_beta_d_if_basis_60_lowvol20', 'v11_bc_beta_d_hv_iv_spread_60_strev1',
        'v11_bzc_beta_z_pcr_50etf_60_lowvol20',
        # 从core 46中选取
        'ac_fscore', 'net_inflow_5', 'mom_5',
    ]
    
    print(f"\n  Walk-forward windows: {len(windows)}")
    print(f"  Rotation candidates: {len(rotation_factors)}")
    
    # ─── 5. 每个窗口计算regime-split IC ───
    all_results = []
    
    for w_idx, (w_start, w_end) in enumerate(windows):
        w_mid = w_start + (w_end - w_start) / 2
        w_label = f"{w_start.year}-{w_end.year}"
        print(f"\n  Window {w_idx+1}/{len(windows)}: {w_label}", end=' ')
        
        # window内的regime标签
        w_ca = ca[(ca['trade_date'] >= w_start) & (ca['trade_date'] <= w_end)]
        w_panic = (w_ca['regime'] == 'panic').sum()
        w_optim = (w_ca['regime'] == 'optimism').sum()
        print(f"[panic={w_panic}, optim={w_optim}]")
        
        window_results = {'window': w_label, 'start': str(w_start.date()), 'end': str(w_end.date()),
                          'panic_days': w_panic, 'optim_days': w_optim}
        
        # V11 衍生品因子
        w_v11_dates = [d for d in v11_ics.columns if isinstance(d, (pd.Timestamp, datetime))
                       and w_start <= d <= w_end]
        if w_v11_dates:
            w_v11 = v11_ics[w_v11_dates].T
            w_v11_regime = w_ca.set_index('trade_date').loc[w_v11_dates, 'regime']
            
            for fname in rotation_factors:
                if fname not in w_v11.columns:
                    continue
                for regime_name in ['panic', 'optimism']:
                    r_dates = w_v11_regime[w_v11_regime == regime_name].index
                    r_ics = w_v11.loc[r_dates, fname].dropna()
                    if len(r_ics) < 10:
                        continue
                    window_results[f'{fname}_{regime_name}_ic'] = r_ics.mean()
                    window_results[f'{fname}_{regime_name}_std'] = r_ics.std()
                    window_results[f'{fname}_{regime_name}_n'] = len(r_ics)
        
        all_results.append(window_results)
    
    # ─── 6. 整理结果 ───
    result_df = pd.DataFrame(all_results)
    result_path = OUTPUT_DIR / "walk_forward_validation.csv"
    result_df.to_csv(result_path, index=False)
    print(f"\n  Saved: {result_path}")
    
    # ─── 7. 稳定性分析 ───
    print(f"\n{'='*70}")
    print(f"  稳定性分析（跨窗口因子IC变异性）")
    print(f"{'='*70}")
    
    ic_cols = [c for c in result_df.columns if c.endswith('_ic')]
    for col in ic_cols:
        vals = result_df[col].dropna()
        if len(vals) < 2:
            continue
        mean_val = vals.mean()
        std_val = vals.std()
        sign_stability = (vals > 0).sum() / len(vals) if mean_val > 0 else (vals < 0).sum() / len(vals)
        t_stat = mean_val / std_val * np.sqrt(len(vals)) if std_val > 0 else 0
        
        fname = col.replace('_panic_ic', '').replace('_optimism_ic', '')
        regime = 'panic' if 'panic' in col else 'optimism'
        
        if abs(mean_val) > 0.005 and sign_stability > 0.70:
            marker = '✓'
        elif abs(mean_val) > 0.005 and sign_stability > 0.60:
            marker = '~'
        else:
            marker = '✗'
        
        print(f"  {marker} {fname:<40s} [{regime}] mean={mean_val:+.4f} std={std_val:.4f} "
              f"sign_stable={sign_stability:.0%} t={t_stat:.1f}")
    
    print(f"\n  Total time: {time.time()-t0:.0f}s")

if __name__ == '__main__':
    main()
