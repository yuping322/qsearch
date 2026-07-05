#!/usr/bin/env python3
"""
QSearch 因子轮动分析系统 v1.0
扫描全系统所有因子的防御↔攻击模式切换行为
"""

import sys, os, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
OUTPUT_DIR = os.path.join(ROOT, "output", "regime_analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

t0 = time.time()

# ═══════════════════════════════════════════
# Phase 1: ca_composite regime signal
# ═══════════════════════════════════════════
print("=" * 60)
print("Phase 1: ca_composite regime signal")
print("=" * 60)

ca = pd.read_parquet(os.path.join(ROOT, "data", "cross_asset", "cross_asset.parquet"))
ca = ca[['trade_date', 'if_basis_csi500', 'qvix_300', 'pcr_50etf']].copy()
ca = ca[ca['trade_date'] >= '2019-01-01'].copy()

for col in ['if_basis_csi500', 'qvix_300', 'pcr_50etf']:
    mu = ca[col].rolling(20, min_periods=15).mean()
    sd = ca[col].rolling(20, min_periods=15).std().clip(lower=1e-8)
    ca[f'z_{col}'] = (ca[col] - mu) / sd

ca['ca_composite'] = -ca['z_if_basis_csi500'] - ca['z_qvix_300'] - ca['z_pcr_50etf']
ca = ca.dropna(subset=['ca_composite']).reset_index(drop=True)
ca['regime'] = np.where(ca['ca_composite'] > 0, 'panic', np.where(ca['ca_composite'] < 0, 'optimism', 'neutral'))

print(f"  Period: {ca['trade_date'].min()} ~ {ca['trade_date'].max()}")
print(f"  Days: {len(ca)} (panic: {(ca['regime']=='panic').sum()}, optim: {(ca['regime']=='optimism').sum()})")

ca[['trade_date', 'ca_composite', 'regime']].to_parquet(os.path.join(OUTPUT_DIR, "regime_signal.parquet"))

# ═══════════════════════════════════════════
# Phase 2: Load factor data (long format, 4.7M rows)
# ═══════════════════════════════════════════
print("\n" + "=" * 60)
print("Phase 2: Loading factor data + returns")
print("=" * 60)

fdf = pd.read_parquet(os.path.join(ROOT, "output", "research", "factor_data", "all_stocks_factors_5y.parquet"))
factor_cols = [c for c in fdf.columns if c not in ['trade_date', 'stock_code', 'universe']]
print(f"  Factors: {len(factor_cols)}, Rows: {len(fdf):,}")
print(f"  Period: {fdf['trade_date'].min()} ~ {fdf['trade_date'].max()}")

# Load fwd returns (wide → long)
fwd = pd.read_parquet(os.path.join(ROOT, "output", "research", "factor_data", "fwd_ret_1d.parquet"))
print(f"  fwd_ret shape: {fwd.shape}")
fwd = fwd.reset_index().melt(id_vars=['trade_date'], var_name='stock_code', value_name='fwd_ret_1d')
fwd = fwd.dropna(subset=['fwd_ret_1d'])
print(f"  fwd_ret melted: {len(fwd):,}")

# Merge
merged = fdf.merge(fwd, on=['trade_date', 'stock_code'], how='inner')
merged = merged.merge(ca[['trade_date', 'ca_composite', 'regime']], on='trade_date', how='inner')
print(f"  Merged: {len(merged):,}")
print(f"  Period: {merged['trade_date'].min()} ~ {merged['trade_date'].max()}")

# ═══════════════════════════════════════════
# Phase 3: Compute per-date IC for all factors at once
# ═══════════════════════════════════════════
print("\n" + "=" * 60)
print("Phase 3: Computing daily ICs (all factors x all dates)")
print("=" * 60)

date_ic_records = []
dates = sorted(merged['trade_date'].unique())
n_dates = len(dates)
n_factors = len(factor_cols)
print(f"  Processing {n_factors} factors × {n_dates} dates...")

for di, date in enumerate(dates):
    if (di + 1) % 200 == 0:
        elapsed = time.time() - t0
        print(f"    [{di+1}/{n_dates}] date={date.date()} ({elapsed:.0f}s elapsed)")
    
    grp = merged[merged['trade_date'] == date]
    if len(grp) < 30:
        continue
    
    r = grp['fwd_ret_1d'].values
    if np.std(r) < 1e-10:
        continue
    
    # Get regime info
    regime = grp['regime'].iloc[0]
    ca_val = grp['ca_composite'].iloc[0]
    
    for fc in factor_cols:
        f = grp[fc].values
        valid = ~(np.isnan(f) | np.isnan(r))
        if valid.sum() < 30:
            continue
        fv = f[valid]
        rv = r[valid]
        if np.std(fv) < 1e-10 or np.std(rv) < 1e-10:
            continue
        ic, _ = spearmanr(fv, rv)
        date_ic_records.append({
            'trade_date': date, 'factor': fc,
            'ic': ic, 'regime': regime,
            'ca_composite': ca_val, 'n_stocks': valid.sum()
        })

ic_df = pd.DataFrame(date_ic_records)
print(f"  Total IC records: {len(ic_df):,}")
ic_df.to_parquet(os.path.join(OUTPUT_DIR, "daily_ics_all_factors.parquet"))

# ═══════════════════════════════════════════
# Phase 4: Per-factor IC aggregation by regime
# ═══════════════════════════════════════════
print("\n" + "=" * 60)
print("Phase 4: Aggregating IC by regime")
print("=" * 60)

def agg_ic_by_regime(sub):
    """Aggregate IC stats per regime for a single factor"""
    records = []
    for regime_name in ['panic', 'optimism']:
        sub_r = sub[sub['regime'] == regime_name]
        ics = sub_r['ic'].values
        if len(ics) < 20:
            continue
        records.append({
            'regime': regime_name,
            'mean_ic': np.mean(ics),
            'std_ic': np.std(ics),
            'ir': np.mean(ics) / np.std(ics) if np.std(ics) > 1e-6 else 0.0,
            'pos_pct': (ics > 0).mean(),
            'n_days': len(ics),
        })
    return records

results = []
for fname in factor_cols:
    sub = ic_df[ic_df['factor'] == fname]
    records = agg_ic_by_regime(sub)
    if len(records) < 2:  # need both regimes
        continue
    
    panic_stats = next(r for r in records if r['regime'] == 'panic')
    optim_stats = next(r for r in records if r['regime'] == 'optimism')
    
    # Full sample
    full_ics = sub['ic'].values
    full_mean = np.mean(full_ics)
    full_std = np.std(full_ics)
    full_ir = full_mean / full_std if full_std > 1e-6 else 0.0
    
    panic_ic = panic_stats['mean_ic']
    optim_ic = optim_stats['mean_ic']
    ic_diff = panic_ic - optim_ic
    ic_flip = abs(ic_diff)
    
    # Classification logic
    if ic_flip < 0.01:
        cls = 'regime_neutral'
    elif panic_ic > 0 and optim_ic < 0:
        cls = 'mode_switching'
    elif panic_ic > optim_ic and ic_diff > 0.02:
        cls = 'defensive'
    elif optim_ic > panic_ic and ic_diff < -0.02:
        cls = 'offensive'
    elif ic_diff > 0.01:
        cls = 'leaning_defensive'
    elif ic_diff < -0.01:
        cls = 'leaning_offensive'
    else:
        cls = 'weak_bias'
    
    results.append({
        'factor': fname,
        'n_obs': len(sub),
        'full_ic': full_mean,
        'full_ir': full_ir,
        'panic_ic': panic_ic,
        'panic_ir': panic_stats['ir'],
        'panic_pos_pct': panic_stats['pos_pct'],
        'panic_days': panic_stats['n_days'],
        'optimism_ic': optim_ic,
        'optimism_ir': optim_stats['ir'],
        'optimism_pos_pct': optim_stats['pos_pct'],
        'optimism_days': optim_stats['n_days'],
        'ic_diff_panic_minus_optim': ic_diff,
        'ic_flip_magnitude': ic_flip,
        'classification': cls,
    })

regime_df = pd.DataFrame(results).sort_values('ic_flip_magnitude', ascending=False)
regime_df.to_csv(os.path.join(OUTPUT_DIR, "regime_analysis_all_factors.csv"), index=False)

print(f"\n  Factors analyzed: {len(regime_df)}")
print(f"  Top 5 regime-sensitive factors:")
for _, r in regime_df.head(5).iterrows():
    print(f"    {r['factor']:<25s}  panic={r['panic_ic']:+7.4f}  optim={r['optimism_ic']:+7.4f}  diff={r['ic_diff_panic_minus_optim']:+7.4f}  [{r['classification']}]")

# ═══════════════════════════════════════════
# Phase 5: Classification summary
# ═══════════════════════════════════════════
print("\n" + "=" * 60)
print("Phase 5: Classification Summary")
print("=" * 60)

for cls in ['defensive', 'leaning_defensive', 'mode_switching',
            'offensive', 'leaning_offensive', 'regime_neutral', 'weak_bias']:
    sub = regime_df[regime_df['classification'] == cls]
    if len(sub) < 4:
        print(f"\n  {cls.upper()} ({len(sub)}):")
        for _, r in sub.iterrows():
            print(f"    {r['factor']:<25s}  panic={r['panic_ic']:+7.4f}  optim={r['optimism_ic']:+7.4f}")
    else:
        print(f"\n  {cls.upper()} ({len(sub)} factors):")
        print(f"    Best: {sub.iloc[0]['factor']:<25s}  diff={sub.iloc[0]['ic_diff_panic_minus_optim']:+7.4f}")
        print(f"    Top: {', '.join(sub.head(5)['factor'].tolist())}")

# ═══════════════════════════════════════════
# Phase 6: Factor family summary
# ═══════════════════════════════════════════
print("\n" + "=" * 60)
print("Phase 6: Factor Family Summary")
print("=" * 60)

family_map = {
    'mom_': '动量', 'low_vol_': '低波', 'vwap_ratio': 'VWAP',
    'zs_close_': '技术', 'bollinger': '技术',
    'high_pct_': '动量',
    'cov_ret_vol_': '量价协方差', 'cov_vr_': '量价协方差',
    'low_turnover_': '换手率', 'turnover_reverse': '换手率',
    'buy_ratio': '资金流', 'sell_reverse': '资金流',
    'net_inflow_': '资金流', 'neg_buy_lg_vol': '资金流',
    'rzye_': '两融',
    'pe_inv': '价值', 'pb_inv': '价值', 'ps_inv': '价值',
    'market_cap': '市值', 'anti_beta': '抗Beta',
    'ac_': '学术因子', 'short_term_reversal': '反转',
    'high_low_range': '振幅', 'close_position': '日内',
    'volume_ratio_': '量比', 'bias_ratio': '乖离率',
    'amihud_illiq': '非流动性',
}

def classify_family(fname):
    for key, family in family_map.items():
        if key in fname:
            return family
    return '其他'

regime_df['family'] = regime_df['factor'].apply(classify_family)
fs = regime_df.groupby('family').agg(
    n=('factor', 'count'),
    avg_flip=('ic_flip_magnitude', 'mean'),
    max_flip=('ic_flip_magnitude', 'max'),
    n_defense=('classification', lambda x: sum(c.startswith('defensive') or c == 'mode_switching' for c in x)),
    n_offense=('classification', lambda x: sum(c.startswith('offensive') or c == 'mode_switching' for c in x)),
).round(4).sort_values('avg_flip', ascending=False)
print(fs.to_string())

# ═══════════════════════════════════════════
# Phase 7: Rotation catalogue (top rotation factors)
# ═══════════════════════════════════════════
print("\n" + "=" * 60)
print("Phase 7: Factor Rotation Catalogue")
print("=" * 60)

catalogue = regime_df[regime_df['ic_flip_magnitude'] > 0.02].copy()
catalogue['recommendation'] = catalogue['classification'].map({
    'defensive': '恐慌期加仓',
    'leaning_defensive': '恐慌期倾向加仓',
    'mode_switching': '双向轮动',
    'offensive': '乐观期加仓',
    'leaning_offensive': '乐观期倾向加仓',
    'regime_neutral': '全期可用',
    'weak_bias': '弱偏倚',
}).fillna('弱偏倚')

def rotation_note(row):
    if row['classification'] in ['defensive', 'mode_switching']:
        return (f"ca>0时使用 (IC+{row['panic_ic']:.3f}), "
                f"ca<0时回避 (IC{row['optimism_ic']:.3f})")
    elif row['classification'] in ['offensive']:
        return (f"ca<0时使用 (IC{row['optimism_ic']:.3f}), "
                f"ca>0时回避 (IC{row['panic_ic']:.3f})")
    elif abs(row['full_ic']) > 0.015:
        return "全期可用，IC稳定"
    return "IC弱，需观察"

catalogue['rotation_note'] = catalogue.apply(rotation_note, axis=1)
catalogue.to_csv(os.path.join(OUTPUT_DIR, "factor_rotation_catalogue.csv"), index=False)

print(f"  Total rotation-worthy factors: {len(catalogue)}")
print(f"  Defense: {(catalogue['classification'].str.contains('defensive|mode_switching')).sum()}")
print(f"  Offense: {(catalogue['classification'].str.contains('offensive|mode_switching')).sum()}")

print(f"\n  Top 15 Rotation Factors:")
cols = ['factor', 'panic_ic', 'optimism_ic', 'ic_diff_panic_minus_optim', 'classification']
print(catalogue.head(15)[cols].to_string(index=False))

# ═══════════════════════════════════════════
# Final Summary
# ═══════════════════════════════════════════
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"  Total factors analyzed: {len(regime_df)}")
for cls in ['defensive', 'leaning_defensive', 'mode_switching',
            'offensive', 'leaning_offensive', 'regime_neutral', 'weak_bias']:
    cnt = (regime_df['classification'] == cls).sum()
    pct = cnt / len(regime_df) * 100
    print(f"    {cls:25s}: {cnt:3d}  ({pct:.0f}%)")

print(f"\n  Runtime: {time.time()-t0:.0f}s")
print(f"  Output files in: {OUTPUT_DIR}/")
