#!/usr/bin/env python3
"""
V11因子防御↔攻击模式切换分析
分析130+ V11衍生品因子的轮动行为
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

# ─── 1. Load regime signal ───
print("=" * 60)
print("Loading regime signal")
print("=" * 60)

regime = pd.read_parquet(os.path.join(OUTPUT_DIR, "regime_signal.parquet"))
print(f"  Regime signal: {len(regime)} days")

# ─── 2. Load fwd_ret_1d (wide→long) ───
print("\n" + "=" * 60)
print("Loading forward returns")
print("=" * 60)

fwd = pd.read_parquet(os.path.join(ROOT, "output", "research", "factor_data", "fwd_ret_1d.parquet"))
fwd = fwd.reset_index().melt(id_vars=['trade_date'], var_name='stock_code', value_name='fwd_ret_1d')
fwd = fwd.dropna(subset=['fwd_ret_1d'])
print(f"  fwd_ret: {len(fwd):,}")

# ─── 3. Load V11 factors (CSV, chunked) ───
print("\n" + "=" * 60)
print("Loading V11 factors")
print("=" * 60)

v11_path = os.path.join(ROOT, "output", "daily_factors_v11_csi500.csv")
v11_chunks = pd.read_csv(v11_path, chunksize=100000, parse_dates=['trade_date'])

# Get factor columns
first_chunk = next(v11_chunks)
v11_cols = [c for c in first_chunk.columns if c not in ['trade_date', 'stock_code']]
n_v11 = len(v11_cols)
print(f"  V11 factor columns: {n_v11}")

# Re-process all chunks
v11_chunks = pd.read_csv(v11_path, chunksize=100000, parse_dates=['trade_date'])
v11_parts = []
for chunk in v11_chunks:
    v11_parts.append(chunk)
v11_df = pd.concat(v11_parts, ignore_index=True)
print(f"  V11 total rows: {len(v11_df):,}")

# ─── 4. Merge V11 + returns + regime ───
print("\n" + "=" * 60)
print("Merging datasets")
print("=" * 60)

merged = v11_df.merge(fwd, on=['trade_date', 'stock_code'], how='inner')
merged = merged.merge(regime, on='trade_date', how='inner')
print(f"  Merged: {len(merged):,}")

# ─── 5. Batch compute daily ICs for ALL V11 factors ───
print("\n" + "=" * 60)
print("Computing daily ICs (all V11 factors × all dates)")
print("=" * 60)

dates = sorted(merged['trade_date'].unique())
print(f"  {n_v11} factors × {len(dates)} dates")

date_ic_records = []
for di, date in enumerate(dates):
    if (di + 1) % 200 == 0:
        elapsed = time.time() - t0
        print(f"    [{di+1}/{len(dates)}] date={date.date()} ({elapsed:.0f}s)")
    
    grp = merged[merged['trade_date'] == date]
    if len(grp) < 30:
        continue
    
    r = grp['fwd_ret_1d'].values
    if np.std(r) < 1e-10:
        continue
    
    regime_name = grp['regime'].iloc[0]
    ca_val = grp['ca_composite'].iloc[0]
    
    for fc in v11_cols:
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
            'ic': ic, 'regime': regime_name,
            'ca_composite': ca_val, 'n_stocks': valid.sum()
        })

ic_df = pd.DataFrame(date_ic_records)
print(f"\n  Total IC records: {len(ic_df):,}")
ic_df.to_parquet(os.path.join(OUTPUT_DIR, "v11_daily_ics.parquet"))

# ─── 6. Per-factor aggregation by regime ───
print("\n" + "=" * 60)
print("Aggregating IC by regime")
print("=" * 60)

results = []
for fname in v11_cols:
    sub = ic_df[ic_df['factor'] == fname]
    
    panic_sub = sub[sub['regime'] == 'panic']
    optim_sub = sub[sub['regime'] == 'optimism']
    
    if len(panic_sub) < 10 or len(optim_sub) < 10:
        continue
    
    def ic_stats(s):
        ics = s['ic'].values
        return {
            'ic': np.mean(ics),
            'std': np.std(ics),
            'ir': np.mean(ics) / np.std(ics) if np.std(ics) > 1e-6 else 0.0,
            'pos_pct': (ics > 0).mean(),
            'n_days': len(ics),
        }
    
    panic_stats = ic_stats(panic_sub)
    optim_stats = ic_stats(optim_sub)
    
    full_ics = sub['ic'].values
    full_mean = np.mean(full_ics)
    full_std = np.std(full_ics)
    
    panic_ic = panic_stats['ic']
    optim_ic = optim_stats['ic']
    ic_diff = panic_ic - optim_ic
    ic_flip = abs(ic_diff)
    
    # Classification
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
        'factor': fname, 'n_obs': len(sub),
        'full_ic': full_mean, 'full_ir': full_mean / full_std if full_std > 1e-6 else 0.0,
        'panic_ic': panic_ic, 'panic_ir': panic_stats['ir'],
        'panic_pos_pct': panic_stats['pos_pct'], 'panic_days': panic_stats['n_days'],
        'optimism_ic': optim_ic, 'optimism_ir': optim_stats['ir'],
        'optimism_pos_pct': optim_stats['pos_pct'], 'optimism_days': optim_stats['n_days'],
        'ic_diff_panic_minus_optim': ic_diff,
        'ic_flip_magnitude': ic_flip,
        'classification': cls,
    })

regime_df = pd.DataFrame(results).sort_values('ic_flip_magnitude', ascending=False)
regime_df.to_csv(os.path.join(OUTPUT_DIR, "v11_regime_analysis.csv"), index=False)

print(f"\n  V11 factors analyzed: {len(regime_df)}")

# ─── 7. Classification summary ───
print("\n  Classification:")
for cls in ['defensive', 'leaning_defensive', 'mode_switching',
            'offensive', 'leaning_offensive', 'regime_neutral', 'weak_bias']:
    cnt = (regime_df['classification'] == cls).sum()
    print(f"    {cls:25s}: {cnt:3d}")

# ─── 8. Summary by ensemble type ───
print("\n  Top 20 by regime-flip magnitude:")
top20 = regime_df.head(20)
for _, r in top20.iterrows():
    print(f"    {r['factor']:<35s}  panic={r['panic_ic']:+7.4f}  optim={r['optimism_ic']:+7.4f}  "
          f"diff={r['ic_diff_panic_minus_optim']:+7.4f}  [{r['classification'][:15]}]")

# ─── 9. Focus on ensemble factors ───
ens_cols = [c for c in v11_cols if 'ens_' in c]
print(f"\n  Ensemble factors ({len(ens_cols)}):")
ens_df = regime_df[regime_df['factor'].isin(ens_cols)].sort_values('ic_flip_magnitude', ascending=False)
for _, r in ens_df.iterrows():
    print(f"    {r['factor']:<25s}  panic={r['panic_ic']:+7.4f}  optim={r['optimism_ic']:+7.4f}  "
          f"diff={r['ic_diff_panic_minus_optim']:+7.4f}  [{r['classification'][:15]}]")

# ─── 10. Save rotation catalogue ───
catalogue_v11 = regime_df[regime_df['ic_flip_magnitude'] > 0.02].copy()
catalogue_v11.to_csv(os.path.join(OUTPUT_DIR, "v11_rotation_catalogue.csv"), index=False)
print(f"\n  V11 rotation catalogue: {len(catalogue_v11)} factors with |diff|>0.02")

# ─── 11. Top defense vs offense factors ───
print(f"\n  Top 5 DEFENSE factors (best in panic):")
defense = regime_df[
    (regime_df['classification'].isin(['defensive', 'leaning_defensive', 'mode_switching'])) &
    (regime_df['panic_ic'] > 0)
].sort_values('panic_ic', ascending=False).head(5)
for _, r in defense.iterrows():
    print(f"    {r['factor']:<35s}  panic={r['panic_ic']:+7.4f}  optim={r['optimism_ic']:+7.4f}")

print(f"\n  Top 5 OFFENSE factors (best in optimism):")
offense = regime_df[
    (regime_df['classification'].isin(['offensive', 'leaning_offensive', 'mode_switching'])) &
    (regime_df['optimism_ic'] > 0)
].sort_values('optimism_ic', ascending=False).head(5)
for _, r in offense.iterrows():
    print(f"    {r['factor']:<35s}  panic={r['panic_ic']:+7.4f}  optim={r['optimism_ic']:+7.4f}")

print(f"\n  Runtime: {time.time()-t0:.0f}s")
