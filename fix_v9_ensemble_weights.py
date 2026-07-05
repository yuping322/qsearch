#!/usr/bin/env python3
"""
Fix v9 ensemble columns in the panel to use signed IC weights instead of abs(IC).

Bug: weighted_ensemble and strong/mega ensembles used abs(IC) as weights,
meaning negative-IC factors contributed positively instead of being shorted.

Fix: Use signed IC normalized by sum(|IC|): w_i = IC_i / sum(|IC_j|)
"""
import numpy as np, pandas as pd, time, json, shutil, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

BASE = '/Users/yuping/Downloads/git/qsearch'
OUTPUT = f'{BASE}/output'
T0 = time.time()

print("=" * 70)
print("V9 Ensemble 修复 — 使用 signed IC 权重 (非 abs(IC))")
print("=" * 70)

# 1. Load the fixed panel
print("\n[1] 加载已修复的 panel...")
panel = pd.read_parquet(f'{OUTPUT}/panel_with_returns_v9.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)
print(f"  {len(panel):,} rows, {panel['trade_date'].nunique()} dates, {panel['stock_code'].nunique()} stocks")

# 2. Load IC estimates
print("\n[2] 加载 IC 估计值...")
with open(f'{OUTPUT}/corrected_v9_factor_ic.json') as f:
    ic_data = json.load(f)
ics = {k: v['IC'] if isinstance(v, dict) and v.get('IC') is not None else 0.0 for k, v in ic_data.items()}
# Also handle flat format
with open(f'{OUTPUT}/comprehensive_fixed_results.json') as f:
    comp = json.load(f)
pure_ic = comp.get('pure_ic', {})
for k, v in pure_ic.items():
    ics[k] = v if v is not None else 0.0

# Print the IC values
factor_names = sorted([c for c in panel.columns if c.startswith('v9_pure_') 
                       or c.startswith('v9_ca_') or c.startswith('v9_ca3_')
                       or c.startswith('v9_comp_') or c.startswith('v9_nl_')
                       or c.startswith('v9_rr_') or c.startswith('v9_hyb_')])
print(f"  Loaded ICs for {len(ics)} factors")

# Categorize factors
pure_names = [n for n in factor_names if n.startswith('v9_pure_')]
ca_names = [n for n in factor_names if n.startswith('v9_ca_') or n.startswith('v9_ca3_')
            or n.startswith('v9_comp_') or n.startswith('v9_nl_')
            or n.startswith('v9_rr_') or n.startswith('v9_hyb_')]

def weighted_ensemble_signed(names, label):
    """Build ensemble using signed IC / sum(|IC|) weights."""
    pos = [(n, ics.get(n, 0)) for n in names]
    pos = [(n, w) for n, w in pos if abs(w) > 0.001]
    pos.sort(key=lambda x: abs(x[1]), reverse=True)
    total_abs = sum(abs(w) for _, w in pos)
    if total_abs < 1e-10:
        print(f"    {label}: 跳过 (无有效因子)")
        return
    result = pd.Series(0.0, index=panel.index)
    weights_log = []
    for n, w in pos:
        s = panel[n].fillna(0)
        z = (s - s.mean()) / s.std(ddof=0)
        nw = w / total_abs
        result += z * nw
        weights_log.append((n, w, nw))
    panel[label] = result
    # Print weights
    print(f"    {label}: {len(pos)} factors, sum|IC|={total_abs:.4f}")
    for n, raw_w, norm_w in weights_log[:8]:
        print(f"      {n:40s} IC={raw_w:+.4f}  weight={norm_w:+.4f}")
    if len(weights_log) > 8:
        print(f"      ... and {len(weights_log)-8} more")

# 3. Rebuild ensembles
print("\n[3] 重建 Ensembles (signed IC)...")

# Pure stock ensemble
weighted_ensemble_signed(pure_names, "v9_ensemble_stock")

# CA ensemble
weighted_ensemble_signed(ca_names, "v9_ensemble_ca")

# All factors ensemble
weighted_ensemble_signed(factor_names, "v9_ensemble_all")

# Top 10 by |IC| for strong and mega
all_pos = [(n, ics.get(n, 0)) for n in factor_names]
all_pos_abs = [(n, abs(ics.get(n, 0))) for n in factor_names]
all_pos_abs.sort(key=lambda x: x[1], reverse=True)
top10 = [n for n, w in all_pos_abs if w > 0.001][:10]

print(f"\n    Top 10 factors by |IC|:")
for n, w in all_pos_abs[:15]:
    dir_mark = "↑" if ics.get(n, 0) > 0 else "↓"
    print(f"      {n:40s} |IC|={w:.4f}  IC={ics.get(n, 0):+.4f} {dir_mark}")

# Strong ensemble: top 10 with signed IC weights
top10_weights = {n: ics.get(n, 0) for n in top10}
tw = sum(abs(w) for w in top10_weights.values())
if tw > 1e-10:
    strong = pd.Series(0.0, index=panel.index)
    print(f"\n    v9_strong_ensemble (top 10, sum(|IC|)={tw:.4f}):")
    for n in top10:
        s = panel[n].fillna(0)
        z = (s - s.mean()) / s.std(ddof=0)
        nw = ics.get(n, 0) / tw
        strong += z * nw
        print(f"      {n:40s} weight={nw:+.4f}")
    panel["v9_strong_ensemble"] = strong
else:
    print("    v9_strong_ensemble: 跳过")

# Mega ensemble: top 5 with signed IC weights
top5 = top10[:5]
t5w = sum(abs(ics.get(n, 0)) for n in top5)
if t5w > 1e-10:
    mega = pd.Series(0.0, index=panel.index)
    print(f"\n    v9_mega_ensemble (top 5, sum(|IC|)={t5w:.4f}):")
    for n in top5:
        s = panel[n].fillna(0)
        z = (s - s.mean()) / s.std(ddof=0)
        nw = ics.get(n, 0) / t5w
        mega += z * nw
        print(f"      {n:40s} weight={nw:+.4f}")
    panel["v9_mega_ensemble"] = mega
else:
    print("    v9_mega_ensemble: 跳过")

# 4. Save
print("\n[4] 保存修复后的 panel...")
old_path = Path(f'{OUTPUT}/panel_with_returns_v9.parquet')
bak_path = Path(f'{OUTPUT}/panel_with_returns_v9_ens_bak.parquet')
if old_path.exists() and not bak_path.exists():
    shutil.copy(str(old_path), str(bak_path))
    print(f"  备份: {bak_path}")

panel.to_parquet(f'{OUTPUT}/panel_with_returns_v9.parquet', index=False)
print(f"  保存: {OUTPUT}/panel_with_returns_v9.parquet ({len(panel):,} rows)")

# 5. Quick IC verification
print("\n[5] 快速 IC 验证...")
from scipy.stats import spearmanr
ensembles = ['v9_ensemble_stock','v9_ensemble_ca','v9_ensemble_all',
             'v9_strong_ensemble','v9_mega_ensemble']
for ens in ensembles:
    valid = panel[ens].notna() & panel['fwd_ret_5'].notna()
    if valid.sum() < 500:
        print(f"  {ens:35s}: 跳过 (n={valid.sum():,})")
        continue
    sub = panel[valid]
    ic, pval = spearmanr(sub[ens], sub['fwd_ret_5'])
    print(f"  {ens:35s}: IC(5d)={ic:+.4f} (p={pval:.6f}) n={valid.sum():,}")

print(f"\n  总耗时: {time.time()-T0:.1f}s")
print("完成!")
