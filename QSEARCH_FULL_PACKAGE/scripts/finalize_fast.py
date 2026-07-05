#!/usr/bin/env python3
"""Quick finalize: rebuild v9_fwd6_hl5, verify, save, generate picks."""
import sys, numpy as np, pandas as pd, warnings, json, os
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')
pr = lambda *a, **k: print(*a, flush=True, **k)

panel = pd.read_parquet('output/panel_salvage_v8.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)

best_factors = ['v9_pure_amount','v9_pure_lowvol20','v9_pure_mom20','v9_pure_closema20','v9_pure_vpretcorr20','v9_pure_strev5']
best_hl = 5
ret_col = 'fwd_ret_5'

# Build v9_fwd6_hl5 ensemble
avail = [f for f in best_factors if f in panel.columns]
all_dates = sorted(panel['trade_date'].unique())
decay = np.exp(-np.log(2) / best_hl)

factor_ic = {f: [] for f in avail}
valid_dates = []
for d in all_dates:
    sub = panel[panel['trade_date']==d].dropna(subset=avail+[ret_col])
    if len(sub) < 30: continue
    valid_dates.append(d)
    for f in avail:
        ic_val, _ = spearmanr(sub[f], sub[ret_col])
        factor_ic[f].append(ic_val if not (np.isnan(ic_val) or np.isinf(ic_val)) else 0.0)

ic_df = pd.DataFrame(factor_ic, index=pd.DatetimeIndex(valid_dates))
ic_vals = ic_df.values
result = np.full(len(panel), np.nan)

for d, group in panel.groupby('trade_date'):
    idx = sorted(group.index)
    if d not in ic_df.index: continue
    pos = ic_df.index.get_loc(d)
    if pos < best_hl: continue
    w_series = np.array([decay ** (pos - 1 - j) for j in range(pos)])
    w_series = w_series / (w_series.sum() + 1e-10)
    weighted_ic = np.average(ic_vals[:pos], weights=w_series, axis=0)
    if np.all(np.abs(weighted_ic) < 1e-8): continue
    combo = np.zeros(len(idx))
    w_sum = 0
    for fi, f in enumerate(avail):
        w = weighted_ic[fi]
        if abs(w) < 1e-6: continue
        vals = panel.loc[idx, f].values
        z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
        combo += z * w
        w_sum += abs(w)
    if w_sum > 1e-8:
        result[idx] = combo / w_sum

panel['v9_fwd6_hl5'] = result

# fwd_ret_5 verification
pr("=== fwd_ret_5 Verification ===")
stock_data = pd.read_parquet('data/stocks/sh_600008.parquet')
stock_data['trade_date'] = pd.to_datetime(stock_data['trade_date'])
stock_data = stock_data.sort_values('trade_date').reset_index(drop=True)
stock_data['manual_fwd5'] = stock_data['pct_change'].shift(-1).rolling(5).sum().shift(-4)
panel_stock = panel[panel['stock_code']=='sh.600008'].copy()
merged = panel_stock.merge(stock_data[['trade_date','manual_fwd5']], on='trade_date', how='inner')
match = np.allclose(merged['fwd_ret_5'].fillna(0), merged['manual_fwd5'].fillna(0), rtol=1e-5, atol=1e-5)
pr(f"  sh.600008: fwd_ret_5 matches manual: {match}")

# Latest picks
pr("\n=== Latest Picks (2026-06-22) ===")
latest = panel[panel['trade_date']=='2026-06-22'].copy()
# Use v6_best4_exp21d (v9_fwd6_hl5 needs warmup and is NaN for latest)
if latest['v9_fwd6_hl5'].notna().sum() > 10:
    signal_col = 'v9_fwd6_hl5'
else:
    signal_col = 'v6_best4_exp21d'  

latest = latest.sort_values(signal_col, ascending=False)
expected = 20
cap_per_ind = max(1, int(expected * 0.25))
kept = []
ind_counts = {}
for idx, row in latest.iterrows():
    ind = row.get('industry', 'UNKNOWN')
    if ind_counts.get(ind, 0) < cap_per_ind:
        kept.append(row.to_dict())
        ind_counts[ind] = ind_counts.get(ind, 0) + 1
    if len(kept) >= 50:
        break

picks = pd.DataFrame(kept)
pr(f"  Signal: {signal_col}")
pr(f"  Top15:")
for i, (_, r) in enumerate(picks.head(15).iterrows()):
    pr(f"    {i+1:>2}. {r['stock_code']:<14} {r[signal_col]:>7.4f}  {r.get('industry','?'):<12}")

# Performance check over last 3 months
pr("\n=== Recent Performance (2026 Q2) ===")
dates_2026 = sorted(panel[panel['trade_date']>='2026-04-01']['trade_date'].unique())
bm = pd.read_parquet('data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm_ret = bm.set_index('trade_date')['daily_return']

for sig_name in ['v8_best', 'v6_best4_exp21d']:
    if sig_name not in panel.columns: continue
    sub = panel.dropna(subset=[sig_name, ret_col])
    p = sub.groupby('trade_date').apply(
        lambda g: g[g[sig_name] >= g[sig_name].quantile(0.7)][ret_col].mean() - g[ret_col].mean(),
        include_groups=False
    )
    excess_5d = p.mean()
    win_rate = (p > 0).mean() * 100
    pr(f"\n  {sig_name} (full sample):")
    pr(f"    Top30% excess per 5d: {excess_5d:.4f}%")
    pr(f"    Win rate: {win_rate:.1f}%")

    # 2026 Q2
    sub_2026q2 = panel[(panel['trade_date']>='2026-04-01') & (panel['trade_date']<='2026-06-22')].dropna(subset=[sig_name, ret_col])
    p_q2 = sub_2026q2.groupby('trade_date').apply(
        lambda g: g[g[sig_name] >= g[sig_name].quantile(0.7)][ret_col].mean() - g[ret_col].mean(),
        include_groups=False
    )
    excess_q2 = p_q2.mean()
    win_q2 = (p_q2 > 0).mean() * 100
    pr(f"    2026 Q2 excess per 5d: {excess_q2:.4f}%")
    pr(f"    2026 Q2 win rate: {win_q2:.1f}%")
    
    # Recent weeks (since June 8)
    sub_rec = panel[panel['trade_date']>='2026-06-08'].dropna(subset=[sig_name, ret_col])
    p_rec = sub_rec.groupby('trade_date').apply(
        lambda g: g[g[sig_name] >= g[sig_name].quantile(0.7)][ret_col].mean() - g[ret_col].mean(),
        include_groups=False
    )
    excess_rec = p_rec.mean()
    pr(f"    Since Jun 8 excess per 5d: {excess_rec:.4f}% (n={len(p_rec)} dates)")

# Save everything
panel.to_parquet('output/panel_final_with_v9fwd6hl5.parquet', index=False)
picks.to_csv(f'output/best_picks_{picks["trade_date"].max().strftime("%Y%m%d")}.csv', index=False)
pr(f"\n✅ Saved panel_final_with_v9fwd6hl5.parquet")
pr(f"✅ Saved best_picks CSV")
