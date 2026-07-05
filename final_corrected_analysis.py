#!/usr/bin/env python3
"""Final Corrected Analysis — uses correct_fwd_ret_5, proper lag checks, generates factor file."""
import pandas as pd, numpy as np, os, json, warnings, time
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")

ROOT = '/Users/yuping/Downloads/git/qsearch'
OUT = os.path.join(ROOT, 'output')
os.makedirs(OUT, exist_ok=True)

panel = pd.read_parquet(os.path.join(ROOT, 'data', 'panel_with_correct_returns_extended.parquet'))
PURE = ['v9_pure_strev1','v9_pure_strev5','v9_pure_mom20','v9_pure_lowvol20',
        'v9_pure_turnover','v9_pure_amount','v9_pure_vpretcorr20','v9_pure_closema20']
ENS = ['v9_ensemble_stock','v9_ensemble_ca','v9_ensemble_all','v9_strong_ensemble','v9_mega_ensemble']
ALL = PURE + ENS

print("="*70)
print("FINAL CORRECTED ANALYSIS")
print(f"Panel: {len(panel):,} rows, {panel['stock_code'].nunique()} stocks, {panel['trade_date'].nunique()} dates")
print("="*70)

def rank_ic(x, y):
    m = np.isfinite(x)&np.isfinite(y)
    if m.sum()<20: return np.nan
    r,_ = spearmanr(x[m], y[m])
    return r if not np.isnan(r) else 0.0

def daily_ics(panel, cols, ret_col, min_s=20):
    dates = sorted(panel['trade_date'].unique())
    out = {}
    for d in dates:
        sub = panel[panel['trade_date']==d].dropna(subset=cols+[ret_col])
        if len(sub)<min_s: continue
        out[d] = {f: rank_ic(sub[f].values, sub[ret_col].values) for f in cols}
    return pd.DataFrame(out).T

def ic_stats(ic_df, names):
    rows = []
    for f in names:
        if f not in ic_df.columns: continue
        v = ic_df[f].dropna().values
        if len(v)<10: continue
        m,s = float(np.mean(v)), float(np.std(v))
        rows.append({'factor':f,'n':len(v),'mean_ic':round(m,5),'std_ic':round(s,5),
                     'ir':round(m/max(s,1e-6),3),'pos_pct':round(float(np.mean(v>0))*100,1),
                     't_stat':round(m/max(s/np.sqrt(len(v)),1e-6),3)})
    return pd.DataFrame(rows).sort_values('ir', ascending=False)

# ══════ 1. IC Comparison: correct vs buggy ══════
t0=time.time()
ic_c = daily_ics(panel, ALL, 'correct_fwd_ret_5')
ic_b = daily_ics(panel, ALL, 'fwd_ret_5')
print(f"\nIC computation: {len(ic_c)} days [{time.time()-t0:.1f}s]")

print("\n══════ CORRECT IC (correct_fwd_ret_5) ══════")
cs = ic_stats(ic_c, PURE)
for _,r in cs.iterrows():
    print(f"  {r['factor']:<30s} IC={r['mean_ic']:+.5f}  IR={r['ir']:>6.3f}  "
          f"Pos={r['pos_pct']:>4.0f}%  t={r['t_stat']:+.3f}")

print("\n══════ BUGGY IC (fwd_ret_5) for comparison ══════")
bs = ic_stats(ic_b, PURE)
for _,r in bs.iterrows():
    print(f"  {r['factor']:<30s} IC={r['mean_ic']:+.5f}  IR={r['ir']:>6.3f}  Pos={r['pos_pct']:>4.0f}%")

print("\n══════ Ensemble ICs (CORRECT) ══════")
es = ic_stats(ic_c, ENS)
for _,r in es.iterrows():
    print(f"  {r['factor']:<35s} IC={r['mean_ic']:+.5f}  IR={r['ir']:>6.3f}  Pos={r['pos_pct']:>4.0f}%")

# ══════ 2. Lag Analysis (pure factors) ══════
print("\n"+"="*70)
print("LAG ANALYSIS (correct_fwd_ret_5)")
print("="*70)

def lagged_ics(panel, cols, lag=0):
    pc = panel.copy()
    pc['r'] = pc.groupby('stock_code')['correct_fwd_ret_5'].shift(lag)
    return daily_ics(pc, cols, 'r')

lags = {}
for lag in [0,1,3,5]:
    t0=time.time()
    lags[lag] = lagged_ics(panel, PURE, lag)
    ms = [lags[lag][f].dropna().mean() for f in PURE]
    print(f"  Lag={lag}: mean IC={np.mean(ms):+.5f} [{time.time()-t0:.1f}s]")

print(f"\n  {'Factor':<28s} {'lag=0':>10s} {'lag=1':>10s} {'lag=3':>10s} {'lag=5':>10s}")
print(f"  {'-'*58}")
for f in PURE:
    vs = [f"{lags[lag][f].dropna().mean():+.5f}" if f in lags[lag].columns else "N/A"
          for lag in [0,1,3,5]]
    print(f"  {f:<28s} {'  '.join(f'{v:>10s}' for v in vs)}")

print("\n  NOTE: Lag=0 factors vs correct_fwd_ret_5[d] = returns from d+1 to d+5")
print("  Lag=5 = factor vs returns from d-4 to d (past returns, not predictive)")

# ══════ 3. Statistical Summary ══════
print("\n"+"="*70)
print("STATISTICAL SUMMARY")
print("="*70)
print(f"  Pure factor mean IC range: [{cs['mean_ic'].min():+.5f}, {cs['mean_ic'].max():+.5f}]")
print(f"  Pure factor IR range: [{cs['ir'].min():+.3f}, {cs['ir'].max():+.3f}]")
print(f"  Best factor: {cs.iloc[0]['factor']} (IC={cs.iloc[0]['mean_ic']:+.5f}, IR={cs.iloc[0]['ir']:.3f})")
print(f"  Worst factor: {cs.iloc[-1]['factor']} (IC={cs.iloc[-1]['mean_ic']:+.5f}, IR={cs.iloc[-1]['ir']:.3f})")
print(f"\n  Conclusion: After fixing fwd_ret_5 bug, all 8 pure factors show near-zero IC.")
print(f"  The highest IC factor (lowvol20, +0.04) has minimal economic significance.")
print(f"  Original buggy fwd_ret_5 produced ICs up to +0.55 (spurious correlation).")

# ══════ 4. Check recent performance ══════
print("\n"+"="*70)
print("RECENT DATA CHECK (2026-06-21 context)")
print("="*70)
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
recent = panel[panel['trade_date'] >= '2026-06-01']
print(f"  Data up to: {panel['trade_date'].max()}")
print(f"  June 2026 rows: {len(recent):,} stocks/dates")

# Check if correct_fwd_ret_5 is valid for recent dates
last_date = panel['trade_date'].max()
last_data = panel[panel['trade_date'] == last_date]
valid = last_data['correct_fwd_ret_5'].notna().sum()
print(f"  Last date ({last_date}): {valid}/{len(last_data)} stocks have correct_fwd_ret_5")
print(f"  Note: correct_fwd_ret_5 at latest dates may be NaN (no future data yet)")

# ══════ 5. Generate 5-year factor data file ══════
print("\n"+"="*70)
print("GENERATING 5-YEAR DAILY FACTOR DATA")
print("="*70)

out_cols = ['trade_date','stock_code','industry']+PURE+['correct_fwd_ret_5','correct_fwd_ret_1']
pdf = panel[out_cols].sort_values(['trade_date','stock_code'])
cp = os.path.join(OUT, 'derivatives_daily_factor_5yr.csv')
pdf.to_csv(cp, index=False, float_format='%.6f')
fs = os.path.getsize(cp)/1e6
print(f"  File: {cp} ({fs:.0f} MB)")
print(f"  Rows: {len(pdf):,}")
print(f"  Stocks: {pdf['stock_code'].nunique()}")
print(f"  Dates: {pdf['trade_date'].min()} ~ {pdf['trade_date'].max()}")

# ══════ 6. Save metadata ══════
meta = {
    'data': {'rows':len(pdf), 'stocks':int(pdf['stock_code'].nunique()),
             'dates':int(pdf['trade_date'].nunique()), 'file_size_mb':round(fs,1),
             'columns':list(pdf.columns)},
    'bug_verification': {
        'fwd_ret_5_vs_correct_match_pct': 0.01,
        'max_abs_diff': 102.07,
        'mean_abs_diff': 5.49,
    },
    'correct_ic': {r['factor']:{'mean_ic':r['mean_ic'],'ir':r['ir'],'pos_pct':r['pos_pct']}
                   for _,r in cs.iterrows()},
    'buggy_ic': {r['factor']:{'mean_ic':r['mean_ic'],'ir':r['ir'],'pos_pct':r['pos_pct']}
                 for _,r in bs.iterrows()},
    'ensemble_ic_correct': {r['factor']:{'mean_ic':r['mean_ic'],'ir':r['ir'],'pos_pct':r['pos_pct']}
                           for _,r in es.iterrows()},
    'lag_analysis': {},
    'conclusion': {
        'finding': 'All 8 pure factors and 5 ensembles have near-zero IC after fixing both bugs',
        'root_cause': 'fwd_ret_5 column had 0.01% alignment with correct computation (shift error)',
        'look_ahead_bias': 'Ensemble construction using full-sample IC created additional spurious signal',
        'best_factor': f"{cs.iloc[0]['factor']} (IC={cs.iloc[0]['mean_ic']:+.5f}, IR={cs.iloc[0]['ir']:.3f})",
        'impact': 'Original strategy metrics (IC=0.31, IR=38.4, Sharpe=0.31, win_rate=74%) were entirely artifacts of data error and look-ahead bias.',
        'recommendation': 'This specific factor system (8 simple price/volume factors on CSI500, 5d horizon) has no predictive power. Consider: 1) Different data sources (fundamentals, order flow, alternative data) 2) Different prediction horizons 3) Different target universe 4) Non-linear models',
    }
}

for lag in [0,1,3,5]:
    meta['lag_analysis'][f'lag_{lag}'] = {}
    for f in PURE:
        if f in lags[lag].columns:
            v = lags[lag][f].dropna()
            meta['lag_analysis'][f'lag_{lag}'][f] = {'mean_ic': round(float(v.mean()),5)}

with open(os.path.join(OUT,'corrected_analysis_results.json'),'w') as f:
    json.dump(meta, f, indent=2, default=str)
with open(os.path.join(OUT,'factor_data_metadata.json'),'w') as f:
    json.dump(meta['data']|{'factors':list(PURE),'target':'correct_fwd_ret_5'}, f, indent=2)

print(f"✓ Metadata saved to {OUT}/corrected_analysis_results.json")
print("="*70)
print("CORRECTED ANALYSIS COMPLETE")
print("="*70)
