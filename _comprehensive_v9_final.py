#!/usr/bin/env python3
"""
Comprehensive V9 Final Analysis - Uses panel_with_correct_returns_extended.parquet
Answers all user questions: factor economics, alpha/beta, stock picks, ensembles, risks
"""
import numpy as np, pandas as pd, json, os, warnings, time
from scipy.stats import spearmanr, pearsonr
warnings.filterwarnings('ignore')

ROOT = '/Users/yuping/Downloads/git/qsearch'
OUT = os.path.join(ROOT, 'output', 'final_v9_analysis')
os.makedirs(OUT, exist_ok=True)
T0 = time.time()

pr = lambda *a, **k: print(*a, flush=True, **k)

# ═══ 1. LOAD ═══
pr("="*70)
pr("COMPREHENSIVE V9 FINAL ANALYSIS")
pr("="*70)

panel = pd.read_parquet(os.path.join(ROOT, 'data', 'panel_with_correct_returns_extended.parquet'))
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)

bm = pd.read_parquet(os.path.join(ROOT, 'data', 'benchmark', 'benchmark_zz500.parquet'))
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm_ret = bm.set_index('trade_date')['daily_return']

# Stock names
names = pd.read_parquet(os.path.join(ROOT, 'data', 'stock_names.parquet'))
name_map = dict(zip(names['stock_code'], names["name"]))

pure_factors = ['v9_pure_strev1','v9_pure_strev5','v9_pure_mom20','v9_pure_lowvol20',
                'v9_pure_turnover','v9_pure_amount','v9_pure_vpretcorr20','v9_pure_closema20']

ensembles = ['v9_ensemble_stock','v9_ensemble_ca','v9_ensemble_all',
             'v9_strong_ensemble','v9_mega_ensemble']

all_factors = pure_factors + ensembles

ret5 = 'correct_fwd_ret_5'
ret1 = 'correct_fwd_ret_1'

pr(f"Panel: {len(panel):,} rows, {panel['stock_code'].nunique()} stocks, {panel['trade_date'].nunique()} days")
pr(f"Period: {panel['trade_date'].min():%Y-%m-%d} ~ {panel['trade_date'].max():%Y-%m-%d}")
pr(f"Pure factors: {len(pure_factors)}, Ensembles: {len(ensembles)}")

# ═══ 2. HELPERS ═══
def daily_rank_ic(panel, signal, ret=ret5, min_n=20):
    """Daily rank IC."""
    ics = []
    for d,g in panel.groupby('trade_date'):
        sub = g.dropna(subset=[signal, ret])
        if len(sub) < min_n: continue
        ic,_ = spearmanr(sub[signal], sub[ret])
        if not np.isnan(ic): ics.append(ic)
    if not ics: return 0,0,0,0
    arr = np.array(ics)
    m,s = np.mean(arr), np.std(arr)
    ir = m/(s+1e-10)
    pos = np.mean(arr>0)*100
    return m, ir, pos, len(ics)

def period_ic(panel, signal):
    res = {}
    for y,g in panel.groupby(panel['trade_date'].dt.year):
        if len(g) > 100:
            mic,ir,pos,n = daily_rank_ic(g, signal)
            if abs(mic) > 0.0001: res[int(y)] = round(mic,4)
    return res

def top_bot_backtest(panel, signal, ret=ret5, top_pct=0.20, bm_ret=None):
    """Simple long-short backtest."""
    dates = sorted(panel['trade_date'].unique())
    port_rets = []
    for d in dates:
        sub = panel[panel['trade_date']==d].dropna(subset=[signal, ret])
        if len(sub) < 30: continue
        n = max(3, int(len(sub)*top_pct))
        sub = sub.sort_values(signal, ascending=False)
        long_r = sub.iloc[:n][ret].mean()/100
        short_r = sub.iloc[-n:][ret].mean()/100
        ls = long_r - short_r
        port_rets.append(ls)
    arr = np.array(port_rets)
    if len(arr) < 5: return {}
    an = np.mean(arr)*252*100
    sd = np.std(arr,ddof=1)*np.sqrt(252)*100
    sr = np.mean(arr)/(np.std(arr,ddof=1)+1e-10)*np.sqrt(252)
    wr = np.mean(arr>0)*100
    return {'ann%':round(an,2),'sharpe':round(sr,3),'win%':round(wr,1),'te%':round(sd,2),'n':len(arr)}

def barra_decomposition(panel, signal, ret=ret5):
    """Simple Barra: decompose signal into size, value, momentum, vol, reversal components + residual alpha."""
    if signal not in panel.columns: return None
    # Cross-sectional regression at each date
    results = []
    for d,g in panel.groupby('trade_date'):
        sub = g.dropna(subset=[signal, ret, 'v9_pure_amount','v9_pure_mom20','v9_pure_lowvol20','v9_pure_strev1'])
        if len(sub) < 30: continue
        y = sub[signal].values
        X = np.column_stack([
            np.ones(len(sub)),  # intercept
            sub['v9_pure_amount'].values,  # size proxy
            sub['v9_pure_mom20'].values,   # momentum
            sub['v9_pure_lowvol20'].values, # low vol
            sub['v9_pure_strev1'].values,  # short-term reversal
        ])
        try:
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            resid = y - X@b
            # R2
            ss_res = np.sum(resid**2)
            ss_tot = np.sum((y-np.mean(y))**2)
            r2 = 1 - ss_res/(ss_tot+1e-10)
            results.append({
                'alpha_var': np.var(resid, ddof=0),
                'beta_var': np.var(X@b, ddof=0),
                'total_var': np.var(y, ddof=0),
                'r2': r2,
                'coeffs': {'size':b[1],'mom':b[2],'vol':b[3],'rev':b[4]},
                'alpha_signal': resid,
                'n': len(sub)
            })
        except: continue
    
    if not results: return None
    
    mean_r2 = np.mean([r['r2'] for r in results])
    mean_alpha_var = np.mean([r['alpha_var'] for r in results])
    mean_beta_var = np.mean([r['beta_var'] for r in results])
    mean_total_var = np.mean([r['total_var'] for r in results])
    
    return {
        'mean_r2': round(mean_r2,4),
        'beta_proportion': round(mean_beta_var/(mean_beta_var+mean_alpha_var+1e-10)*100,1),
        'alpha_proportion': round(mean_alpha_var/(mean_beta_var+mean_alpha_var+1e-10)*100,1),
        'mean_coeffs': {
            'size': round(np.mean([r['coeffs']['size'] for r in results]),4),
            'mom': round(np.mean([r['coeffs']['mom'] for r in results]),4),
            'vol': round(np.mean([r['coeffs']['vol'] for r in results]),4),
            'rev': round(np.mean([r['coeffs']['rev'] for r in results]),4),
        },
        'n_dates': len(results)
    }

# ═══ 3. FACTOR IC & BACKTEST ═══
pr("\n[1] Computing factor ICs...")
factor_results = []
for f in all_factors:
    if f not in panel.columns: continue
    mic, ir, pos, n = daily_rank_ic(panel, f)
    ann_ic = period_ic(panel, f)
    bt = top_bot_backtest(panel, f, bm_ret=bm_ret)
    factor_results.append({
        'factor': f, 'IC': round(mic,4), 'IR': round(ir,3),
        'pos%': round(pos,1), 'n_days': n,
        'ann_IC': ann_ic,
        'bt_sharpe': bt.get('sharpe',0),
        'bt_ann%': bt.get('ann%',0),
        'bt_win%': bt.get('win%',0)
    })
    pr(f"  {f:30s} IC={mic:+.4f} IR={ir:.3f} pos={pos:.0f}% bt_SR={bt.get('sharpe',0):.3f}")

factor_df = pd.DataFrame(factor_results)
factor_df.to_csv(os.path.join(OUT, 'factor_ics.csv'), index=False)

# ═══ 4. ENSEMBLE EVALUATION ═══
pr("\n[2] Ensemble IC (with correct_fwd_ret_5, no look-ahead)...")
for f in ensembles:
    if f in panel.columns:
        mic, ir, pos, n = daily_rank_ic(panel, f)
        bt = top_bot_backtest(panel, f, bm_ret=bm_ret)
        pr(f"  {f:25s} IC={mic:+.4f} IR={ir:.3f} pos={pos:.0f}% bt_SR={bt.get('sharpe',0):.3f}")

# ═══ 5. BARRA DECOMPOSITION ═══
pr("\n[3] Barra decomposition (alpha vs beta)...")
barra_results = {}
for f in pure_factors + ensembles:
    if f not in panel.columns: continue
    barra = barra_decomposition(panel, f)
    if barra:
        barra_results[f] = barra
        pr(f"  {f:30s} R2={barra['mean_r2']:.3f} alpha%={barra['alpha_proportion']:.1f}% beta%={barra['beta_proportion']:.1f}%")

barra_df = pd.DataFrame([{
    'factor': k, 'r2': v['mean_r2'], 'alpha%': v['alpha_proportion'],
    'beta%': v['beta_proportion'], 'n_dates': v['n_dates']
} for k,v in barra_results.items()])
barra_df.to_csv(os.path.join(OUT, 'barra_decomposition.csv'), index=False)

# ═══ 6. LATEST PICKS ═══
pr("\n[4] Latest stock picks...")
latest_date = panel['trade_date'].max()
pr(f"  Latest data: {latest_date:%Y-%m-%d}")

# Use the best pure factor ensemble
best_ens = max(factor_results, key=lambda x: x['IC'] if x['factor'] in pure_factors else -999)
pr(f"  Best pure factor: {best_ens['factor']} IC={best_ens['IC']:.4f}")

# Score stocks using equal-weighted composite of ALL pure factors
latest = panel[panel['trade_date']==latest_date].copy()
for f in pure_factors:
    if f in latest.columns:
        latest[f'_z_{f}'] = (latest[f] - latest[f].mean()) / (latest[f].std()+1e-10)

z_cols = [f'_z_{f}' for f in pure_factors if f'_z_{f}' in latest.columns]
latest['composite'] = latest[z_cols].mean(axis=1)
picks = latest.sort_values('composite', ascending=False).head(30)
picks['stock_name'] = picks['stock_code'].map(name_map)

pr(f"  Top 30 stocks (equally-weighted composite score):")
for i, (_, row) in enumerate(picks.iterrows()):
    pr(f"  {i+1:2d}. {row['stock_code']} ({row['stock_name']}) score={row['composite']:.4f}")

picks.to_csv(os.path.join(OUT, 'latest_picks.csv'), index=False)

# ═══ 7. WEEKLY PERFORMANCE (last 12 weeks) ═══
pr("\n[5] Weekly performance of top picks (last 12 weeks)...")
weeks_result = []
for w_start in range(12):
    w_date = latest_date - pd.Timedelta(days=(w_start+1)*7)
    w_panel = panel[panel['trade_date']==panel['trade_date'][panel['trade_date']<=w_date].max()]
    if len(w_panel) < 50: continue
    
    # Get top picks for this week
    for f in pure_factors:
        if f in w_panel.columns:
            w_panel[f'_z_{f}'] = (w_panel[f] - w_panel[f].mean()) / (w_panel[f].std()+1e-10)
    w_panel['composite'] = w_panel[[c for c in w_panel.columns if c.startswith('_z_')]].mean(axis=1)
    top = w_panel.sort_values('composite', ascending=False).head(20)
    bot = w_panel.sort_values('composite', ascending=True).head(20)
    
    # Check future 5-day return
    top_ret = top[ret5].mean()
    bot_ret = bot[ret5].mean()
    weeks_result.append({
        'week': str(w_date.date()), 'n_picks': len(top),
        'top_fwd5%': round(top_ret,2), 'bot_fwd5%': round(bot_ret,2),
        'spread%': round(top_ret-bot_ret,2)
    })

week_df = pd.DataFrame(weeks_result)
week_df.to_csv(os.path.join(OUT, 'weekly_performance.csv'), index=False)
for _,r in week_df.iterrows():
    pr(f"  Week {r['week']}: top={r['top_fwd5%']:+.2f}% bot={r['bot_fwd5%']:+.2f}% spread={r['spread%']:+.2f}%")

# ═══ 8. FWD RET CHECK - CORRECT VS BUGGY ═══
pr("\n[6] Comparing correct_fwd_ret_5 vs buggy fwd_ret_5...")
both = panel.dropna(subset=['fwd_ret_5', ret5])
if len(both) > 0:
    diff = (both['fwd_ret_5'] - both[ret5]).abs()
    pr(f"  Mean abs diff: {diff.mean():.4f}")
    pr(f"  Max abs diff: {diff.max():.4f}")
    pr(f"  Correlation: {both['fwd_ret_5'].corr(both[ret5]):.4f}")

# ═══ 9. CROSS-ASSET ANALYSIS ═══
pr("\n[7] Cross-asset basis & PCR factor ICs...")
ca_factors = [c for c in panel.columns if c.startswith('v9_ca_')]
ca_results = []
for f in ca_factors:
    if f not in panel.columns: continue
    mic, ir, pos, n = daily_rank_ic(panel, f)
    if abs(mic) > 0.001:
        ca_results.append({'factor': f, 'IC': round(mic,4), 'IR': round(ir,3), 'pos%': round(pos,1)})
        pr(f"  {f:40s} IC={mic:+.4f} IR={ir:.3f} pos={pos:.0f}%")

ca_df = pd.DataFrame(ca_results)
if len(ca_df) > 0:
    ca_df.to_csv(os.path.join(OUT, 'cross_asset_ics.csv'), index=False)

# ═══ 10. SECTOR ANALYSIS ═══
pr("\n[8] Sector distribution of top picks...")
sector_dist = latest.groupby('industry').apply(
    lambda g: g.sort_values('composite', ascending=False).head(3)['composite'].mean()
).sort_values(ascending=False)
for ind, score in sector_dist.items():
    pr(f"  {ind:20s} avg_top3_score={score:.4f}")

# ═══ 11. GENERATE 5-YEAR DAILY FACTOR DATA ═══
pr("\n[9] Generating 5-year daily factor data file...")
factor_data = panel[['trade_date','stock_code'] + pure_factors + ensembles + [ret1, ret5, 'correct_fwd_ret_1',ret5,'industry']].copy()
outpath = os.path.join(OUT, 'v9_factors_5y_daily.parquet')
factor_data.to_parquet(outpath, index=False)
pr(f"  Saved: {outpath}")
pr(f"  Shape: {factor_data.shape}")

# ═══ 12. DATA QUALITY EVALUATION ═══
pr("\n[10] Data quality evaluation...")
dq = {
    'total_rows': len(panel),
    'total_stocks': int(panel['stock_code'].nunique()),
    'total_dates': int(panel['trade_date'].nunique()),
    'date_range': [str(d)[:10] for d in [panel['trade_date'].min(), panel['trade_date'].max()]],
    'pure_factors': pure_factors,
    'ensembles': ensembles,
    'null_counts': {},
}
for f in all_factors:
    if f in panel.columns:
        nulls = panel[f].isna().sum()
        if nulls > 0:
            dq['null_counts'][f] = int(nulls)

latest_data = panel['trade_date'].max()
dq['latest_date'] = str(latest_data)[:10]
dq['stale_days'] = int((pd.Timestamp.now() - latest_data).days)

# ═══ 13. COMPILE RESULTS ═══
pr("\n" + "="*70)
pr("FINAL SUMMARY")
pr("="*70)

# Best factor analysis
best_pure = max(factor_results, key=lambda x: x['IC'] if x['factor'] in pure_factors else -999)
best_ens_ = max(factor_results, key=lambda x: x['IC'] if x['factor'] in ensembles else -999)
pr(f"\nBest pure factor: {best_pure['factor']} IC={best_pure['IC']:.4f} IR={best_pure['IR']:.3f} bt_SR={best_pure['bt_sharpe']:.3f}")
pr(f"Best ensemble:    {best_ens_['factor']} IC={best_ens_['IC']:.4f} IR={best_ens_['IR']:.3f} bt_SR={best_ens_['bt_sharpe']:.3f}")

# Compile full results
all_res = {
    'generated_at': str(pd.Timestamp.now()),
    'data_quality': dq,
    'factors': factor_results,
    'barra': barra_results,
    'cross_asset': ca_results if ca_results else [],
    'weekly': weeks_result if weeks_result else [],
    'latest_picks': [{k: (v if not isinstance(v, (np.integer, np.floating)) else float(v)) for k,v in row.items()} for _, row in picks.head(20).iterrows()],
    'best_pure_factor': best_pure['factor'],
    'best_ensemble': best_ens_['factor'] if best_ens_['IC'] > best_pure['IC'] else 'none',
}

with open(os.path.join(OUT, 'final_results.json'), 'w') as f:
    json.dump(all_res, f, indent=2, ensure_ascii=False, default=str)

elapsed = time.time() - T0
pr(f"\nComplete in {elapsed:.0f}s")
pr(f"Results saved to: {OUT}")
