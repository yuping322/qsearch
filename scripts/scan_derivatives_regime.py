#!/usr/bin/env python3
"""
Derivative Factors Regime-Switching Analysis
Compute and analyze 50+ derivative factor expressions in panic vs optimism regimes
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

# ─── 1. Load stock data with cross-asset fields ───
print("=" * 60)
print("Loading market data (with CA fields)")
print("=" * 60)
from qsearch.data.provider import DataProvider
dp = DataProvider(cache_dir=str(os.path.join(ROOT, "data")))
df = dp.load_price_data("csi500", "2021-01-01", "2026-06-18")
print(f"  Loaded: {len(df):,} rows, {df['stock_code'].nunique()} stocks")

# ─── 2. Compute fwd returns ───
print("\n" + "=" * 60)
print("Computing forward returns")
print("=" * 60)
df = df.sort_values(["stock_code", "trade_date"]).copy()
df['ret_1d'] = df.groupby("stock_code")['close'].pct_change().shift(-1)
print(f"  Done: {df['ret_1d'].notna().sum():,} valid obs")

# ─── 3. Merge ca_composite regime ───
print("\n" + "=" * 60)
print("Merging regime signal")
print("=" * 60)
regime = pd.read_parquet(os.path.join(OUTPUT_DIR, "regime_signal.parquet"))
df = df.merge(regime, on='trade_date', how='inner')
print(f"  Merged: {len(df):,}")

# ─── 4. Compute derivative factor expressions ───
print("\n" + "=" * 60)
print("Computing derivative factors")
print("=" * 60)

# The 50 derivative expressions from eval_derivatives_factors.py
# Focus on the most relevant for regime-switching
derivative_exprs = [
    # Pure Basis
    ("(-1)*if_basis_csi500", "basis_ic"),
    ("(-1)*if_basis", "basis_if"),
    
    # Basis + Low Vol (core thesis)
    ("(-1)*if_basis_csi500 * rank(-ts_std(returns,20))", "basis_lowvol_ic"),
    ("(-1)*if_basis * rank(-ts_std(returns,20))", "basis_lowvol_if"),
    ("(-1)*ih_basis * rank(-ts_std(returns,20))", "basis_lowvol_ih"),
    
    # Basis + Volume
    ("(-1)*if_basis_csi500 * rank(amount)", "basis_vol_ic"),
    
    # Basis + Momentum
    ("(-1)*if_basis_csi500 * sign(ts_mean(returns,20))", "basis_mom_ic"),
    ("(-1)*if_basis_csi500 * rank(ts_mean(returns,20))", "basis_mom_rk_ic"),
    
    # Basis Spreads
    ("(-1)*(if_basis_csi500-if_basis)*rank(-ts_std(returns,20))", "bias_spread_lowvol"),
    
    # Basis Trend
    ("(-1)*sign(ts_delta(if_basis_csi500,5))", "basis_ic_trend_5d"),
    ("(-1)*ts_zscore(if_basis_csi500,20)", "basis_ic_zscore20"),
    
    # QVIX
    ("(-1)*qvix_50", "iv_50"),
    ("(-1)*qvix_300", "iv_300"),
    
    # QVIX + Stock
    ("(-1)*qvix_50 * rank(-ts_std(returns,20))", "iv_lowvol_50"),
    ("(-1)*qvix_300 * rank(-ts_std(returns,20))", "iv_lowvol_300"),
    ("(-1)*qvix_300 * rank(ts_mean(returns,20))", "iv_mom_300"),
    
    # HV-IV Spread
    ("(-1)*hv_iv_spread", "hv_iv_raw"),
    ("(-1)*hv_iv_spread * rank(-ts_std(returns,20))", "hv_iv_lowvol"),
    
    # PCR
    ("(-1)*pcr_50etf", "pcr_50"),
    ("(-1)*ts_zscore(pcr_50etf,20)", "pcr_50_zscore20"),
    ("(-1)*pcr_50etf * rank(-ts_std(returns,20))", "pcr_lowvol_50"),
    ("(-1)*pcr_300etf * rank(-ts_std(returns,20))", "pcr_lowvol_300"),
    
    # Cross-Domain
    ("(-1)*(if_basis_csi500+qvix_50)*rank(-ts_std(returns,20))", "basis_iv_lowvol"),
    ("(-1)*(if_basis_csi500+pcr_50etf)*rank(-ts_std(returns,20))", "basis_pcr_lowvol"),
    
    # Regime Change (most relevant!)
    ("(-1)*sign(ts_zscore(qvix_300,20)-ts_zscore(qvix_300,60))*rank(-ts_std(returns,20))", "iv_regime_lowvol"),
    ("(-1)*sign(ts_mean(if_basis_csi500,5)-ts_mean(if_basis_csi500,20))*rank(-ts_std(returns,20))", "basis_regime_lowvol"),
    
    # Mixed
    ("(-1)*if_basis_csi500*rank(-ts_std(returns,20))*rank(ts_mean(returns,20))", "basis_lowvol_mom"),
    ("(-1)*(if_basis_csi500+qvix_300+pcr_50etf)/3*rank(-ts_std(returns,20))", "composite_risk_lowvol"),
]

from qsearch.lib.expression import compute_factor_values

deriv_values = {}
for expr, name in derivative_exprs:
    try:
        vals = compute_factor_values(expr, df)
        if vals is not None and isinstance(vals, pd.Series) and vals.nunique() > 1:
            deriv_values[name] = vals
            print(f"  ✓ {name:<25s}  nunique={vals.nunique():,}")
        else:
            print(f"  ✗ {name:<25s}  no unique values")
    except Exception as e:
        print(f"  ✗ {name:<25s}  error: {str(e)[:50]}")

# ─── 5. Compute per-date IC by regime for each derivative factor ───
print("\n" + "=" * 60)
print("Computing regime-split IC for derivatives")
print("=" * 60)

deriv_results = []
for fname, fvals in deriv_values.items():
    tmp = pd.DataFrame({
        'trade_date': df['trade_date'].values,
        'stock_code': df['stock_code'].values,
        'factor_val': fvals.values,
        'fwd_ret': df['ret_1d'].values,
        'regime': df['regime'].values,
        'ca_composite': df['ca_composite'].values,
    }).dropna(subset=['factor_val', 'fwd_ret'])
    
    if len(tmp) < 1000:
        continue
    
    # Per-regime IC
    regime_ics = {}
    for regime_name in ['panic', 'optimism']:
        sub = tmp[tmp['regime'] == regime_name]
        daily_ics = []
        for date, grp in sub.groupby('trade_date'):
            if len(grp) < 30: continue
            f, r = grp['factor_val'].values, grp['fwd_ret'].values
            if np.std(f) < 1e-10 or np.std(r) < 1e-10: continue
            ic, _ = spearmanr(f, r)
            daily_ics.append(ic)
        regime_ics[regime_name] = (np.mean(daily_ics), np.std(daily_ics), len(daily_ics)) if daily_ics else (np.nan, np.nan, 0)
    
    # Full sample IC
    full_ics = []
    for date, grp in tmp.groupby('trade_date'):
        if len(grp) < 30: continue
        f, r = grp['factor_val'].values, grp['fwd_ret'].values
        if np.std(f) < 1e-10 or np.std(r) < 1e-10: continue
        ic, _ = spearmanr(f, r)
        full_ics.append(ic)
    full_mean = np.mean(full_ics) if full_ics else np.nan
    
    panic_ic = regime_ics['panic'][0]
    optim_ic = regime_ics['optimism'][0]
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
    
    deriv_results.append({
        'factor': fname, 
        'full_ic': full_mean,
        'panic_ic': panic_ic, 'panic_days': regime_ics['panic'][2],
        'optimism_ic': optim_ic, 'optimism_days': regime_ics['optimism'][2],
        'ic_diff': ic_diff,
        'ic_flip': ic_flip,
        'classification': cls,
    })

deriv_df = pd.DataFrame(deriv_results).sort_values('ic_flip', ascending=False)
deriv_df.to_csv(os.path.join(OUTPUT_DIR, "derivatives_regime_analysis.csv"), index=False)

print(f"\n  Derivative factors analyzed: {len(deriv_df)}")
print(f"\n  Top 15 by regime-flip magnitude:")
for _, r in deriv_df.head(15).iterrows():
    print(f"    {r['factor']:<25s}  panic={r['panic_ic']:+7.4f}  optim={r['optimism_ic']:+7.4f}  diff={r['ic_diff']:+7.4f}  [{r['classification'][:15]}]")

print(f"\n  Classification breakdown:")
for cls in ['defensive','leaning_defensive','mode_switching','offensive','leaning_offensive','regime_neutral','weak_bias']:
    cnt = (deriv_df['classification'] == cls).sum()
    if cnt > 0:
        print(f"    {cls:25s}: {cnt}")

print(f"\n  Runtime: {time.time()-t0:.0f}s")
