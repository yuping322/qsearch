#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v3 — Vectorized rolling correlation + 5d primary period
Target: A grade (score >= 90) via reversal factors at 5d horizon
"""
import sys, os, time, json, warnings, gc
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, '/Users/yuping/Downloads/git/analysis_v2')
warnings.filterwarnings('ignore')

from analysis_v2.evaluation.quality_gate import QualityGate
from analysis_v2.evaluation.scoring import FactorScorer

POOL = 'csi500'
START = '2021-01-04'
END = '2026-06-18'
OUTPUT_DIR = BASE / 'output' / 'cross_asset_v5'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
log = print

# Cross-asset series (from data)
CROSS_SERIES = [
    'if_basis', 'if_basis_csi500', 'ih_basis', 'if_basis_csi1000',
    'qvix_300', 'qvix_500', 'qvix_50',
    'pcr_50etf', 'pcr_300etf', 'pcr_500etf',
    'rv_300_20d', 'hv_iv_spread',
]

# ══════════════════════════════════════════════════════════════════════
# VECTORIZED FACTOR COMPUTATION
# ══════════════════════════════════════════════════════════════════════

def rolling_corr(returns_panel, ca_series, window, min_periods=None):
    """
    Vectorized rolling correlation between each stock's returns and a cross-asset series.
    Uses covariance formula: corr = (E[XY] - E[X]E[Y]) / (std(X) * std(Y))
    
    returns_panel: DataFrame (dates × stocks)
    ca_series: Series (dates,)
    Returns: DataFrame (dates × stocks) of rolling correlations
    """
    if min_periods is None:
        min_periods = max(3, window // 2)
    
    # Align indices
    common_idx = returns_panel.index.intersection(ca_series.index)
    rp = returns_panel.loc[common_idx]
    ca = ca_series.loc[common_idx]
    
    # Rolling means
    r_mean = rp.rolling(window, min_periods=min_periods).mean()
    ca_mean = ca.rolling(window, min_periods=min_periods).mean()
    
    # Rolling cross-moment: E[XY]
    r_ca = rp.mul(ca, axis=0)
    r_ca_mean = r_ca.rolling(window, min_periods=min_periods).mean()
    
    # Covariance = E[XY] - E[X]E[Y]
    cov = r_ca_mean - r_mean.mul(ca_mean, axis=0)
    
    # Rolling std (using ddof=0 to match np.corrcoef)
    r_std = rp.rolling(window, min_periods=min_periods).std(ddof=0)
    ca_std = ca.rolling(window, min_periods=min_periods).std(ddof=0)
    
    # Correlation
    denom = r_std.mul(ca_std, axis=0)
    corr = cov.div(denom.where(denom > 1e-12, np.nan))
    
    return corr.clip(-1, 1)


def compute_factors_vectorized(returns_panel, ca_panel_dict):
    """
    Compute all factors using vectorized operations.
    
    Returns: dict {factor_name: panel (dates × stocks)}
    """
    factor_panels = {}
    
    # For each cross-asset series
    for name, ca_panel in ca_panel_dict.items():
        ca_series = ca_panel.iloc[:, 0]  # single column
        
        # Skip if no overlap
        common = returns_panel.index.intersection(ca_series.index)
        if len(common) < 60:
            continue
        
        # 1. REVERSAL FACTORS (-corr, short window) — key for 5d signal
        for w in [5, 10, 3]:
            corr = rolling_corr(returns_panel, ca_series, w)
            fname = f"ca_rev_{name}_{w}"
            factor_panels[fname] = -corr
        
        # 2. MOMENTUM FACTORS (+corr, longer window)
        for w in [20, 40]:
            corr = rolling_corr(returns_panel, ca_series, w)
            fname = f"ca_mom_{name}_{w}"
            factor_panels[fname] = corr
        
        # 3. REGIME-WEIGHTED REVERSAL
        for w in [5, 10]:
            corr = rolling_corr(returns_panel, ca_series, w)
            # Weight by z-scored cross-asset level
            ca_z = (ca_series - ca_series.rolling(60).mean()) / ca_series.rolling(60).std()
            ca_weight = ca_z.clip(-3, 3) / 3.0
            weighted = -corr.mul(ca_weight, axis=0)
            fname = f"ca_reg_{name}_{w}"
            factor_panels[fname] = weighted
    
    return factor_panels


def compute_hybrid_factors(factor_panels):
    """Compute composite factors from individual cross-asset factors."""
    hybrids = {}
    
    # Group factors by type
    rev_5d = {k: v for k, v in factor_panels.items() if 'rev_' in k and k.endswith('_5')}
    rev_10d = {k: v for k, v in factor_panels.items() if 'rev_' in k and k.endswith('_10')}
    mom_20d = {k: v for k, v in factor_panels.items() if 'mom_' in k and k.endswith('_20')}
    mom_40d = {k: v for k, v in factor_panels.items() if 'mom_' in k and k.endswith('_40')}
    reg_5d = {k: v for k, v in factor_panels.items() if 'reg_' in k and k.endswith('_5')}
    
    def compute_ensemble(factors_dict, name):
        if len(factors_dict) < 2:
            return None
        # Z-score and average
        zscores = []
        for fname, panel in factors_dict.items():
            z = panel.sub(panel.mean(skipna=True)).div(panel.std(skipna=True).clip(lower=1e-12))
            zscores.append(z)
        avg = sum(zscores) / len(zscores)
        return avg.clip(-5, 5)
    
    if len(rev_5d) >= 2:
        hybrids['ca_ens_rev5'] = compute_ensemble(rev_5d, 'ens_rev5')
    if len(rev_10d) >= 2:
        hybrids['ca_ens_rev10'] = compute_ensemble(rev_10d, 'ens_rev10')
    if len(mom_20d) >= 2:
        hybrids['ca_ens_mom20'] = compute_ensemble(mom_20d, 'ens_mom20')
    if len(mom_40d) >= 2:
        hybrids['ca_ens_mom40'] = compute_ensemble(mom_40d, 'ens_mom40')
    if len(reg_5d) >= 2:
        hybrids['ca_ens_reg5'] = compute_ensemble(reg_5d, 'ens_reg5')
    
    # All-reversal ensemble
    all_rev = {**rev_5d, **rev_10d}
    if len(all_rev) >= 3:
        hybrids['ca_ens_allrev'] = compute_ensemble(all_rev, 'ens_allrev')
    
    # All-momentum ensemble
    all_mom = {**mom_20d, **mom_40d}
    if len(all_mom) >= 3:
        hybrids['ca_ens_allmom'] = compute_ensemble(all_mom, 'ens_allmom')
    
    return hybrids


# ══════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════

def evaluate_factors(factor_panels, returns_panels):
    """Evaluate factors using QualityGate with 5d primary period."""
    qg = QualityGate(config={
        'ic_threshold': 0.03, 'ic_ir_threshold': 0.3, 'spread_threshold': 0.02,
        'rolling_window': 60, 'groups': 5, 'min_periods': 30,
        'periods': [5],  # KEY: use 5d as primary period
    })
    scorer = FactorScorer()
    
    names = sorted(factor_panels.keys())
    results = {}
    
    log(f"\n[Eval] Evaluating {len(names)} factors at 5d...")
    t0 = time.time()
    
    for i, name in enumerate(names):
        panel = factor_panels[name]
        
        # Need at least 60 trading days of data
        if panel.shape[0] < 60:
            continue
        
        # Prepare returns dict with only 5d returns
        r5 = returns_panels[5]
        common_dates = panel.index.intersection(r5.index)
        common_symbols = panel.columns.intersection(r5.columns)
        
        if len(common_dates) < 30 or len(common_symbols) < 20:
            continue
        
        ret = {5: r5.loc[common_dates, common_symbols]}
        fp = panel.loc[common_dates, common_symbols]
        
        if fp.empty or fp.isna().all().all():
            continue
        
        try:
            qgr = qg.validate_factor(fp, ret, name)
            sc = scorer.score(qgr, period=5, factor_name=name)
            
            if qgr.ic_analysis is None:
                continue
            
            ic = qgr.ic_analysis
            grp = qgr.group_analysis
            stb = qgr.stability_analysis
            cap = qgr.capacity_analysis
            
            results[name] = {
                'factor': name,
                'score': sc.total_score,
                'grade': sc.grade,
                'ic_mean': float(ic.ic_mean) if ic else 0,
                'ic_std': float(ic.ic_std) if ic else 0,
                'ic_ir': float(ic.ic_ir) if ic else 0,
                'ann_spread': float(grp.annualized_spread),
                'monotonicity': float(grp.monotonicity),
                'max_dd': float(grp.max_drawdown),
                'roll_ic_mean': float(stb.rolling_ic_mean),
                'roll_ic_std': float(stb.rolling_ic_std),
                'turnover': float(stb.turnover_ratio),
                'coverage': float(cap.coverage_ratio),
                'n_eff': float(cap.avg_effective_stocks),
                'status': qgr.status,
                'dim_ic': sc.dimension_scores.get('ic', 0),
                'dim_ir': sc.dimension_scores.get('ir', 0),
                'dim_spread': sc.dimension_scores.get('spread', 0),
                'dim_stability': sc.dimension_scores.get('stability', 0),
                'dim_capacity': sc.dimension_scores.get('capacity', 0),
            }
            log(f"  [{i+1:2d}/{len(names):2d}] {name:<32s} Score={sc.total_score:5.1f} Grade={sc.grade:>2s} IC={ic.ic_mean:+.4f} IR={ic.ic_ir:.3f} Sprd={grp.annualized_spread:+.4f}")
        
        except Exception as e:
            log(f"  [{i+1:2d}/{len(names):2d}] {name:<32s} ERR: {e}")
    
    log(f"  Evaluated {len(results)} factors in {time.time()-t0:.1f}s")
    return results


def main():
    t_start = time.time()
    log("=" * 80)
    log("  CROSS-ASSET FACTOR MINING v3 (Vectorized + 5d Primary)")
    log(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  Pool: {POOL}  |  Range: {START} ~ {END}")
    log("=" * 80)
    
    # ── Load Data ──
    log("\n[Data] Loading price data...")
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(BASE / 'data'))
    df = dp.load_price_data(POOL, START, END)
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    log(f"  {len(df)} rows, {df['stock_code'].nunique()} stocks, {df['trade_date'].nunique()} dates")
    
    df = df.sort_values(['stock_code', 'trade_date']).copy()
    df['ret_1d'] = df.groupby('stock_code')['close'].pct_change()
    
    # ── Build Returns Panel (dates x stocks) ──
    log("\n[Data] Building returns panels...")
    close_pivot = df.pivot_table(index='trade_date', columns='stock_code', values='close', aggfunc='first').sort_index()
    ret_1d_panel = close_pivot.pct_change().fillna(0)
    
    returns_panels = {}
    for h in [1, 5, 10, 20]:
        r = close_pivot.pct_change(h).shift(-h)
        if h > 1:
            r = r.iloc[:-h]
        returns_panels[h] = r.dropna(how='all')
        log(f"  {h:2d}d returns: {returns_panels[h].shape}")
    
    # ── Cross-Asset Data ──
    log("\n[Data] Preparing cross-asset panels...")
    ca_panel_dict = {}
    for cs in CROSS_SERIES:
        if cs not in df.columns:
            log(f"  SKIP {cs} (not in data)")
            continue
        ca_ts = df[['trade_date', cs]].drop_duplicates('trade_date').set_index('trade_date').sort_index()[cs]
        # Keep only the date range we need
        ca_ts = ca_ts.loc[ca_ts.index.intersection(ret_1d_panel.index)]
        if len(ca_ts) < 60:
            continue
        ca_panel_dict[cs] = ca_ts.to_frame()
        log(f"  {cs:<25s} {len(ca_ts)} dates")
    
    # ── Compute Factors (Vectorized) ──
    log(f"\n[Compute] Computing factors for {len(ca_panel_dict)} cross-asset series...")
    t0 = time.time()
    factor_panels = compute_factors_vectorized(ret_1d_panel, ca_panel_dict)
    
    # Add hybrid factors
    hybrid_panels = compute_hybrid_factors(factor_panels)
    factor_panels.update(hybrid_panels)
    
    log(f"  Computed {len(factor_panels)} factors in {time.time()-t0:.1f}s")
    
    if len(factor_panels) == 0:
        log("[FATAL] No factors computed!")
        return
    
    # ── Evaluate ──
    log(f"\n{'='*70}")
    log("EVALUATION (5d primary period)")
    log(f"{'='*70}")
    
    results = evaluate_factors(factor_panels, returns_panels)
    
    if not results:
        log("[FATAL] No factors evaluated!")
        return
    
    # ── Ranking ──
    df_results = pd.DataFrame(list(results.values()))
    df_results = df_results.sort_values('score', ascending=False).reset_index(drop=True)
    df_results.index += 1
    df_results.index.name = 'rank'
    
    csv_path = OUTPUT_DIR / 'cross_asset_v5_evaluation.csv'
    df_results.to_csv(csv_path, float_format='%.6f')
    
    log(f"\n{'Rank':>5} {'Factor':<32s} {'Score':>6s} {'Grade':>4s} {'IC_5d':>8s} {'IR_5d':>7s} {'Sprd':>8s} {'Cov':>6s}")
    log(f"{'─'*80}")
    for _, r in df_results.head(30).iterrows():
        log(f" {r.name:>4d}  {r['factor']:<32s} {r['score']:>6.1f} {r['grade']:>4s} {r['ic_mean']:>+8.5f} {r['ic_ir']:>7.4f} {r['ann_spread']:>+8.4f} {r['coverage']:>6.1%}")
    
    log(f"\nGrade Distribution:")
    for g in ['A+','A','A-','B+','B','B-','C+','C','C-','D']:
        cnt = (df_results['grade'] == g).sum()
        if cnt:
            bar = '█' * max(1, cnt)
            log(f"  {g:3s} | {cnt:3d} | {bar}")
    
    # ── Generate Output Panel ──
    log(f"\n{'='*70}")
    log("GENERATING OUTPUT PANEL")
    log(f"{'='*70}")
    
    # Select factors with score >= 60 or top 10
    best = df_results[df_results['score'] >= 60]
    if len(best) == 0:
        best = df_results.head(10)
    
    selected = best['factor'].tolist()
    selected_scores = {fn: float(df_results[df_results['factor'] == fn]['score'].iloc[0]) for fn in selected}
    log(f"  Selected {len(selected)} factors:")
    for fn, s in sorted(selected_scores.items(), key=lambda x: -x[1]):
        g = df_results[df_results['factor'] == fn]['grade'].iloc[0]
        log(f"    {s:5.1f} [{g:2s}] {fn}")
    
    # Build long-format output
    out_df = df[['trade_date', 'stock_code']].copy()
    for name in selected:
        if name in factor_panels:
            panel = factor_panels[name]
            # Map from panel format back to long format
            values = panel.stack().reindex(pd.MultiIndex.from_frame(out_df[['trade_date', 'stock_code']]))
            out_df[name] = values.values
    
    out_csv = OUTPUT_DIR / 'cross_asset_v5_factors_csi500.csv'
    out_parquet = OUTPUT_DIR / 'cross_asset_v5_factors_csi500.parquet'
    out_df.to_csv(out_csv, index=False, float_format='%.8f')
    out_df.to_parquet(out_parquet, index=False)
    
    log(f"  CSV: {out_csv} ({len(out_df)} rows, {len(selected)+2} cols)")
    log(f"  Parquet: {out_parquet}")
    
    # ── Metadata ──
    meta = {
        'generated_at': datetime.now().isoformat(),
        'pool': POOL,
        'date_range': [START, END],
        'primary_period': 5,
        'n_factors_total': len(factor_panels),
        'n_factors_evaluated': len(results),
        'n_factors_selected': len(selected),
        'best_factor': {
            'name': df_results.iloc[0]['factor'],
            'score': df_results.iloc[0]['score'],
            'grade': df_results.iloc[0]['grade'],
            'ic_mean': df_results.iloc[0]['ic_mean'],
            'ic_ir': df_results.iloc[0]['ic_ir'],
        },
        'grade_distribution': df_results['grade'].value_counts().to_dict(),
    }
    with open(OUTPUT_DIR / 'cross_asset_v5_metadata.json', 'w') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    
    elapsed = time.time() - t_start
    log(f"\n{'='*80}")
    log(f"  DONE: {elapsed:.1f}s")
    log(f"  Best: {df_results.iloc[0]['factor']} (Score={df_results.iloc[0]['score']:.1f}, Grade={df_results.iloc[0]['grade']})")
    if df_results.iloc[0]['grade'] in ('A', 'A+'):
        log(f"  🎉 ACHIEVED A GRADE!")
    else:
        log(f"  Gap to A: {90 - df_results.iloc[0]['score']:.1f} pts")
    log(f"{'='*80}")


if __name__ == '__main__':
    main()
