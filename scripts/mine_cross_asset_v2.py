#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v2 — Direct pandas/numpy computation + analysis_v2 evaluation
Much faster than expression engine for cross-asset factors.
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
OUTPUT_DIR = BASE / 'output' / 'cross_asset_v4'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
log = print

# ══════════════════════════════════════════════════════════════════════
# FACTOR GENERATORS — each takes (df_grouped, cross_data) returns a Series
# ══════════════════════════════════════════════════════════════════════

def make_corr_factor(cross_col, window, sign=-1):
    """Rolling correlation between returns and a cross-asset series."""
    def compute(df_grp, cross_df):
        # Align cross-asset data with stock group
        result = []
        for stock_code, grp in df_grp:
            grp = grp.sort_values('trade_date')
            ca = cross_df.reindex(grp['trade_date']).values.flatten()
            ret = grp['ret_1d'].values
            corr = pd.Series(np.nan, index=grp.index)
            for i in range(window, len(grp)):
                x = ca[i-window:i]
                y = ret[i-window:i]
                mask = ~(np.isnan(x) | np.isnan(y))
                if mask.sum() >= window // 2:
                    with np.errstate(invalid='ignore'):
                        c = np.corrcoef(x[mask], y[mask])[0,1]
                    if not np.isnan(c):
                        corr.iloc[i] = c
            result.append(sign * corr)
        return pd.concat(result)
    compute.__name__ = f"corr_{cross_col}_{window}_{sign}"
    return compute

def make_reversal_factor(cross_col, window=5, sign=-1):
    """Short-term reversal of cross-asset sensitivity (key for 5d signal)."""
    def compute(df_grp, cross_df):
        result = []
        for stock_code, grp in df_grp:
            grp = grp.sort_values('trade_date')
            ca = cross_df.reindex(grp['trade_date']).values.flatten()
            ret = grp['ret_1d'].values
            corr = pd.Series(np.nan, index=grp.index)
            for i in range(window, len(grp)):
                x = ca[i-window:i]
                y = ret[i-window:i]
                mask = ~(np.isnan(x) | np.isnan(y))
                if mask.sum() >= max(3, window // 2):
                    with np.errstate(invalid='ignore'):
                        c = np.corrcoef(x[mask], y[mask])[0,1]
                    if not np.isnan(c):
                        corr.iloc[i] = c
            result.append(sign * corr)
        return pd.concat(result)
    compute.__name__ = f"rev_{cross_col}_{window}_{sign}"
    return compute

def make_cov_factor(cross_col, window, sign=-1):
    """Rolling covariance between returns and a cross-asset series."""
    def compute(df_grp, cross_df):
        result = []
        for stock_code, grp in df_grp:
            grp = grp.sort_values('trade_date')
            ca = cross_df.reindex(grp['trade_date']).values.flatten()
            ret = grp['ret_1d'].values
            cov = pd.Series(np.nan, index=grp.index)
            for i in range(window, len(grp)):
                x = ca[i-window:i]
                y = ret[i-window:i]
                mask = ~(np.isnan(x) | np.isnan(y))
                if mask.sum() >= window // 2:
                    with np.errstate(invalid='ignore'):
                        c = np.cov(x[mask], y[mask])[0,1]
                    if not np.isnan(c):
                        cov.iloc[i] = c
            result.append(sign * cov)
        return pd.concat(result)
    compute.__name__ = f"cov_{cross_col}_{window}_{sign}"
    return compute

def make_defensive_factor(cross_col, ret_vol_window=20):
    """Low-vol stocks when cross-asset signal is high."""
    def compute(df_grp, cross_df):
        result = []
        for stock_code, grp in df_grp:
            grp = grp.sort_values('trade_date')
            ca = cross_df.reindex(grp['trade_date']).values.flatten()
            ret = grp['ret_1d'].values
            vol = pd.Series(np.nan, index=grp.index)
            ca_s = pd.Series(np.nan, index=grp.index)
            for i in range(ret_vol_window, len(grp)):
                r = ret[i-ret_vol_window:i]
                mask = ~np.isnan(r)
                if mask.sum() >= ret_vol_window // 2:
                    vol.iloc[i] = np.nanstd(r[mask])
                if not np.isnan(ca[i]):
                    ca_s.iloc[i] = ca[i]
            # Cross-sectional ranks
            result.append((-1) * vol.rank(pct=True) * ca_s.rank(pct=True))
        return pd.concat(result)
    compute.__name__ = f"def_{cross_col}_{ret_vol_window}"
    return compute

def make_regime_factor(corr_window, cross_col, sign=-1):
    """Regime-weighted: basis sensitivity × cross-asset regime."""
    def compute(df_grp, cross_df):
        result = []
        for stock_code, grp in df_grp:
            grp = grp.sort_values('trade_date')
            ca = cross_df.reindex(grp['trade_date']).values.flatten()
            ret = grp['ret_1d'].values
            sens = pd.Series(np.nan, index=grp.index)
            for i in range(corr_window, len(grp)):
                x = ca[i-corr_window:i]
                y = ret[i-corr_window:i]
                mask = ~(np.isnan(x) | np.isnan(y))
                if mask.sum() >= corr_window // 2:
                    with np.errstate(invalid='ignore'):
                        c = np.corrcoef(x[mask], y[mask])[0,1]
                    if not np.isnan(c):
                        sens.iloc[i] = sign * c
            ca_r = pd.Series(ca, index=grp.index).rank(pct=True)
            result.append(sens.rank(pct=True) * ca_r)
        return pd.concat(result)
    compute.__name__ = f"reg_{corr_window}_{cross_col}_{sign}"
    return compute

def make_pcr_factor(cross_col, window=20, sign=-1):
    """PCR-based: correlation with PCR changes."""
    def compute(df_grp, cross_df):
        result = []
        for stock_code, grp in df_grp:
            grp = grp.sort_values('trade_date')
            ca = cross_df.reindex(grp['trade_date']).values.flatten()
            ca_delta = np.diff(ca, prepend=ca[0])
            ret = grp['ret_1d'].values
            corr = pd.Series(np.nan, index=grp.index)
            for i in range(window, len(grp)):
                x = ca_delta[i-window:i]
                y = ret[i-window:i]
                mask = ~(np.isnan(x) | np.isnan(y))
                if mask.sum() >= window // 2:
                    with np.errstate(invalid='ignore'):
                        c = np.corrcoef(x[mask], y[mask])[0,1]
                    if not np.isnan(c):
                        corr.iloc[i] = sign * c
            result.append(corr)
        return pd.concat(result)
    compute.__name__ = f"pcr_{cross_col}_{window}_{sign}"
    return compute

def make_hybrid_factor(signals, prefix='hybrid'):
    """Composite of multiple cross-asset z-scores."""
    def compute(df_grp, cross_df):
        components = []
        for i, (sig_type, cross_col, window, sig) in enumerate(signals):
            comp = []
            for stock_code, grp in df_grp:
                grp = grp.sort_values('trade_date')
                ca = cross_df.reindex(grp['trade_date']).values.flatten()
                ret = grp['ret_1d'].values
                vals = pd.Series(np.nan, index=grp.index)
                for j in range(window, len(grp)):
                    x = ca[j-window:j]
                    y = ret[j-window:j]
                    mask = ~(np.isnan(x) | np.isnan(y))
                    if mask.sum() >= window // 2:
                        with np.errstate(invalid='ignore'):
                            if sig_type == 'corr':
                                c = np.corrcoef(x[mask], y[mask])[0,1]
                            elif sig_type == 'cov':
                                c = np.cov(x[mask], y[mask])[0,1]
                            if not np.isnan(c):
                                vals.iloc[j] = sig * c
                comp.append(vals)
            components.append(pd.concat(comp))
        # Combine with z-scores
        combined = None
        for c in components:
            z = (c - c.groupby(c.index.get_level_values(0) if isinstance(c.index, pd.MultiIndex) else c.index).transform('mean')) / c.groupby(c.index.get_level_values(0) if isinstance(c.index, pd.MultiIndex) else c.index).transform('std')
            if combined is None:
                combined = z
            else:
                combined = combined.add(z, fill_value=0)
        return combined
    compute.__name__ = f"hybrid_{prefix}"
    return compute


# ══════════════════════════════════════════════════════════════════════
# FACTOR DEFINITIONS
# ══════════════════════════════════════════════════════════════════════

# Each factor entry: (name, generator_function, cross_col, [params])
# Using factory functions to create callables

FACTOR_DEFS = []

# A. CORRELATION-BASED (Basis Momentum)
cross_series = ['if_basis', 'if_basis_csi500', 'if_basis_csi1000', 'ih_basis', 
                'qvix_300', 'qvix_500', 'qvix_50', 
                'pcr_300etf', 'pcr_50etf',
                'hv_iv_spread', 'rv_300_20d']

for cs in cross_series[:4]:  # Basis series - negate
    for w in [20, 40]:
        FACTOR_DEFS.append((f"ca_mom_{cs}_{w}", make_corr_factor(cs, w, sign=-1), cs, w, -1))
        FACTOR_DEFS.append((f"ca_cov_{cs}_{w}", make_cov_factor(cs, w, sign=-1), cs, w, -1))

for cs in cross_series[4:8]:  # QVIX/PCR - keep sign
    for w in [20, 40]:
        FACTOR_DEFS.append((f"ca_mom_{cs}_{w}", make_corr_factor(cs, w, sign=1), cs, w, 1))

for cs in cross_series[8:]:  # HV-IV, RV - experiment with sign
    for w in [20, 40]:
        FACTOR_DEFS.append((f"ca_mom_{cs}_{w}", make_corr_factor(cs, w, sign=1), cs, w, 1))

# B. REVERSAL FACTORS (5d) — these generated the strongest signals in V3
for cs in cross_series:
    FACTOR_DEFS.append((f"ca_rev_{cs}_5", make_reversal_factor(cs, 5, sign=-1), cs, 5, -1))

# C. DEFENSIVE FACTORS
for cs in ['qvix_300', 'hv_iv_spread', 'pcr_300etf', 'if_basis']:
    FACTOR_DEFS.append((f"ca_def_{cs}", make_defensive_factor(cs, 20), cs, 20, None))

# D. REGIME-WEIGHTED FACTORS
for cs in ['qvix_300', 'hv_iv_spread', 'pcr_300etf']:
    for w in [20, 40]:
        FACTOR_DEFS.append((f"ca_reg_{cs}_{w}", make_regime_factor(w, cs, sign=-1), cs, w, -1))

# E. PCR factors
for cs in ['pcr_300etf', 'pcr_50etf']:
    for w in [20, 40]:
        FACTOR_DEFS.append((f"ca_pcr_{cs}_{w}", make_pcr_factor(cs, w, sign=-1), cs, w, -1))


def safe_groupby(df, by):
    """Thread-safe groupby."""
    for k, g in df.groupby(by, sort=False):
        yield k, g


def compute_all_factors(price_df):
    """Compute all cross-asset factors."""
    log(f"\n[Compute] Loading and computing factors...")
    t0 = time.time()

    # Prepare cross-asset data as separate DataFrames
    cross_data = {}
    for cs in cross_series:
        if cs in price_df.columns:
            ca = price_df[['trade_date', cs]].drop_duplicates('trade_date').set_index('trade_date')
            cross_data[cs] = ca

    # Group price data by stock
    df_grouped = list(price_df.groupby('stock_code', sort=False))

    # Compute each factor
    factor_series = {}
    n = len(FACTOR_DEFS)
    for i, (name, gen_func, cs, window, sign) in enumerate(FACTOR_DEFS):
        if cs not in cross_data:
            log(f"  [{i+1}/{n}] SKIP {name:<40s} (no cross data: {cs})")
            continue
        try:
            vals = gen_func(df_grouped, cross_data[cs])
            if vals is None or len(vals) == 0 or vals.nunique() <= 1:
                log(f"  [{i+1}/{n}] FAIL {name:<40s} (const/no data)")
                continue
            factor_series[name] = vals
            nnz = vals.notna().sum()
            log(f"  [{i+1}/{n}] OK   {name:<40s} (values={nnz:>6d}, unique={vals.nunique():>5d})")
        except Exception as e:
            log(f"  [{i+1}/{n}] ERR  {name:<40s} {e}")

    log(f"\n  Computed {len(factor_series)}/{n} factors in {time.time()-t0:.1f}s")
    return factor_series, cross_data


def build_returns_panels(price_df):
    """Build forward returns panels."""
    close_pivot = price_df.pivot_table(index='trade_date', columns='stock_code', values='close', aggfunc='first').sort_index()
    returns_panels = {}
    for h in [1, 5, 10, 20]:
        r = close_pivot.pct_change(h).shift(-h)
        r = r.iloc[:-h]
        returns_panels[h] = r.dropna(how='all')
    return returns_panels


def evaluate_factors(factor_series_dict, price_df, returns_panels, batch_name='eval'):
    """Evaluate factors using QualityGate + FactorScorer."""
    qg = QualityGate(config={
        'ic_threshold': 0.03, 'ic_ir_threshold': 0.3, 'spread_threshold': 0.02,
        'rolling_window': 60, 'groups': 5, 'min_periods': 30,
        'periods': [1, 5, 10, 20],
    })
    scorer = FactorScorer()

    names = list(factor_series_dict.keys())
    results = {}
    
    log(f"\n[Eval] Evaluating {len(names)} factors...")
    t0 = time.time()

    for i, name in enumerate(names):
        s = factor_series_dict[name]
        # Build panel
        tmp = price_df[['trade_date', 'stock_code']].copy()
        idx = s.index if hasattr(s, 'index') else price_df.index
        tmp = tmp.loc[idx] if hasattr(tmp, 'loc') else tmp
        vals = s.values if hasattr(s, 'values') else s
        tmp[name] = vals
        panel = tmp.pivot_table(index='trade_date', columns='stock_code', values=name, aggfunc='first').sort_index()
        
        if panel.empty or len(panel) < 30:
            continue

        try:
            rets = {}
            for h in [1, 5, 10, 20]:
                if h not in returns_panels:
                    continue
                cd = panel.index.intersection(returns_panels[h].index)
                cs = panel.columns.intersection(returns_panels[h].columns)
                rets[h] = returns_panels[h].loc[cd, cs]

            qgr = qg.validate_factor(panel, rets, name)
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
            log(f"  [{i+1:2d}/{len(names):2d}] {name:<36s} Score={sc.total_score:5.1f} Grade={sc.grade:>2s} IC={ic.ic_mean:+.4f} IR={ic.ic_ir:.3f} Spread={grp.annualized_spread:+.4f}")

        except Exception as e:
            log(f"  [{i+1:2d}/{len(names):2d}] {name:<36s} ERR: {e}")

    log(f"  Evaluated {len(results)} factors in {time.time()-t0:.1f}s")
    return results


def main():
    t_start = time.time()
    log("=" * 80)
    log("  CROSS-ASSET FACTOR MINING v2")
    log(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  Pool: {POOL}  |  Range: {START} ~ {END}")
    log("=" * 80)

    # Load data
    log("\n[Data] Loading...")
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(BASE / 'data'))
    df = dp.load_price_data(POOL, START, END)
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    log(f"  {len(df)} rows, {df['stock_code'].nunique()} stocks, {df['trade_date'].nunique()} dates")

    # Add daily returns
    df = df.sort_values(['stock_code', 'trade_date']).copy()
    df['ret_1d'] = df.groupby('stock_code')['close'].pct_change()

    # Compute factors
    factor_series, cross_data = compute_all_factors(df)

    if len(factor_series) == 0:
        log("[FATAL] No factors computed!")
        return

    # Build returns panels
    returns_panels = build_returns_panels(df)

    # Evaluate
    log(f"\n{'='*70}")
    log("EVALUATION")
    log(f"{'='*70}")
    
    results = evaluate_factors(factor_series, df, returns_panels, 'new')

    if not results:
        log("[FATAL] No factors evaluated!")
        return

    # Ranking
    df_results = pd.DataFrame(list(results.values()))
    df_results = df_results.sort_values('score', ascending=False).reset_index(drop=True)
    df_results.index += 1
    df_results.index.name = 'rank'

    csv_path = OUTPUT_DIR / 'cross_asset_v4_evaluation.csv'
    df_results.to_csv(csv_path, float_format='%.6f')

    log(f"\n{'Rank':>5} {'Factor':<36s} {'Score':>6s} {'Grade':>4s} {'IC_mean':>8s} {'IC_IR':>7s} {'Sprd':>8s} {'Cov':>6s}")
    log(f"{'─'*80}")
    for _, r in df_results.head(30).iterrows():
        log(f" {r.name:>4d}  {r['factor']:<36s} {r['score']:>6.1f} {r['grade']:>4s} {r['ic_mean']:>+8.5f} {r['ic_ir']:>7.4f} {r['ann_spread']:>+8.4f} {r['coverage']:>6.1%}")

    log(f"\nGrade Distribution:")
    for g in ['A+','A','A-','B+','B','B-','C+','C','C-','D']:
        cnt = (df_results['grade'] == g).sum()
        if cnt:
            bar = '█' * max(1, cnt)
            log(f"  {g:3s} | {cnt:3d} | {bar}")

    # Generate output panel with best factors
    log(f"\n{'='*70}")
    log("GENERATING OUTPUT PANEL")
    log(f"{'='*70}")

    # Select best factors (score >= 70)
    best = df_results[df_results['score'] >= 60]
    if len(best) == 0:
        best = df_results.head(10)

    selected = best['factor'].tolist()
    log(f"  Selected {len(selected)} factors")

    # Build the panel using long format
    tmp = df[['trade_date', 'stock_code']].copy()
    for name in selected:
        if name in factor_series:
            s = factor_series[name]
            tmp[name] = s.values if hasattr(s, 'values') else s

    out_csv = OUTPUT_DIR / 'cross_asset_v4_factors_csi500.csv'
    out_parquet = OUTPUT_DIR / 'cross_asset_v4_factors_csi500.parquet'
    tmp.to_csv(out_csv, index=False, float_format='%.8f')
    tmp.to_parquet(out_parquet, index=False)

    log(f"  CSV: {out_csv} ({len(tmp)} rows, {len(selected)+2} cols)")
    log(f"  Parquet: {out_parquet}")

    # Save metadata
    meta = {
        'generated_at': datetime.now().isoformat(),
        'pool': POOL,
        'date_range': [START, END],
        'n_factors_total': len(factor_series),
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
    with open(OUTPUT_DIR / 'cross_asset_v4_metadata.json', 'w') as f:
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
