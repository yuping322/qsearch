#!/usr/bin/env python3
"""
Cross-Asset Factor Mining + analysis_v2 Evaluation Pipeline

Strategy:
1. Evaluate existing V3 cross-asset factors (baseline)
2. Generate NEW cross-asset factor expressions
3. Evaluate using analysis_v2 QualityGate + FactorScorer
4. Iterate for A grade
5. Save final 5-year daily panel
"""
import sys, os, time, json, warnings, gc
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, '/Users/yuping/Downloads/git/analysis_v2')
warnings.filterwarnings('ignore')

from analysis_v2.evaluation.quality_gate import QualityGate
from analysis_v2.evaluation.scoring import FactorScorer
from analysis_v2.core.ic_core import cross_sectional_ic

np.random.seed(42)

POOL = 'csi500'
START = '2021-01-04'
END = '2026-06-18'
OUTPUT_DIR = BASE / 'output' / 'cross_asset_v4'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

log = print

# ══════════════════════════════════════════════════════════════════════
# 1. NEW FACTOR DEFINITIONS
# ══════════════════════════════════════════════════════════════════════

# Cross-asset factor families with expression definitions
# Each factor uses cross-asset variables: if_basis, if_basis_csi500, ih_basis,
# qvix_300, qvix_500, qvix_50, pcr_50etf, pcr_300etf, pcr_500etf,
# hv_iv_spread, rv_300_20d, iv_300

NEW_FACTOR_DEFS = {
    # ── Family: CA_BASIS_MOM (Basis Momentum @ 20/40/60) ──
    "ca_basis_mom_20": "(-1) * ts_corr(returns, if_basis, 20)",
    "ca_basis_csi500_mom_20": "(-1) * ts_corr(returns, if_basis_csi500, 20)",
    "ca_basis_csi1000_mom_20": "(-1) * ts_corr(returns, if_basis_csi1000, 20)",
    "ca_ih_basis_mom_20": "(-1) * ts_corr(returns, ih_basis, 20)",

    # ── Family: CA_BASIS_MOM_LONG (Basis Momentum @ 40/60) ──
    "ca_basis_mom_40": "(-1) * ts_corr(returns, if_basis, 40)",
    "ca_basis_csi500_mom_40": "(-1) * ts_corr(returns, if_basis_csi500, 40)",
    "ca_basis_csi1000_mom_40": "(-1) * ts_corr(returns, if_basis_csi1000, 40)",
    "ca_ih_basis_mom_60": "(-1) * ts_corr(returns, ih_basis, 60)",

    # ── Family: CA_BASIS_COV (Basis Covariance) ──
    "ca_basis_cov_40": "(-1) * ts_cov(returns, if_basis, 40)",
    "ca_basis_csi500_cov_40": "(-1) * ts_cov(returns, if_basis_csi500, 40)",

    # ── Family: CA_QVIX_SENS (QVIX/IV Sensitivity) ──
    "ca_qvix_300_sens_20": "ts_corr(returns, qvix_300, 20)",
    "ca_qvix_500_sens_20": "ts_corr(returns, qvix_500, 20)",
    "ca_qvix_50_sens_20": "ts_corr(returns, qvix_50, 20)",
    "ca_qvix_300_sens_40": "ts_corr(returns, qvix_300, 40)",
    "ca_qvix_delta_sens": "ts_corr(returns, ts_delta(qvix_300, 1), 20)",
    "ca_qvix_300_cov_40": "ts_cov(returns, qvix_300, 40)",

    # ── Family: CA_VRP (Volatility Risk Premium) ──
    "ca_vrp_hviv_sens": "ts_corr(returns, hv_iv_spread, 20)",
    "ca_vrp_hviv_sens_40": "ts_corr(returns, hv_iv_spread, 40)",
    "ca_vrp_rv_sens": "ts_corr(returns, rv_300_20d, 20)",

    # ── Family: CA_REV (Reversal 5d on cross-asset sensitivity) ──
    "ca_rev_basis_5": "(-1) * ts_corr(returns, if_basis, 5)",
    "ca_rev_csi500_basis_5": "(-1) * ts_corr(returns, if_basis_csi500, 5)",
    "ca_rev_qvix_5": "(-1) * ts_corr(returns, qvix_300, 5)",
    "ca_rev_hviv_5": "(-1) * ts_corr(returns, hv_iv_spread, 5)",
    "ca_rev_rv_5": "(-1) * ts_corr(returns, rv_300_20d, 5)",
    "ca_rev_ih_basis_5": "(-1) * ts_corr(returns, ih_basis, 5)",

    # ── Family: CA_DEFENSIVE (Low Vol when cross-asset signals) ──
    "ca_def_qvix_lowvol": "(-1) * rank(ts_std(returns, 20)) * rank(qvix_300)",
    "ca_def_hviv_lowvol": "(-1) * rank(ts_std(returns, 20)) * rank(hv_iv_spread)",
    "ca_def_pcr_lowvol": "(-1) * rank(ts_std(returns, 20)) * rank(pcr_300etf)",
    "ca_def_basis_lowvol": "(-1) * rank(ts_std(returns, 20)) * rank(-if_basis)",

    # ── Family: CA_REGIME_BASIS (Basis regime-weighted) ──
    "ca_reg_basis_risk": "rank(ts_corr(returns, if_basis, 20)) * rank(qvix_300)",
    "ca_reg_basis_csi500_risk": "rank(ts_corr(returns, if_basis_csi500, 20)) * rank(qvix_300)",

    # ── Family: CA_PCR (Put/Call Ratio) ──
    "ca_pcr_300_sens": "ts_corr(returns, pcr_300etf, 20)",
    "ca_pcr_300_sens_40": "ts_corr(returns, pcr_300etf, 40)",
    "ca_pcr_50_sens": "ts_corr(returns, pcr_50etf, 20)",
    "ca_pcr_fear": "(-1) * rank(pcr_300etf) * rank(ts_std(returns, 20))",
    "ca_pcr_qvix_interact": "(-1) * rank(qvix_300) * rank(pcr_300etf)",

    # ── Family: CA_BASIS_TREND (Basis trend following) ──
    "ca_basis_trend": "ts_corr(ts_mean(if_basis, 5), ts_mean(if_basis, 60), 20)",
    "ca_basis_csi500_trend": "ts_corr(ts_mean(if_basis_csi500, 5), ts_mean(if_basis_csi500, 60), 20)",

    # ── Family: CA_QVIX_TREND (QVIX momentum) ──
    "ca_qvix_trend": "(-1) * ts_delta(qvix_300, 20) + rank(qvix_300)",
    "ca_qvix_momentum": "(-1) * ts_mean(qvix_300, 5) / ts_mean(qvix_300, 60)",

    # ── Family: CA_DIVERGENCE (Cross-asset divergence signals) ──
    "ca_div_basis_qvix": "zscore(if_basis) - zscore(qvix_300)",
    "ca_div_hviv_qvix": "zscore(hv_iv_spread) - zscore(qvix_300)",
    "ca_div_basis_pcr": "rank(if_basis) - rank(pcr_300etf)",

    # ── Family: CA_HYBRID (Hybrid alpha combinations) ──
    "ca_hybrid_bs_qvix": "rank(zscore(ts_corr(returns, if_basis, 20)) + zscore(ts_corr(returns, qvix_300, 20)))",
    "ca_hybrid_bs_hviv": "rank(zscore(ts_corr(returns, if_basis, 20)) + zscore(ts_corr(returns, hv_iv_spread, 20)))",
    "ca_hybrid_qvix_pcr": "rank(zscore(ts_corr(returns, qvix_300, 20)) + zscore(ts_corr(returns, pcr_300etf, 20)))",
    "ca_hybrid_triple": "rank(zscore(ts_corr(returns, if_basis, 20)) + zscore(ts_corr(returns, qvix_300, 20)) + zscore(ts_corr(returns, pcr_300etf, 20)))",

    # ── Family: CA_QVIX_VALUE (QVIX range/value) ──
    "ca_qvix_value": "(-1) * rank(qvix_300) * rank(ts_zscore(returns, 20))",
    "ca_qvix_extreme": "(-1) * rank(ts_zscore(qvix_300, 60)) * rank(ts_std(returns, 20))",
    "ca_hviv_extreme": "(-1) * rank(ts_zscore(hv_iv_spread, 60)) * rank(ts_std(returns, 20))",

    # ── Family: CA_AMOUNT_SIGNAL (cross-asset x volume) ──
    "ca_basis_volume": "(-1) * rank(if_basis) * rank(ts_zscore(amount, 20))",
    "ca_qvix_volume": "(-1) * rank(qvix_300) * rank(ts_zscore(amount, 20))",

    # ── Family: CA_VOL_VOL (Vol of vol) ──
    "ca_vol_qvix_sigma": "(-1) * ts_std(qvix_300, 20) * rank(ts_std(returns, 20))",
}

# ══════════════════════════════════════════════════════════════════════
# 2. DATA LOADING
# ══════════════════════════════════════════════════════════════════════

def load_v3_factors():
    """Load existing V3 cross-asset factors from parquet."""
    v3_path = BASE / 'output' / 'daily_factors_v3_csi500.parquet'
    if not v3_path.exists():
        log("[WARNING] V3 parquet not found, trying CSV...")
        csv_path = BASE / 'output' / 'daily_factors_v3_csi500.csv'
        df = pd.read_csv(csv_path)
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        return df
    df = pd.read_parquet(v3_path)
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    log(f"  V3 factors loaded: {len([c for c in df.columns if c not in ('trade_date','stock_code')])} factors, {len(df)} rows")
    return df


def load_price_data():
    """Load price + cross-asset data."""
    log("\n[Data] Loading price data...")
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(BASE / 'data'))
    t0 = time.time()
    df = dp.load_price_data(POOL, START, END)
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    log(f"  Loaded: {len(df)} rows, {df['stock_code'].nunique()} stocks, {df['trade_date'].nunique()} dates ({time.time()-t0:.1f}s)")

    # Add forward returns
    df = df.sort_values(['stock_code', 'trade_date']).copy()
    for h in [1, 5, 10, 20]:
        df[f'ret_{h}d'] = df.groupby('stock_code')['close'].pct_change(-h).shift(-h)

    # Cross-asset columns
    cross_cols = [c for c in df.columns if c.startswith(('if_','ih_','qvix_','pcr_','hv_','iv_','rv_'))]
    log(f"  Cross-asset columns: {len(cross_cols)}")
    return df, cross_cols


# ══════════════════════════════════════════════════════════════════════
# 3. FACTOR COMPUTATION
# ══════════════════════════════════════════════════════════════════════

def compute_factors(df, factor_defs, batch_name='new'):
    """Compute factor values from expression definitions using expression engine."""
    from qsearch.lib.expression import compute_factor_values
    results = {}
    names = list(factor_defs.keys())
    n = len(names)
    log(f"\n[Compute] Computing {n} {batch_name} factors...")
    t0 = time.time()
    for i, name in enumerate(names):
        expr = factor_defs[name]
        try:
            vals = compute_factor_values(expr, df)
            if vals is None or not hasattr(vals, '__len__') or len(vals) == 0:
                log(f"  [{i+1}/{n}] {name:<32s} FAIL (empty)")
                continue
            s = pd.Series(vals.values, index=df.index) if hasattr(vals, 'values') else vals
            if s.nunique() <= 1:
                log(f"  [{i+1}/{n}] {name:<32s} FAIL (constant)")
                continue
            results[name] = pd.Series(s.values, index=df.index)
            log(f"  [{i+1}/{n}] {name:<32s} OK  (n={s.nunique():>6d}, nan={s.isna().sum():>6d})")
        except Exception as e:
            log(f"  [{i+1}/{n}] {name:<32s} ERROR: {e}")
    log(f"  Computed {len(results)}/{n} factors ({time.time()-t0:.1f}s)")
    return results


def build_factor_panel(df, factor_series_dict, factor_names=None):
    """Build date × stock panel from factor series."""
    names = factor_names or list(factor_series_dict.keys())
    panels = {}
    for name in names:
        s = factor_series_dict[name]
        tmp = df[['trade_date', 'stock_code']].copy()
        tmp[name] = s.values
        panel = tmp.pivot_table(index='trade_date', columns='stock_code', values=name, aggfunc='first')
        panels[name] = panel.sort_index()
    return panels


# ══════════════════════════════════════════════════════════════════════
# 4. EVALUATION
# ═════════IZED══════════════════════════════════════════════════════════

def evaluate_factors(panels, returns_panels, factor_names, eval_name='eval'):
    """Evaluate factors using analysis_v2 QualityGate + FactorScorer."""
    qg = QualityGate(config={
        'ic_threshold': 0.03, 'ic_ir_threshold': 0.3, 'spread_threshold': 0.02,
        'rolling_window': 60, 'groups': 5, 'min_periods': 30,
        'periods': [1, 5, 10, 20],
    })
    scorer = FactorScorer()

    results = {}
    for i, name in enumerate(factor_names):
        if name not in panels:
            continue
        fp = panels[name]
        if fp.empty or len(fp) < 20:
            continue

        try:
            rets = {}
            for h in [1, 5, 10, 20]:
                cd = fp.index.intersection(returns_panels[h].index)
                cs = fp.columns.intersection(returns_panels[h].columns)
                rets[h] = returns_panels[h].loc[cd, cs]

            qgr = qg.validate_factor(fp, rets, name)
            sc = scorer.score(qgr, period=5, factor_name=name)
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
                'ann_spread': float(grp.annualized_spread) if grp else 0,
                'monotonicity': float(grp.monotonicity) if grp else 0,
                'max_dd': float(grp.max_drawdown) if grp else 0,
                'roll_ic_mean': float(stb.rolling_ic_mean) if stb else 0,
                'roll_ic_std': float(stb.rolling_ic_std) if stb else 0,
                'turnover': float(stb.turnover_ratio) if stb else 0,
                'coverage': float(cap.coverage_ratio) if cap else 0,
                'n_eff': float(cap.avg_effective_stocks) if cap else 0,
                'status': qgr.status,
                'dim_ic': sc.dimension_scores.get('ic', 0),
                'dim_ir': sc.dimension_scores.get('ir', 0),
                'dim_spread': sc.dimension_scores.get('spread', 0),
                'dim_stability': sc.dimension_scores.get('stability', 0),
                'dim_capacity': sc.dimension_scores.get('capacity', 0),
            }

            grade_str = results[name]['grade']
            log(f"  [{i+1:2d}/{len(factor_names):2d}] {name:<36s} Score={sc.total_score:5.1f} Grade={grade_str:>2s} IC={ic.ic_mean:+.4f} IR={ic.ic_ir:.3f} AnnSpread={grp.annualized_spread:+.4f} Status={qgr.status}")

        except Exception as e:
            log(f"  [{i+1:2d}/{len(factor_names):2d}] {name:<36s} ERROR: {e}")

    return results


# ══════════════════════════════════════════════════════════════════════
# 5. MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════

def run_pipeline():
    t_start = time.time()
    log("=" * 80)
    log("  CROSS-ASSET FACTOR MINING + EVALUATION PIPELINE")
    log(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  Pool: {POOL}  |  Range: {START} ~ {END}")
    log("=" * 80)

    # ── Load V3 factors ──
    log("\n" + "─" * 70)
    log("STEP 1: Load V3 existing cross-asset factors")
    log("─" * 70)
    v3_df = load_v3_factors()

    # ── Load price data ──
    price_df, cross_cols = load_price_data()

    # ── Compute NEW factors ──
    log("\n" + "─" * 70)
    log("STEP 2: Compute new cross-asset factors")
    log("─" * 70)
    new_factors = compute_factors(price_df, NEW_FACTOR_DEFS, 'new')

    # ── Build returns panels ──
    log("\n[Eval] Building returns panels...")
    close_pivot = price_df.pivot_table(index='trade_date', columns='stock_code', values='close', aggfunc='first').sort_index()
    returns_panels = {}
    for h in [1, 5, 10, 20]:
        r = close_pivot.pct_change(h).shift(-h)
        r = r.iloc[:-h]
        returns_panels[h] = r.dropna(how='all')
    log(f"  Returns panels: {len(returns_panels[1])} dates")

    # ── Evaluate V3 factors ──
    log("\n" + "─" * 70)
    log("STEP 3: Evaluate V3 existing factors")
    log("─" * 70)
    v3_factor_names = [c for c in v3_df.columns if c not in ('trade_date', 'stock_code')]
    v3_panels = build_factor_panel(v3_df, {n: v3_df[n] for n in v3_factor_names}, v3_factor_names)
    v3_results = evaluate_factors(v3_panels, returns_panels, v3_factor_names, 'V3')

    # ── Evaluate NEW factors ──
    log("\n" + "─" * 70)
    log("STEP 4: Evaluate NEW cross-asset factors")
    log("─" * 70)
    new_panels = build_factor_panel(price_df, new_factors, list(new_factors.keys()))
    new_results = evaluate_factors(new_panels, returns_panels, list(new_factors.keys()), 'NEW')

    # ── Merge & Rank ──
    log("\n" + "═" * 70)
    log("STEP 5: Combined Ranking")
    log("═" * 70)

    all_results = {}
    all_results.update(v3_results)
    all_results.update(new_results)

    if not all_results:
        log("[ERROR] No factors evaluated!")
        return

    df_results = pd.DataFrame(list(all_results.values()))
    df_results = df_results.sort_values('score', ascending=False).reset_index(drop=True)
    df_results.index += 1
    df_results.index.name = 'rank'

    csv_path = OUTPUT_DIR / 'cross_asset_v4_evaluation.csv'
    df_results.to_csv(csv_path, float_format='%.6f')
    log(f"\nSaved: {csv_path}")

    # Print ranking
    log(f"\n{'Rank':>5} {'Factor':<36s} {'Score':>6s} {'Grade':>4s} {'IC_mean':>8s} {'IC_IR':>7s} {'Sprd':>8s} {'Stb':>8s} {'Cov':>6s} {'Status':>7s}")
    log(f"{'─'*100}")
    for _, r in df_results.head(30).iterrows():
        log(f" {r.name:>4d}  {r['factor']:<36s} {r['score']:>6.1f} {r['grade']:>4s} {r['ic_mean']:>+8.5f} {r['ic_ir']:>7.4f} {r['ann_spread']:>+8.4f} {r['roll_ic_std']:>8.5f} {r['coverage']:>6.1%} {r['status']:>7s}")

    # Grade distribution
    log(f"\nGrade Distribution (ALL {len(df_results)} factors):")
    for g in ['A+','A','A-','B+','B','B-','C+','C','C-','D']:
        cnt = (df_results['grade'] == g).sum()
        if cnt:
            bar = '█' * max(1, cnt)
            log(f"  {g:3s} | {cnt:3d} | {bar}")
    log(f"  {'OTHER':3s} | {len(df_results) - sum((df_results['grade'] == g).sum() for g in ['A+','A','A-','B+','B','B-','C+','C','C-','D']):3d}")

    # Top 10 detailed
    log(f"\nTop 10 Factors (Detailed):")
    log(f"{'─'*80}")
    for _, r in df_results.head(10).iterrows():
        log(f"  {r['factor']:<36s}")
        log(f"    Score={r['score']:.1f} Grade={r['grade']} | IC={r['ic_mean']:+.5f} IR={r['ic_ir']:.4f} | "
            f"Spread={r['ann_spread']:+.4f} Mono={r['monotonicity']:.3f} DD={r['max_dd']:.3f} | "
            f"Stab={r['roll_ic_std']:.4f} Turn={r['turnover']:.3f} | "
            f"Cov={r['coverage']:.1%} N={r['n_eff']:.0f} | {r['status']}")
        log(f"    DIMS: IC={r['dim_ic']:.1f} IR={r['dim_ir']:.1f} Sprd={r['dim_spread']:.1f} "
            f"Stb={r['dim_stability']:.1f} Cap={r['dim_capacity']:.1f}")

    # ══════════════════════════════════════════════════════════════════
    # 6. GENERATE FINAL FACTOR DATA
    # ══════════════════════════════════════════════════════════════════

    log("\n" + "═" * 70)
    log("STEP 6: Generate Final Factor Data File")
    log("═" * 70)

    # Select factors with score >= 60 (B-) and all that are usable
    good_results = df_results[df_results['score'] >= 60].copy()
    if len(good_results) == 0:
        log("[WARNING] No factors with score >= 60. Using all evaluated.")

    selected_factors = good_results['factor'].tolist() if len(good_results) > 0 else df_results['factor'].tolist()
    # Also include V3 best performers
    v3_best = df_results[df_results['factor'].str.startswith('v3_')].head(10)['factor'].tolist()
    selected = list(dict.fromkeys(v3_best + selected_factors))  # deduplicate preserving order

    log(f"  Selected {len(selected)} factors for output")

    # Build final panel
    all_panels = {}
    all_panels.update(v3_panels)
    all_panels.update(new_panels)

    dates = sorted(set().union(*[p.index for name, p in all_panels.items() if name in selected]))
    stocks = sorted(set().union(*[p.columns for name, p in all_panels.items() if name in selected]))

    log(f"  Assembling panel: {len(dates)} dates x {len(stocks)} stocks x {len(selected)} factors")

    # Build long-format DataFrame
    rows_list = []
    for date in dates:
        for stock in stocks:
            row = {'trade_date': date, 'stock_code': stock}
            for name in selected:
                if name in all_panels:
                    p = all_panels[name]
                    if date in p.index and stock in p.columns:
                        v = p.loc[date, stock]
                        if pd.notna(v):
                            row[name] = float(v)
            rows_list.append(row)

    final_df = pd.DataFrame(rows_list)
    log(f"  Final DataFrame: {final_df.shape}")

    # Save
    parquet_path = OUTPUT_DIR / 'cross_asset_v4_factors_csi500.parquet'
    csv_path2 = OUTPUT_DIR / 'cross_asset_v4_factors_csi500.csv'

    final_df.to_parquet(parquet_path, index=False)
    final_df.to_csv(csv_path2, index=False, float_format='%.8f')

    log(f"\n  Saved parquet: {parquet_path}")
    log(f"  Saved CSV:     {csv_path2}")
    log(f"  Factors: {len(selected)}, Stocks: {len(stocks)}, Rows: {len(final_df)}")

    # Save metadata
    meta = {
        'generated_at': datetime.now().isoformat(),
        'pool': POOL,
        'date_range': [START, END],
        'n_factors': len(selected),
        'n_stocks': len(stocks),
        'n_rows': len(final_df),
        'factors': selected,
        'evaluation': {
            'n_v3_evaluated': len(v3_results),
            'n_new_evaluated': len(new_results),
            'best_factor': {
                'name': df_results.iloc[0]['factor'],
                'score': df_results.iloc[0]['score'],
                'grade': df_results.iloc[0]['grade'],
                'ic_mean': df_results.iloc[0]['ic_mean'],
                'ic_ir': df_results.iloc[0]['ic_ir'],
            }
        },
        'grade_distribution': df_results['grade'].value_counts().to_dict(),
    }
    with open(OUTPUT_DIR / 'cross_asset_v4_metadata.json', 'w') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # Summary
    elapsed = time.time() - t_start
    log(f"\n{'=' * 80}")
    log(f"  PIPELINE COMPLETE")
    log(f"  Total time: {elapsed:.1f}s")
    log(f"  V3 factors evaluated: {len(v3_results)}")
    log(f"  New factors evaluated: {len(new_results)}")
    log(f"  Factors in output: {len(selected)}")
    log(f"  Best factor: {df_results.iloc[0]['factor']} (Score={df_results.iloc[0]['score']:.1f}, Grade={df_results.iloc[0]['grade']})")
    if df_results.iloc[0]['grade'] in ('A', 'A+'):
        log(f"  🎉 TARGET ACHIEVED!")
    else:
        gap_a = 90 - df_results.iloc[0]['score']
        log(f"  Gap to A: {gap_a:.1f} points")
    log(f"  Output: {OUTPUT_DIR}")
    log(f"{'=' * 80}")

    return df_results, meta


if __name__ == '__main__':
    df_results, meta = run_pipeline()
