#!/usr/bin/env python3
"""Orthogonality Check: cross-asset factors vs stock-only baselines.

Computes daily IC time-series for top new factors and baselines,
then reports pairwise IC correlations.
"""
from __future__ import annotations

import logging, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("orthogonality")

from qsearch.lib.expression import compute_factor_values
REPO_ROOT = Path(__file__).resolve().parent.parent

def load_data(pool: str):
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(REPO_ROOT / "data"))
    df = dp.load_price_data(pool, "2015-01-01", "2025-12-31")
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    return df

def _daily_ic(factor_vals, fwd_ret):
    mask = factor_vals.notna() & fwd_ret.notna()
    if mask.sum() < 10:
        return None
    try:
        ic, _ = spearmanr(factor_vals[mask], fwd_ret[mask])
        return ic if not np.isnan(ic) else None
    except:
        return None

def compute_ic_series(expr, df, horizon=5):
    try:
        v = compute_factor_values(expr, df)
        if v is None or not isinstance(v, pd.Series) or v.nunique() <= 1:
            return pd.Series(dtype=float)
    except:
        return pd.Series(dtype=float)
    
    fwd_col = f"ret_{horizon}d"
    tmp = df[["trade_date"]].copy()
    tmp["f"] = v
    tmp["r"] = df[fwd_col]
    tmp = tmp.dropna(subset=["f", "r"])
    
    ics = {}
    for date, g in tmp.groupby("trade_date", sort=True):
        ic = _daily_ic(g["f"], g["r"])
        if ic is not None:
            ics[date] = ic
    return pd.Series(ics)

# Define factors to test
BASELINES = [
    ("rank_amount", "rank(amount)"),
    ("rank_stdvol", "rank(-ts_std(returns,20))"),
    ("rank_mom20", "rank(ts_mean(returns,20))"),
    ("rank_adv20", "rank(adv20)"),
    ("returns_1d", "returns"),
]

# Top genuine cross-asset factors from mining (excluding raw CA*rank which is just monotonic)
CROSS_FACTORS = [
    # Strategy B: Sensitivity
    ("cov_if_basis_40", "ts_cov(returns, if_basis, 40)"),
    ("corr_lag1_qvix300_20", "ts_corr(returns, ts_delta(qvix_300, 1), 20)"),
    ("corr_qvix300_20", "ts_corr(returns, qvix_300, 20)"),
    ("cov_ih_basis_40", "ts_cov(returns, ih_basis, 40)"),
    ("corr_if_basis_60", "ts_corr(returns, if_basis, 60)"),
    ("corr_lag5_qvix300_20", "ts_corr(returns, ts_delta(qvix_300, 5), 20)"),
    
    # Strategy D: Regime-switching where()
    ("where_calm_amount", "where(if_basis > 0 & hv_iv_spread > 0, rank(amount), (-1)*rank(amount))"),
    ("where_complacent_amount", "where(hv_iv_spread > 0 & qvix_300 < ts_mean(qvix_300,20), rank(amount), (-1)*rank(amount))"),
    ("where_hviv_pos_amount", "where(hv_iv_spread > 0, rank(amount), (-1)*rank(amount))"),
    ("where_qvix_high_stdvol", "where(qvix_300 > 1.5*ts_mean(qvix_300,20), rank(-ts_std(returns,20)), (-1)*rank(-ts_std(returns,20)))"),
    ("where_qvix_high_amount_neg", "where(qvix_300 > 1.5*ts_mean(qvix_300,20), rank(amount), (-1)*rank(amount))"),
    ("where_basis_neg_amount", "where(if_basis < 0, rank(amount), (-1)*rank(amount))"),
]

ALL_FACTORS = BASELINES + CROSS_FACTORS

def main():
    pool = "csi500"
    horizon = 5
    logger.info("Loading %s...", pool)
    df = load_data(pool)
    df[f"ret_{horizon}d"] = df.groupby("stock_code")["close"].pct_change(periods=-horizon).shift(-horizon)
    
    # Compute IC series for all factors
    ic_series = {}
    for name, expr in ALL_FACTORS:
        logger.info("Computing %s...", name)
        s = compute_ic_series(expr, df, horizon)
        if len(s) > 20:
            ic_series[name] = s
            logger.info("  %s: IC=%.4f IR=%.2f [%d days]", name, s.mean(), s.mean()/max(s.std(),1e-8), len(s))
    
    # Build correlation matrix
    ic_df = pd.DataFrame(ic_series)
    corr = ic_df.corr(method="spearman")
    
    print(f"\n{'='*80}")
    print(f"  ORTHOGONALITY ANALYSIS — CSI500, {horizon}d")
    print(f"{'='*80}\n")
    
    # Print correlation matrix
    names = [n for n in ic_series.keys()]
    print(f"  {'Factor':40s}", end="")
    for n2 in names:
        print(f"  {n2[:8]:>8s}", end="")
    print()
    print(f"  {'-'*40}", end="")
    for _ in names:
        print(f"  {'-'*8}", end="")
    print()
    
    for n1 in names:
        ic_val = ic_series[n1].mean()
        print(f"  {n1:40s}  {ic_val:+8.4f}", end="")
        for n2 in names:
            if n1 == n2:
                print(f"  {'——':>8s}", end="")
            else:
                print(f"  {corr.loc[n1,n2]:+8.3f}", end="")
        print()
    
    # Max correlation with baselines for each cross-asset factor
    baseline_names = [n for n,_ in BASELINES]
    print(f"\n{'='*80}")
    print(f"  INCREMENTAL VALUE: Cross-asset vs Baselines")
    print(f"{'='*80}")
    print(f"  {'Factor':40s} {'IC':>8s} {'Max|Corr|':>10s} {'With Baseline':>20s}")
    print(f"  {'-'*40} {'-'*8} {'-'*10} {'-'*20}")
    for name, expr in CROSS_FACTORS:
        if name not in ic_series:
            continue
        ic_v = ic_series[name].mean()
        max_corr = 0
        max_bl = ""
        for bl in baseline_names:
            if bl in corr.columns and name in corr.index:
                c = abs(corr.loc[name, bl])
                if c > max_corr:
                    max_corr = c
                    max_bl = bl
        print(f"  {name:40s} {ic_v:+8.4f}  {max_corr:10.3f}  {max_bl:20s}")
    
    # Summary
    print(f"\n{'='*80}")
    print(f"  SUMMARY")
    print(f"{'='*80}")
    print(f"  Total factors: {len(names)}")
    print(f"  Baselines: {len(baseline_names)}")
    print(f"  Cross-asset factors: {len(CROSS_FACTORS)}")
    
    # Count which cross-asset factors have |corr| < 0.5 with all baselines (i.e., are orthogonal)
    orthogonal = 0
    for name, expr in CROSS_FACTORS:
        if name not in ic_series:
            continue
        max_c = max(abs(corr.loc[name, bl]) for bl in baseline_names if bl in corr.columns)
        if max_c < 0.5:
            orthogonal += 1
            print(f"  ✅ {name:40s} — ORTHOGONAL (max|ρ|={max_c:.3f})")
        else:
            print(f"  ⚠️  {name:40s} — CORRELATED (max|ρ|={max_c:.3f})")
    
    print(f"\n  Orthogonal cross-asset factors: {orthogonal}/{len(CROSS_FACTORS)}")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
