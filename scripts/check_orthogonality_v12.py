#!/usr/bin/env python3
"""V12 Zhihu Top Factor Orthogonality Check.

Computes daily IC time-series correlations between the top 8 factors
to verify they provide orthogonal alpha.
"""
from __future__ import annotations
import logging, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, "/Users/yuping/Downloads/git/qsearch")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("v12_orthogonality")
REPO_ROOT = Path("/Users/yuping/Downloads/git/qsearch")
from qsearch.lib.expression import compute_factor_values

def load_data(pool: str):
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(REPO_ROOT / "data"))
    df = dp.load_price_data(pool, "2024-01-01", "2026-06-18")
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
    except Exception as e:
        logger.warning("  FAILED: %s", e)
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

# Top 8 factors covering 5 diverse themes
FACTORS = [
    ("neg_ts_corr_close_vol_10", "rank(negate(ts_corr(close, volume, 10)))"),
    ("group_rank_ts_corr_close_amt_20_sector", "group_rank(ts_corr(close, amount, 20), sector)"),
    ("decay_linear_ts_corr_ts_delta_close5_vol5_10_5", "rank(decay_linear(ts_corr(ts_delta(close, 5), ts_delta(volume, 5), 10), 5))"),
    ("rank_ts_delta_pe_ttm_20_div_ts_mean_pe_ttm_60", "rank(ts_delta(pe_ttm, 20) / ts_mean(pe_ttm, 60))"),
    ("indneutralize_neg_ts_delta_pe_ttm_20_industry", "indneutralize(rank(negate(ts_delta(pe_ttm, 20))), industry)"),
    ("group_rank_ts_std_returns_20_industry", "group_rank(ts_std(returns, 20), industry)"),
    ("rank_ts_argmax_close_20_minus_ts_argmin_close_20", "rank(ts_argmax(close, 20) - ts_argmin(close, 20))"),
    ("rank_ts_mean_vol_5_div_ts_mean_vol_60_minus_1", "rank(ts_mean(volume, 5) / ts_mean(volume, 60) - 1)"),
]

# Also check correlation with baseline factors
BASELINES = [
    ("rank_neg_ts_std_returns_20", "rank(-ts_std(returns, 20))"),
    ("rank_mom_20", "rank(ts_mean(returns, 20))"),
    ("rank_neg_pe_ttm", "rank(negate(pe_ttm))"),
    ("rank_neg_pb", "rank(negate(pb))"),
]

ALL_FACTORS = FACTORS + BASELINES

def main():
    pool = "csi1000"
    horizon = 5
    logger.info("Loading %s data...", pool)
    t0 = time.time()
    df = load_data(pool)
    df[f"ret_{horizon}d"] = df.groupby("stock_code")["close"].pct_change(periods=-horizon).shift(-horizon)
    logger.info("Loaded %d rows, %d stocks in %.0fs", len(df), df["stock_code"].nunique(), time.time()-t0)

    # Compute IC series for all factors
    ic_series = {}
    for name, expr in ALL_FACTORS:
        logger.info("Computing %s...", name)
        t1 = time.time()
        s = compute_ic_series(expr, df, horizon)
        if len(s) > 20:
            ic_series[name] = s
            mean_ic = s.mean()
            ir_ = mean_ic / max(s.std(), 1e-8)
            logger.info("  IC=%.4f IR=%.2f [%d days, %.0fs]", mean_ic, ir_, len(s), time.time()-t1)
        else:
            logger.warning("  Insufficient data (%d days), skipping", len(s))
    
    if len(ic_series) < 4:
        logger.error("Too few factors with valid IC series (%d), aborting", len(ic_series))
        return
    
    # Build correlation matrix
    ic_df = pd.DataFrame(ic_series)
    corr = ic_df.corr(method="spearman")
    
    names = [n for n in ALL_FACTORS if n in ic_series]
    
    print(f"\n{'='*100}")
    print(f"  V12 TOP FACTOR ORTHOGONALITY — {pool}, {horizon}d")
    print(f"{'='*100}\n")
    
    # Print correlation matrix with factor names
    print(f"  {'Factor':55s} {'MeanIC':>8s}", end="")
    for n2 in names:
        print(f"  {n2[:12]:>12s}", end="")
    print()
    print(f"  {'-'*55} {'-'*8}", end="")
    for _ in names:
        print(f"  {'-'*12}", end="")
    print()
    
    for n1 in names:
        ic_val = ic_series[n1].mean()
        ir_val = ic_val / max(ic_series[n1].std(), 1e-8)
        print(f"  {n1:55s} {ic_val:+7.4f} {ir_val:+5.2f}", end="")
        for n2 in names:
            if n1 == n2:
                print(f"  {'——':>12s}", end="")
            else:
                print(f"  {corr.loc[n1,n2]:+12.3f}", end="")
        print()
    
    # Summary for top 8 factors vs baselines
    factor_names = [n for n,_ in FACTORS if n in ic_series]
    baseline_names = [n for n,_ in BASELINES if n in ic_series]
    
    print(f"\n{'='*100}")
    print(f"  CROSS-CORRELATION WITH BASELINES")
    print(f"{'='*100}")
    print(f"  {'Factor':55s} {'IC':>8s} {'IR':>6s} {'Max|ρ| vs Baseline':>20s} {'Most-Correlated Baseline':>30s}")
    print(f"  {'-'*55} {'-'*8} {'-'*6} {'-'*20} {'-'*30}")
    
    for name in factor_names:
        ic_v = ic_series[name].mean()
        ir_v = ic_v / max(ic_series[name].std(), 1e-8)
        max_corr = 0
        max_bl = ""
        for bl in baseline_names:
            if bl in corr.columns and name in corr.index:
                c = abs(corr.loc[name, bl])
                if c > max_corr:
                    max_corr = c
                    max_bl = bl
        print(f"  {name:55s} {ic_v:+8.4f} {ir_v:+6.2f}  {max_corr:19.3f}  {max_bl:30s}")
    
    # Mutual correlations within top 8 factors (not vs baselines)
    print(f"\n{'='*100}")
    print(f"  MUTUAL CORRELATIONS WITHIN TOP 8 FACTORS")
    print(f"{'='*100}")
    
    # Average pairwise |ρ|
    pairs = []
    for i, n1 in enumerate(factor_names):
        max_c = 0
        max_n = ""
        for j, n2 in enumerate(factor_names):
            if i < j:
                c = abs(corr.loc[n1, n2])
                pairs.append((n1, n2, c))
                if c > max_c:
                    max_c = c
                    max_n = n2
        print(f"  {n1:55s} — max|ρ|={max_c:.3f} with {max_n[:20]}")
    
    avg_corr = sum(p[2] for p in pairs) / max(len(pairs), 1)
    print(f"\n  Average pairwise |ρ| within top 8: {avg_corr:.3f}")
    
    # Count orthogonal factors (|ρ| < 0.5 with ALL other factors)
    print(f"\n{'='*100}")
    print(f"  ORTHOGONALITY VERDICT")
    print(f"{'='*100}")
    orthogonal_count = 0
    for n1 in factor_names:
        max_with_any = 0
        for n2 in factor_names:
            if n1 != n2 and n2 in corr.columns and n1 in corr.index:
                c = abs(corr.loc[n1, n2])
                if c > max_with_any:
                    max_with_any = c
        for bl in baseline_names:
            if bl in corr.columns and n1 in corr.index:
                c = abs(corr.loc[n1, bl])
                if c > max_with_any:
                    max_with_any = c
        
        if max_with_any < 0.5:
            orthogonal_count += 1
            print(f"  ✅ {n1:55s} — ORTHOGONAL (max|ρ|={max_with_any:.3f})")
        else:
            print(f"  ⚠️  {n1:55s} — CORRELATED (max|ρ|={max_with_any:.3f})")
    
    print(f"\n  Orthogonal factors: {orthogonal_count}/{len(factor_names)}")
    print(f"{'='*100}")

if __name__ == "__main__":
    main()
