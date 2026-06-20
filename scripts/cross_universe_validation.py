#!/usr/bin/env python3
"""
Cross-Universe Validation for Top Cross-Asset Factors.

Tests the best CSI500 factors on HS300 and CSI1000 universes.
Focused on Strategy B (sensitivity) and Strategy D (where/regime) factors.
"""
from __future__ import annotations

import logging, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cross_uni")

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

def compute_ic_series(expr, df, horizon):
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


# Top factors from CSI500 v2 mining (best IC/IR, by strategy)
TOP_FACTORS = [
    # Strategy B: Covariance (best)
    ("B_cov", "cov_returns_if_basis_40", "ts_cov(returns, if_basis, 40)"),
    ("B_cov", "cov_returns_ih_basis_40", "ts_cov(returns, ih_basis, 40)"),
    ("B_cov", "cov_returns_if_basis_20", "ts_cov(returns, if_basis, 20)"),
    
    # Strategy B: Correlation
    ("B_corr", "corr_returns_qvix_300_20", "ts_corr(returns, qvix_300, 20)"),
    ("B_corr", "corr_returns_qvix_300_40", "ts_corr(returns, qvix_300, 40)"),
    ("B_corr", "corr_returns_if_basis_60", "ts_corr(returns, if_basis, 60)"),
    ("B_corr", "corr_returns_if_basis_40", "ts_corr(returns, if_basis, 40)"),
    ("B_corr", "corr_returns_qvix_50_20", "ts_corr(returns, qvix_50, 20)"),
    
    # Strategy B: Lagged correlation (stock reaction delay)
    ("B_lag", "corr_returns_lag1_qvix_300_20", "ts_corr(returns, ts_delta(qvix_300, 1), 20)"),
    ("B_lag", "corr_returns_lag5_qvix_300_20", "ts_corr(returns, ts_delta(qvix_300, 5), 20)"),
    ("B_lag", "corr_returns_lag2_qvix_300_20", "ts_corr(returns, ts_delta(qvix_300, 2), 20)"),
    ("B_lag", "corr_returns_lag1_if_basis_20", "ts_corr(returns, ts_delta(if_basis, 1), 20)"),
    
    # Strategy B: Vol sensitivity
    ("B_vol", "corr_vol_if_basis_20", "ts_corr(ts_std(returns,5), if_basis, 20)"),
    
    # Strategy D: Regime-switching where() — top performers
    ("D_where", "where_calm_amount", "where(if_basis > 0 & hv_iv_spread > 0, rank(amount), (-1)*rank(amount))"),
    ("D_where", "where_complacent_low_iv_amount", "where(hv_iv_spread > 0 & qvix_300 < ts_mean(qvix_300,20), rank(amount), (-1)*rank(amount))"),
    ("D_where", "where_hv_iv_pos_amount", "where(hv_iv_spread > 0, rank(amount), (-1)*rank(amount))"),
    ("D_where", "where_panic_high_iv_amount", "where(hv_iv_spread < 0 & qvix_300 > ts_mean(qvix_300,20), rank(amount), (-1)*rank(amount))"),
    ("D_where", "where_qvix_high_1.5x_stdvol", "where(qvix_300 > 1.5*ts_mean(qvix_300,20), rank(-ts_std(returns,20)), (-1)*rank(-ts_std(returns,20)))"),
    ("D_where", "where_stress_amount", "where(if_basis < 0 & hv_iv_spread < 0, rank(amount), (-1)*rank(amount))"),
    ("D_where", "where_basis_neg_amount", "where(if_basis < 0, rank(amount), (-1)*rank(amount))"),
]

# Baselines for reference
BASELINES = [
    ("baseline", "rank_amount", "rank(amount)"),
    ("baseline", "rank_stdvol", "rank(-ts_std(returns,20))"),
    ("baseline", "rank_mom20", "rank(ts_mean(returns,20))"),
]

ALL_FACTORS = TOP_FACTORS + BASELINES

POOLS = {"hs300": "HS300", "csi500": "CSI500", "csi1000": "CSI1000"}
HORIZONS = [5, 10, 20]


def main():
    results = []
    
    for pool, pool_label in POOLS.items():
        logger.info("=" * 60)
        logger.info("Loading %s...", pool)
        t0 = time.time()
        df = load_data(pool)
        for h in HORIZONS:
            fwd = f"ret_{h}d"
            if fwd not in df.columns:
                df[fwd] = df.groupby("stock_code")["close"].pct_change(periods=-h).shift(-h)
        dt = time.time() - t0
        logger.info("%s: %d rows, %d stocks, %d dates (%.1fs)",
                    pool_label, len(df), df["stock_code"].nunique(), df["trade_date"].nunique(), dt)
        
        for cat, name, expr in ALL_FACTORS:
            t0 = time.time()
            for h in HORIZONS:
                s = compute_ic_series(expr, df, h)
                if len(s) < 20:
                    continue
                ic_val = float(s.mean())
                ir_val = ic_val / max(float(s.std()), 1e-8)
                results.append({
                    "pool": pool_label,
                    "category": cat,
                    "name": name,
                    "horizon": h,
                    "n_days": len(s),
                    "mean_ic": round(ic_val, 5),
                    "ic_ir": round(ir_val, 3),
                })
            logger.info("  %s: %s (%.1fs)", pool_label, name, time.time() - t0)
    
    df_r = pd.DataFrame(results)
    
    # Print cross-universe comparison
    print(f"\n{'='*120}")
    print(f"  CROSS-UNIVERSE VALIDATION")
    print(f"{'='*120}")
    
    # For each factor, show IC across all pools at each horizon
    for name in sorted(set(r["name"] for r in results)):
        sub = df_r[df_r["name"] == name]
        if sub.empty:
            continue
        cat = sub["category"].iloc[0]
        print(f"\n  [{cat}] {name}")
        print(f"  {'Pool':>10s}", end="")
        for h in HORIZONS:
            print(f"  {'IC_'+str(h)+'d':>10s}  {'IR_'+str(h)+'d':>8s}", end="")
        print()
        print(f"  {'-'*10}", end="")
        for h in HORIZONS:
            print(f"  {'-'*10}  {'-'*8}", end="")
        print()
        for pool_label in ["HS300", "CSI500", "CSI1000"]:
            s = sub[sub["pool"] == pool_label]
            print(f"  {pool_label:>10s}", end="")
            for h in HORIZONS:
                row = s[s["horizon"] == h]
                if not row.empty:
                    r = row.iloc[0]
                    print(f"  {r['mean_ic']:+10.4f}  {r['ic_ir']:>8.2f}", end="")
                else:
                    print(f"  {'N/A':>10s}  {'N/A':>8s}", end="")
            print()
    
    # Summary: best factor per pool
    print(f"\n{'='*120}")
    print(f"  BEST FACTOR PER POOL (by mean |IC|)")
    print(f"{'='*120}")
    for pool_label in ["HS300", "CSI500", "CSI1000"]:
        sub = df_r[(df_r["pool"] == pool_label) & (df_r["category"] != "baseline")]
        if sub.empty:
            continue
        best = sub.loc[sub["mean_ic"].abs().idxmax()]
        print(f"  {pool_label:>10s}: {best['name']:40s} IC={best['mean_ic']:+7.4f} IR={best['ic_ir']:.2f} h={best['horizon']}d")
    
    # Cross-universe stability
    print(f"\n{'='*120}")
    print(f"  CROSS-UNIVERSE STABILITY")
    print(f"{'='*120}")
    print(f"  A factor is 'stable' if IC has same sign across ALL pools at a given horizon")
    stable_count = 0
    for name in sorted(set(r["name"] for r in results)):
        sub = df_r[(df_r["name"] == name) & (df_r["category"] != "baseline")]
        for h in HORIZONS:
            sub_h = sub[sub["horizon"] == h]
            if len(sub_h) < 2:
                continue
            ics = sub_h["mean_ic"].values
            if all(ic > 0 for ic in ics) or all(ic < 0 for ic in ics):
                avg_ic = np.mean(ics)
                min_ic = min(ics)
                stable_count += 1
                print(f"  ✅ {name:45s} h={h}d  ICs={'/'.join(f'{ic:+5.3f}' for ic in ics)}  avg={avg_ic:+5.3f}")
    
    print(f"\n  Stable factors: {stable_count}")
    print(f"{'='*120}")
    
    # Save
    out_path = REPO_ROOT / "output" / "cross_universe_validation.csv"
    df_r.to_csv(out_path, index=False)
    logger.info("Saved to %s", out_path)
    print(f"\nFull results saved to {out_path}")


if __name__ == "__main__":
    main()
