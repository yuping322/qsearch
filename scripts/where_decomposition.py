#!/usr/bin/env python3
"""
Decomposition Analysis for Strategy D: where() Regime-Switching Factors.

Question: Does the where() factor's predictive power come from:
  (a) The underlying stock factor (e.g., rank(amount)) — which is already well-known?
  (b) The regime timing accuracy?
  (c) Genuine new interaction?

Theory: For where(condition, factor, -factor):
  - When condition = True:  where_factor = factor  ⇒ daily IC = baseline_IC
  - When condition = False: where_factor = -factor ⇒ daily IC = -baseline_IC
  
  Therefore: where_IC ≈ baseline_IC × (2 × regime_accuracy − 1)
  where regime_accuracy = P(condition picks correct direction)

This script verifies this decomposition empirically.
"""
from __future__ import annotations

import logging, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("where_decomp")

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


def get_daily_factor_value(expr, df):
    """Get daily cross-sectional factor values (used to compute per-date regime accuracy)."""
    try:
        v = compute_factor_values(expr, df)
        return v if isinstance(v, pd.Series) else None
    except:
        return None


# where() factors to decompose
WHERE_FACTORS = [
    ("where_calm_amount", "where(if_basis > 0 & hv_iv_spread > 0, rank(amount), (-1)*rank(amount))", "rank(amount)"),
    ("where_hv_iv_pos_amount", "where(hv_iv_spread > 0, rank(amount), (-1)*rank(amount))", "rank(amount)"),
    ("where_complacent_low_iv_amount", "where(hv_iv_spread > 0 & qvix_300 < ts_mean(qvix_300,20), rank(amount), (-1)*rank(amount))", "rank(amount)"),
    ("where_stress_amount", "where(if_basis < 0 & hv_iv_spread < 0, rank(amount), (-1)*rank(amount))", "rank(amount)"),
    ("where_basis_neg_amount", "where(if_basis < 0, rank(amount), (-1)*rank(amount))", "rank(amount)"),
    ("where_qvix_high_1.5x_stdvol", "where(qvix_300 > 1.5*ts_mean(qvix_300,20), rank(-ts_std(returns,20)), (-1)*rank(-ts_std(returns,20)))", "rank(-ts_std(returns,20))"),
    ("where_panic_high_iv_amount", "where(hv_iv_spread < 0 & qvix_300 > ts_mean(qvix_300,20), rank(amount), (-1)*rank(amount))", "rank(amount)"),
    ("where_hv_iv_pos_stdvol", "where(hv_iv_spread > 0, rank(-ts_std(returns,20)), (-1)*rank(-ts_std(returns,20)))", "rank(-ts_std(returns,20))"),
]


def main():
    pool = "csi500"
    horizon = 5
    logger.info("Loading %s data...", pool)
    df = load_data(pool)
    df[f"ret_{horizon}d"] = df.groupby("stock_code")["close"].pct_change(periods=-horizon).shift(-horizon)
    logger.info("Data: %d rows, %d stocks, %d dates",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique())

    print(f"\n{'='*100}")
    print(f"  where() FACTOR DECOMPOSITION")
    print(f"  Pool: {pool.upper()}, Horizon: {horizon}d")
    print(f"{'='*100}")

    # For each where() factor, decompose the IC into baseline + regime timing
    for name, where_expr, baseline_expr in WHERE_FACTORS:
        logger.info("Decomposing %s...", name)
        
        # Compute IC series for where() and baseline
        where_ic = compute_ic_series(where_expr, df, horizon)
        baseline_ic = compute_ic_series(baseline_expr, df, horizon)
        
        if len(where_ic) < 20 or len(baseline_ic) < 20:
            logger.info("  %s: insufficient data", name)
            continue
        
        # Align dates
        common = where_ic.index.intersection(baseline_ic.index)
        if len(common) < 20:
            continue
        where_v = where_ic.loc[common].values
        baseline_v = baseline_ic.loc[common].values
        
        # 1. Check correlation between where_IC and baseline_IC
        ic_corr = np.corrcoef(where_v, baseline_v)[0, 1]
        
        # 2. Check: when is where_IC ≈ baseline_IC vs where_IC ≈ -baseline_IC?
        # This tells us the regime accuracy
        same_sign = (where_v > 0) == (baseline_v > 0)
        regime_accuracy = same_sign.mean()
        
        # 3. The decomposition equation
        # where_IC_i = baseline_IC_i × (2 × accuracy_i - 1)
        # If regime accuracy is constant p, then:
        # E[where_IC] = E[baseline_IC] × (2p - 1)
        expected_where_mean = baseline_v.mean() * (2 * regime_accuracy - 1)
        actual_where_mean = where_v.mean()
        
        # 4. More detailed: compute per-date accuracy
        # On days where condition=True, where_IC should ≈ baseline_IC
        # On days where condition=False, where_IC should ≈ -baseline_IC
        prediction = np.where(same_sign, baseline_v, -baseline_v)
        prediction_error = np.mean((where_v - prediction) ** 2)
        naive_error = np.mean((where_v - baseline_v) ** 2)
        improvement = (naive_error - prediction_error) / naive_error * 100
        
        print(f"\n  {'─'*80}")
        print(f"  [{name}]")
        print(f"  {'─'*80}")
        print(f"    where()  IC = {actual_where_mean:+.4f}  IR = {actual_where_mean/max(where_v.std(),1e-8):.2f}")
        print(f"    baseline IC = {baseline_v.mean():+.4f}  IR = {baseline_v.mean()/max(baseline_v.std(),1e-8):.2f}")
        print(f"    IC correlation: ρ = {ic_corr:.4f}")
        print(f"    Regime accuracy (same-direction days): {regime_accuracy:.1%}")
        print(f"    Expected where() IC = baseline_IC × (2×accuracy - 1) = {baseline_v.mean():+.4f} × ({2*regime_accuracy-1:+.4f}) = {expected_where_mean:+.4f}")
        print(f"    Actual where() IC = {actual_where_mean:+.4f}")
        print(f"    Prediction error (signed regime model): MSE = {prediction_error:.6f}")
        print(f"    Improvement over naive baseline model: {improvement:.1f}%")
        
        # 5. Regime accuracy analysis: is the regime timing itself predictive?
        # Test if regime condition predicts sign of returns
        # This would mean the regime condition adds value beyond the baseline
        cond = get_daily_factor_value(where_expr, df)
        if cond is not None:
            cond_sign = np.sign(cond)
            fwd_col = f"ret_{horizon}d"
            tmp = df[["trade_date"]].copy()
            tmp["cond_sign"] = cond_sign
            tmp["fwd_ret"] = df[fwd_col]
            tmp = tmp.dropna()
            
            # Does the regime direction predict returns?
            reg_ics = {}
            for date, g in tmp.groupby("trade_date", sort=True):
                mask = g["cond_sign"].notna() & g["fwd_ret"].notna()
                if mask.sum() < 10:
                    continue
                ic = _daily_ic(g["cond_sign"], g["fwd_ret"])
                if ic is not None:
                    reg_ics[date] = ic
            
            if len(reg_ics) > 20:
                reg_ic_vals = list(reg_ics.values())
                reg_mean_ic = np.mean(reg_ic_vals)
                print(f"    Regime condition direction IC = {reg_mean_ic:+.4f}  (does regime predict returns?)")
    
    print(f"\n{'='*100}")
    print(f"  SUMMARY: REGIME SWITCHING VALUE")
    print(f"{'='*100}")
    print(f"  If where() IC ≈ baseline_IC × (2×accuracy - 1), and accuracy ≈ 0.5,")
    print(f"  the where() factor adds NO value beyond the baseline factor.")
    print(f"  The question is: does the regime timing improve or degrade the baseline?")
    print(f"  If accuracy > 0.5: regime timing is net beneficial")
    print(f"  If accuracy < 0.5: regime timing is net harmful")
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
