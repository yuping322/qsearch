#!/usr/bin/env python3
"""
Validation: Are raw CA×rank factors just monotonic transforms?

Hypothesis: Since cross-asset variables (qvix_300, if_basis, etc.) are
market-level scalars (same for all stocks on a given day), multiplying
them by rank(stock_factor) just scales/reflects the ranks without changing
cross-sectional ordering. If true, the daily IC series should be either
IDENTICAL or a perfect sign-flip of the baseline factor's IC series.

Tests:
 1. Daily IC time-series correlation between raw_CA×rank and baseline rank()
 2. Exact daily IC match (should be ±1.0 correlation if monotonic)
 3. Prints whether each raw factor is a "dead transform" or genuinely novel
"""
from __future__ import annotations

import logging, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("validate_raw_ca")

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


def main():
    pool = "csi500"
    horizon = 5
    logger.info("Loading %s data...", pool)
    df = load_data(pool)
    df[f"ret_{horizon}d"] = df.groupby("stock_code")["close"].pct_change(periods=-horizon).shift(-horizon)
    logger.info("Data: %d rows, %d stocks, %d dates",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique())

    # Baselines (stock-only factors)
    baselines = {
        "rank_amount": "rank(amount)",
        "rank_stdvol": "rank(-ts_std(returns,20))",
        "rank_mom20": "rank(ts_mean(returns,20))",
    }

    # Raw CA × rank factors (suspected monotonic transforms)
    ca_vars = ["if_basis", "if_basis_csi500", "ih_basis", "qvix_300", "qvix_50", "hv_iv_spread"]
    stock_factors = [
        ("amount", "rank(amount)"),
        ("stdvol", "rank(-ts_std(returns,20))"),
    ]

    raw_factors = {}
    for ca_var in ca_vars:
        for sf_name, sf_expr in stock_factors:
            name = f"raw_{ca_var}_x_{sf_name}"
            expr = f"(-1)*{ca_var}*{sf_expr}"
            raw_factors[name] = expr

    # Also test z-scored versions
    z_factors = {}
    for ca_var in ca_vars:
        for sf_name, sf_expr in stock_factors:
            name = f"z_{ca_var}_x_{sf_name}"
            expr = f"(-1)*ts_zscore({ca_var},20)*{sf_expr}"
            z_factors[name] = expr

    # Compute IC series
    print(f"\n{'='*80}")
    print(f"  VALIDATION: Raw CA×Rank — Monotonic Transform Check")
    print(f"  Pool: {pool.upper()}, Horizon: {horizon}d")
    print(f"{'='*80}")

    all_series = {}

    for label, expr in baselines.items():
        logger.info("Computing baseline: %s...", label)
        s = compute_ic_series(expr, df, horizon)
        if len(s) > 20:
            all_series[label] = s
            logger.info("  %s: IC=%.4f IR=%.2f [%d days]", label, s.mean(), s.mean()/max(s.std(),1e-8), len(s))

    for factors, family in [(raw_factors, "Raw CA×rank"), (z_factors, "Z-scored CA×rank")]:
        print(f"\n  ─── {family} ───")
        for name, expr in factors.items():
            logger.info("Computing %s...", name)
            s = compute_ic_series(expr, df, horizon)
            if len(s) < 20:
                logger.info("  %s: skipped (insufficient data)", name)
                continue
            all_series[name] = s
            ic_val = s.mean()
            ir_val = ic_val / max(s.std(), 1e-8)

            # Compare with baseline
            # Determine which baseline this factor wraps
            baseline_key = None
            for bl_name, _ in baselines.items():
                if bl_name.replace("rank_", "") in name:
                    baseline_key = bl_name
                    break

            if baseline_key and baseline_key in all_series:
                # Align dates
                common = s.index.intersection(all_series[baseline_key].index)
                if len(common) > 20:
                    s_a = s.loc[common].values
                    s_b = all_series[baseline_key].loc[common].values
                    corr = np.corrcoef(s_a, s_b)[0, 1]
                    exact_match = np.allclose(s_a, s_b) or np.allclose(s_a, -s_b)

                    if exact_match:
                        verdict = "⚠️  DEAD TRANSFORM — exact daily IC match with baseline (just a scalar scaling)"
                    elif abs(corr) > 0.99:
                        verdict = f"⚠️  NEAR-DEAD — |ρ|={corr:.4f} with {baseline_key}"
                    elif abs(corr) > 0.9:
                        verdict = f"🔶 HIGH CORR — |ρ|={corr:.4f} with {baseline_key} (mild differentiation)"
                    else:
                        verdict = f"✅ GENUINE — |ρ|={corr:.4f} with {baseline_key}"
                else:
                    verdict = f"  INSUFFICIENT OVERLAP ({len(common)} days)"
            else:
                verdict = "  NO BASELINE MATCH"

            print(f"  {name:40s} IC={ic_val:+8.4f} IR={ir_val:6.2f}  {verdict}")

    # Summary table
    print(f"\n{'='*80}")
    print(f"  SUMMARY")
    print(f"{'='*80}")
    print(f"\n  Baselines for reference:")
    for bl_name in baselines:
        if bl_name in all_series:
            s = all_series[bl_name]
            print(f"    {bl_name:40s} IC={s.mean():+8.4f} IR={s.mean()/max(s.std(),1e-8):6.2f}")

    # Count dead transforms
    dead_count = 0
    genuine_count = 0
    for name in list(raw_factors.keys()) + list(z_factors.keys()):
        if name not in all_series:
            continue
        s = all_series[name]
        baseline_key = None
        for bl_name in baselines:
            if bl_name.replace("rank_", "") in name:
                baseline_key = bl_name
                break
        if baseline_key and baseline_key in all_series:
            common = s.index.intersection(all_series[baseline_key].index)
            if len(common) > 20:
                corr = abs(np.corrcoef(s.loc[common].values, all_series[baseline_key].loc[common].values)[0, 1])
                if corr > 0.99:
                    dead_count += 1
                else:
                    genuine_count += 1

    print(f"\n  Dead transforms (|ρ|>0.99): {dead_count}")
    print(f"  Genuine differentiators: {genuine_count}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
