#!/usr/bin/env python3
"""
Strategy A Subperiod Robustness Analysis.

Tests whether the time-series predictive power of cross-asset variables
is stable across different market regimes / subperiods.

Periods:
  2015-2017:  Volatile recovery (crash -> repair)
  2018-2020:  Trade war -> COVID
  2021-2023:  Post-COVID recovery -> regulatory crackdown
  2024-2025:  Recent period
"""
from __future__ import annotations

import argparse, logging, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("strategy_a_sub")

REPO_ROOT = Path(__file__).resolve().parent.parent

CA_VARS = ["if_basis", "if_basis_csi500", "ih_basis", "if_basis_csi1000",
           "qvix_300", "qvix_500", "qvix_50",
           "pcr_50etf", "pcr_300etf", "pcr_500etf",
           "hv_iv_spread", "rv_300_20d", "iv_300"]

PERIODS = {
    "2015-2017": ("2015-01-01", "2017-12-31"),
    "2018-2020": ("2018-01-01", "2020-12-31"),
    "2021-2023": ("2021-01-01", "2023-12-31"),
    "2024-2025": ("2024-01-01", "2025-12-31"),
    "full_2015_2025": ("2015-01-01", "2025-12-31"),
}

HORIZONS = [5, 10, 20]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500", choices=["hs300", "csi500", "csi1000"])
    args = parser.parse_args()
    
    # Load full data
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(REPO_ROOT / "data"))
    df = dp.load_price_data(args.pool, "2015-01-01", "2025-12-31")
    logger.info("Loaded full data: %d rows, %d dates", len(df), df["trade_date"].nunique())
    
    # Extract daily CA data and index returns
    ca_cols = [c for c in CA_VARS if c in df.columns]
    daily_ca = df.groupby("trade_date")[ca_cols].first().reset_index()
    daily_rets = df.groupby("trade_date")["pct_change"].mean().rename("idx_ret")
    daily_ca = daily_ca.merge(daily_rets, on="trade_date", how="left")
    daily_ca = daily_ca.sort_values("trade_date")
    
    # Forward returns
    for h in HORIZONS:
        fwd_col = f"idx_fwd_{h}d"
        daily_ca[fwd_col] = daily_ca["idx_ret"].shift(-h).rolling(h, min_periods=h).sum()
    
    results = []
    
    for period_label, (start, end) in PERIODS.items():
        sub = daily_ca[(daily_ca["trade_date"] >= start) & (daily_ca["trade_date"] <= end)].copy()
        if len(sub) < 30:
            continue
        
        for var in ca_cols:
            if var not in sub.columns:
                continue
            for h in HORIZONS:
                fwd_col = f"idx_fwd_{h}d"
                if fwd_col not in sub.columns:
                    continue
                tmp = sub[[var, fwd_col]].dropna()
                if len(tmp) < 20:
                    continue
                
                x = tmp[var].values
                y = tmp[fwd_col].values
                try:
                    ic, pval = spearmanr(x, y)
                    if np.isnan(ic):
                        continue
                except:
                    continue
                
                results.append({
                    "period": period_label,
                    "variable": var,
                    "horizon": h,
                    "n_days": len(tmp),
                    "rank_ic": round(ic, 5),
                    "p_value": round(pval, 4),
                    "abs_ic": round(abs(ic), 5),
                })
    
    df_r = pd.DataFrame(results)
    
    # Print results
    print(f"\n{'='*120}")
    print(f"  STRATEGY A: SUBPERIOD ROBUSTNESS — {args.pool.upper()}")
    print(f"{'='*120}")
    
    # Per-variable, show IC across periods
    for var in sorted(df_r["variable"].unique()):
        sub = df_r[df_r["variable"] == var]
        print(f"\n  {var}")
        print(f"  {'Period':15s}", end="")
        for h in HORIZONS:
            print(f"  {f'IC_{h}d':>8s}  {'p-val':>6s}  {'N':>5s}", end="")
        print()
        print(f"  {'-'*15}", end="")
        for h in HORIZONS:
            print(f"  {'-'*8}  {'-'*6}  {'-'*5}", end="")
        print()
        
        for period_label in PERIODS:
            sp = sub[sub["period"] == period_label]
            print(f"  {period_label:15s}", end="")
            for h in HORIZONS:
                row = sp[sp["horizon"] == h]
                if not row.empty:
                    r = row.iloc[0]
                    sig = "**" if r["p_value"] < 0.01 else ("*" if r["p_value"] < 0.05 else "")
                    print(f"  {r['rank_ic']:+8.4f}{sig:2s} {r['p_value']:6.4f} {r['n_days']:5d}", end="")
                else:
                    print(f"  {'N/A':>8s}  {'N/A':>6s}  {'N/A':>5s}", end="")
            print()
    
    # Stability summary
    print(f"\n{'='*120}")
    print(f"  SIGN STABILITY ANALYSIS")
    print(f"  A variable is stable if IC has same sign across all subperiods")
    print(f"{'='*120}")
    stable_count = 0
    for var in sorted(df_r["variable"].unique()):
        sub = df_r[df_r["variable"] == var]
        for h in HORIZONS:
            sub_h = sub[sub["horizon"] == h]
            sub_h_valid = sub_h[sub_h["period"] != "full_2015_2025"]  # exclude full
            if len(sub_h_valid) < 3:
                continue
            ics = sub_h_valid["rank_ic"].values
            # Check all same sign
            if all(ic > 0 for ic in ics) or all(ic < 0 for ic in ics):
                mean_ic = np.mean(ics)
                min_ic = min(ics)
                max_ic = max(ics)
                stable_count += 1
                pvals = sub_h_valid["p_value"].values
                sig_count = sum(p < 0.05 for p in pvals)
                print(f"  ✅ {var:20s} h={h}d  ICs={'/'.join(f'{ic:+5.3f}' for ic in ics)}  | mean={mean_ic:+5.3f} range=[{min_ic:.3f},{max_ic:.3f}] sig={sig_count}/{len(sub_h_valid)}")
    
    print(f"\n  Stable variable×horizon combos: {stable_count}")
    
    # Best variables by overall |IC| (full period)
    print(f"\n{'='*120}")
    print(f"  TOP VARIABLES BY FULL-PERIOD |IC|")
    print(f"{'='*120}")
    full = df_r[df_r["period"] == "full_2015_2025"].sort_values("abs_ic", ascending=False)
    for _, r in full.head(15).iterrows():
        print(f"  {r['variable']:20s} h={r['horizon']:2d}d  IC={r['rank_ic']:+8.4f}  p={r['p_value']:6.4f}  N={r['n_days']:5d}")
    
    # Save
    out_path = REPO_ROOT / "output" / f"strategy_a_subperiod_{args.pool}.csv"
    df_r.to_csv(out_path, index=False)
    logger.info("Saved to %s", out_path)


if __name__ == "__main__":
    main()
