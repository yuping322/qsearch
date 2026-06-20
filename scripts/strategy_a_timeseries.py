#!/usr/bin/env python3
"""Strategy A: Time Series Market Timing — cross-asset variables predicting index returns.

This is a completely orthogonal signal — separate from all stock-level factors.
Tests if cross-asset variables can predict forward index returns (1d to 20d).
"""
from __future__ import annotations

import argparse, logging, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("strategy_a")

REPO_ROOT = Path(__file__).resolve().parent.parent

CA_VARS = ["if_basis", "if_basis_csi500", "ih_basis", "if_basis_csi1000",
           "qvix_300", "qvix_500", "qvix_50",
           "pcr_50etf", "pcr_300etf", "pcr_500etf",
           "hv_iv_spread", "rv_300_20d", "iv_300"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500", choices=["hs300", "csi500", "csi1000"])
    parser.add_argument("--start-date", default="2015-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 10, 20])
    args = parser.parse_args()

    # Load price data (needs stock-level data to compute index returns)
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(REPO_ROOT / "data"))
    df = dp.load_price_data(args.pool, args.start_date, args.end_date)
    logger.info("Loaded: %d rows, %d stocks, %d dates",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique())

    if len(df) < 100:
        logger.error("Insufficient data")
        return

    # Step 1: Extract daily cross-asset data (one row per date)
    ca_cols = [c for c in CA_VARS if c in df.columns]
    daily_ca = df.groupby("trade_date")[ca_cols].first().reset_index()
    daily_ca = daily_ca.sort_values("trade_date")
    logger.info("Daily cross-asset data: %d days, %d vars", len(daily_ca), len(ca_cols))

    # Step 2: Compute forward index returns
    # Equal-weighted average of stock daily returns within pool
    daily_rets = df.groupby("trade_date")["pct_change"].mean().rename("idx_ret")
    daily_ca = daily_ca.merge(daily_rets, on="trade_date", how="left")

    # Forward returns
    for h in args.horizons:
        fwd_col = f"idx_fwd_{h}d"
        # shift(-h) = forward return over h days
        daily_ca[fwd_col] = daily_ca["idx_ret"].shift(-h).rolling(h, min_periods=h).sum()

    daily_ca = daily_ca.dropna(subset=["idx_ret"])
    logger.info("Daily data with index returns: %d days", len(daily_ca))

    # Step 3: Test each CA variable's predictive power for forward index returns
    results = []
    for var in ca_cols:
        for h in args.horizons:
            fwd_col = f"idx_fwd_{h}d"
            tmp = daily_ca[[var, fwd_col]].dropna()
            if len(tmp) < 30:
                continue

            x = tmp[var].values
            y = tmp[fwd_col].values
            try:
                ic, pval = spearmanr(x, y)
                if np.isnan(ic):
                    continue
            except Exception:
                continue

            # Directional accuracy: sign(x) predicts sign(y)?
            # Use direction of z-score deviation
            z = (x - np.mean(x)) / max(np.std(x), 1e-8)
            direction_hit = np.mean((z > 0) == (y > 0))

            results.append({
                "variable": var,
                "horizon": h,
                "n_days": len(tmp),
                "rank_ic": round(ic, 5),
                "p_value": round(pval, 4),
                "dir_acc": round(direction_hit, 3),
                "abs_ic": round(abs(ic), 5),
            })

    df_r = pd.DataFrame(results)
    df_r = df_r.sort_values("abs_ic", ascending=False)

    # Print results
    print(f"\n{'='*80}")
    print(f"  STRATEGY A: Time-Series Market Timing")
    print(f"  Pool: {args.pool.upper()}  |  {args.start_date} ~ {args.end_date}")
    print(f"  Testing if cross-asset variables predict index forward returns")
    print(f"{'='*80}")
    print(f"\n  {'Variable':20s} {'Horizon':>8s} {'Rank IC':>8s} {'p-val':>6s} {'Dir%':>5s} {'N':>6s}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*6} {'-'*5} {'-'*6}")
    for _, r in df_r.head(30).iterrows():
        sig = " **" if r["p_value"] < 0.01 else (" *" if r["p_value"] < 0.05 else "")
        print(f"  {r['variable']:20s} {r['horizon']:>4d}d   {r['rank_ic']:+8.4f}  {r['p_value']:6.4f}{sig} {r['dir_acc']:5.2f} {r['n_days']:6d}")

    # Summary per horizon
    print(f"\n{'='*80}")
    print(f"  SUMMARY PER HORIZON")
    print(f"{'='*80}")
    for h in args.horizons:
        sub = df_r[df_r["horizon"] == h].sort_values("abs_ic", ascending=False)
        if sub.empty:
            continue
        print(f"\n  {h}d horizon — Top 5:")
        print(f"  {'Variable':20s}  {'IC':>8s}  {'p-val':>6s}  {'Dir%':>5s}")
        for _, r in sub.head(5).iterrows():
            sig = "**" if r["p_value"] < 0.01 else ("*" if r["p_value"] < 0.05 else "")
            print(f"  {r['variable']:20s}  {r['rank_ic']:+8.4f}  {r['p_value']:6.4f}{sig}  {r['dir_acc']:5.2f}")

    # Save
    out_path = REPO_ROOT / "output" / f"strategy_a_timeseries_{args.pool}.csv"
    df_r.to_csv(out_path, index=False)
    logger.info("Saved to %s", out_path)

    print(f"\n{'='*80}")
    print(f"  DONE — {len(df_r)} tests")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
