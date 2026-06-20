#!/usr/bin/env python3
"""Deepened Cross-Asset Factor Mining — composites, decay, acceleration."""
from __future__ import annotations
import logging, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
from qsearch.lib.expression import compute_factor_values
from qsearch.data.provider import DataProvider
REPO = Path(__file__).resolve().parent.parent

def compute_ic_series(expr, df, h):
    try:
        v = compute_factor_values(expr, df)
        if v is None or not isinstance(v, pd.Series) or v.nunique() <= 1:
            return pd.Series(dtype=float)
    except:
        return pd.Series(dtype=float)
    fwd = f"ret_{h}d"
    tmp = df[["trade_date"]].copy()
    tmp["f"] = v; tmp["r"] = df[fwd]
    tmp = tmp.dropna(subset=["f","r"])
    ics = {}
    for date, g in tmp.groupby("trade_date", sort=True):
        mask = g["f"].notna() & g["r"].notna()
        if mask.sum() < 10: continue
        try:
            ic, _ = spearmanr(g["f"][mask], g["r"][mask])
            if not np.isnan(ic): ics[date] = ic
        except: pass
    return pd.Series(ics)

composites = [
    ("CA_COMP_IFBASIS_QVIX", "ts_zscore(ts_corr(returns, if_basis, 40), 30) + ts_zscore(ts_corr(returns, qvix_300, 20), 30)"),
    ("CA_COMP_LAG_QVIX_IFBASIS", "ts_zscore(ts_corr(returns, ts_delta(qvix_300, 1), 20), 30) + ts_zscore(ts_corr(returns, if_basis, 40), 30)"),
    ("CA_COMP_THREE_WAY", "ts_zscore(ts_cov(returns, if_basis, 40), 30) + ts_zscore(ts_corr(returns, ts_delta(qvix_300, 1), 20), 30) + ts_zscore(ts_corr(returns, qvix_50, 20), 30)"),
    ("CA_DECAY_IFBASIS_40", "ts_corr(returns, if_basis, 40) * decay_linear(ts_corr(returns, if_basis, 40), 20)"),
    ("CA_ACCEL_IFBASIS_40", "ts_delta(ts_corr(returns, if_basis, 40), 5)"),
    ("CA_BASIS_TREND", "ts_corr(returns, if_basis, 40) * sign(ts_mean(if_basis, 20) - ts_mean(if_basis, 60))"),
    ("CA_SENS_RANK_COV_IFBASIS_40", "ts_zscore(ts_cov(returns, if_basis, 40), 30)"),
    ("CA_SENS_RANK_LAG1_QVIX_20", "ts_zscore(ts_corr(returns, ts_delta(qvix_300, 1), 20), 30)"),
]

H = [5, 10, 20]

def main():
    dp = DataProvider(cache_dir=str(REPO / "data"))
    for pool, plbl in [("csi500","CSI500"),("hs300","HS300"),("csi1000","CSI1000")]:
        print(f"\n{'='*80}")
        print(f"  {plbl}")
        print(f"{'='*80}")
        df = dp.load_price_data(pool, "2015-01-01", "2025-12-31")
        df = df.sort_values(["stock_code","trade_date"]).copy()
        for h in H:
            fwd = f"ret_{h}d"
            if fwd not in df.columns:
                df[fwd] = df.groupby("stock_code")["close"].pct_change(periods=-h).shift(-h)
        
        print(f"  {'Name':40s}  {'IC_5d':>8s} {'IR_5d':>6s}  {'IC_10d':>8s} {'IR_10d':>6s}  {'IC_20d':>8s} {'IR_20d':>6s}")
        print(f"  {'-'*40}  {'-'*8} {'-'*6}  {'-'*8} {'-'*6}  {'-'*8} {'-'*6}")
        
        for name, expr in composites:
            vals = {}
            for h in H:
                s = compute_ic_series(expr, df, h)
                if len(s) > 20:
                    vals[h] = (s.mean(), s.mean()/max(s.std(),1e-8))
            print(f"  {name:40s}  {vals.get(5,('N/A',''))[0]:>+8.4f} {vals.get(5,('',''))[1]:>6.2f}  {vals.get(10,('N/A',''))[0]:>+8.4f} {vals.get(10,('',''))[1]:>6.2f}  {vals.get(20,('N/A',''))[0]:>+8.4f} {vals.get(20,('',''))[1]:>6.2f}")

if __name__ == "__main__":
    main()
