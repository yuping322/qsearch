#!/usr/bin/env python3
"""Supplement 50ETF Options PCR data via akshare.
Backfills from 2015-02-09 (first trading day of 50ETF options) to present."""

import sys, os, time
from datetime import date
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CACHE_DIR = PROJECT_ROOT / "data" / "cross_asset"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
PCR_CACHE = CACHE_DIR / "option_pcr.parquet"

logger = print

def trading_days(start, end):
    return [d.strftime("%Y%m%d") for d in pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end))]

def fetch_pcr_single(date_str):
    import akshare as ak
    try:
        df = ak.option_daily_stats_sse(date=date_str)
        if df is None or df.empty or "合约标的代码" not in df.columns:
            return None
        rows = []
        for _, r in df.iterrows():
            try:
                pcr = float(r.get("认沽/认购", np.nan))
            except:
                pcr = np.nan
            rows.append({
                "trade_date": pd.Timestamp(date_str),
                "option_symbol": str(r.get("合约标的代码", "")),
                "option_name": str(r.get("合约标的名称", "")),
                "pcr_volume": pcr,
                "call_volume": float(r.get("认购成交量", np.nan)),
                "put_volume": float(r.get("认沽成交量", np.nan)),
                "total_volume": float(r.get("总成交量", np.nan)),
            })
        return rows if rows else None
    except:
        return None

def backfill_pcr(force=False, workers=4):
    start = "2015-02-09"
    end = date.today().strftime("%Y-%m-%d")
    
    existing = set()
    if PCR_CACHE.exists() and not force:
        try:
            existing_df = pd.read_parquet(PCR_CACHE)
            if not existing_df.empty:
                existing = set(existing_df["trade_date"].dt.strftime("%Y%m%d"))
                logger(f"[PCR] Already cached {len(existing)} unique days")
        except:
            pass
    
    all_days = trading_days(start, end)
    needed = [d for d in all_days if d not in existing]
    if not needed:
        logger("[PCR] All days already cached!")
        return pd.read_parquet(PCR_CACHE)
    
    logger(f"[PCR] Fetching {len(needed)} trading days ({len(existing)} cached)...")
    
    results = []
    N = len(needed)
    
    if workers > 1 and N > 8:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {pool.submit(fetch_pcr_single, d): d for d in needed}
            for idx, f in enumerate(as_completed(fut_map)):
                try:
                    rows = f.result()
                    if rows:
                        results.extend(rows)
                except:
                    pass
                if (idx + 1) % 200 == 0:
                    logger(f"[PCR] {idx+1}/{N}")
    else:
        for i, d in enumerate(needed):
            rows = fetch_pcr_single(d)
            if rows:
                results.extend(rows)
            if (i + 1) % 50 == 0:
                logger(f"[PCR] {i+1}/{N}")
    
    if not results:
        logger("[PCR] No new data")
        return pd.read_parquet(PCR_CACHE) if existing else pd.DataFrame()
    
    new_df = pd.DataFrame(results).drop_duplicates(subset=["trade_date", "option_symbol"]).sort_values("trade_date")
    
    combined = new_df
    if existing:
        existing_df = pd.read_parquet(PCR_CACHE)
        combined = pd.concat([existing_df, new_df]).drop_duplicates(subset=["trade_date", "option_symbol"], keep="last").sort_values("trade_date")
    
    combined.to_parquet(PCR_CACHE, index=False)
    logger(f"[PCR] Saved: {len(combined)} total, {len(new_df)} new")
    logger(f"[PCR] Date range: {combined['trade_date'].min()} ~ {combined['trade_date'].max()}")
    for sym, grp in combined.groupby("option_symbol"):
        logger(f"  {sym}: {grp['trade_date'].min().date()} ~ {grp['trade_date'].max().date()} ({len(grp)} days)")
    
    return combined

if __name__ == "__main__":
    t0 = time.time()
    df = backfill_pcr(workers=6)
    logger(f"\nTotal time: {time.time()-t0:.1f}s, rows={len(df)}")
