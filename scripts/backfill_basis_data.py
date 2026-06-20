#!/usr/bin/env python3
"""Backfill all basis data using akshare bulk APIs.

Strategy - much faster than per-day looping:
1. Get index data (HS300, CSI500, CSI1000, SZ50) in bulk
2. For each futures product (IF, IC, IH, IM), fetch all front-month contracts
   via futures_hist_em (bulk per contract), then find the closest-to-expiry
   contract for each date.
3. Calculate basis = (futures - index) / index * 100
"""

import sys, os, time, re
from datetime import date, datetime
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CACHE_DIR = PROJECT_ROOT / "data" / "cross_asset"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
BASIS_CACHE = CACHE_DIR / "basis_backfill.parquet"
INDEX_CACHE = CACHE_DIR / "index_data.parquet"

logger = print

# ── Index Symbols for akshare ──────────────────────────────────────
INDEX_SYMBOLS = {
    "hs300":  {"akshare": "sh000300", "name": "沪深300"},
    "csi500": {"akshare": "sh000905", "name": "中证500"},
    "csi1000":{"akshare": "sh000852", "name": "中证1000"},
    "sz50":   {"akshare": "sh000016", "name": "上证50"},
}

# Futures product config: prefix, start date, corresponding index
FUTURES_PRODUCTS = [
    {"prefix": "IF", "start": "2010-04-16", "index_key": "hs300"},
    {"prefix": "IC", "start": "2015-04-16", "index_key": "csi500"},
    {"prefix": "IH", "start": "2015-04-16", "index_key": "sz50"},
    {"prefix": "IM", "start": "2022-07-22", "index_key": "csi1000"},
]


def fetch_all_index_data():
    """Fetch all index data in bulk via akshare."""
    import akshare as ak
    
    if INDEX_CACHE.exists():
        cached = pd.read_parquet(INDEX_CACHE)
        logger(f"[Index] Loaded {len(cached)} rows from cache")
        return cached
    
    all_parts = []
    for key, cfg in INDEX_SYMBOLS.items():
        try:
            df = ak.stock_zh_index_daily(symbol=cfg["akshare"])
            df["date"] = pd.to_datetime(df["date"])
            df["index_key"] = key
            all_parts.append(df[["date", "index_key", "close"]].rename(columns={"date": "trade_date"}))
            logger(f"[Index] Fetched {cfg['name']}: {df['date'].min().date()} ~ {df['date'].max().date()} ({len(df)} days)")
        except Exception as e:
            logger(f"[Index] Failed {cfg['name']}: {e}")
    
    if not all_parts:
        return pd.DataFrame()
    
    result = pd.concat(all_parts, ignore_index=True).sort_values(["index_key", "trade_date"])
    result.to_parquet(INDEX_CACHE, index=False)
    return result


def fetch_futures_contracts_bulk():
    """Fetch all futures contracts' full history via akshare bulk API.
    
    For each product (IF/IC/IH/IM), list all available contracts and
    get their full history. Then for each date, find the front-month
    (lowest month code, i.e. closest to expiry) contract.
    """
    import akshare as ak
    
    result_cache = CACHE_DIR / "futures_raw.parquet"
    if result_cache.exists():
        cached = pd.read_parquet(result_cache)
        logger(f"[Futures] Loaded {len(cached)} rows from cache")
        return cached
    
    # Get all CFFEX markets from futures_hist_em
    logger("[Futures] Fetching all CFFEX futures contracts...")
    
    all_contracts = []
    for prod in FUTURES_PRODUCTS:
        prefix = prod["prefix"]
        # futures_hist_em takes symbol like 'IFM' for main contract, 
        # but we need specific contracts. Use futures_hist_daily_cffex
        # which returns ALL contracts for a given date, then extract
        # individual contract histories.
        try:
            # First, get available contract codes for this product
            # by sampling a recent date
            sample_date = "20260613"
            cffex = ak.futures_hist_daily_cffex(date=sample_date)
            prod_contracts = [s for s in cffex["symbol"].unique() if s.startswith(prefix)]
            
            for contract in prod_contracts:
                try:
                    df = ak.futures_hist_em(symbol=contract, period="daily", start_date="20100101", end_date="20260613", adjust="")
                    if df is None or df.empty:
                        continue
                    df = df.rename(columns={"日期": "trade_date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low", "成交量": "volume", "持仓量": "open_interest"})
                    df["trade_date"] = pd.to_datetime(df["trade_date"])
                    df["symbol"] = contract
                    df["product"] = prefix
                    df["contract_month"] = int(contract[-4:])
                    all_contracts.append(df[["trade_date", "symbol", "product", "contract_month", "close"]])
                    time.sleep(0.2)
                except Exception as e:
                    pass
            
            logger(f"[Futures] {prefix}: {len(all_contracts)} contracts fetched so far")
        except Exception as e:
            logger(f"[Futures] Error fetching {prefix}: {e}")
    
    if not all_contracts:
        logger("[Futures] No contracts fetched, falling back to per-day CFFEX method")
        return pd.DataFrame()
    
    result = pd.concat(all_contracts, ignore_index=True).sort_values(["product", "trade_date"])
    result.to_parquet(result_cache, index=False)
    logger(f"[Futures] Total: {len(result)} rows from {result['symbol'].nunique()} contracts")
    return result


def fetch_futures_per_day():
    """Fallback: per-day CFFEX futures fetch, same as original cross_asset.py."""
    import akshare as ak
    
    start = "2010-04-16"
    end = date.today().strftime("%Y-%m-%d")
    all_dates = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end))
    
    rows_dict = {}  # (trade_date, prefix) -> close
    
    N = len(all_dates)
    for i, dt in enumerate(all_dates):
        ds = dt.strftime("%Y%m%d")
        try:
            cffex = ak.futures_hist_daily_cffex(date=ds)
        except:
            continue
        
        for prefix in ["IF", "IC", "IH", "IM"]:
            contracts = cffex[cffex["symbol"].str.match(f"^{prefix}\\d{{4}}$", na=False)]
            if len(contracts) == 0:
                continue
            months = [int(s[-4:]) for s in contracts["symbol"]]
            front = contracts.iloc[np.argmin(months)]
            rows_dict[(dt, prefix)] = float(front["close"])
        
        if (i + 1) % 500 == 0:
            logger(f"[Futures/Day] {i+1}/{N}")
    
    return rows_dict


def compute_basis():
    """Compute basis = (futures - index) / index * 100 for all products."""
    
    index_df = fetch_all_index_data()
    if index_df.empty:
        logger("[Basis] No index data!")
        return pd.DataFrame()
    
    pivot_idx = index_df.pivot(index="trade_date", columns="index_key", values="close")
    
    # Try to use bulk futures first
    futures_df = fetch_futures_contracts_bulk()
    use_bulk = len(futures_df) > 0
    
    if use_bulk:
        # Front-month logic: for each date and product, find the contract with
        # the lowest contract_month (closest to expiry) that is still trading
        def front_month_at_date(group):
            """For a product, find front-month contract at each date."""
            group = group.sort_values("trade_date")
            # Group by date, find contract with minimum month
            front = group.loc[group.groupby("trade_date")["contract_month"].idxmin()]
            return front
        
        front_by_product = {}
        for prod in FUTURES_PRODUCTS:
            prefix = prod["prefix"]
            prod_data = futures_df[futures_df["product"] == prefix].copy()
            if len(prod_data) == 0:
                continue
            front = front_month_at_date(prod_data)
            front_by_product[prefix] = front.set_index("trade_date")["close"]
        
        basis_rows = []
        for dt in pivot_idx.index:
            row = {"trade_date": dt}
            for prod in FUTURES_PRODUCTS:
                prefix = prod["prefix"]
                index_key = prod["index_key"]
                if prefix in front_by_product and dt in front_by_product[prefix].index:
                    fut_close = front_by_product[prefix].loc[dt]
                    idx_close = pivot_idx.loc[dt, index_key]
                    if idx_close != 0 and not np.isnan(idx_close):
                        row[f"basis_{prefix}"] = (fut_close - idx_close) / idx_close * 100
                    else:
                        row[f"basis_{prefix}"] = np.nan
                else:
                    row[f"basis_{prefix}"] = np.nan
            basis_rows.append(row)
        
        return pd.DataFrame(basis_rows)
    else:
        # Fallback: per-day CFFEX (same as original)
        logger("[Basis] Falling back to per-day CFFEX method")
        from qsearch.data.cross_asset import fetch_cross_asset_daily
        result = fetch_cross_asset_daily("2010-01-01", date.today().strftime("%Y-%m-%d"), cache_dir=CACHE_DIR, force_refetch=True)
        return result


if __name__ == "__main__":
    t0 = time.time()
    df = compute_basis()
    elapsed = time.time() - t0
    logger(f"\n[Basis] Result: {len(df)} rows, {elapsed:.0f}s")
    if not df.empty:
        logger(f"[Basis] Date range: {df['trade_date'].min()} ~ {df['trade_date'].max()}")
        basis_cols = [c for c in df.columns if 'basis' in c.lower()]
        for c in basis_cols:
            valid = df[c].notna().sum()
            logger(f"  {c}: {valid} valid values, range [{df[c].min():.2f}, {df[c].max():.2f}]")
        df.to_parquet(BASIS_CACHE, index=False)
        logger(f"[Basis] Saved to {BASIS_CACHE}")
