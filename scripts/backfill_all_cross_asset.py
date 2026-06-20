#!/usr/bin/env python3
"""One-shot comprehensive cross-asset data backfill.

Fetches and merges:
  1. Futures basis (IF/IC/IH/IM front-month) via Tushare Pro
  2. Index close (HS300/CSI500/CSI1000/SZ50) via akshare
  3. QVIX (implied vol) via akshare
  4. PCR (put/call ratio) from cached option_pcr.parquet

Output: data/cross_asset/cross_asset.parquet (full history 2010~present)
"""

import sys, os, time
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CACHE_DIR = PROJECT_ROOT / "data" / "cross_asset"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

logger = print

# ── Tushare Pro setup ──────────────────────────────────────────────
TUSHARE_TOKEN = "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"


def fetch_futures_continuous(ts_code, start, end):
    """Fetch a continuous futures contract series, paginating if needed.

    Tushare has a 2000-row limit per call, so we may need 2 chunks for
    products with data going back to 2010.
    """
    import tushare as ts
    pro = ts.pro_api(TUSHARE_TOKEN)
    parts = []
    remaining_end = end
    while True:
        df = pro.fut_daily(ts_code=ts_code, start_date=start, end_date=remaining_end)
        if df is None or df.empty:
            break
        # Convert trade_date from YYYYMMDD string to datetime
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        parts.append(df)
        earliest = df["trade_date"].min()
        latest = df["trade_date"].max()
        logger(f"  {ts_code}: {len(df)} rows [{earliest.date()} ~ {latest.date()}]")
        if len(df) < 2000 or earliest <= pd.Timestamp(start):
            break
        remaining_end = (earliest - timedelta(days=1)).strftime("%Y%m%d")
    if not parts:
        return pd.DataFrame()
    result = pd.concat(parts, ignore_index=True)
    result = result.drop_duplicates(subset="trade_date").sort_values("trade_date")
    return result


def fetch_all_futures():
    """Fetch all 4 index futures front-month continuous series."""
    prods = [
        ("IFL1.CFX",  "20100401", date.today().strftime("%Y%m%d"), "if_basis"),
        ("ICL1.CFX",  "20150401", date.today().strftime("%Y%m%d"), "if_basis_csi500"),
        ("IHL1.CFX",  "20150401", date.today().strftime("%Y%m%d"), "ih_basis"),
        ("IML1.CFX",  "20220601", date.today().strftime("%Y%m%d"), "if_basis_csi1000"),
    ]
    all_series = {}
    for ts_code, start, end, col_name in prods:
        logger(f"\n[Futures] Fetching {ts_code} ({col_name})...")
        df = fetch_futures_continuous(ts_code, start, end)
        if df.empty:
            logger(f"  WARNING: {ts_code} returned no data!")
            continue
        s = df.set_index("trade_date")["close"].rename(col_name)
        all_series[col_name] = s
        logger(f"  {col_name}: {len(s)} days [{s.index.min().date()} ~ {s.index.max().date()}]")
    return all_series


def fetch_index_data():
    """Fetch all 4 index close prices."""
    import akshare as ak
    indices = {
        "hs300":   {"ak": "sh000300", "out": "index_hs300"},
        "csi500":  {"ak": "sh000905", "out": "index_csi500"},
        "sz50":    {"ak": "sh000016", "out": "index_sz50"},
        "csi1000": {"ak": "sh000852", "out": "index_csi1000"},
    }
    index_series = {}
    for key, cfg in indices.items():
        try:
            df = ak.stock_zh_index_daily(symbol=cfg["ak"])
            df["date"] = pd.to_datetime(df["date"])
            s = df.set_index("date")["close"].rename(cfg["out"])
            index_series[cfg["out"]] = s
            logger(f"[Index] {cfg['out']}: {len(s)} days [{s.index.min().date()} ~ {s.index.max().date()}]")
        except Exception as e:
            logger(f"[Index] Failed {cfg['out']}: {e}")
    return index_series


def fetch_qvix_data():
    """Fetch QVIX (implied vol) for 300ETF, 500ETF, 50ETF."""
    import akshare as ak
    qvix_conf = [
        ("300", "index_option_300etf_qvix"),
        ("500", "index_option_500etf_qvix"),
        ("50",  "index_option_50etf_qvix"),
    ]
    qvix_series = {}
    for label, func_name in qvix_conf:
        try:
            fn = getattr(ak, func_name)
            df = fn()
            df["date"] = pd.to_datetime(df["date"])
            s = df.set_index("date")["close"].rename(f"qvix_{label}")
            qvix_series[f"qvix_{label}"] = s
            logger(f"[QVIX] qvix_{label}: {len(s)} days [{s.index.min().date()} ~ {s.index.max().date()}]")
        except Exception as e:
            logger(f"[QVIX] Failed qvix_{label}: {e}")
            qvix_series[f"qvix_{label}"] = pd.Series(dtype=float, name=f"qvix_{label}")
    return qvix_series


def load_pcr_data():
    """Load PCR from cached option_pcr.parquet."""
    pcr_path = CACHE_DIR / "option_pcr.parquet"
    if not pcr_path.exists():
        logger("[PCR] No cached PCR data found")
        return {}
    df = pd.read_parquet(pcr_path)
    sym_map = {"510050": "pcr_50etf", "510300": "pcr_300etf", "510500": "pcr_500etf"}
    pcr_series = {}
    for sym, col_name in sym_map.items():
        sub = df[df["option_symbol"] == sym][["trade_date", "pcr_volume"]].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("trade_date")
        s = sub.set_index("trade_date")["pcr_volume"].rename(col_name).astype(float)
        s = s / 100.0  # percentage -> ratio
        pcr_series[col_name] = s
        logger(f"[PCR] {col_name}: {len(s)} days [{s.index.min().date()} ~ {s.index.max().date()}]")
    return pcr_series


def compute_hv_iv_spread(index_300, qvix_300):
    """Compute realized vol (20d) and HV-IV spread."""
    if index_300 is None or len(index_300) < 21:
        return None, None, None
    returns = index_300.pct_change()
    rv_20d = returns.rolling(20).std() * np.sqrt(252) * 100
    rv_20d = rv_20d.rename("rv_300_20d")
    iv_300 = qvix_300.rename("iv_300") if qvix_300 is not None else pd.Series(dtype=float, name="iv_300")
    spread = (rv_20d - iv_300).rename("hv_iv_spread") if iv_300 is not None else None
    return rv_20d, iv_300, spread


def align_and_merge(futures, indices, qvix, pcr):
    """Align all data on a common date index and compute derived fields."""
    # Collect all index values
    all_indexes = list(futures.values()) + list(indices.values()) + list(qvix.values()) + list(pcr.values())
    all_dates = pd.to_datetime(sorted(set().union(*[s.index for s in all_indexes if s is not None])))
    result = pd.DataFrame({"trade_date": all_dates}).set_index("trade_date")

    # Add futures series
    for col, s in futures.items():
        if s is not None:
            result[col] = s

    # Basis calculation: (futures - index) / index * 100
    basis_map = {
        "if_basis":          "index_hs300",
        "if_basis_csi500":   "index_csi500",
        "if_basis_csi1000":  "index_csi1000",
        "ih_basis":          "index_sz50",
    }
    for basis_col, idx_key in basis_map.items():
        if basis_col not in result.columns:
            continue
        idx_series = indices.get(idx_key)
        if idx_series is None:
            result[basis_col] = np.nan
            continue
        result[basis_col] = (result[basis_col] - idx_series) / idx_series * 100

    # Add QVIX
    for col, s in qvix.items():
        if s is not None:
            result[col] = s

    # Add PCR
    for col, s in pcr.items():
        if s is not None:
            result[col] = s

    # HV/IV spread
    rv, iv, spread = compute_hv_iv_spread(indices.get("index_hs300"), qvix.get("qvix_300"))
    if rv is not None:
        result["rv_300_20d"] = rv
        result["iv_300"] = iv
        result["hv_iv_spread"] = spread

    return result.reset_index()


def backfill_all():
    t0 = time.time()
    logger("=" * 60)
    logger("Cross-Asset Data Backfill")
    logger("=" * 60)

    logger("\n--- Step 1: Futures Continuous Contracts (Tushare Pro) ---")
    futures = fetch_all_futures()
    if not futures:
        logger("ERROR: No futures data fetched!")
        return

    logger("\n--- Step 2: Index Close Prices (akshare) ---")
    indices = fetch_index_data()

    logger("\n--- Step 3: QVIX Implied Vol (akshare) ---")
    qvix = fetch_qvix_data()

    logger("\n--- Step 4: Option PCR (cached) ---")
    pcr = load_pcr_data()

    logger("\n--- Step 5: Merging & computing derived fields ---")
    result = align_and_merge(futures, indices, qvix, pcr)

    logger(f"\nMerged data: {len(result)} rows")
    logger(f"Date range: {result['trade_date'].min().date()} ~ {result['trade_date'].max().date()}")
    for col in result.columns:
        if col == "trade_date":
            continue
        non_null = result[col].notna().sum()
        logger(f"  {col}: {non_null}/{len(result)} non-null  [{result[col].min():.4f}, {result[col].max():.4f}]")

    out_path = CACHE_DIR / "cross_asset.parquet"
    result.to_parquet(out_path, index=False)
    logger(f"\nSaved to {out_path}")
    elapsed = time.time() - t0
    logger(f"\nTotal time: {elapsed:.1f}s")
    return result


if __name__ == "__main__":
    backfill_all()
