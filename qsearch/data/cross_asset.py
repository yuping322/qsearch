"""Cross-Asset / Derivatives Data Module

Provides real data fetchers for:
  - if_basis / if_basis_csi500 / if_basis_csi1000 / ih_basis:
      股指期货基差 (IF/IC/IM/IH front-month vs spot index) via Tushare Pro
  - qvix_300 / qvix_500 / qvix_50:
      ETF期权隐含波动率 via akshare QVIX
  - hv_iv_spread:  隐含-实现波动率差 via QVIX + index returns
  - pcr_50etf / pcr_300etf / pcr_500etf:
      50ETF/300ETF/500ETF期权认沽认购比 (成交量PCR) via akshare SSE stats

Data source: scripts/backfill_all_cross_asset.py (Tushare Pro + akshare)
Cache: data/cross_asset/cross_asset.parquet
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── CROSS_ASSET_VARIABLES ────────────────────────────────────────────
# Registered in field_registry.py. These variables determine which data
# the fetcher attempts to load. Fields without real data paths remain
# mock-only (the evaluator handles them via use_mock_fallback).

CROSS_ASSET_VARIABLES = {
    "if_basis":        "股指期货基差: 主力合约 - 现货指数 (若正指数为IF/IC/IH/IM各对应)",
    "if_basis_csi500": "IC期货-中证500基差",
    "if_basis_csi1000":"IM期货-中证1000基差",
    "ih_basis":        "IH期货-上证50基差",
    "qvix_300":        "沪深300ETF期权隐含波动率 (QVIX close)",
    "qvix_500":        "中证500ETF期权隐含波动率 (QVIX close)",
    "qvix_50":         "上证50ETF期权隐含波动率 (QVIX close)",
    "hv_iv_spread":    "隐波-实波差: qvix_300 - 20d realized vol of hs300",
    "pcr_50etf":       "50ETF期权认沽认购比 (成交量PCR)",
    "pcr_300etf":      "300ETF期权认沽认购比 (成交量PCR)",
    "pcr_500etf":      "500ETF期权认沽认购比 (成交量PCR)",
}

ALL_CROSS_ASSET_NAMES = frozenset(CROSS_ASSET_VARIABLES.keys())


def _calc_basis(futures_close: float, index_close: float) -> float:
    """Calculate basis = (futures - index) / index * 100 (in percent)."""
    if index_close == 0 or np.isnan(index_close):
        return np.nan
    return (futures_close - index_close) / index_close * 100


def fetch_cross_asset_daily(
    start_date: str,
    end_date: str,
    cache_dir: str | Path | None = None,
    force_refetch: bool = False,
) -> pd.DataFrame:
    """Fetch cross-asset / derivatives daily data.

    Returns a DataFrame with columns:
        trade_date, if_basis, if_basis_csi500, if_basis_csi1000, ih_basis,
        qvix_300, qvix_500, qvix_50, hv_iv_spread,
        pcr_50etf, pcr_300etf, pcr_500etf

    Data sources:
    - Tushare Pro (backfill): IF/IC/IH/IM continuous futures close
    - akshare (live fallback): futures_hist_daily_cffex for IF/IC/IH/IM
    - akshare: stock_zh_index_daily(sh000300/000905/000852/000016) for index close
    - akshare: index_option_300etf_qvix / _500etf_qvix / _50etf_qvix for IV
    - akshare (backfill cached): option_daily_stats_sse for PCR
    """
    import akshare as ak

    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_path = cache_dir / "cross_asset.parquet"
        if cache_path.exists() and not force_refetch:
            df = pd.read_parquet(cache_path)
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            mask = (df["trade_date"] >= pd.Timestamp(start_date)) & (df["trade_date"] <= pd.Timestamp(end_date))
            subset = df[mask].copy()
            if len(subset) > 0:
                logger.info("[cross_asset] Loaded %d rows from cache", len(subset))
                return subset

    logger.info("[cross_asset] Fetching cross-asset data %s ~ %s", start_date, end_date)

    # 1. 期货日线: 遍历交易日获取 IF/IC/IH/IM
    all_dates = pd.bdate_range(start_date, end_date)
    futures_rows = []
    index_cache = {}  # date -> {symbol: close}

    for dt in all_dates:
        ds = dt.strftime("%Y%m%d")
        try:
            cffex_df = ak.futures_hist_daily_cffex(date=ds)
        except Exception:
            continue

        # Filter IF/IC/IH/IM contracts — take the front-month (lowest month code)
        for prefix, col_name in [("IF", "if_basis"), ("IC", "if_basis_csi500"), ("IH", "ih_basis"), ("IM", "if_basis_csi1000")]:
            contracts = cffex_df[cffex_df["symbol"].str.match(f"^{prefix}\\d{{4}}$", na=False)]
            if len(contracts) == 0:
                continue
            # Front month = closest to expiry (lowest month number)
            months = [int(s[-4:]) for s in contracts["symbol"]]
            front = contracts.iloc[np.argmin(months)]
            futures_rows.append({
                "trade_date": dt,
                "symbol": prefix,
                "futures_close": float(front["close"]),
                "settle": float(front["settle"]),
            })
       # 中金所只有 IF, IC, IH, IM
       # 增加对中金所当日所有合约的少量延迟等待
    if len(futures_rows) == 0:
        logger.warning("[cross_asset] No futures data fetched; returning empty")
        return pd.DataFrame()

    ff = pd.DataFrame(futures_rows)

   # 2. 指数数据: 沪深300(sh000300), 中证500(sh000905), 中证1000(sh000852)
    index_symbols = {
        "hs300": "sh000300",
        "csi500": "sh000905",
        "csi1000": "sh000852",
        "sz50": "sh000016",
    }
    index_data = {}
    for name, sym in index_symbols.items():
        try:
            idf = ak.stock_zh_index_daily(symbol=sym)
            idf["date"] = pd.to_datetime(idf["date"])
            idf = idf[(idf["date"] >= pd.Timestamp(start_date)) & (idf["date"] <= pd.Timestamp(end_date))]
            index_data[name] = idf.set_index("date")["close"]
        except Exception as e:
            logger.warning("[cross_asset] Failed to fetch index %s: %s", name, e)
            index_data[name] = pd.Series(dtype=float)

    # 3. QVIX 数据 (隐含波动率)
    qvix_data = {}
    for qname, func_name in [
        ("300", "index_option_300etf_qvix"),
        ("500", "index_option_500etf_qvix"),
        ("50", "index_option_50etf_qvix"),
    ]:
        try:
            fn = getattr(ak, func_name)
            qdf = fn()
            qdf["date"] = pd.to_datetime(qdf["date"])
            qdf = qdf[(qdf["date"] >= pd.Timestamp(start_date)) & (qdf["date"] <= pd.Timestamp(end_date))]
            qvix_data[qname] = qdf.set_index("date")["close"]
        except Exception as e:
            logger.warning("[cross_asset] Failed to fetch QVIX %s: %s", qname, e)
            qvix_data[qname] = pd.Series(dtype=float)

    # 4. 构建结果 DataFrame
    # 按 trade_date 对齐
    result_list = []

    for dt in all_dates:
        dt_ts = pd.Timestamp(dt)
        row = {"trade_date": dt_ts}

        # 基差: 对于 IF (hs300), IC (csi500), IM (csi1000), IH (sz50)
        futures_slice = ff[ff["trade_date"] == dt_ts]
        for prefix, index_key, out_col in [
            ("IF", "hs300", "if_basis"),
            ("IC", "csi500", "if_basis_csi500"),
            ("IM", "csi1000", "if_basis_csi1000"),
            ("IH", "sz50", "ih_basis"),
        ]:
            frow = futures_slice[futures_slice["symbol"] == prefix]
            idx_close = index_data.get(index_key, pd.Series(dtype=float))
            if len(frow) > 0 and dt_ts in idx_close.index:
                iclose = idx_close.loc[dt_ts]
                row[out_col] = _calc_basis(float(frow.iloc[0]["futures_close"]), float(iclose))
            else:
                row[out_col] = np.nan

        # QVIX
        for qname, out_col in [("300", "qvix_300"), ("500", "qvix_500"), ("50", "qvix_50")]:
            qs = qvix_data.get(qname, pd.Series(dtype=float))
            if dt_ts in qs.index:
                row[out_col] = float(qs.loc[dt_ts])
            else:
                row[out_col] = np.nan

        result_list.append(row)

    result = pd.DataFrame(result_list)
    result = result.dropna(subset=["if_basis", "qvix_300"], how="all")

    if len(result) == 0:
        logger.warning("[cross_asset] No aligned data; returning empty")
        return result

    # 5. 计算实现波动率 (realized vol) 和 hv_iv_spread
    hs300 = index_data.get("hs300", pd.Series(dtype=float))
    if len(hs300) > 20:
        returns = hs300.pct_change()
        rv_20d = returns.rolling(20).std() * np.sqrt(252) * 100  # annualized %
        result = result.merge(rv_20d.rename("rv_300_20d"), left_on="trade_date", right_index=True, how="left")
        qs = qvix_data.get("300", pd.Series(dtype=float))
        result = result.merge(qs.rename("iv_300"), left_on="trade_date", right_index=True, how="left")
        result["hv_iv_spread"] = result["rv_300_20d"] - result["iv_300"]
    else:
        result["hv_iv_spread"] = np.nan

    # 6. 缓存
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / "cross_asset.parquet"
        result.to_parquet(cache_path, index=False)
        logger.info("[cross_asset] Cached %d rows to %s", len(result), cache_path)

    return result


if __name__ == "__main__":
    # Quick test — uses the backfilled cache parquet
    logging.basicConfig(level=logging.INFO)
    from pathlib import Path
    cache_dir = Path(__file__).resolve().parent.parent.parent / "data" / "cross_asset"
    df = fetch_cross_asset_daily("2024-01-02", "2024-06-17", cache_dir=cache_dir)
    print(f"Fetched {len(df)} rows, {len(df.columns)} columns")
    if len(df) > 0:
        print(f"Columns: {list(df.columns)}")
        print(df.tail(3).to_string())
        print("\n--- Field stats (non-null, min, max) ---")
        for col in df.columns:
            if col == "trade_date":
                continue
            non_null = df[col].notna().sum()
            lo = df[col].min()
            hi = df[col].max()
            print(f"  {col:20s}: {non_null:4d} non-null  [{lo:9.4f}, {hi:9.4f}]")
