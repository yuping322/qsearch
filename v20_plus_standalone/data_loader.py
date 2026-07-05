"""
V20+ Alpha System — Data Loader

Loads CSI500 daily price data, tushare fundamental data (pe, pb, turnover_rate),
and industry classification. Handles column aliases and merge conflicts.
"""

import sys, os, json, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from config import (
    QSEARCH_DIR, STOCK_UNIVERSE, PRICE_START, PRICE_END,
    INDUSTRY_MAP_PATH, FWD_RET_PATH, FWD_RET_MIN_DATE,
    FWD_RET_SCALE, FWD_RET_CLIP_PCT,
)


def load_price_data() -> pd.DataFrame:
    """Load CSI500 daily price + fundamental data.

    Returns a DataFrame with columns:
      trade_date, stock_code, open, high, low, close, volume, amount,
      pct_change, vwap, returns, pe_ttm, pb, turnover_rate_f, industry
    """
    sys.path.insert(0, QSEARCH_DIR)
    from qsearch.data.provider import DataProvider

    dp = DataProvider()
    df = dp.load_price_data(stock_codes=STOCK_UNIVERSE, start_date=PRICE_START, end_date=PRICE_END)
    if df.empty:
        raise ValueError(f"No price data for {STOCK_UNIVERSE} from {PRICE_START} to {PRICE_END}")

    # Compute daily returns if not present
    if "returns" not in df.columns:
        df["returns"] = df.groupby("stock_code")["close"].pct_change()

    # Merge tushare daily_basic for fundamental columns
    codes = df["stock_code"].unique().tolist()
    tdf = dp.load_tushare_data("daily_basic", stock_codes=codes, start_date=PRICE_START, end_date=PRICE_END)
    if not tdf.empty:
        keep = [c for c in ["stock_code", "trade_date", "pe_ttm", "pb", "turnover_rate_f"]
                if c in tdf.columns]
        tdf = tdf[keep]
        df = df.merge(tdf, on=["stock_code", "trade_date"], how="left")
    else:
        print("  WARNING: No daily_basic data — PE/PB/turnover factors will be unavailable")
        for col in ["pe_ttm", "pb", "turnover_rate_f"]:
            if col not in df.columns:
                df[col] = np.nan

    # Merge industry mapping (static, same across all dates)
    df = _merge_industry(df)

    return df


def _merge_industry(df: pd.DataFrame) -> pd.DataFrame:
    """Merge static industry classification from JSON map."""
    try:
        with open(INDUSTRY_MAP_PATH) as f:
            ind_map = json.load(f)
        stock_to_ind = {}
        for sc, info in ind_map.items():
            if isinstance(info, dict) and "industry" in info:
                stock_to_ind[sc] = info["industry"]
        if stock_to_ind:
            df["industry"] = df["stock_code"].map(stock_to_ind)
            df["industry"] = df["industry"].fillna("Unknown")
            ninst = df["industry"].nunique()
            nun = (df["industry"] == "Unknown").sum()
            print(f"  Industry mapped: {ninst} groups ({nun}/{len(df)} unknown)")
        else:
            df["industry"] = "Unknown"
    except Exception as e:
        print(f"  WARNING: Industry map not loaded ({e}) — using 'Unknown'")
        df["industry"] = "Unknown"
    return df


def load_forward_returns() -> pd.DataFrame:
    """Load pre-computed 5-day forward returns.

    Returns: DataFrame with columns [trade_date, stock_code, fwd_ret]
      where fwd_ret is in PERCENTAGE units (5% = 5.0).
    """
    fwd = pd.read_parquet(FWD_RET_PATH)
    fwd = fwd[fwd["trade_date"] >= FWD_RET_MIN_DATE]
    print(f"  Forward returns: {len(fwd):,} rows, {fwd['trade_date'].nunique()} dates")
    return fwd


def scale_and_clip_fwd_ret(
    fwd_ret: pd.Series,
    scale: float = FWD_RET_SCALE,
    clip_pct: float = FWD_RET_CLIP_PCT,
) -> pd.Series:
    """Convert fwd_ret from raw percentage to decimal returns, with winsorization.

    fwd_ret value of 5.0 → 0.05 decimal return.
    Values beyond ±clip_pct are clipped.
    """
    ret = fwd_ret / scale
    bound = clip_pct / 100.0
    n_clipped_lower = (ret < -bound).sum()
    n_clipped_upper = (ret > bound).sum()
    ret = ret.clip(lower=-bound, upper=bound)
    if n_clipped_lower > 0 or n_clipped_upper > 0:
        print(f"    Winsorized: {n_clipped_lower} lower / {n_clipped_upper} upper (bound=±{clip_pct}%)")
    return ret


def load_v11_comparison() -> dict:
    """Load V11 system backtest results for comparison."""
    try:
        v11 = pd.read_parquet(str(QSEARCH_DIR) + "/output/weekly_v11_analysis_v2.parquet")
        v11_avg = v11["avg_ret"].mean()
        v11_win = v11["hit_rate"].mean()
        v11_cum = (1 + v11["avg_ret"] / 100).prod() - 1
        return {"avg": v11_avg, "win": v11_win, "cum": v11_cum * 100,
                "label": f"V11系统 ({len(v11)}周)", "weeks": len(v11)}
    except Exception:
        return None


def load_standard_comparison() -> dict:
    """Load Standard system backtest results for comparison."""
    try:
        import json as _json
        with open(str(QSEARCH_DIR) + "/output/stock_picks_analysis_0623.json") as f:
            std_data = _json.load(f)
        ws = std_data["weekly_summary"]
        return {"avg": ws["avg_ret"], "bm": ws["avg_bm"],
                "cum": ws["cum_ret"], "cum_bm": ws["cum_bm"],
                "label": "Standard系统"}
    except Exception:
        return None
