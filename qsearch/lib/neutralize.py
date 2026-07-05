"""Factor neutralization — DEPRECATED SHIM

This module is deprecated. The canonical pure-pandas/numpy neutralization
implementation has moved to ``qsearch.lib._neutralize_core`` (ADR-0004).

``get_industry_data()`` (baostock-based) remains here temporarily until
it is migrated to ``qsearch.data`` — it is NOT a pure computation function
and violates the lib/ contract.

New code should import from ``qsearch.lib`` directly:
    from qsearch.lib import cap_neutralize, industry_neutralize, neutralize_factor
"""

import logging
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Re-export canonical implementations from _neutralize_core
from qsearch.lib._neutralize_core import (
    cap_neutralize,
    industry_neutralize,
    neutralize,
)

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Global lock for baostock
_bs_lock = threading.Lock()


def neutralize_factor(
    factor_values: pd.Series,
    market_df: pd.DataFrame,
    industry: bool = False,
    market_cap: bool = False,
) -> pd.Series:
    """Apply neutralization to factor values.

    Deprecated: use ``qsearch.lib.neutralize()`` instead, which accepts
    explicit column names rather than relying on market_df structure.

    Args:
        factor_values: Factor values (same index as market_df).
        market_df: Market data DataFrame.
        industry: Whether to apply industry neutralization.
        market_cap: Whether to apply market-cap neutralization.

    Returns:
        Neutralized factor values.
    """
    if not industry and not market_cap:
        return factor_values

    work = market_df[["trade_date", "stock_code"]].copy()
    work["factor_value"] = factor_values.values

    if industry:
        # Get industry data
        ind_data = get_industry_data(market_df["stock_code"].unique().tolist())
        if ind_data is not None and len(ind_data) > 0:
            work = work.merge(ind_data[["stock_code", "industry"]], on="stock_code", how="left")
            work["industry"] = work["industry"].fillna("其他")
            work["factor_value"] = industry_neutralize(work).values
            work = work.drop(columns=["industry"])
        else:
            logger.warning("Industry data not available, skipping industry neutralization")

    if market_cap:
        if "total_mv" in market_df.columns:
            work["market_cap"] = market_df["total_mv"].values
        elif "circ_mv" in market_df.columns:
            work["market_cap"] = market_df["circ_mv"].values
        else:
            shares_col = market_df["shares"].values if "shares" in market_df.columns else np.ones(len(market_df))
            work["market_cap"] = market_df["close"].values * shares_col
        work["factor_value"] = cap_neutralize(work).values
        work = work.drop(columns=["market_cap"])

    return pd.Series(work["factor_value"].values, index=factor_values.index)


def get_industry_data(stock_codes: list) -> "Optional[pd.DataFrame]":
    """Get industry classification for stocks from baostock.

    Uses Shenwan Level-1 industry classification. Caches per month.

    Note: This function calls an external API (baostock) and therefore
    violates the lib/ "zero business dependencies" contract. It will be
    migrated to ``qsearch.data`` in a future refactor.
    """
    cache_dir = _PROJECT_ROOT / "data" / "industry"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Monthly cache
    month_key = time.strftime("%Y-%m")
    cache_path = cache_dir / f"industry_{month_key}.parquet"

    if cache_path.exists():
        try:
            df = pd.read_parquet(cache_path)
            if len(df) > 100:
                return df
        except Exception as e:
            logger.warning(f"[Neutralize] parquet 缓存读取失败: {e}")
            pass

    # Fetch from baostock
    try:
        import baostock as bs
    except ImportError:
        logger.warning("baostock not installed, cannot fetch industry data")
        return None

    results = []
    with _bs_lock:
        try:
            lg = bs.login()
            if lg.error_code != "0":
                return None

            for code in stock_codes:
                try:
                    rs = bs.query_stock_industry(code=code)
                    while rs.error_code == "0" and rs.next():
                        row = rs.get_row_data()
                        if len(row) >= 4:
                            results.append({
                                "stock_code": row[1],
                                "industry": row[3],  # industry name
                                "industry_code": row[2] if len(row) > 2 else "",
                            })
                        break  # Only need one row per stock
                except Exception as e:
                    logger.warning(f"[Neutralize] baostock 获取行业数据失败: {e}")
                    continue
        finally:
            try:
                bs.logout()
            except Exception as e:
                logger.warning(f"[Neutralize] baostock 注销失败: {e}")

    if not results:
        return None

    df = pd.DataFrame(results)
    try:
        df.to_parquet(cache_path, index=False)
    except Exception as e:
        logger.warning(f"[Neutralize] parquet 缓存写入失败: {e}")
        pass

    logger.info(f"Fetched industry data for {len(df)} stocks")
    return df
