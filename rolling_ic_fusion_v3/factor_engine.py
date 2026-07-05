#!/usr/bin/env python3
"""因子计算 — F7(52周新高) + F15(资金流) + F3(20日低波) + F4(60日低波) + F10(Anti-Beta)

所有因子输出为原始值(raw)，后续由主回测引擎做截面z-score归一化。

F10修正:
  正确 Anti-Beta = -corr(stock_return, market_return, 60)。
  市场收益 = 当日全市场股票pct_change的截面均值。
  使用 pandas rolling().corr() 向量化，约10秒/500股。
"""
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any
import config


def compute_f7(panel: pd.DataFrame) -> pd.Series:
    """F7: 52周新高比率 = close / rolling_max(high, 252)"""
    high_252 = panel.groupby("stock_code")["high"].transform(
        lambda x: x.rolling(252, min_periods=60).max())
    result = panel["close"] / high_252.replace(0, 1e-10)
    return result.fillna(0.5)


def compute_f15(panel: pd.DataFrame) -> pd.Series:
    """F15: 资金流强度 = buy_lg_vol / (buy_lg_vol + sell_lg_vol)
    无资金流数据的日期→NaN；无交易日(denom=0)→0.5中性
    """
    buy = panel["buy_lg_vol"].values
    sell = panel["sell_lg_vol"].values
    denom = buy + sell
    result = np.full(len(buy), np.nan)
    has_data = ~np.isnan(denom)
    result[has_data] = np.where(
        denom[has_data] > 0,
        buy[has_data] / (denom[has_data] + 1e-10),
        0.5
    )
    return pd.Series(result, index=panel.index)


def compute_f3(panel: pd.DataFrame) -> pd.Series:
    """F3: 20日低波动 = -std(returns, 20)"""
    ret = panel.groupby("stock_code")["pct_change"].transform(lambda x: x / 100.0)
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20, min_periods=5).std())
    return (-vol).fillna(0.0)


def compute_f4(panel: pd.DataFrame) -> pd.Series:
    """F4: 60日低波动 = -std(returns, 60)"""
    ret = panel.groupby("stock_code")["pct_change"].transform(lambda x: x / 100.0)
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(60, min_periods=10).std())
    return (-vol).fillna(0.0)


def compute_f10_fast(panel: pd.DataFrame) -> pd.Series:
    """F10: Anti-Beta — 向量化实现

    市场收益 = 每日所有股票的pct_change均值
    使用 unstack()->rolling().corr() 向量化, 比逐股票循环快20x+
    """
    ret = panel["pct_change"] / 100.0
    mkt_ret = panel.groupby("trade_date")["pct_change"].transform("mean") / 100.0

    tmp = panel[["stock_code", "trade_date"]].copy()
    tmp["ret"] = ret.values
    tmp["mkt"] = mkt_ret.values

    codes = panel["stock_code"].unique()
    result = np.full(len(panel), np.nan)
    result_idx = np.arange(len(panel))

    for code in codes:
        mask = panel["stock_code"].values == code
        idx = result_idx[mask]
        if mask.sum() < 60:
            continue
        s_ret = tmp.loc[panel.index[mask], "ret"]
        s_mkt = tmp.loc[panel.index[mask], "mkt"]
        corr = s_ret.rolling(60, min_periods=20).corr(s_mkt)
        result[idx] = corr.values

    return pd.Series(-result, index=panel.index).fillna(0.0)


def compute_all_factors(
    price_df: pd.DataFrame,
    moneyflow_df: Optional[pd.DataFrame] = None,
    factor_keys: Optional[list] = None,
) -> pd.DataFrame:
    """计算所有因子, 返回含因子raw列的DataFrame"""
    if factor_keys is None:
        factor_keys = config.active_factor_keys()
    fk_set = set(factor_keys)

    df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    if "F7" in fk_set:
        print("  [factor] F7 52周新高...")
        df["f7_raw"] = compute_f7(df)

    if "F15" in fk_set:
        print("  [factor] F15 资金流强度...")
        if moneyflow_df is not None and "buy_lg_vol" in moneyflow_df.columns:
            df = df.merge(
                moneyflow_df[["trade_date", "stock_code", "buy_lg_vol", "sell_lg_vol"]],
                on=["trade_date", "stock_code"], how="left")
            df["f15_raw"] = compute_f15(df)
            df = df.drop(columns=["buy_lg_vol", "sell_lg_vol"])
        else:
            print("    WARNING: 无资金流数据, F15=NaN")
            df["f15_raw"] = np.nan

    if "F3" in fk_set:
        print("  [factor] F3 20日低波动...")
        df["f3_raw"] = compute_f3(df)

    if "F4" in fk_set:
        print("  [factor] F4 60日低波动...")
        df["f4_raw"] = compute_f4(df)

    if "F10" in fk_set:
        print("  [factor] F10 Anti-Beta (fast)...")
        df["f10_raw"] = compute_f10_fast(df)

    # 截面z-score
    print("  [factor] 截面z-score归一化...")
    name_map = {k: config.FACTOR_DEFS[k]["name"] for k in factor_keys}
    for k in factor_keys:
        name = name_map[k]
        col = f"{name}_raw"
        if col not in df.columns:
            continue
        z = df[col].groupby(df["trade_date"]).transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-10))
        df[f"{name}_zscore"] = z.fillna(0)

    print(f"  [factor] Done. {len(df):,}行, {df['trade_date'].nunique()}日")
    return df
