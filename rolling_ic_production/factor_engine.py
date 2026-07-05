#!/usr/bin/env python3
"""因子计算引擎 — F7, F15, F3, F4, F10

数据需求:
  - F7: close, high (OHLCV)
  - F15: buy_lg_vol, sell_lg_vol (MoneyFlow)
  - F3: returns (OHLCV)
  - F4: returns (OHLCV)
  - F10: returns (OHLCV)

F10修正说明:
  原实现中用 ts_corr(close, ts_mean(close,252),60) 代替 AntiBeta,
  但正确的 AntiBeta = -corr(stock_return, market_return, 60)。
  本模块使用横截面 market_return (所有股票pct_change日均值) 计算。
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional

import config


def compute_f7(panel: pd.DataFrame) -> pd.Series:
    """F7: 52周新高比率 = close / rolling_max(high, 252)
    值域 [0, 1], 越接近1越好 (越靠近52周高点)
    """
    grp = panel.groupby("stock_code")["high"]
    high_252 = grp.transform(lambda x: x.rolling(252, min_periods=60).max())
    result = panel["close"] / high_252.replace(0, 1e-10)
    return result.fillna(0.5)  # NaN时填充中性值


def compute_f15(panel: pd.DataFrame) -> pd.Series:
    """F15: 资金流强度 = buy_lg_vol / (buy_lg_vol + sell_lg_vol)
    值域 [0, 1], >0.5表示大单净买入, 越大越好
    数据源: Tushare moneyflow (buy_lg_vol, sell_lg_vol)

    注意: 必须在调用前将 moneyflow 数据 merge 到 panel 中
    """
    buy = panel["buy_lg_vol"].values
    sell = panel["sell_lg_vol"].values
    denom = buy + sell
    result = np.where(denom > 0, buy / (denom + 1e-10), 0.5)
    return pd.Series(result, index=panel.index)


def compute_f3(panel: pd.DataFrame) -> pd.Series:
    """F3: 20日低波动 = -std(returns, 20)
    值域 负值, 越接近0(波动越小)越好
    """
    ret = panel.groupby("stock_code")["pct_change"].transform(lambda x: x / 100.0)
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20, min_periods=5).std()
    )
    return (-vol).fillna(0.0)


def compute_f4(panel: pd.DataFrame) -> pd.Series:
    """F4: 60日低波动 = -std(returns, 60)
    与F3逻辑一致但窗口更长
    """
    ret = panel.groupby("stock_code")["pct_change"].transform(lambda x: x / 100.0)
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(60, min_periods=10).std()
    )
    return (-vol).fillna(0.0)


def compute_f10(panel: pd.DataFrame) -> pd.Series:
    """F10: Anti-Beta = -corr(stock_ret, market_ret, 60)

    市场收益计算方式: 每个交易日所有股票的 pct_change 均值
    然后计算个股与该市场收益的60日滚动相关系数, 取负值

    值域 [-1, 1], 越大越好(负Beta/低Beta=抗跌)
    """
    ret = panel.groupby("stock_code")["pct_change"].transform(lambda x: x / 100.0)

    # 市场收益 = 日截面均值 (这才是正确的)
    market_ret = panel.groupby("trade_date")["pct_change"].transform(
        lambda x: x.mean() / 100.0
    )

    # 60日滚动相关系数
    # 先拼成每个stock的df, 再分组rolling corr
    temp = pd.DataFrame({
        "stock_ret": ret.values,
        "market_ret": market_ret.values,
    }, index=panel.index)
    temp["stock_group"] = panel["stock_code"].values

    beta = np.full(len(panel), np.nan)
    for code in panel["stock_code"].unique():
        mask = panel["stock_code"] == code
        idx = panel.index[mask]
        sr = temp.loc[idx, "stock_ret"].values
        mr = temp.loc[idx, "market_ret"].values
        # 滚动60日corr
        for i in range(len(sr)):
            if i < 20:  # 至少20个观测
                continue
            si = max(0, i - 60)
            s = sr[si:i + 1]
            m = mr[si:i + 1]
            if len(s) < 20 or np.std(s) == 0 or np.std(m) == 0:
                continue
            corr = np.corrcoef(s, m)[0, 1]
            beta[idx[i]] = corr

    # Anti-Beta = -corr
    result = pd.Series(-beta, index=panel.index).fillna(0.0)
    return result


def compute_all_factors(
    price_df: pd.DataFrame,
    moneyflow_df: Optional[pd.DataFrame] = None,
    factor_keys: Optional[List[str]] = None,
) -> pd.DataFrame:
    """计算所有指定因子，返回带因子值的DataFrame

    Parameters
    ----------
    price_df : pd.DataFrame
        包含OHLCV的基础数据 (含 trade_date, stock_code, close, high, pct_change)
    moneyflow_df : pd.DataFrame, optional
        资金流数据 (含 trade_date, stock_code, buy_lg_vol, sell_lg_vol)
    factor_keys : list, optional
        要计算的因子键列表

    Returns
    -------
    pd.DataFrame
        原数据 + 因子列 (f7, f15, f3, f4, f10 raw values + zscores)
    """
    if factor_keys is None:
        factor_keys = config.active_factor_keys()

    df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # F7: 52周新高
    if any(k.startswith("F7") for k in factor_keys):
        print("  [F7] 52周新高...")
        df["f7_raw"] = compute_f7(df)

    # F15: 资金流强度 (需要mf数据)
    mf_keys = [k for k in factor_keys if k.startswith("F15")]
    if mf_keys:
        print("  [F15] 资金流强度...")
        if moneyflow_df is not None and "buy_lg_vol" in moneyflow_df.columns:
            key_cols = ["trade_date", "stock_code"]
            df = df.merge(
                moneyflow_df[key_cols + ["buy_lg_vol", "sell_lg_vol"]],
                on=key_cols, how="left"
            )
            df["f15_raw"] = compute_f15(df)
            # 资金流数据只覆盖特定时间段，用 NA 标记NaN并在后续过滤
            df = df.drop(columns=["buy_lg_vol", "sell_lg_vol"])
        else:
            print("    WARNING: 无资金流数据，F15设为NaN")
            df["f15_raw"] = np.nan

    # F3: 20日低波动
    if any(k.startswith("F3") for k in factor_keys):
        print("  [F3] 20日低波动...")
        df["f3_raw"] = compute_f3(df)

    # F4: 60日低波动
    if any(k.startswith("F4") for k in factor_keys):
        print("  [F4] 60日低波动...")
        df["f4_raw"] = compute_f4(df)

    # F10: Anti-Beta
    if any(k.startswith("F10") for k in factor_keys):
        print("  [F10] Anti-Beta (修正版)...")
        df["f10_raw"] = compute_f10(df)

    # 所有因子做截面z-score
    print("  截面z-score归一化...")
    for fk in factor_keys:
        short = config.FACTOR_DEFS[fk]["name"].lower()
        col = f"{short}_raw"
        if col not in df.columns:
            continue
        raw = df[col]
        z = raw.groupby(df["trade_date"]).transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-10)
        )
        df[f"{short}_zscore"] = z.fillna(0)

    print(f"  Done. {len(df):,} rows, {df['trade_date'].nunique()} trading days")
    return df


def cs_rank_pct(s: pd.Series, group_by: Optional[pd.Series] = None) -> pd.Series:
    """横截面rank百分比归一化 [0,1]"""
    if group_by is not None:
        return s.groupby(group_by).rank(pct=True)
    return s.rank(pct=True)


def cs_zscore(s: pd.Series, group_by: Optional[pd.Series] = None) -> pd.Series:
    """横截面z-score归一化"""
    if group_by is not None:
        return s.groupby(group_by).transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-10)
        )
    mu, sd = s.mean(), s.std()
    return (s - mu) / (sd + 1e-10)
