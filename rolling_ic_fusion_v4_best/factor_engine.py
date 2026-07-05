#!/usr/bin/env python3
"""
因子计算引擎 — F7(52周新高) + F15(资金流) + F3(20日低波) [v4最佳: 去掉F4/F10]

所有因子均为原始值 + 截面z-score归一化两种输出。
z-score用于IC计算和加权融合，raw值用于回测。

因子经济学逻辑:
  F7  (52周新高)  : A股动量效应，接近高点的股票趋势持续
  F15 (资金流强度): 大单净买入比例，主力资金动向
  F3  (20日低波)  : 低风险异象，散户偏好彩票型高波动股导致低波股被低估
  F4  (60日低波)  : 同上，但r=0.96冗余(v4已移除)
  F10 (Anti-Beta)  : 低Beta溢价，持续负IC(v4已移除)

数据依赖:
  - OHLCV日线: F7/F3/F4/F10
  - Tushare资金流: F15 (buy_lg_vol, sell_lg_vol)
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import config


def compute_f7(panel: pd.DataFrame) -> pd.Series:
    """F7: 52周新高比率 = close / ts_max(high, 252)

    值域 [0, 1], 越接近1越好（越靠近52周高点=动量持续）。
    新股前60个交易日常量为0.5（中性值）。
    """
    grp = panel.groupby("stock_code")["high"]
    high_252 = grp.transform(lambda x: x.rolling(252, min_periods=60).max())
    result = panel["close"] / high_252.replace(0, 1e-10)
    return result.fillna(0.5)


def compute_f15(panel: pd.DataFrame) -> pd.Series:
    """F15: 资金流强度 = buy_lg_vol / (buy_lg_vol + sell_lg_vol)

    值域 [0, 1], >0.5表示大单净买入（主力看多）。
    无资金流数据的日期返回NaN（避免IC计算污染）。
    数据源: Tushare moneyflow 的 buy_lg_vol 和 sell_lg_vol 列。
    """
    buy = panel["buy_lg_vol"].values
    sell = panel["sell_lg_vol"].values
    denom = buy + sell
    result = np.full(len(buy), np.nan)
    has_data = ~np.isnan(denom)
    result[has_data] = np.where(
        denom[has_data] > 0,
        buy[has_data] / (denom[has_data] + 1e-10),
        0.5  # 无交易→中性
    )
    return pd.Series(result, index=panel.index)


def compute_f3(panel: pd.DataFrame) -> pd.Series:
    """F3: 20日低波动 = -ts_std(returns, 20)

    值域 ≤0（绝对值越大波动越大）。
    低波动股票获得较高得分（绝对值接近0）。
    """
    ret = panel.groupby("stock_code")["pct_change"].transform(
        lambda x: x / 100.0
    )
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20, min_periods=5).std()
    )
    return (-vol).fillna(0.0)


def compute_f4(panel: pd.DataFrame) -> pd.Series:
    """F4: 60日低波动 = -ts_std(returns, 60)

    与F3相同逻辑，60日周期。与F3高度相关(r=0.96)，
    保留两者让IC自适应选择最优周期。
    """
    ret = panel.groupby("stock_code")["pct_change"].transform(
        lambda x: x / 100.0
    )
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(60, min_periods=10).std()
    )
    return (-vol).fillna(0.0)


def compute_f10(panel: pd.DataFrame) -> pd.Series:
    """F10: Anti-Beta = -corr(stock_ret, market_ret, 60)

    市场收益 = 每个交易日所有股票的截面均值。
    使用rolling().corr()向量化计算。
    值域 [-1, 1], 值越大越好（低Beta=抗跌=Alpha）。
    """
    ret = panel.groupby("stock_code")["pct_change"].transform(
        lambda x: x / 100.0
    )
    market_ret = panel.groupby("trade_date")["pct_change"].transform(
        lambda x: x.mean() / 100.0
    )

    # 逐股票计算滚动相关系数
    result = np.full(len(panel), np.nan)
    codes = panel["stock_code"].values
    ret_arr = ret.values
    mkt_arr = market_ret.values

    for code in panel["stock_code"].unique():
        mask = codes == code
        if mask.sum() < 60:
            continue
        idx = panel.index[mask]
        s = pd.Series(ret_arr[mask], index=idx)
        m = pd.Series(mkt_arr[mask], index=idx)
        corr = s.rolling(60, min_periods=20).corr(m)
        result[mask] = corr.values

    return pd.Series(-result, index=panel.index).fillna(0.0)


def cross_sectional_zscore(series: pd.Series, group: pd.Series) -> pd.Series:
    """截面z-score归一化（按交易日分组）"""
    return series.groupby(group).transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-10)
    )


def compute_all_factors(
    price_df: pd.DataFrame,
    moneyflow_df: Optional[pd.DataFrame] = None,
    factor_keys: Optional[List[str]] = None,
) -> pd.DataFrame:
    """计算所有指定因子，返回带因子列和zscore列的DataFrame

    Parameters
    ----------
    price_df : pd.DataFrame
        OHLCV日线数据，必须包含 trade_date, stock_code, close, high, pct_change
    moneyflow_df : pd.DataFrame, optional
        资金流数据，必须包含 trade_date, stock_code, buy_lg_vol, sell_lg_vol
    factor_keys : list, optional
        需要计算的因子，默认全部5个

    Returns
    -------
    pd.DataFrame
        原始数据 + f*_raw + f*_zscore 列
    """
    if factor_keys is None:
        factor_keys = config.active_factor_keys()

    df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    print(f"  [factor] 数据: {len(df):,} 行, {df['trade_date'].nunique()} 交易日")

    # ── F7: 52周新高 ──
    if any(k.startswith("F7") for k in factor_keys):
        print("  [factor] ▶ F7 52周新高...")
        df["f7_raw"] = compute_f7(df)

    # ── F15: 资金流强度（需merge资金流数据） ──
    mf_keys = [k for k in factor_keys if k.startswith("F15")]
    if mf_keys:
        print("  [factor] ▶ F15 资金流强度...")
        if moneyflow_df is not None and "buy_lg_vol" in moneyflow_df.columns:
            key_cols = ["trade_date", "stock_code"]
            mf_merge = moneyflow_df[key_cols + ["buy_lg_vol", "sell_lg_vol"]].copy()
            mf_merge["trade_date"] = pd.to_datetime(mf_merge["trade_date"])
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            df = df.merge(mf_merge, on=key_cols, how="left")
            df["f15_raw"] = compute_f15(df)
            # 用完即删，避免列膨胀
            df = df.drop(columns=["buy_lg_vol", "sell_lg_vol"])
            mf_count = df["f15_raw"].notna().sum()
            print(f"          有数据: {mf_count:,} 行 "
                  f"({mf_count/len(df)*100:.0f}%覆盖率)")
        else:
            print("    ⚠ WARNING: 无资金流数据，F15设为NaN")
            df["f15_raw"] = np.nan

    # ── F3: 20日低波动 ──
    if any(k.startswith("F3") for k in factor_keys):
        print("  [factor] ▶ F3 20日低波动...")
        df["f3_raw"] = compute_f3(df)

    # ── F4: 60日低波动 ──
    if any(k.startswith("F4") for k in factor_keys):
        print("  [factor] ▶ F4 60日低波动...")
        df["f4_raw"] = compute_f4(df)

    # ── F10: Anti-Beta ──
    if any(k.startswith("F10") for k in factor_keys):
        print("  [factor] ▶ F10 Anti-Beta...")
        df["f10_raw"] = compute_f10(df)

    # ── 截面z-score归一化 ──
    print("  [factor] ▷ 截面z-score归一化...")
    for fk in factor_keys:
        short = config.FACTOR_DEFS[fk]["name"].lower()
        col = f"{short}_raw"
        if col not in df.columns:
            continue
        z = cross_sectional_zscore(df[col], df["trade_date"])
        df[f"{short}_zscore"] = z.fillna(0)

    print(f"  [factor] ✓ 完成: {len(df):,} 行, {df['trade_date'].nunique()} 交易日")
    return df
