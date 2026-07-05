#!/usr/bin/env python3
"""因子计算引擎 — F7(52周新高) + F15(资金流) + F3(20日低波) + F4(60日低波) + F10(Anti-Beta)

所有因子均为截面rank归一化输出，方便后续IC计算和加权融合。

F10修正说明:
  原实现中错误地用 ts_corr(close, ts_mean(close,252),60) 代替 Anti-Beta。
  正确的 Anti-Beta = -corr(stock_return, market_return, 60)。
  本模块使用横截面 market_return (所有股票pct_change日均值) 计算。
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import config


def compute_f7(panel: pd.DataFrame) -> pd.Series:
    """F7: 52周新高比率 = close / rolling_max(high, 252)
    值域 [0, 1], 越接近1越好（越靠近52周高点）
    """
    grp = panel.groupby("stock_code")["high"]
    high_252 = grp.transform(lambda x: x.rolling(252, min_periods=60).max())
    result = panel["close"] / high_252.replace(0, 1e-10)
    return result.fillna(0.5)


def compute_f15(panel: pd.DataFrame) -> pd.Series:
    """F15: 资金流强度 = buy_lg_vol / (buy_lg_vol + sell_lg_vol)
    值域 [0, 1], >0.5表示大单净买入
    数据源: Tushare moneyflow (buy_lg_vol, sell_lg_vol)
    
    注意: 无资金流数据的日期返回 NaN（非0.5），
    确保 IC 计算只基于有真实数据的日期。
    """
    buy = panel["buy_lg_vol"].values
    sell = panel["sell_lg_vol"].values
    denom = buy + sell
    # NaN表示无数据→NaN；0表示无交易→0.5（中性）；>0→正常计算
    result = np.full(len(buy), np.nan)
    has_data = ~np.isnan(denom)
    result[has_data] = np.where(
        denom[has_data] > 0,
        buy[has_data] / (denom[has_data] + 1e-10),
        0.5
    )
    return pd.Series(result, index=panel.index)


def compute_f3(panel: pd.DataFrame) -> pd.Series:
    """F3: 20日低波动 = -std(returns, 20)
    越接近0（波动越小）→ 得分越高
    """
    ret = panel.groupby("stock_code")["pct_change"].transform(lambda x: x / 100.0)
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20, min_periods=5).std()
    )
    return (-vol).fillna(0.0)


def compute_f4(panel: pd.DataFrame) -> pd.Series:
    """F4: 60日低波动 = -std(returns, 60)"""
    ret = panel.groupby("stock_code")["pct_change"].transform(lambda x: x / 100.0)
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(60, min_periods=10).std()
    )
    return (-vol).fillna(0.0)


def compute_f10(panel: pd.DataFrame) -> pd.Series:
    """F10: Anti-Beta = -corr(stock_ret, market_ret, 60)

    市场收益 = 每个交易日所有股票的截面均值
    使用 rolling().corr() 向量化计算，避免 Python 双循环。
    值域 [-1, 1], 越大越好（低Beta=抗跌）
    """
    ret = panel.groupby("stock_code")["pct_change"].transform(lambda x: x / 100.0)
    market_ret = panel.groupby("trade_date")["pct_change"].transform(
        lambda x: x.mean() / 100.0
    )

    tmp = pd.DataFrame({
        "ret": ret.values,
        "mkt": market_ret.values,
    }, index=panel.index)

    codes = panel["stock_code"].values
    result = np.full(len(panel), np.nan)

    for code in panel["stock_code"].unique():
        mask = codes == code
        if mask.sum() < 60:
            continue
        idx = panel.index[mask]
        s = tmp.loc[idx, "ret"]
        m = tmp.loc[idx, "mkt"]
        corr = s.rolling(60, min_periods=20).corr(m)
        result[idx] = corr.values

    return pd.Series(-result, index=panel.index).fillna(0.0)


def compute_all_factors(
    price_df: pd.DataFrame,
    moneyflow_df: Optional[pd.DataFrame] = None,
    factor_keys: Optional[List[str]] = None,
) -> pd.DataFrame:
    """计算所有指定因子，返回带因子列和zscore列的DataFrame"""
    if factor_keys is None:
        factor_keys = config.active_factor_keys()

    df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    if any(k.startswith("F7") for k in factor_keys):
        print("  [factor] F7 52周新高...")
        df["f7_raw"] = compute_f7(df)

    mf_keys = [k for k in factor_keys if k.startswith("F15")]
    if mf_keys:
        print("  [factor] F15 资金流强度...")
        if moneyflow_df is not None and "buy_lg_vol" in moneyflow_df.columns:
            key_cols = ["trade_date", "stock_code"]
            df = df.merge(
                moneyflow_df[key_cols + ["buy_lg_vol", "sell_lg_vol"]],
                on=key_cols, how="left"
            )
            df["f15_raw"] = compute_f15(df)
            df = df.drop(columns=["buy_lg_vol", "sell_lg_vol"])
        else:
            print("    WARNING: 无资金流数据，F15设为NaN")
            df["f15_raw"] = np.nan

    if any(k.startswith("F3") for k in factor_keys):
        print("  [factor] F3 20日低波动...")
        df["f3_raw"] = compute_f3(df)

    if any(k.startswith("F4") for k in factor_keys):
        print("  [factor] F4 60日低波动...")
        df["f4_raw"] = compute_f4(df)

    if any(k.startswith("F10") for k in factor_keys):
        print("  [factor] F10 Anti-Beta...")
        df["f10_raw"] = compute_f10(df)

    # 截面z-score归一化
    print("  [factor] 截面z-score归一化...")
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

    print(f"  [factor] Done. {len(df):,} rows, {df['trade_date'].nunique()} days")
    return df


# ── 快速版 F10 (替代上面 Python 双循环版本) ──
