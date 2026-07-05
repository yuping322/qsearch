"""Factor Engine: compute all 5 factors F7/F15/F3/F4/F10"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


def compute_factor_f7(panel: pd.DataFrame) -> pd.Series:
    """F7: 52周新高 = close / 252日最高价
   资金逻辑: 接近52周新高的股票表示趋势向上、强者恒强
   数值范围: [0, 1]，越接近1越好
   数据需求: close, high
   """
    grp = panel.groupby("stock_code")["high"]
    high_252 = grp.transform(lambda x: x.rolling(252, min_periods=60).max())
    result = panel["close"] / high_252.replace(0, 1e-10)
    return result.fillna(0)


def compute_factor_f15(panel: pd.DataFrame) -> pd.Series:
    """F15: 资金流强度 = buy_lg_vol / (buy_lg_vol + sell_lg_vol)
   资金逻辑: 大单买入占比越高 -> 主力买入意愿越强 -> 看涨
   数值范围: [0, 1]，>0.5表示净买入
   数据需求: buy_lg_vol, sell_lg_vol (Tushare moneyflow)
   """
    buy = panel["buy_lg_vol"].values
    sell = panel["sell_lg_vol"].values
    denom = buy + sell
    result = np.where(denom > 0, buy / (denom + 1e-10), 0.5)
    return pd.Series(result, index=panel.index)


def compute_factor_f3(panel: pd.DataFrame) -> pd.Series:
    """F3: 20日低波动 = -ts_std(returns, 20)
   资金逻辑: 低波动 = 回撤小 = 防御性强 (熊市防御)
   数值范围: 负值，越接近0(波动越小)越好
   数据需求: close
   """
    ret = panel.groupby("stock_code")["close"].pct_change()
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20, min_periods=5).std()
    )
    return (-vol).fillna(0)


def compute_factor_f4(panel: pd.DataFrame) -> pd.Series:
    """F4: 60日低波动 = -ts_std(returns, 60)
   与F3逻辑一致但窗口更长，捕捉中期低波动特征
   数值范围: 负值，越接近0越好
   数据需求: close
   """
    ret = panel.groupby("stock_code")["close"].pct_change()
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(60, min_periods=10).std()
    )
    return (-vol).fillna(0)


def compute_factor_f10(panel: pd.DataFrame) -> pd.Series:
    """F10: Anti-Beta = -corr(stock_ret, market_ret, 60)
   资金逻辑: 与大盘低相关/负相关 -> 独立行情 -> 大盘下跌时抗跌
   数值范围: [-1, 1]，越大越好(负Beta)
   数据需求: close
   """
    ret = panel.groupby("stock_code")["close"].pct_change()
    market_ret = panel.groupby("trade_date")["close"].transform(
        lambda x: x.pct_change()
    )
    beta = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(60, min_periods=20).corr(market_ret.loc[x.index])
    )
    return (-beta).fillna(0)


def compute_all_factors(
    price_df: pd.DataFrame,
    moneyflow_df: Optional[pd.DataFrame] = None,
    factor_list: Optional[List[str]] = None,
) -> pd.DataFrame:
    """计算所有指定因子，返回带因子值的DataFrame"""
    result = price_df.copy()
    if factor_list is None:
        factor_list = ["f7", "f15", "f3", "f4", "f10"]
    result = result.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    if "f7" in factor_list:
        print("  [F7] 52周新高...")
        result["f7"] = compute_factor_f7(result)

    if "f15" in factor_list:
        print("  [F15] 资金流强度...")
        if moneyflow_df is not None and "buy_lg_vol" in moneyflow_df.columns:
            key_cols = ["trade_date", "stock_code"]
            result = result.merge(
                moneyflow_df[key_cols + ["buy_lg_vol", "sell_lg_vol"]],
                on=key_cols, how="left"
            )
            result["f15"] = compute_factor_f15(result)
            result = result.drop(columns=["buy_lg_vol", "sell_lg_vol"])
        else:
            print("    WARNING: No moneyflow data, using volume proxy for F15")
            avg_vol = result.groupby("stock_code")["volume"].transform(
                lambda x: x.rolling(20).mean()
            )
            result["f15"] = (result["volume"] / avg_vol.replace(0, 1e-10)).fillna(1.0)

    if "f3" in factor_list:
        print("  [F3] 20日低波动...")
        result["f3"] = compute_factor_f3(result)

    if "f4" in factor_list:
        print("  [F4] 60日低波动...")
        result["f4"] = compute_factor_f4(result)

    if "f10" in factor_list:
        print("  [F10] Anti-Beta...")
        result["f10"] = compute_factor_f10(result)

    return result


def rank_normalize(series: pd.Series, group_col: Optional[pd.Series] = None) -> pd.Series:
    """横截面rank归一化到[0,1]"""
    if group_col is not None:
        return series.groupby(group_col).rank(pct=True)
    return series.rank(pct=True)


def zscore_normalize(series: pd.Series, group_col: Optional[pd.Series] = None) -> pd.Series:
    """横截面zscore归一化"""
    if group_col is not None:
        return series.groupby(group_col).transform(
            lambda x: (x - x.mean()) / x.std().replace(0, 1e-10)
        )
    return (series - series.mean()) / series.std().replace(0, 1e-10)
