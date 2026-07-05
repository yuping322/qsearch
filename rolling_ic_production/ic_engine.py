#!/usr/bin/env python3
"""滚动IC计算引擎

核心思想: 每个交易日计算各因子的截面Rank IC，然后滚动窗口
取均值作为下一期的因子权重依据。

IC计算方法:
  - Rank IC: Spearman秩相关(标准做法, 抗异常值)

权重映射方法:
  - positive: IC<0时权重=0, IC>0时权重视IC大小
  - softmax: softmax(IC/temperature)
  - raw: 直接使用IC (可能负权)
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from typing import Dict, List, Optional, Tuple

import config


def compute_daily_rank_ic(
    df: pd.DataFrame,
    factor_raw_cols: List[str],
    forward_ret_col: str = "fwd_ret_5",
    min_stocks: int = 30,
) -> pd.DataFrame:
    """计算每个交易日的截面Rank IC

    对每个交易日，计算每个因子raw值与未来收益的Spearman秩相关。

    Parameters
    ----------
    df : pd.DataFrame
        包含因子值和未来收益的数据
    factor_raw_cols : list
        因子raw列名列表 (如 ["f7_raw", "f15_raw", "f3_raw", "f4_raw", "f10_raw"])
    forward_ret_col : str
        未来收益列名
    min_stocks : int
        最少股票数, 少于则跳过该日

    Returns
    -------
    pd.DataFrame
        index=trade_date, columns=factor_names, values=Rank IC
    """
    dates = sorted(df["trade_date"].unique())
    factor_names = [c.replace("_raw", "") for c in factor_raw_cols]
    ic_records = []

    for d in dates:
        sub = df[df["trade_date"] == d].dropna(
            subset=factor_raw_cols + [forward_ret_col]
        )
        if len(sub) < min_stocks:
            continue

        row = {"trade_date": d}
        for raw_col, fname in zip(factor_raw_cols, factor_names):
            vals = sub[raw_col].values
            fwd = sub[forward_ret_col].values
            mask = np.isfinite(vals) & np.isfinite(fwd)
            if mask.sum() >= min_stocks:
                ic_val, _ = spearmanr(vals[mask], fwd[mask])
                row[fname] = ic_val if not np.isnan(ic_val) else 0.0
            else:
                row[fname] = 0.0
        ic_records.append(row)

    ic_df = pd.DataFrame(ic_records).set_index("trade_date")
    return ic_df


def compute_rolling_ic(
    daily_ic: pd.DataFrame,
    window: int = 60,
    min_periods: int = 20,
    method: str = "rolling",
    halflife: int = 40,
) -> pd.DataFrame:
    """计算滚动IC（均值）

    Parameters
    ----------
    daily_ic : pd.DataFrame
        每日IC数据 (index=trade_date)
    window : int
        滚动窗口大小
    min_periods : int
        最小期内天数
    method : str
        "rolling": 简单滚动平均
        "ewm": 指数加权 (halflife参数)
    halflife : int
        EWM半衰期

    Returns
    -------
    pd.DataFrame
        滚动IC, index=trade_date, columns=factor_names
    """
    if method == "ewm":
        return daily_ic.ewm(
            halflife=halflife, min_periods=min_periods, ignore_na=True
        ).mean()
    else:
        return daily_ic.rolling(window=window, min_periods=min_periods).mean()


def compute_weights(
    ic_row: pd.Series,
    method: str = "positive",
    temperature: float = 1.0,
    min_weight: float = 0.05,
) -> np.ndarray:
    """将IC值映射为因子权重

    步骤:
    1. 根据method计算原始权重
    2. 归一化到和为1
    3. 裁剪到 [min_weight, 0.70]

    Parameters
    ----------
    ic_row : pd.Series
        各因子的滚动IC值
    method : str
        "positive": max(IC, 0), 负IC置零
        "softmax": softmax(IC/temperature)
        "raw": 直接归一化(保留负权)
    temperature : float
        softmax温度
    min_weight : float
        最低权重

    Returns
    -------
    np.ndarray
        归一化权重, 和为1
    """
    values = ic_row.values.copy()

    if np.all(np.isnan(values)):
        # 全NaN → 等权
        n = len(values)
        return np.ones(n) / n

    values = np.nan_to_num(values, nan=0.0)

    if method == "positive":
        weights = np.maximum(values, 0)
    elif method == "softmax":
        exp_vals = np.exp(values / max(temperature, 0.01))
        weights = exp_vals / (exp_vals.sum() + 1e-10)
    elif method == "raw":
        weights = values
    else:
        raise ValueError(f"Unknown weight method: {method}")

    total = weights.sum()
    if total > 0:
        weights = weights / total
    else:
        weights = np.ones(len(values)) / len(values)

    # 裁剪
    weights = np.clip(weights, min_weight, 0.70)
    weights = weights / weights.sum()

    return weights


def compute_weights_history(
    rolling_ic: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    method: str = "positive",
    smooth_alpha: float = 0.70,
    smooth_enabled: bool = True,
    temperature: float = 1.0,
    min_weight: float = 0.05,
    factor_cols: Optional[List[str]] = None,
) -> Dict:
    """计算每个调仓日的因子权重

    对每个调仓日:
    1. 查找该日期最近的滚动IC
    2. 计算权重
    3. 可选: 指数平滑

    Parameters
    ----------
    rolling_ic : pd.DataFrame
        滚动IC数据
    rebalance_dates : list of Timestamp
        调仓日列表
    method : str
        权重映射方法
    smooth_alpha : float
        指数平滑系数
    smooth_enabled : bool
        是否启用平滑
    temperature : float
        softmax温度
    min_weight : float
        最低权重
    factor_cols : list, optional
        因子列名列表

    Returns
    -------
    dict
        {date: {factor_name: weight}}
    """
    if factor_cols is None:
        factor_cols = rolling_ic.columns.tolist()

    weights_history = {}
    prev_weights = None

    for rd in rebalance_dates:
        # 找最近的有效IC数据点
        if rd in rolling_ic.index:
            ic_row = rolling_ic.loc[rd]
        else:
            avail = rolling_ic.index[rolling_ic.index <= rd]
            if len(avail) == 0:
                continue
            ic_row = rolling_ic.loc[avail[-1]]

        if isinstance(ic_row, pd.DataFrame):
            ic_row = ic_row.iloc[-1]

        w = compute_weights(ic_row, method=method, temperature=temperature,
                            min_weight=min_weight)

        # 指数平滑
        if smooth_enabled and prev_weights is not None:
            w = smooth_alpha * w + (1 - smooth_alpha) * prev_weights
            w = w / w.sum()

        weights_history[rd] = {
            col: round(float(w[i]), 4) for i, col in enumerate(factor_cols)
        }
        prev_weights = w.copy()

    return weights_history


def compute_composite_score(
    df_slice: pd.DataFrame,
    factor_zscore_cols: List[str],
    weights: np.ndarray,
) -> pd.Series:
    """计算加权复合得分

    1. 对每个因子做截面rank pct
    2. 加权求和
    """
    scores = None
    for i, col in enumerate(factor_zscore_cols):
        if col in df_slice.columns:
            rank_pct = df_slice[col].rank(pct=True).fillna(0.5)
            contribution = rank_pct * weights[i]
            if scores is None:
                scores = contribution
            else:
                scores += contribution
    return scores


def ic_summary_stats(ic_df: pd.DataFrame) -> pd.DataFrame:
    """IC统计摘要"""
    rows = []
    for col in ic_df.columns:
        vals = ic_df[col].dropna().values
        if len(vals) == 0:
            continue
        rows.append({
            "factor": col,
            "mean_ic": float(np.mean(vals)),
            "std_ic": float(np.std(vals)),
            "ir": float(np.mean(vals) / max(np.std(vals), 0.001)),
            "positive_pct": float(np.mean(vals > 0)) * 100,
            "t_stat": float(np.mean(vals) / max(np.std(vals) / np.sqrt(len(vals)), 0.001)),
            "latest_60d": float(np.mean(vals[-60:])) if len(vals) >= 60 else 0,
        })
    return pd.DataFrame(rows)
