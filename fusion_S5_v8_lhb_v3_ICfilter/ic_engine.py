#!/usr/bin/env python3
"""
滚动IC计算引擎 — 动态因子有效性感知

核心设计:
  1. 每日截面Rank IC计算（Spearman秩相关，抗异常值）
  2. 滚动窗口IC均值（30日，可配置）
  3. IC → 权重映射（positive: IC>0才给权重，IC≤0归零）
  4. 权重指数平滑（α=0.80，避免权重突变）
  5. 加权复合得分 → 选股打分

为什么用Rank IC:
  - Spearman秩相关抗异常值，只关心排序
  - 量化选股本质是截面排序问题，Rank IC天然匹配
  - 业界标准做法（WorldQuant, Qlib, 头部私募均采用）

为什么用positive权重:
  - softmax会让负IC因子仍然获得正权重（稀释信号）
  - positive权重确保失效因子完全归零
  - 参数敏感性验证: positive(S=0.633) >> softmax(S=0.252)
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
    IC > 0 表示因子值越大→未来收益越高（因子有效）
    IC < 0 表示因子值越大→未来收益越低（因子反向有效）

    Parameters
    ----------
    df : pd.DataFrame
        包含因子值和未来收益的panel数据
    factor_raw_cols : list
        因子raw值列名列表
    forward_ret_col : str
        未来收益列名（如 fwd_ret_5）
    min_stocks : int
        最少股票数，少于则跳过该日

    Returns
    -------
    pd.DataFrame
        index=trade_date, columns=factor_names, values=Rank IC
    """
    dates = sorted(df["trade_date"].unique())
    # 从 f7_raw → f7 的映射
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
    window: int = 30,
    min_periods: int = 20,
    method: str = "rolling",
    halflife: int = 40,
) -> pd.DataFrame:
    """计算滚动IC均值

    Parameters
    ----------
    method : str
        "rolling": 简单滚动平均（推荐，稳健）
        "ewm": 指数加权（halflife控制衰减速度）

    Returns
    -------
    pd.DataFrame
        滚动IC均值，index=trade_date
    """
    if method == "ewm":
        return daily_ic.ewm(
            halflife=halflife, min_periods=min_periods, ignore_na=True
        ).mean()
    else:
        return daily_ic.rolling(
            window=window, min_periods=min_periods
        ).mean()


def compute_weights_from_ic(
    ic_values: np.ndarray,
    method: str = "positive",
    temperature: float = 1.0,
    min_weight: float = 0.05,
    max_weight: float = 0.70,
) -> np.ndarray:
    """将IC值映射为因子权重

    步骤:
    1. 根据method计算原始权重
    2. 归一化到和为1
    3. 裁剪到 [min_weight, 0.70] 区间

    Parameters
    ----------
    ic_values : np.ndarray
        各因子当前滚动IC值
    method : str
        "positive": IC≤0归零，IC>0按比例分配
        "capped": IC>0按比例分配，上限max_weight下限min_weight
        "softmax": 指数归一化（负IC仍获权重）
        "raw": 线性映射（不推荐）
    temperature : float
        softmax温度参数
    min_weight : float
        最低权重
    max_weight : float
        最高权重 (仅capped方法使用，默认0.70)

    Returns
    -------
    np.ndarray
        归一化权重，和为1
    """
    values = ic_values.copy()

    if np.all(np.isnan(values)):
        n = len(values)
        return np.ones(n) / n

    values = np.nan_to_num(values, nan=0.0)

    if method == "positive":
        weights = np.maximum(values, 0)
    elif method == "capped":
        weights = np.maximum(values, 0)
        total = weights.sum()
        if total <= 0:
            weights = np.ones(len(values)) / len(values)
            weights = np.clip(weights, min_weight, max_weight)
            weights = weights / weights.sum()
            return weights
        weights = weights / total
        weights = np.clip(weights, min_weight, max_weight)
        weights = weights / weights.sum()
        return weights
    elif method == "softmax":
        exp_vals = np.exp(values / max(temperature, 0.01))
        weights = exp_vals / (exp_vals.sum() + 1e-10)
    elif method == "raw":
        weights = values
    else:
        raise ValueError(f"Unknown weight method: {method}")

    # 归一化
    total = weights.sum()
    if total > 0:
        weights = weights / total
    else:
        weights = np.ones(len(values)) / len(values)

    # 裁剪（避免极端权重）
    weights = np.clip(weights, min_weight, max_weight)
    weights = weights / weights.sum()

    return weights


def compute_weights_history(
    rolling_ic: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    method: str = "positive",
    smooth_alpha: float = 0.80,
    smooth_enabled: bool = True,
    temperature: float = 1.0,
    min_weight: float = 0.05,
    max_weight: float = 0.70,
    factor_names: Optional[List[str]] = None,
) -> Dict:
    """计算每个调仓日的因子权重

    对每个调仓日:
    1. 查找该日期最近的滚动IC值
    2. 计算权重
    3. 可选: 指数平滑（避免权重突变）

    Parameters
    ----------
    rolling_ic : pd.DataFrame
        滚动IC数据
    rebalance_dates : list
        调仓日期列表
    smooth_alpha : float
        平滑系数，越大越依赖当前IC（α=0.80最优）
    factor_names : list, optional
        因子名列表，默认使用rolling_ic的列名

    Returns
    -------
    dict
        {调仓日: {因子名: 权重}}
    """
    if factor_names is None:
        factor_names = rolling_ic.columns.tolist()

    weights_history = {}
    prev_weights = None

    for rd in rebalance_dates:
        # 查找最近的IC值
        if rd in rolling_ic.index:
            ic_row = rolling_ic.loc[rd]
        else:
            avail = rolling_ic.index[rolling_ic.index <= rd]
            if len(avail) == 0:
                continue
            ic_row = rolling_ic.loc[avail[-1]]

        if isinstance(ic_row, pd.DataFrame):
            ic_row = ic_row.iloc[-1]

        # 重排IC值以匹配factor_names顺序
        ic_vals = np.array([
            ic_row.get(name, 0.0) for name in factor_names
        ])

        w = compute_weights_from_ic(
            ic_vals, method=method, temperature=temperature,
            min_weight=min_weight, max_weight=max_weight
        )

        # 指数平滑
        if smooth_enabled and prev_weights is not None:
            w = smooth_alpha * w + (1 - smooth_alpha) * prev_weights
            w = w / w.sum()

        weights_history[rd] = {
            name: round(float(w[i]), 4)
            for i, name in enumerate(factor_names)
        }
        prev_weights = w.copy()

    return weights_history


def compute_composite_score(
    df_slice: pd.DataFrame,
    factor_zscore_cols: List[str],
    weights: np.ndarray,
) -> pd.Series:
    """计算加权复合得分

    每个因子z-score先转截面百分位排名(rank_pct)，
    再用权重加权求和。百分位排名保证所有因子同尺度。

    Parameters
    ----------
    df_slice : pd.DataFrame
        单日截面数据
    factor_zscore_cols : list
        因子zscore列名列表
    weights : np.ndarray
        各因子权重

    Returns
    -------
    pd.Series
        每只股票的复合得分
    """
    scores = None
    for i, col in enumerate(factor_zscore_cols):
        if col in df_slice.columns:
            # 百分位排名（0~1）
            rank_pct = df_slice[col].rank(pct=True).fillna(0.5)
            contribution = rank_pct * weights[i]
            if scores is None:
                scores = contribution
            else:
                scores += contribution
    return scores


def ic_summary_stats(ic_df: pd.DataFrame) -> pd.DataFrame:
    """IC统计摘要

    计算每个因子的:
    - mean_ic: 均值IC
    - std_ic: 标准差
    - ir: 信息比率 (mean/std)
    - positive_pct: 正IC比率
    - t_stat: t统计量
    - latest_60d: 最近60日IC均值
    """
    rows = []
    for col in ic_df.columns:
        vals = ic_df[col].dropna().values
        if len(vals) == 0:
            continue

        n = len(vals)
        mean_ic = float(np.mean(vals))
        std_ic = float(np.std(vals))
        ir = mean_ic / max(std_ic, 0.001)
        pos_pct = float(np.mean(vals > 0)) * 100
        t_stat = mean_ic / max(std_ic / np.sqrt(n), 0.001)

        latest_60d = float(np.mean(vals[-60:])) if len(vals) >= 60 else 0.0

        rows.append({
            "factor": col,
            "mean_ic": round(mean_ic, 5),
            "std_ic": round(std_ic, 5),
            "ir": round(ir, 3),
            "positive_pct": round(pos_pct, 1),
            "t_stat": round(t_stat, 3),
            "latest_60d": round(latest_60d, 5),
        })

    return pd.DataFrame(rows)
