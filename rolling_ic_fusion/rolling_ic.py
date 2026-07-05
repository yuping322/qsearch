"""Rolling IC权重计算引擎

核心思想: 因子有效性随时间变化，用滚动窗口的历史IC作为下一期的权重
- 如果最近X天F7的IC很高，就给F7更高权重
- 如果最近X天F10的IC为负，就降低F10权重甚至做空
- 每个持有期重新计算权重，实现因子择时

支持的IC计算方法:
  1. rank_ic: Spearman秩相关系数 (标准做法)
  2. pearson_ic: Pearson相关系数
  3. quantile_ic: 分位数IC (Top20% vs Bottom20%收益差)

支持的权重映射:
  1. raw: 直接使用IC作为权重
  2. abs: 使用IC绝对值作为权重
  3. positive: 只保留正IC，负IC置零
  4. softmax: 对IC做softmax变换
  5. rank: 对IC做rank归一化
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable


def compute_rank_ic(
    factor_series: pd.Series,
    forward_return: pd.Series,
    mask: Optional[pd.Series] = None,
) -> float:
    """计算截面Rank IC (Spearman相关系数)
    
    Parameters
    ----------
    factor_series : pd.Series
        当日横截面的因子值
    forward_return : pd.Series
        对应的未来N日收益
    mask : pd.Series, optional
        用于排除某些样本的布尔mask
        
    Returns
    -------
    float : Rank IC值
    """
    data = pd.DataFrame({"factor": factor_series, "ret": forward_return})
    if mask is not None:
        data = data[mask]
    data = data.dropna()
    if len(data) < 30:
        return 0.0
    return data["factor"].rank().corr(data["ret"].rank())


def compute_ic_for_date(
    df: pd.DataFrame,
    date: pd.Timestamp,
    factor_col: str,
    fwd_ret_col: str = "fwd_ret_5",
    min_stocks: int = 30,
) -> float:
    """计算特定日期的截面IC"""
    d = df[df["trade_date"] == date].dropna(subset=[factor_col, fwd_ret_col])
    if len(d) < min_stocks:
        return np.nan
    return d[factor_col].rank().corr(d[fwd_ret_col].rank())


def compute_rolling_ic(
    df: pd.DataFrame,
    factor_cols: List[str],
    fwd_ret_col: str = "fwd_ret_5",
    ic_window: int = 60,
    min_periods: int = 20,
) -> pd.DataFrame:
    """计算各因子的滚动IC序列
    
    Parameters
    ----------
    df : pd.DataFrame
        包含因子值和未来收益的完整数据 (必须含 trade_date 列)
    factor_cols : List[str]
        要计算的因子列名列表
    fwd_ret_col : str
        未来收益列名
    ic_window : int
        滚动IC计算窗口（交易日数）
    min_periods : int
        最小有效期内天数
        
    Returns
    -------
    pd.DataFrame
        index=trade_date, columns=factor_cols, values=rolling_ic
        每个值是截至该日期的滚动窗口IC均值
    """
    dates = sorted(df["trade_date"].unique())
    factor_ics = {col: [] for col in factor_cols}
    ic_dates = []
    
    for date in dates:
        d = df[df["trade_date"] == date].dropna(subset=factor_cols + [fwd_ret_col])
        if len(d) < 30:
            for col in factor_cols:
                factor_ics[col].append(np.nan)
            ic_dates.append(date)
            continue
        
        for col in factor_cols:
            ic = d[col].rank().corr(d[fwd_ret_col].rank())
            factor_ics[col].append(ic)
        ic_dates.append(date)
    
    ic_df = pd.DataFrame(factor_ics, index=ic_dates)
    
    # 滚动平均
    ic_rolling = ic_df.rolling(window=ic_window, min_periods=min_periods).mean()
    
    return ic_rolling


def compute_rolling_ic_ewm(
    df: pd.DataFrame,
    factor_cols: List[str],
    fwd_ret_col: str = "fwd_ret_5",
    halflife: int = 40,
    min_periods: int = 20,
) -> pd.DataFrame:
    """用指数加权计算滚动IC (EWM版本)
    
    相比简单滚动平均，EWM给予近期IC更高权重，
    更能快速响应因子有效性的变化
    
    Parameters
    ----------
    halflife : int
        半衰期（交易日数），默认40天 ≈ 2个月
    """
    dates = sorted(df["trade_date"].unique())
    factor_ics = {col: [] for col in factor_cols}
    ic_dates = []
    
    for date in dates:
        d = df[df["trade_date"] == date].dropna(subset=factor_cols + [fwd_ret_col])
        if len(d) < 30:
            for col in factor_cols:
                factor_ics[col].append(np.nan)
            ic_dates.append(date)
            continue
        for col in factor_cols:
            ic = d[col].rank().corr(d[fwd_ret_col].rank())
            factor_ics[col].append(ic)
        ic_dates.append(date)
    
    ic_df = pd.DataFrame(factor_ics, index=ic_dates)
    ic_ewm = ic_df.ewm(halflife=halflife, min_periods=min_periods, ignore_na=True).mean()
    
    return ic_ewm


def compute_weights_from_ic(
    ic_series: pd.Series,
    method: str = "softmax",
    temperature: float = 1.0,
    min_weight: float = 0.05,
) -> np.ndarray:
    """将IC值映射为因子权重
    
    Parameters
    ----------
    ic_series : pd.Series
        各因子的IC值
    method : str
        权重映射方法:
        - "raw": 直接使用IC，可能为负
        - "positive": 只保留正IC，负值置零
        - "abs": IC绝对值
        - "softmax": softmax变换 (默认)
        - "rank": rank归一化
    temperature : float
        softmax温度参数，越大权重越均匀
    min_weight : float
        最低权重，防止某个因子完全消失
        
    Returns
    -------
    np.ndarray : 归一化的权重数组，和为1
    """
    values = ic_series.values.copy()
    
    if method == "raw":
        weights = values
    elif method == "positive":
        weights = np.maximum(values, 0)
    elif method == "abs":
        weights = np.abs(values)
    elif method == "softmax":
        exp_vals = np.exp(values / max(temperature, 0.01))
        weights = exp_vals / (exp_vals.sum() + 1e-10)
    elif method == "rank":
        weights = pd.Series(values).rank(pct=True).values
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # 确保最低权重
    total = weights.sum()
    if total > 0:
        weights = weights / total
    else:
        weights = np.ones(len(values)) / len(values)
    
    # 裁剪: 最大不超过70%，最小不低于min_weight
    weights = np.clip(weights, min_weight, 0.70)
    weights = weights / weights.sum()
    
    return weights


def compute_composite_score(
    df_slice: pd.DataFrame,
    factor_cols: List[str],
    weights: np.ndarray,
    normalize: bool = True,
) -> pd.Series:
    """计算加权复合得分"""
    if normalize:
        scores = pd.DataFrame(index=df_slice.index)
        for i, col in enumerate(factor_cols):
            scores[col] = df_slice[col].rank(pct=True)
        composite = scores.dot(weights)
    else:
        composite = df_slice[factor_cols].dot(weights)
    return composite


def rolling_ic_weighting(
    df: pd.DataFrame,
    factor_cols: List[str],
    fwd_ret_col: str = "fwd_ret_5",
    ic_window: int = 60,
    ic_method: str = "ewm",
    weight_method: str = "softmax",
    halflife: int = 40,
    temperature: float = 1.0,
    min_weight: float = 0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """完整滚动IC加权流程
    
    对每个交易日，使用历史IC计算当期因子权重
    
    Returns
    -------
    weights_history : pd.DataFrame
        每个交易日的因子权重
    composite_scores : pd.DataFrame
        每个交易日的加权复合得分
    """
    # 计算滚动IC
    if ic_method == "ewm":
        ic_history = compute_rolling_ic_ewm(
            df, factor_cols, fwd_ret_col, halflife=halflife, min_periods=ic_window // 3
        )
    else:
        ic_history = compute_rolling_ic(
            df, factor_cols, fwd_ret_col, ic_window=ic_window, min_periods=ic_window // 3
        )
    
    # 对每个日期计算权重和复合得分
    weights_history = {}
    composite_scores = {}
    
    for date in ic_history.index:
        ic_row = ic_history.loc[date]
        if ic_row.isna().all():
            # 没有有效的IC历史，使用等权
            weights = np.ones(len(factor_cols)) / len(factor_cols)
        else:
            weights = compute_weights_from_ic(
                ic_row.fillna(0), method=weight_method,
                temperature=temperature, min_weight=min_weight
            )
        
        weights_history[date] = weights
        
        # 计算该日期的复合得分
        d = df[df["trade_date"] == date].dropna(subset=factor_cols)
        if len(d) > 0:
            scores = compute_composite_score(d, factor_cols, weights)
            composite_scores[date] = scores
    
    weights_df = pd.DataFrame(weights_history, index=factor_cols).T
    return weights_df, ic_history


def get_weight_summary(weights_history: pd.DataFrame) -> pd.DataFrame:
    """生成权重统计摘要"""
    summary = pd.DataFrame({
        "mean_weight": weights_history.mean(),
        "std_weight": weights_history.std(),
        "max_weight": weights_history.max(),
        "min_weight": weights_history.min(),
        "nonzero_pct": (weights_history > 0.01).mean() * 100,
    })
    summary["dominant_pct"] = pd.DataFrame(
        weights_history.values == weights_history.values.max(axis=1, keepdims=True)
    ).mean().values * 100
    return summary
