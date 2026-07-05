#!/usr/bin/env python3
"""滚动IC计算 — 动态因子有效性感知

核心:
  1. 每日截面Rank IC (Spearman秩相关, 业界标准)
  2. 滚动窗口IC均值 → 敏感性分析证实30日最优
  3. IC → 权重映射: positive(IC>0才给权), softmax, raw
  4. 权重指数平滑(α=0.80最优)避免突变
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from typing import Dict, List, Optional


def compute_daily_rank_ic(
    df: pd.DataFrame,
    factor_raw_cols: List[str],
    forward_ret_col: str = "fwd_ret_5",
    min_stocks: int = 30,
) -> pd.DataFrame:
    """计算每日截面Rank IC"""
    dates = sorted(df["trade_date"].unique())
    factor_names = [c.replace("_raw", "") for c in factor_raw_cols]
    records = []
    for d in dates:
        sub = df[df["trade_date"] == d].dropna(
            subset=factor_raw_cols + [forward_ret_col])
        if len(sub) < min_stocks:
            continue
        row = {"trade_date": d}
        for raw_col, fn in zip(factor_raw_cols, factor_names):
            vals = sub[raw_col].values
            fwd = sub[forward_ret_col].values
            mask = np.isfinite(vals) & np.isfinite(fwd)
            if mask.sum() >= min_stocks:
                ic_val, _ = spearmanr(vals[mask], fwd[mask])
                row[fn] = ic_val if not np.isnan(ic_val) else 0.0
            else:
                row[fn] = 0.0
        records.append(row)
    return pd.DataFrame(records).set_index("trade_date")


def compute_rolling_ic(
    daily_ic: pd.DataFrame,
    window: int = 60,
    min_periods: int = 20,
    method: str = "rolling",
) -> pd.DataFrame:
    """滚动IC均值"""
    if method == "ewm":
        return daily_ic.ewm(halflife=window, min_periods=min_periods,
                            ignore_na=True).mean()
    return daily_ic.rolling(window=window, min_periods=min_periods).mean()


def compute_weights(
    ic_row: pd.Series,
    method: str = "positive",
    min_weight: float = 0.05,
) -> np.ndarray:
    """IC → 权重映射"""
    values = ic_row.values.copy()
    if np.all(np.isnan(values)):
        return np.ones(len(values)) / len(values)
    values = np.nan_to_num(values, nan=0.0)

    if method == "positive":
        weights = np.maximum(values, 0)
    elif method == "softmax":
        exp_vals = np.exp(values)
        weights = exp_vals / (exp_vals.sum() + 1e-10)
    elif method == "raw":
        weights = values
    else:
        raise ValueError(f"Unknown method: {method}")

    total = weights.sum()
    if total > 0:
        weights = weights / total
    else:
        weights = np.ones(len(values)) / len(values)
    weights = np.clip(weights, min_weight, 0.70)
    weights = weights / weights.sum()
    return weights


def compute_weights_history(
    rolling_ic: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    method: str = "positive",
    smooth_alpha: float = 0.80,
    smooth_enabled: bool = True,
    min_weight: float = 0.05,
    factor_cols: Optional[List[str]] = None,
) -> Dict:
    """计算每个调仓日的因子权重"""
    if factor_cols is None:
        factor_cols = rolling_ic.columns.tolist()

    weights_history = {}
    prev_weights = None
    for rd in rebalance_dates:
        if rd in rolling_ic.index:
            ic_row = rolling_ic.loc[rd]
        else:
            avail = rolling_ic.index[rolling_ic.index <= rd]
            if len(avail) == 0:
                continue
            ic_row = rolling_ic.loc[avail[-1]]
        if isinstance(ic_row, pd.DataFrame):
            ic_row = ic_row.iloc[-1]

        w = compute_weights(ic_row, method=method, min_weight=min_weight)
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
    """加权复合得分 = sum(rank_pct × weight)"""
    scores = None
    for i, col in enumerate(factor_zscore_cols):
        if col in df_slice.columns:
            rank_pct = df_slice[col].rank(pct=True).fillna(0.5)
            contribution = rank_pct * weights[i]
            scores = contribution if scores is None else scores + contribution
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
            "t_stat": float(np.mean(vals) / max(
                np.std(vals) / np.sqrt(len(vals)), 0.001)),
            "latest_60d": float(np.mean(vals[-60:])) if len(vals) >= 60 else 0,
        })
    return pd.DataFrame(rows)
