#!/usr/bin/env python3
"""
滚动IC计算引擎 — 动态因子有效性感知 (v4兼容, v5未修改)

核心设计:
  1. 每日截面Rank IC计算 (Spearman秩相关)
  2. 滚动窗口IC均值
  3. IC → 权重映射
  4. 权重指数平滑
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
    """计算每个交易日的截面Rank IC"""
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
    window: int = 30,
    min_periods: int = 20,
    method: str = "rolling",
    halflife: int = 40,
) -> pd.DataFrame:
    """计算滚动IC均值"""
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
) -> np.ndarray:
    """将IC值映射为因子权重"""
    values = ic_values.copy()
    if np.all(np.isnan(values)):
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
    weights = np.clip(weights, min_weight, 0.70)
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
    factor_names: Optional[List[str]] = None,
) -> Dict:
    """计算每个调仓日的因子权重"""
    if factor_names is None:
        factor_names = rolling_ic.columns.tolist()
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

        ic_vals = np.array([
            ic_row.get(name, 0.0) for name in factor_names
        ])
        w = compute_weights_from_ic(
            ic_vals, method=method, temperature=temperature,
            min_weight=min_weight
        )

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
    """计算加权复合得分"""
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
