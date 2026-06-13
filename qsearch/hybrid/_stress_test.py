"""
_stress_test.py — 压力测试场景

在指定市场下行情景中测试策略表现。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def run_stress_tests(
    returns_by_factor: pd.DataFrame, baseline_weights: np.ndarray
) -> dict:
    """
    在指定压力时期测试策略表现。

    压力场景:
    - 2018: 全年熊市
    - 2022: 震荡下行
    - 2020-03: COVID 冲击
    - 2024-01: 微盘股崩盘

    Parameters
    ----------
    returns_by_factor : pd.DataFrame
        各因子日收益率矩阵 (date × factor)。
    baseline_weights : np.ndarray
        基准组合权重向量。

    Returns
    -------
    dict : {period_name: metrics_dict}
    """
    stress_periods = {
        "2018_bear": {
            "start": "2018-01-01", "end": "2018-12-31",
            "label": "2018 全年熊市",
        },
        "2022_stagflation": {
            "start": "2022-01-01", "end": "2022-12-31",
            "label": "2022 震荡下行",
        },
        "2020_covid": {
            "start": "2020-03-01", "end": "2020-04-30",
            "label": "2020 COVID 冲击",
        },
        "2024_microcap": {
            "start": "2024-01-01", "end": "2024-02-29",
            "label": "2024 微盘股崩盘",
        },
    }

    results = {}
    for period_name, period in stress_periods.items():
        mask = (
            returns_by_factor.index >= pd.Timestamp(period["start"])
        ) & (returns_by_factor.index <= pd.Timestamp(period["end"]))
        period_rets = returns_by_factor.loc[mask]

        if len(period_rets) < 10:
            results[period_name] = {
                "error": "insufficient data",
                "n_days": len(period_rets),
            }
            continue

        port = period_rets.values @ baseline_weights
        port = pd.Series(port, index=period_rets.index)

        m = _calc_metrics(port, period["label"])
        results[period_name] = m

    return results


def _calc_metrics(sr: pd.Series, label: str = "", rf: float = 0.02) -> dict:
    """计算收益率序列的核心指标。"""
    sr = sr.dropna()
    if len(sr) < 10:
        return {
            "sharpe": 0, "ann_ret_pct": 0, "ann_vol_pct": 0,
            "mdd_pct": 0, "calmar": 0, "sortino": 0,
            "win_rate": 0, "n_days": len(sr), "label": label,
        }

    ann_ret = (1 + sr.mean()) ** 252 - 1
    ann_vol = sr.std() * math.sqrt(252)
    sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else 0
    cum = (1 + sr).cumprod()
    peak = cum.cummax()
    mdd = float(((cum - peak) / peak).min())
    calmar = ann_ret / abs(mdd) if mdd != 0 else 0
    downside = sr[sr < 0]
    downside_vol = downside.std() * math.sqrt(252) if len(downside) > 5 else ann_vol
    sortino = (ann_ret - rf) / downside_vol if downside_vol > 0 else 0
    win_rate = (sr > 0).mean()

    return {
        "sharpe": round(sharpe, 3),
        "ann_ret_pct": round(ann_ret * 100, 2),
        "ann_vol_pct": round(ann_vol * 100, 1),
        "mdd_pct": round(mdd * 100, 2),
        "calmar": round(calmar, 3),
        "sortino": round(sortino, 3),
        "win_rate": round(win_rate, 3),
        "n_days": len(sr),
        "label": label,
    }
