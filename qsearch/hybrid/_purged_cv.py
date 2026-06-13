"""
_purged_cv.py — Purged Walk-Forward Cross-Validation

时间序列交叉验证，在训练集和测试集之间加入 purge 间隔，防止前视偏差。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def purged_walk_forward_cv(
    returns_by_factor: pd.DataFrame,
    n_splits: int = 5,
    purge_pct: float = 0.1,
) -> dict:
    """
    Purged Walk-Forward Cross-Validation.

    将数据分为 n_splits 个时间段，每次用前段训练、后段测试，
    并在训练集和测试集之间加入 purge 间隔。

    Parameters
    ----------
    returns_by_factor : pd.DataFrame
        各因子日收益率矩阵 (date × factor)。
    n_splits : int
        折数。
    purge_pct : float
        purge 间隔占总长度的比例。

    Returns
    -------
    dict with avg_train_sharpe, avg_test_sharpe, sharpe_decay, folds。
    """
    dates = sorted(returns_by_factor.index)
    n = len(dates)
    split_size = n // n_splits
    results = []

    for fold in range(1, n_splits):
        train_end = split_size * fold
        purge_gap = int(n * purge_pct)
        test_start = min(train_end + purge_gap, n - split_size)
        test_end = min(test_start + split_size, n)

        if test_end - test_start < 20:
            continue

        train_dates_list = dates[:train_end]
        test_dates_list = dates[test_start:test_end]

        train_data = returns_by_factor.loc[train_dates_list]
        test_data = returns_by_factor.loc[test_dates_list]

        if len(train_data) < 20 or len(test_data) < 10:
            continue

        # Train: compute factor weights based on Sharpe in training period
        train_sharpe = (
            train_data.mean() / train_data.std() * math.sqrt(252)
        )
        train_sharpe = train_sharpe.fillna(0).clip(-3, 3)

        # Equal-weight top 50% for simplicity
        n_keep = max(1, int(len(train_sharpe) * 0.5))
        top_idx = np.argsort(-train_sharpe.values)[:n_keep]
        weights = np.zeros(len(train_sharpe))
        weights[top_idx] = 1.0 / n_keep

        # Test: apply weights
        test_port = test_data.dot(weights)
        test_sharpe = (
            test_port.mean() / test_port.std() * math.sqrt(252)
            if test_port.std() > 1e-8
            else 0.0
        )
        test_ret = test_port.mean() * 252

        results.append({
            "fold": fold,
            "train_start": str(dates[0]),
            "train_end": str(dates[train_end - 1]) if train_end > 0 else str(dates[0]),
            "test_start": str(dates[test_start]),
            "test_end": str(dates[test_end - 1]),
            "train_n": len(train_data),
            "test_n": len(test_data),
            "train_sharpe": round(float(train_sharpe.mean()), 3),
            "test_sharpe": round(float(test_sharpe), 3),
            "test_ann_ret": round(float(test_ret * 100), 2),
        })

    if not results:
        return {
            "n_splits": 0,
            "avg_train_sharpe": 0,
            "avg_test_sharpe": 0,
            "folds": [],
        }

    avg_train = float(np.mean([r["train_sharpe"] for r in results]))
    avg_test = float(np.mean([r["test_sharpe"] for r in results]))

    return {
        "n_splits": len(results),
        "avg_train_sharpe": round(avg_train, 3),
        "avg_test_sharpe": round(avg_test, 3),
        "sharpe_decay": round(avg_train - avg_test, 3),
        "folds": results,
    }
