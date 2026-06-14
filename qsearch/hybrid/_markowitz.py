"""
_markowitz.py — Markowitz L2 正则化组合优化

Mean-Variance 优化 + L2 正则，使用 scipy.optimize.minimize 实现。
"""

from __future__ import annotations

import numpy as np


def markowitz_l2_optimization(
    returns_matrix: "pd.DataFrame",
    lambda_l2: float = 0.01,
    target_vol: float = 0.08,
) -> tuple[np.ndarray, dict]:
    """
    Markowitz Mean-Variance 优化 + L2 正则。

    目标: max (w'μ - λ_l2 * ||w||²)
    约束: w'Σw = target_vol², sum(w) = 1, 0 <= w <= 0.3

    Parameters
    ----------
    returns_matrix : pd.DataFrame
        因子收益率矩阵 (date × factor)。
    lambda_l2 : float
        L2 正则强度。
    target_vol : float
        目标年化波动率。

    Returns
    -------
    tuple (weights, info_dict)
    """
    from scipy.optimize import minimize

    import pandas as pd
    # Handle both DataFrame and numpy array
    if isinstance(returns_matrix, pd.DataFrame):
        n = returns_matrix.shape[1]
        mu = returns_matrix.mean().values * 252
        sigma = returns_matrix.cov().values * 252
    else:
        n = returns_matrix.shape[1]
        mu = np.mean(returns_matrix, axis=0) * 252
        sigma = np.cov(returns_matrix, rowvar=False) * 252

    def objective(w):
        port_ret = w @ mu
        port_var = w @ sigma @ w
        reg = lambda_l2 * np.sum(w**2)
        return -(port_ret - reg)

    def constraint_vol(w):
        return target_vol - np.sqrt(w @ sigma @ w)

    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "ineq", "fun": constraint_vol},
    ]
    bounds = [(0.0, 0.3)] * n

    best_res = None
    best_obj = -1e10

    for _ in range(5):
        w0 = np.random.dirichlet(np.ones(n))
        res = minimize(
            objective, w0, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        if res.success:
            obj_val = res.fun
            if -obj_val > best_obj:
                best_obj = -obj_val
                best_res = res

    if best_res is None:
        return np.ones(n) / n, {
            "status": "failed",
            "fallback": "equal_weight",
        }

    w = best_res.x
    port_ret = w @ mu
    port_vol = np.sqrt(w @ sigma @ w)

    info = {
        "expected_ann_ret": round(float(port_ret * 100), 2),
        "expected_ann_vol": round(float(port_vol * 100), 1),
        "expected_sharpe": round(float(port_ret / port_vol), 3),
        "max_weight": round(float(w.max()), 4),
        "min_weight": round(float(w.min()), 4),
        "n_positive": int((w > 1e-4).sum()),
        "herfindahl": round(float(np.sum(w**2)), 4),
        "status": "converged",
    }
    return w, info
