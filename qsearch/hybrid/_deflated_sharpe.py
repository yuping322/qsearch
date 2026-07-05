"""
_deflated_sharpe.py — Deflated Sharpe Ratio & 多重假设检验

Bailey & Lopez de Prado (2014) DSR 实现。
校正从 N 个候选策略中选择最佳时多重比较的偏误。
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as sp_stats


def compute_deflated_sharpe_ratio(
    observed_sharpe: float,
    num_trials: int,
    num_observations: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> dict:
    """
    Compute Deflated Sharpe Ratio (DSR) per Bailey & Lopez de Prado (2014).

    Parameters
    ----------
    observed_sharpe : float
        年化 Sharpe Ratio。
    num_trials : int
        候选策略数量 (因子变体数)。
    num_observations : int
        独立观测数 (交易日数)。
    skewness : float
        收益率偏度。
    kurtosis : float
        收益率峰度 (高斯=3)。

    Returns
    -------
    dict with dsr, e_max_sr, std_max_sr, p_value 等。
    """
    if num_trials <= 1:
        return {
            "dsr": observed_sharpe,
            "e_max_sr": observed_sharpe,
            "std_max_sr": 0.0,
            "p_value": 1.0,
            "num_trials": num_trials,
        }

    T = num_observations
    N = num_trials
    var_sr = 252.0 / T  # under null SR=0
    gamma_euler = 0.5772156649
    sigma = math.sqrt(var_sr)

    try:
        inv_n = sp_stats.norm.ppf(1 - 1.0 / N)
        inv_n2 = sp_stats.norm.ppf(1 - 1.0 / N * math.exp(-1))
        e_max_sr = sigma * ((1 - gamma_euler) * inv_n + gamma_euler * inv_n2)
        # Gumbel approximation: Var[max Z] ~ pi^2/6 * (z2-z1)^2
        # z2-z1 is the Renyi scale parameter for max of N i.i.d. N(0,1)
        z_diff = inv_n2 - inv_n
        std_max_sr = sigma * math.pi / math.sqrt(6.0) * z_diff
        if std_max_sr < sigma * 0.01:
            std_max_sr = sigma * math.sqrt(1.0 / N)
    except Exception:
        try:
            e_max_sr = sigma * math.sqrt(2 * math.log(N))
            # Asymptotic Gumbel scale: a_N = 1/sqrt(2*ln(N)), SD = pi*a_N/sqrt(6)
            a_N = 1.0 / math.sqrt(2.0 * math.log(N))
            std_max_sr = sigma * math.pi / math.sqrt(6.0) * a_N
        except Exception:
            e_max_sr = sigma * 2.0
            std_max_sr = sigma

    dsr = (observed_sharpe - e_max_sr) / std_max_sr if std_max_sr > 1e-8 else 0.0
    p_value = 1.0 - sp_stats.norm.cdf(dsr)

    return {
        "dsr": round(dsr, 3),
        "e_max_sr": round(e_max_sr, 4),
        "std_max_sr": round(std_max_sr, 4),
        "p_value": round(p_value, 4),
        "num_trials": N,
        "num_observations": T,
        "observed_sr": round(observed_sharpe, 3),
    }


def compute_dsr_for_strategy(
    returns_series: "pd.Series", num_trials: int = 252
) -> dict:
    """计算给定收益率序列的 Deflated Sharpe Ratio。"""
    import pandas as pd
    sr = returns_series.dropna()
    if len(sr) < 10 or sr.std() < 1e-8:
        return {"dsr": 0.0, "error": "insufficient_data"}
    sr_daily = sr.mean() / sr.std()
    sr_annual = sr_daily * math.sqrt(252)
    skew = float(sr.skew()) if len(sr) > 3 else 0.0
    kurt = float(sr.kurt()) + 3 if len(sr) > 3 else 3.0
    return compute_deflated_sharpe_ratio(
        sr_annual, num_trials, len(sr), skew, kurt
    )


def run_random_strategy_distribution(
    all_returns_matrix: np.ndarray, n_random: int = 1000
) -> dict:
    """
    生成随机策略分布以对比。

    从因子收益率矩阵中随机采样加权组合，模拟随机策略的 Sharpe 分布。
    """
    np.random.seed(42)
    n_dates, n_factors = all_returns_matrix.shape
    random_sharpes = []

    for _ in range(n_random):
        w = np.random.dirichlet(np.ones(n_factors))
        port_ret = all_returns_matrix.dot(w)
        s = (
            port_ret.mean() / port_ret.std() * math.sqrt(252)
            if port_ret.std() > 1e-8
            else 0.0
        )
        random_sharpes.append(s)

    random_sharpes = np.array(random_sharpes)
    return {
        "mean_random_sr": float(np.mean(random_sharpes)),
        "std_random_sr": float(np.std(random_sharpes)),
        "max_random_sr": float(np.max(random_sharpes)),
        "percentile_95": float(np.percentile(random_sharpes, 95)),
        "percentile_99": float(np.percentile(random_sharpes, 99)),
        "n_random": n_random,
    }
