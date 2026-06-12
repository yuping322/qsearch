"""PnLAttribution — 收益归因（Brinson 归因）

对应深化设计 §4.7，决策记录 Q7-A（Brinson 归因）。
"""
from __future__ import annotations

import numpy as np

from qsearch.monitor._models import AttributionResult


class PnLAttribution:
    """收益归因 — Brinson 归因分解

    将超额收益分解为：
      - 配置效应（Allocation Effect）：行业配置带来的超额收益
      - 选股效应（Selection Effect）：行业内选股带来的超额收益
      - 交互效应（Interaction Effect）：配置与选股的交互
    """

    def attribute(
        self,
        period: str,
        pool: str,
        portfolio_weights: dict[str, float],       # {sector: portfolio_weight}
        benchmark_weights: dict[str, float],       # {sector: benchmark_weight}
        portfolio_sector_returns: dict[str, float], # {sector: portfolio_return}
        benchmark_sector_returns: dict[str, float], # {sector: benchmark_return}
        portfolio_total_return: float,
        benchmark_total_return: float,
    ) -> AttributionResult:
        """执行 Brinson 归因

        Args:
            portfolio_weights: 组合在各行业的权重
            benchmark_weights: 基准在各行业的权重
            portfolio_sector_returns: 组合在各行业的收益
            benchmark_sector_returns: 基准在各行业的收益
            portfolio_total_return: 组合总收益
            benchmark_total_return: 基准总收益

        Returns:
            AttributionResult
        """
        all_sectors = set(portfolio_weights.keys()) | set(benchmark_weights.keys())

        allocation_effect = 0.0
        selection_effect = 0.0
        interaction_effect = 0.0
        sector_contributions: dict[str, dict] = {}

        for sector in all_sectors:
            w_p = portfolio_weights.get(sector, 0.0)
            w_b = benchmark_weights.get(sector, 0.0)
            r_p = portfolio_sector_returns.get(sector, 0.0)
            r_b = benchmark_sector_returns.get(sector, 0.0)

            # 配置效应: (w_p - w_b) * (r_b - r_b_total)
            alloc = (w_p - w_b) * (r_b - benchmark_total_return)
            # 选股效应: w_b * (r_p - r_b)
            select = w_b * (r_p - r_b)
            # 交互效应: (w_p - w_b) * (r_p - r_b)
            interact = (w_p - w_b) * (r_p - r_b)

            allocation_effect += alloc
            selection_effect += select
            interaction_effect += interact

            sector_contributions[sector] = {
                "allocation": alloc,
                "selection": select,
                "interaction": interact,
                "total": alloc + select + interact,
            }

        total_excess = portfolio_total_return - benchmark_total_return
        residual = total_excess - (allocation_effect + selection_effect + interaction_effect)

        return AttributionResult(
            period=period,
            pool=pool,
            allocation_effect=allocation_effect,
            selection_effect=selection_effect,
            interaction_effect=interaction_effect,
            total_excess_return=total_excess,
            sector_contributions=sector_contributions,
            residual=residual,
        )


class FamaMacBethAttribution:
    """Fama-MacBeth 因子归因（Phase E 增强，决策 Q7-B v2）

    两步法：
      1. 时间序列回归：R_it = alpha_i + beta_i * f_t + epsilon_it
         — 每只股票对因子做滚动回归，估计因子暴露 beta_i
      2. 截面回归：R_t = lambda_t * beta_t + eta_t
         — 每期截面用 beta 对收益做回归，估计因子溢价 lambda_t

    需要 60-120 个交易日的因子收益序列。
    """

    def __init__(self, min_periods: int = 60, max_periods: int = 120):
        self.min_periods = min_periods
        self.max_periods = max_periods

    def attribute(
        self,
        period: str,
        pool: str,
        stock_returns: dict[str, list[float]],          # {stock: [r_1, ..., r_T]}
        factor_returns: dict[str, list[float]],         # {factor: [f_1, ..., f_T]}
        stock_factors: dict[str, dict[str, float]],     # {stock: {factor: exposure}}
        benchmark_return: float = 0.0,
    ) -> FamaMacBethResult:
        """执行 Fama-MacBeth 归因

        Args:
            period: 归因期间标识
            pool: 股票池
            stock_returns: {stock: [日收益率序列]}
            factor_returns: {factor: [因子收益率序列]}
            stock_factors: {stock: {factor: 因子暴露}}
            benchmark_return: 基准收益（用于计算残差）

        Returns:
            FamaMacBethResult
        """
        from qsearch.monitor._models import FamaMacBethResult

        stocks = list(stock_returns.keys())
        factors = list(factor_returns.keys())
        T = min(
            min(len(r) for r in stock_returns.values()),
            min(len(f) for f in factor_returns.values()),
        )
        T = min(T, self.max_periods)

        if T < self.min_periods or not stocks or not factors:
            return FamaMacBethResult(
                period=period, pool=pool,
                factor_exposures={}, factor_returns={},
                t_stats={}, p_values={},
                n_periods=T, n_stocks=len(stocks),
            )

        # Step 1: 时间序列回归 — 估计每只股票的因子暴露 beta_i
        # R_it = alpha_i + sum_j beta_ij * f_jt + epsilon_it
        import numpy as np
        from scipy import stats

        # 构建因子收益率矩阵 [T x K]
        F = np.column_stack([factor_returns[f][:T] for f in factors])
        # 添加截距项
        F_with_const = np.column_stack([np.ones(T), F])  # [T x (K+1)]

        betas: dict[str, float] = {}
        t_stats: dict[str, float] = {}
        p_values: dict[str, float] = {}
        factor_exposures: dict[str, float] = {}

        for stock in stocks:
            r = np.array(stock_returns[stock][:T])
            if np.std(r) < 1e-10:
                continue

            try:
                # OLS: R = alpha + beta * F
                beta_vec, residuals, rank, s = np.linalg.lstsq(F_with_const, r, rcond=None)
                # beta_vec[0] = alpha, beta_vec[1:] = factor betas
                n = T
                k = len(factors)
                mse = np.sum(residuals**2) / (n - k - 1)
                var_beta = mse * np.linalg.inv(F_with_const.T @ F_with_const).diagonal()

                for j, factor in enumerate(factors):
                    beta_j = beta_vec[j + 1]  # skip alpha
                    se_j = np.sqrt(var_beta[j + 1]) if var_beta[j + 1] > 0 else 1e-10
                    t_j = beta_j / se_j
                    p_j = 2 * (1 - stats.t.cdf(abs(t_j), df=n - k - 1))

                    factor_exposures[f"{stock}:{factor}"] = beta_j
                    betas[f"{stock}:{factor}"] = beta_j
                    t_stats[f"{stock}:{factor}"] = t_j
                    p_values[f"{stock}:{factor}"] = p_j

            except np.linalg.LinAlgError:
                continue

        # Step 2: 截面回归 — 每期估计因子溢价 lambda_t
        # R_t = lambda_t * beta_t + eta_t
        # 对每个时间点 t，用所有股票的 beta 对收益做截面回归

        factor_premia: dict[str, list[float]] = {f: [] for f in factors}
        r_squared_list: list[float] = []

        for t in range(T):
            # 收集该期所有股票的 beta 和收益
            y_t = np.array([stock_returns[s][t] for s in stocks])
            X_t_list = []
            valid_stocks = []
            for s in stocks:
                row = []
                for f in factors:
                    key = f"{s}:{f}"
                    if key in betas:
                        row.append(betas[key])
                    else:
                        row.append(0.0)
                X_t_list.append(row)
                valid_stocks.append(s)

            if not X_t_list:
                continue

            X_t = np.array(X_t_list)
            # 截面回归: R_t = lambda * beta + eta
            try:
                coeffs, res, rank, s = np.linalg.lstsq(X_t, y_t, rcond=None)
                for j, factor in enumerate(factors):
                    factor_premia[factor].append(float(coeffs[j]))

                # R²
                y_pred = X_t @ coeffs
                ss_res = np.sum((y_t - y_pred) ** 2)
                ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
                r2 = 1.0 - ss_res / (ss_tot + 1e-10)
                r_squared_list.append(r2)
            except np.linalg.LinAlgError:
                continue

        # 计算因子溢价的均值和 t 统计量
        avg_factor_returns: dict[str, float] = {}
        avg_t_stats: dict[str, float] = {}
        avg_p_values: dict[str, float] = {}

        for factor in factors:
            premia = factor_premia.get(factor, [])
            if len(premia) < 2:
                avg_factor_returns[factor] = 0.0
                avg_t_stats[factor] = 0.0
                avg_p_values[factor] = 1.0
                continue

            mean_premium = float(np.mean(premia))
            se_premium = float(np.std(premia) / np.sqrt(len(premia)))
            t_val = mean_premium / (se_premium + 1e-10)
            p_val = 2 * (1 - stats.t.cdf(abs(t_val), df=len(premia) - 1))

            avg_factor_returns[factor] = mean_premium
            avg_t_stats[factor] = t_val
            avg_p_values[factor] = p_val

        avg_r2 = float(np.mean(r_squared_list)) if r_squared_list else 0.0

        # 计算残差（无法解释的超额收益）
        # 用最新一期的因子溢价和暴露计算预期收益
        expected_returns: list[float] = []
        actual_returns: list[float] = []
        for s in stocks:
            expected_r = 0.0
            for f in factors:
                key = f"{s}:{f}"
                if key in betas and f in avg_factor_returns:
                    expected_r += betas[key] * avg_factor_returns[f]
            expected_returns.append(expected_r)
            actual_returns.append(stock_returns[s][-1] if stock_returns[s] else 0.0)

        residual = float(np.mean(actual_returns) - np.mean(expected_returns)) if expected_returns else 0.0

        return FamaMacBethResult(
            period=period,
            pool=pool,
            factor_exposures=factor_exposures,
            factor_returns=avg_factor_returns,
            t_stats=avg_t_stats,
            p_values=avg_p_values,
            r_squared=avg_r2,
            n_periods=T,
            n_stocks=len(stocks),
            residual=residual,
        )
