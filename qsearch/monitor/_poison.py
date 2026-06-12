"""PoisonGuard — 全因子崩塌检测

对应深化设计 §7.5，决策记录 Q6-B（三个维度：IC 崩塌 + 相关性崩塌 + 换手率崩塌）。
"""
from __future__ import annotations

import numpy as np

from qsearch.monitor._models import PoisonReport
from qsearch.core.config.monitor import MonitorConfig


class PoisonGuard:
    """PoisonGuard — 多维度崩塌检测（Phase E 增强）

    检测维度（v2，决策 Q6-B v2）：
      1. IC 崩塌：全因子平均 IC < -0.01
      2. 相关性崩塌：因子间平均相关性突然上升 > 0.8（30 日变化 > 0.3）
      3. 换手率崩塌：全因子平均换手率 > 0.5
      4. 波动率崩塌：市场波动率 > 历史 95 分位（Phase E 新增）
      5. 流动性崩塌：全市场成交额 < 历史 5 分位（Phase E 新增）

    决策逻辑：
      - 任一维度崩塌 + 确认 3 天：warning
      - 两个维度同时崩塌：critical，暂停交易
      - 三个维度同时崩塌：liquidate，强制清仓（Phase E 新增）
    """

    def __init__(self, config: MonitorConfig | None = None):
        self.config = config or MonitorConfig()
        self._history: dict[str, list[dict]] = {}  # pool -> [snapshots]

    def check(
        self,
        pool: str,
        all_factor_ic: list[float],
        all_factor_corr: list[float],
        all_factor_turnover: list[float],
        trade_date: str,
        market_volatility: float | None = None,     # Phase E: 市场波动率
        market_liquidity: float | None = None,      # Phase E: 市场成交额
        volatility_percentile: float | None = None, # Phase E: 波动率历史分位
        liquidity_percentile: float | None = None,  # Phase E: 流动性历史分位
    ) -> PoisonReport:
        """执行崩塌检测

        Args:
            pool: 股票池
            all_factor_ic: 所有因子的当前 IC 值
            all_factor_corr: 因子间相关系数矩阵的上三角值
            all_factor_turnover: 所有因子的当前换手率
            trade_date: 交易日
            market_volatility: 当前市场波动率（Phase E）
            market_liquidity: 当前市场成交额（Phase E）
            volatility_percentile: 波动率历史分位（Phase E）
            liquidity_percentile: 流动性历史分位（Phase E）

        Returns:
            PoisonReport
        """
        avg_ic = float(np.mean(all_factor_ic)) if all_factor_ic else 0.0
        avg_corr = float(np.mean(all_factor_corr)) if all_factor_corr else 0.0
        avg_turnover = float(np.mean(all_factor_turnover)) if all_factor_turnover else 0.0
        avg_vol = float(market_volatility) if market_volatility is not None else 0.0
        avg_liq = float(market_liquidity) if market_liquidity is not None else 0.0

        # 检测各维度
        ic_collapse = avg_ic < self.config.poison_ic_threshold
        corr_collapse = avg_corr > self.config.poison_corr_threshold
        turnover_collapse = avg_turnover > self.config.poison_turnover_threshold
        # Phase E: 波动率崩塌（历史 95 分位以上）
        vol_collapse = False
        if volatility_percentile is not None:
            vol_collapse = volatility_percentile > self.config.poison_volatility_threshold
        elif market_volatility is not None:
            vol_collapse = market_volatility > 0.03  # 日波动率 > 3% 作为粗略阈值
        # Phase E: 流动性崩塌（历史 5 分位以下）
        liq_collapse = False
        if liquidity_percentile is not None:
            liq_collapse = liquidity_percentile < self.config.poison_liquidity_threshold
        elif market_liquidity is not None:
            liq_collapse = market_liquidity < 5e9  # 日成交额 < 50亿 作为粗略阈值

        # 记录历史
        if pool not in self._history:
            self._history[pool] = []
        self._history[pool].append({
            "trade_date": trade_date,
            "avg_ic": avg_ic,
            "avg_corr": avg_corr,
            "avg_turnover": avg_turnover,
            "avg_volatility": avg_vol,
            "avg_liquidity": avg_liq,
            "ic_collapse": ic_collapse,
            "corr_collapse": corr_collapse,
            "turnover_collapse": turnover_collapse,
            "volatility_collapse": vol_collapse,
            "liquidity_collapse": liq_collapse,
        })

        # 相关性变化检测（30 日变化）
        if len(self._history[pool]) >= 30:
            recent_corr = np.mean([s["avg_corr"] for s in self._history[pool][-30:]])
            earlier_corr = np.mean([s["avg_corr"] for s in self._history[pool][-60:-30]])
            corr_change = recent_corr - earlier_corr
            if corr_change > self.config.poison_corr_change_threshold:
                corr_collapse = True

        # 确认天数
        dimensions = sum([ic_collapse, corr_collapse, turnover_collapse, vol_collapse, liq_collapse])
        confirm_days = 0
        if dimensions > 0:
            recent = self._history[pool][-self.config.poison_confirm_days:]
            consistent_days = sum(
                1 for s in recent
                if s["ic_collapse"] == ic_collapse
                or s["corr_collapse"] == corr_collapse
                or s["turnover_collapse"] == turnover_collapse
                or s.get("volatility_collapse", False) == vol_collapse
                or s.get("liquidity_collapse", False) == liq_collapse
            )
            confirm_days = max(0, self.config.poison_confirm_days - consistent_days)

        # 决策
        is_poisoned = False
        severity = "none"
        message = ""

        if dimensions >= self.config.poison_liquidate_dims:
            is_poisoned = True
            severity = "liquidate"
            message = (
                f"LIQUIDATE: {dimensions} dimensions collapsed "
                f"(IC={avg_ic:.4f}, corr={avg_corr:.4f}, turnover={avg_turnover:.4f}, "
                f"vol={avg_vol:.4f}, liq={avg_liq:.2e})"
            )
        elif dimensions >= 2:
            is_poisoned = True
            severity = "critical"
            message = (
                f"Critical: {dimensions} dimensions collapsed "
                f"(IC={avg_ic:.4f}, corr={avg_corr:.4f}, turnover={avg_turnover:.4f})"
            )
        elif dimensions >= 1 and confirm_days <= 0:
            is_poisoned = True
            severity = "warning"
            message = f"Warning: 1 dimension collapsed, confirm_days={confirm_days}"

        return PoisonReport(
            is_poisoned=is_poisoned,
            severity=severity,
            ic_collapse=ic_collapse,
            correlation_collapse=corr_collapse,
            turnover_collapse=turnover_collapse,
            volatility_collapse=vol_collapse,
            liquidity_collapse=liq_collapse,
            dimensions_triggered=dimensions,
            avg_ic=avg_ic,
            avg_correlation=avg_corr,
            avg_turnover=avg_turnover,
            avg_volatility=avg_vol,
            avg_liquidity=avg_liq,
            confirm_days_remaining=confirm_days,
            message=message,
        )
