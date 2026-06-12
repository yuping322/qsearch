"""RiskBudget — 风险预算约束

对权重锚定后的候选股票施加硬约束（Layer 7a）：
  1. 流动性约束：持仓量 ≤ ADV × max_adv_ratio
  2. 个股上限：单只股票 ≤ max_stock_weight
  3. 个股下限：单只股票 ≥ min_stock_weight
  4. 行业上限：单行业 ≤ max_industry_weight
  5. 换手率约束：单边换手率 ≤ max_turnover_rate

冲突解决策略：硬截断 + 备选池补充。
"""
from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np

from qsearch.portfolio._config import PortfolioConfig
from qsearch.portfolio._models import TargetOrder, PortfolioState

logger = logging.getLogger(__name__)


class RiskBudget:
    """风险预算约束器"""

    def __init__(self, config: PortfolioConfig | None = None):
        self.config = config or PortfolioConfig()

    def apply(
        self,
        candidates: list[dict],
        portfolio_state: PortfolioState,
        trade_date: str,
        pool: str,
    ) -> tuple[list[dict], list[str]]:
        """应用硬约束，返回过滤后的候选列表和告警列表

        Args:
            candidates: 权重锚定后的候选股票列表（每项含 stock_code, weight, industry, adv_20d 等）
            portfolio_state: 当前组合状态
            trade_date: 交易日
            pool: 股票池

        Returns:
            (filtered_candidates, warnings)
        """
        warnings: list[str] = []
        if not candidates:
            return [], warnings

        cfg = self.config
        filtered = list(candidates)

        # ── 1. 流动性约束 ──
        filtered = self._apply_liquidity_constraint(filtered, warnings)

        # ── 2. 个股上限 ──
        filtered = self._apply_max_stock_weight(filtered, cfg.max_stock_weight, warnings)

        # ── 3. 行业上限 ──
        filtered = self._apply_industry_cap(filtered, cfg.max_industry_weight, warnings)

        # ── 4. 个股下限（剔除权重过低的股票） ──
        filtered = self._apply_min_stock_weight(filtered, cfg.min_stock_weight, warnings)

        # ── 5. 换手率约束 ──
        filtered = self._apply_turnover_constraint(
            filtered, portfolio_state, cfg.max_turnover_rate, warnings
        )

        # ── 6. 目标数量检查 ──
        if len(filtered) < cfg.min_stocks_alert:
            warnings.append(
                f"候选股票数 {len(filtered)} 低于告警阈值 {cfg.min_stocks_alert}"
            )

        return filtered, warnings

    def _apply_liquidity_constraint(
        self, candidates: list[dict], warnings: list[str]
    ) -> list[dict]:
        """流动性约束：剔除 ADV 不足的股票"""
        cfg = self.config
        filtered = []
        for c in candidates:
            adv = c.get("adv_20d", c.get("adv", 0))
            weight = c.get("weight", 0)
            # 如果没有 ADV 数据，跳过流动性检查
            if adv <= 0:
                filtered.append(c)
                continue
            # 估算持仓金额占比 ADV
            implied_adv_ratio = weight / adv if adv > 0 else 0
            if implied_adv_ratio > cfg.max_adv_ratio:
                warnings.append(
                    f"流动性约束剔除 {c['stock_code']}: "
                    f"weight={weight:.4f} > ADV×{cfg.max_adv_ratio} ({adv * cfg.max_adv_ratio:.4f})"
                )
                continue
            filtered.append(c)
        return filtered

    def _apply_max_stock_weight(
        self, candidates: list[dict], max_w: float, warnings: list[str]
    ) -> list[dict]:
        """个股上限：clip 超限权重"""
        for c in candidates:
            if c.get("weight", 0) > max_w:
                warnings.append(
                    f"个股上限 clip {c['stock_code']}: {c['weight']:.4f} → {max_w:.4f}"
                )
                c["weight"] = max_w
        return candidates

    def _apply_min_stock_weight(
        self, candidates: list[dict], min_w: float, warnings: list[str]
    ) -> list[dict]:
        """个股下限：剔除权重过低的股票"""
        filtered = []
        for c in candidates:
            if c.get("weight", 0) < min_w:
                warnings.append(
                    f"个股下限剔除 {c['stock_code']}: weight={c['weight']:.4f} < {min_w:.4f}"
                )
                continue
            filtered.append(c)
        return filtered

    def _apply_industry_cap(
        self, candidates: list[dict], max_ind_w: float, warnings: list[str]
    ) -> list[dict]:
        """行业上限：按行业聚合，超限行业按权重排序截断"""
        # 按行业分组
        industry_groups: dict[str, list[dict]] = defaultdict(list)
        for c in candidates:
            ind = c.get("industry", "unknown")
            industry_groups[ind].append(c)

        filtered = []
        for ind, group in industry_groups.items():
            total_w = sum(c.get("weight", 0) for c in group)
            if total_w <= max_ind_w:
                filtered.extend(group)
            else:
                # 按权重降序排列，保留权重最高的股票直到行业上限
                group.sort(key=lambda x: -x.get("weight", 0))
                current_w = 0.0
                for c in group:
                    w = c.get("weight", 0)
                    if current_w + w <= max_ind_w:
                        filtered.append(c)
                        current_w += w
                    else:
                        # 可以部分保留，但这里简单截断
                        warnings.append(
                            f"行业上限截断 {ind}: 剔除 {c['stock_code']} "
                            f"(行业总权重 {total_w:.4f} > {max_ind_w:.4f})"
                        )
        return filtered

    def _apply_turnover_constraint(
        self,
        candidates: list[dict],
        portfolio_state: PortfolioState,
        max_to: float,
        warnings: list[str],
    ) -> list[dict]:
        """换手率约束：估算单边换手率，超限时按 conviction 排序截断"""
        # 估算换手率：新权重 - 当前权重的绝对值之和 / 2
        current_weights = portfolio_state.weights
        estimated_to = 0.0
        for c in candidates:
            code = c["stock_code"]
            target_w = c.get("weight", 0)
            current_w = current_weights.get(code, 0.0)
            estimated_to += abs(target_w - current_w)
        estimated_to /= 2.0

        if estimated_to <= max_to:
            return candidates

        # 超限：按 conviction 排序，保留 conviction 最高的股票
        warnings.append(
            f"换手率约束: 估算 {estimated_to:.4f} > {max_to:.4f}, 按 conviction 截断"
        )
        candidates.sort(key=lambda x: -x.get("conviction", x.get("score", 0)))
        # 逐步添加直到换手率达标
        selected = []
        current_to = 0.0
        for c in candidates:
            code = c["stock_code"]
            target_w = c.get("weight", 0)
            current_w = current_weights.get(code, 0.0)
            delta = abs(target_w - current_w)
            if current_to + delta / 2 <= max_to:
                selected.append(c)
                current_to += delta / 2
            else:
                break

        return selected

