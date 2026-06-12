"""ConcentratedSelector — 集中持仓选择器

对应深化设计 §3.4，决策记录 Q2（Softmax, T = 1 - conviction）。
"""
from __future__ import annotations

import numpy as np


class ConcentratedSelector:
    """集中持仓选择器 — 按共识强度选 top 15-20

    权重分配策略（决策 Q2-B）：
      - conviction >= 0.8: Softmax 加权，T = 1 - conviction
      - 0.6 <= conviction < 0.8: 等权 + score 微调
      - conviction < 0.4: 等权（低共识时分散不如集中）
    """

    def select(
        self,
        stock_scores: dict[str, float],
        max_positions: int = 20,
        min_score: float = 0.0,
        conviction: float = 1.0,
    ) -> list[tuple[str, float]]:
        """选择持仓并分配权重

        Args:
            stock_scores: {stock_code: composite_score}
            max_positions: 最大持仓数
            min_score: 最低分数阈值
            conviction: 整体共识分数 (0-1)

        Returns:
            [(stock_code, weight), ...] 权重之和为 1
        """
        if not stock_scores:
            return []

        # 1. 按 score 降序排列
        sorted_stocks = sorted(stock_scores.items(), key=lambda x: x[1], reverse=True)

        # 2. 剔除低分股票
        filtered = [(s, sc) for s, sc in sorted_stocks if sc > min_score]

        # 3. 根据共识水平决定持仓数
        if conviction < 0.4:
            # 低共识：5-10 只，等权
            n_positions = min(max_positions // 2, len(filtered), 10)
            n_positions = max(n_positions, 5)
            candidates = filtered[:n_positions]
            weight = 1.0 / len(candidates)
            return [(s, weight) for s, _ in candidates]

        elif conviction < 0.6:
            # 较低共识：10-15 只，等权
            n_positions = min(int(max_positions * 0.6), len(filtered), 15)
            n_positions = max(n_positions, 5)
            candidates = filtered[:n_positions]
            weight = 1.0 / len(candidates)
            return [(s, weight) for s, _ in candidates]

        elif conviction < 0.8:
            # 中等共识：10-15 只，等权 + score 微调
            n_positions = min(int(max_positions * 0.7), len(filtered), 15)
            n_positions = max(n_positions, 8)
            candidates = filtered[:n_positions]
            return self._equal_weight_with_tweak(candidates)

        else:
            # 高共识：15-20 只，Softmax 加权
            n_positions = min(max_positions, len(filtered))
            n_positions = max(n_positions, 10)
            candidates = filtered[:n_positions]
            return self._softmax_weight(candidates, conviction)

    def _softmax_weight(
        self,
        candidates: list[tuple[str, float]],
        conviction: float,
    ) -> list[tuple[str, float]]:
        """Softmax 权重分配，T = 1 - conviction

        当 conviction 高（接近 1）时 T 接近 0，权重分布陡峭（集中）
        当 conviction 低（接近 0）时 T 接近 1，权重分布平滑（分散）
        """
        scores = np.array([sc for _, sc in candidates])
        temperature = max(1.0 - conviction, 0.1)  # T = 1 - conviction, 最小 0.1

        # Softmax with temperature
        exp_scores = np.exp((scores - scores.max()) / temperature)
        weights = exp_scores / exp_scores.sum()

        return [(s, float(w)) for (s, _), w in zip(candidates, weights)]

    def _equal_weight_with_tweak(
        self,
        candidates: list[tuple[str, float]],
    ) -> list[tuple[str, float]]:
        """等权 + score 微调

        基础等权，然后用 score 做微小调整（±20% 范围）
        """
        n = len(candidates)
        base_weight = 1.0 / n
        scores = np.array([sc for _, sc in candidates])
        score_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)
        # 调整因子：0.8 ~ 1.2
        tweak = 0.8 + 0.4 * score_norm
        weights = base_weight * tweak
        weights = weights / weights.sum()  # 重新归一化

        return [(s, float(w)) for (s, _), w in zip(candidates, weights)]
