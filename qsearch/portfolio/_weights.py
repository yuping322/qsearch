"""WeightAnchoring — 权重锚定策略

将 Adaptive Ensemble 的 SignalOutput 转化为初始权重分配。
支持多种策略，默认使用 clipped conviction-weighted。
"""
from __future__ import annotations

import numpy as np

from qsearch.portfolio._config import PortfolioConfig


class WeightAnchoring:
    """权重锚定器

    将信号中的 conviction 分数转化为初始权重。
    支持策略:
      - equal: 等权 top N
      - conviction: 线性归一化 conviction
      - clipped_conviction: clip 后归一化 (默认)
      - rank: 排名权重
    """

    def __init__(self, config: PortfolioConfig | None = None):
        self.config = config or PortfolioConfig()

    def compute_weights(
        self,
        stocks: list[dict],
        method: str | None = None,
    ) -> list[dict]:
        """计算初始权重

        Args:
            stocks: SignalOutput.stocks，每项含 stock_code, score/conviction 等
            method: 权重策略，None 使用 config.weight_method

        Returns:
            每项增加 weight 字段的 stocks 列表
        """
        method = method or self.config.weight_method
        if not stocks:
            return []

        n = len(stocks)
        result = [dict(s) for s in stocks]  # 浅拷贝

        if method == "equal":
            w = 1.0 / n
            for r in result:
                r["weight"] = w

        elif method == "conviction":
            scores = np.array([r.get("conviction", r.get("score", 0.5)) for r in result])
            total = scores.sum()
            if total > 0:
                for r, s in zip(result, scores):
                    r["weight"] = float(s / total)
            else:
                w = 1.0 / n
                for r in result:
                    r["weight"] = w

        elif method == "clipped_conviction":
            low = self.config.conviction_clip_low
            high = self.config.conviction_clip_high
            scores = np.array([r.get("conviction", r.get("score", 0.5)) for r in result])
            clipped = np.clip(scores, low, high)
            total = clipped.sum()
            if total > 0:
                for r, s in zip(result, clipped):
                    r["weight"] = float(s / total)
            else:
                w = 1.0 / n
                for r in result:
                    r["weight"] = w

        elif method == "rank":
            # 排名权重: w_i = (N - rank_i + 1) / sum(1..N)
            denom = n * (n + 1) / 2
            for i, r in enumerate(result):
                r["weight"] = float((n - i) / denom)

        else:
            raise ValueError(f"Unknown weight method: {method}")

        return result
