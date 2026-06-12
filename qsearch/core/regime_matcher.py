"""RegimeMatcher — Regime 匹配引擎

对应深化设计 §2.1.2。
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class RegimeMatch:
    """Regime 匹配结果"""
    trade_date: str
    similarity: float
    regime_cluster: int
    features: dict


class RegimeMatcher:
    """Regime 匹配引擎 — 今日 regime → 历史相似 regime 检索"""

    def __init__(self):
        self._history: list[dict] = []  # [{trade_date, features, cluster}]

    def load_history(self, regime_entries: list[dict]):
        """加载历史 regime 数据"""
        self._history = regime_entries

    def find_similar_regimes(
        self,
        today_regime: dict,
        top_k: int = 3,
    ) -> list[RegimeMatch]:
        """基于欧氏距离检索最相似的历史 regime 窗口

        Args:
            today_regime: 今日 regime 特征向量 {trend, volatility, liquidity, style, size, dispersion}
            top_k: 返回最相似的 k 个

        Returns:
            RegimeMatch 列表
        """
        if not self._history:
            return []

        # 提取特征向量
        feature_keys = ["trend", "volatility", "liquidity", "style", "size", "dispersion"]
        today_vec = np.array([today_regime.get(k, 0.0) for k in feature_keys])

        similarities = []
        for entry in self._history:
            hist_vec = np.array([entry.get(k, 0.0) for k in feature_keys])
            # 欧氏距离
            dist = np.linalg.norm(today_vec - hist_vec)
            # 转换为相似度（距离越小相似度越高）
            sim = 1.0 / (1.0 + dist)
            similarities.append((sim, entry))

        # 按相似度降序排列
        similarities.sort(key=lambda x: x[0], reverse=True)

        return [
            RegimeMatch(
                trade_date=entry["trade_date"],
                similarity=sim,
                regime_cluster=entry.get("regime_cluster", -1),
                features={k: entry.get(k, 0.0) for k in feature_keys},
            )
            for sim, entry in similarities[:top_k]
        ]

    def regime_transition_probability(
        self,
        current: dict,
        target_cluster: int,
        horizon: int = 5,
    ) -> float:
        """计算从当前 regime 转移到 target 状态的概率

        简化实现：基于历史转移频率
        """
        if len(self._history) < horizon + 1:
            return 0.0

        # 找到当前 regime 最近的匹配
        matches = self.find_similar_regimes(current, top_k=1)
        if not matches:
            return 0.0

        current_cluster = matches[0].regime_cluster

        # 统计历史中从 current_cluster 到 target_cluster 的转移
        transitions = 0
        total = 0
        for i in range(len(self._history) - horizon):
            if self._history[i].get("regime_cluster") == current_cluster:
                total += 1
                future_clusters = {
                    self._history[j].get("regime_cluster")
                    for j in range(i + 1, min(i + horizon + 1, len(self._history)))
                }
                if target_cluster in future_clusters:
                    transitions += 1

        return transitions / total if total > 0 else 0.0
