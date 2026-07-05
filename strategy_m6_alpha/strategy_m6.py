"""
M6_积极Alpha 因子选股策略
=========================
基于4个CSI500排名因子的加权组合，在每日收盘后选出排名前10%的股票池。

策略定义:
    M6 = r_F15_raw * 0.30 + r_F7_raw * 0.30 + r_F12_mf_buy_ratio * 0.20 + r_F10_anti_beta * 0.20

使用方式:
    from strategy_m6_alpha.strategy_m6 import M6Strategy
    strategy = M6Strategy()
    picks = strategy.select_stocks(factor_data, trade_date='2026-06-18')
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json, warnings
warnings.filterwarnings('ignore')

CONFIG_PATH = Path(__file__).parent / "config" / "factor_weights.json"


class M6Strategy:
    """
    M6_积极Alpha 因子选股策略

    参数:
        weights: 因子权重字典。默认使用原始M6权重配置。
        top_pct: 选股比例，默认10%
    """

    def __init__(self, weights: dict = None, top_pct: float = 0.10):
        self.config = self._load_config()
        if weights is None:
            weights = self.config.get("factor_weights_original", {})
        self.weights = {k: v["weight"] for k, v in weights.items()}
        self.directions = {k: v.get("direction", "positive") for k, v in weights.items()}
        self.top_pct = top_pct
        self.factor_names = list(self.weights.keys())
        self._validate_weights()

    def _validate_weights(self):
        total = sum(self.weights.values())
        if not abs(total - 1.0) < 1e-6:
            # 允许微小舍入误差，但记录警告
            if abs(total - 1.0) > 0.01:
                print(f"[警告] M6权重和={total:.4f}，不等于1.0")

    def _load_config(self):
        try:
            with open(CONFIG_PATH) as f:
                return json.load(f)
        except FileNotFoundError:
            return {
                "factor_weights_original": {
                    "r_F15_raw": {"weight": 0.30},
                    "r_F7_raw": {"weight": 0.30},
                    "r_F12_mf_buy_ratio": {"weight": 0.20},
                    "r_F10_anti_beta": {"weight": 0.20},
                }
            }

    def score_stocks(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        对输入的所有股票计算M6综合得分

        参数:
            df: 包含因子排名列 (r_F15_raw, r_F7_raw 等) 的DataFrame

        返回:
            添加了 'M6_score' 列的DataFrame
        """
        result = df.copy()
        result['M6_score'] = 0.0
        for factor, weight in self.weights.items():
            if factor in result.columns:
                result['M6_score'] += result[factor] * weight
            else:
                print(f"[警告] 因子 {factor} 不在输入数据中，跳过")
        return result

    def select_stocks(self, df: pd.DataFrame, trade_date: str = None) -> pd.DataFrame:
        """
        基于M6综合得分选出最优股票池

        参数:
            df: 因子数据DataFrame (包含 r_F15_raw 等排名因子列)
            trade_date: 指定交易日。为None则使用全部数据。

        返回:
            按得分降序排列的选股结果，含M6_score列
        """
        if trade_date is not None:
            day_data = df[df['trade_date'] == trade_date].copy()
            if len(day_data) == 0:
                print(f"[警告] 交易日 {trade_date} 无数据")
                return pd.DataFrame()
        else:
            day_data = df.copy()

        if len(day_data) < 20:
            print(f"[警告] 可用股票数 {len(day_data)} < 20，选股可能不稳定")
        scored = self.score_stocks(day_data)
        scored = scored.sort_values('M6_score', ascending=False)
        top_count = max(1, int(len(scored) * self.top_pct))
        return scored.head(top_count)

    def get_info(self) -> dict:
        return {
            "name": "M6_积极Alpha",
            "weights": self.weights,
            "top_pct": self.top_pct,
            "factor_names": self.factor_names,
        }


def create_strategy(version: str = "original") -> M6Strategy:
    """工厂函数: 创建指定版本的M6策略实例"""
    config_path = Path(__file__).parent / "config" / "factor_weights.json"
    with open(config_path) as f:
        config = json.load(f)

    version_map = {
        "original": "factor_weights_original",
        "2026_adjusted": "factor_weights_2026_adjusted",
    }
    key = version_map.get(version, "factor_weights_original")
    return M6Strategy(weights=config.get(key))
