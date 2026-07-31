"""PortfolioConfig — 组合构建层配置 (SSOT)

这是 `portfolio_config.json` 的 Python 映射, 所有模块从此处加载。
`portfolio/_config.py` 已废弃, 所有代码应该使用此配置。

对应深化设计 §3.8, 决策记录 Q1-Q3。
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ── 默认配置路径 ──
_DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "production" / "config" / "portfolio_config.json"
)


@dataclass
class PortfolioConfig:
    """组合构建配置 — 从 portfolio_config.json 加载

    加载优先级:
      1. 显式传入 config_path
      2. PRODUCTION_CONFIG_PATH 环境变量
      3. 默认 production/config/portfolio_config.json
    """

    # ── 因子配置 (JSON 加载) ──
    factors: list[dict] = field(default_factory=list)
    factor_weights: dict[str, float] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)

    # ── 持仓约束 ──
    max_positions: int = 20
    min_positions: int = 5
    max_single_weight: float = 0.15
    max_sector_weight: float = 0.3
    min_stock_score: float = 0.0

    # ── 再平衡 ──
    rebalance_frequency: int = 5
    turnover_limit: float = 0.3
    min_trade_threshold: float = 0.01
    emergency_rebalance_conviction_drop: float = 0.3

    # ── 择时 ──
    min_conviction_to_trade: float = 0.4
    half_position_conviction: float = 0.6
    full_position_conviction: float = 0.8
    friday_reduce_ratio: float = 0.7
    holiday_reduce_ratio: float = 0.5

    # ── 容量 ──
    aum: float = 5e7
    cost_rate: float = 0.003

    # ── 权重分配 ──
    softmax_temperature_base: float = 1.0
    min_temperature: float = 0.1

    # ── 生产参数 (from JSON parameters) ──
    dd_cash_start: float = -0.05
    dd_cash_peak: float = -0.12
    max_cash_ratio: float = 0.5
    target_ann_vol: float = 0.1

    def __post_init__(self):
        if self.factors:
            self.factor_weights = {
                f["name"]: f.get("weight", 0)
                for f in self.factors
            }

    @classmethod
    def from_json(cls, config_path: str | Path | None = None) -> "PortfolioConfig":
        """从 JSON 配置文件加载 PortfolioConfig"""
        path = config_path
        if path is None:
            path = os.environ.get("PRODUCTION_CONFIG_PATH")
        if path is None:
            path = _DEFAULT_CONFIG_PATH

        path = Path(path)
        if not path.exists():
            logger.warning(f"配置 {path} 不存在, 使用默认值")
            return cls()

        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"配置加载失败: {e}, 使用默认值")
            return cls()

        params = data.get("parameters", {})
        factors = data.get("portfolio", [])

        cfg = cls(
            factors=factors,
            parameters=params,
            dd_cash_start=float(params.get("dd_cash_start", -0.05)),
            dd_cash_peak=float(params.get("dd_cash_peak", -0.12)),
            max_cash_ratio=float(params.get("max_cash_ratio", 0.5)),
            target_ann_vol=float(params.get("target_ann_vol", 0.1)),
            max_single_weight=float(params.get("max_single_weight", 0.15)),
        )
        return cfg

    @classmethod
    def from_file(cls, path: str | Path) -> "PortfolioConfig":
        """显式指定路径加载"""
        return cls.from_json(Path(path))

    def get_active_factors(self, oos_gate: bool = True) -> list[dict]:
        """获取活跃因子列表

        Args:
            oos_gate: 如果为 True, 只返回 OOS 门禁通过的因子
        """
        if not oos_gate:
            return list(self.factors)
        return [
            f for f in self.factors
            if f.get("oos_certificate", {}).get("pass_gate", False)
        ]

    def get_pool_factors(self, pool: str, oos_gate: bool = True) -> list[dict]:
        """获取指定 pool 的因子"""
        factors = self.get_active_factors(oos_gate)
        if pool == "csi500":
            return [f for f in factors if f.get("pool") in ("csi500", "hs300")]
        return [f for f in factors if f.get("pool") == pool]
