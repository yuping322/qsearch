"""Portfolio methodology — formal portfolio construction methodology.

Formalizes the portfolio construction process: factor selection, weighting,
allocation, risk management, and regime adaptation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AllocationMethod(Enum):
    EQUAL_WEIGHT = "ew"
    VOL_PARITY = "vp"
    RISK_PARITY = "risk_parity"
    MARKOWITZ = "markowitz"
    RISK_BUDGETING = "risk_budgeting"
    REGIME_ADAPTIVE = "regime_adaptive"


@dataclass
class PortfolioMethodology:
    """Formal portfolio construction methodology.

    Encodes the lessons from 40+ research directions into a structured
    portfolio construction process.
    """
    name: str = "default"
    allocation_method: AllocationMethod = AllocationMethod.VOL_PARITY
    max_factors_per_pool: int = 7  # A股单一市场正交上限
    max_pools: int = 4
    regime_adaptive: bool = True
    cost_rate: float = 0.0015
    rebalance_frequency: str = "monthly"  # daily | weekly | monthly
    use_industry_neutral: bool = True
    use_cap_neutral: bool = False
    stop_loss: float = 0.0
    max_position: float = 0.05
    min_weight: float = 0.01

    # Cross-pool allocation
    pool_allocation: dict[str, float] = field(default_factory=lambda: {
        "csi500": 0.30,
        "csi1000": 0.30,
        "hs300": 0.20,
        "csi2000": 0.20,
    })

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "allocation_method": self.allocation_method.value,
            "max_factors_per_pool": self.max_factors_per_pool,
            "max_pools": self.max_pools,
            "regime_adaptive": self.regime_adaptive,
            "cost_rate": self.cost_rate,
            "rebalance_frequency": self.rebalance_frequency,
            "use_industry_neutral": self.use_industry_neutral,
            "use_cap_neutral": self.use_cap_neutral,
            "stop_loss": self.stop_loss,
            "max_position": self.max_position,
            "min_weight": self.min_weight,
            "pool_allocation": dict(self.pool_allocation),
        }


class PortfolioMethodologyBuilder:
    """Builder for creating PortfolioMethodology instances from research evidence.

    Maps the research archive findings to concrete portfolio construction rules.
    """

    @staticmethod
    def for_evidence_level(level: int) -> PortfolioMethodology:
        """Return appropriate methodology for a given evidence level."""
        base = PortfolioMethodology()
        if level >= 5:
            # High-evidence: use vol parity, more concentrated
            base.allocation_method = AllocationMethod.VOL_PARITY
            base.max_factors_per_pool = 5
        elif level >= 4:
            base.allocation_method = AllocationMethod.RISK_PARITY
            base.max_factors_per_pool = 7
        else:
            # Low-evidence: equal weight, diversified
            base.allocation_method = AllocationMethod.EQUAL_WEIGHT
            base.max_factors_per_pool = 10
        return base

    @staticmethod
    def regime_adaptive_methodology() -> PortfolioMethodology:
        """Return methodology optimized for regime-adaptive portfolios."""
        return PortfolioMethodology(
            name="regime_adaptive",
            allocation_method=AllocationMethod.REGIME_ADAPTIVE,
            max_factors_per_pool=5,
            regime_adaptive=True,
            rebalance_frequency="weekly",
        )

    @staticmethod
    def low_vol_methodology() -> PortfolioMethodology:
        """Return methodology optimized for low-volatility strategies."""
        return PortfolioMethodology(
            name="low_vol",
            allocation_method=AllocationMethod.VOL_PARITY,
            max_factors_per_pool=3,
            regime_adaptive=True,
            stop_loss=0.15,
            max_position=0.03,
        )

    @staticmethod
    def momentum_methodology() -> PortfolioMethodology:
        """Return methodology optimized for momentum strategies."""
        return PortfolioMethodology(
            name="momentum",
            allocation_method=AllocationMethod.EQUAL_WEIGHT,
            max_factors_per_pool=2,
            regime_adaptive=True,
            stop_loss=0.20,
            rebalance_frequency="weekly",
        )
