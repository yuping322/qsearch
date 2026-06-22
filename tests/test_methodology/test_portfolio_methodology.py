"""Tests for PortfolioMethodology."""
from __future__ import annotations

import pytest
from qsearch.methodology.portfolio_methodology import (
    PortfolioMethodology, PortfolioMethodologyBuilder, AllocationMethod,
)


class TestPortfolioMethodologyBuilder:
    """Test the PortfolioMethodologyBuilder."""

    def test_for_evidence_level_5(self):
        pm = PortfolioMethodologyBuilder.for_evidence_level(5)
        assert pm.allocation_method == AllocationMethod.VOL_PARITY
        assert pm.max_factors_per_pool == 5

    def test_for_evidence_level_4(self):
        pm = PortfolioMethodologyBuilder.for_evidence_level(4)
        assert pm.allocation_method == AllocationMethod.RISK_PARITY
        assert pm.max_factors_per_pool == 7

    def test_for_evidence_level_3(self):
        pm = PortfolioMethodologyBuilder.for_evidence_level(3)
        assert pm.allocation_method == AllocationMethod.EQUAL_WEIGHT
        assert pm.max_factors_per_pool == 10

    def test_for_evidence_level_2(self):
        pm = PortfolioMethodologyBuilder.for_evidence_level(2)
        assert pm.allocation_method == AllocationMethod.EQUAL_WEIGHT
        assert pm.max_factors_per_pool == 10

    def test_for_evidence_level_1(self):
        pm = PortfolioMethodologyBuilder.for_evidence_level(1)
        assert pm.allocation_method == AllocationMethod.EQUAL_WEIGHT

    def test_low_vol_methodology(self):
        pm = PortfolioMethodologyBuilder.low_vol_methodology()
        assert pm.name == "low_vol"
        assert pm.allocation_method == AllocationMethod.VOL_PARITY
        assert pm.max_factors_per_pool == 3
        assert pm.stop_loss == 0.15
        assert pm.max_position == 0.03

    def test_momentum_methodology(self):
        pm = PortfolioMethodologyBuilder.momentum_methodology()
        assert pm.name == "momentum"
        assert pm.allocation_method == AllocationMethod.EQUAL_WEIGHT
        assert pm.max_factors_per_pool == 2
        assert pm.stop_loss == 0.20
        assert pm.rebalance_frequency == "weekly"

    def test_regime_adaptive_methodology(self):
        pm = PortfolioMethodologyBuilder.regime_adaptive_methodology()
        assert pm.name == "regime_adaptive"
        assert pm.allocation_method == AllocationMethod.REGIME_ADAPTIVE
        assert pm.max_factors_per_pool == 5
        assert pm.regime_adaptive is True
        assert pm.rebalance_frequency == "weekly"


class TestPortfolioMethodology:
    """Test PortfolioMethodology data class."""

    def test_default_construction(self):
        pm = PortfolioMethodology()
        assert pm.allocation_method == AllocationMethod.VOL_PARITY
        assert pm.max_factors_per_pool == 7
        assert pm.rebalance_frequency == "monthly"
        assert pm.regime_adaptive is True

    def test_custom_construction(self):
        pm = PortfolioMethodology(
            name="custom",
            allocation_method=AllocationMethod.EQUAL_WEIGHT,
            max_factors_per_pool=3,
            rebalance_frequency="weekly",
        )
        assert pm.name == "custom"
        assert pm.allocation_method == AllocationMethod.EQUAL_WEIGHT
        assert pm.max_factors_per_pool == 3
        assert pm.rebalance_frequency == "weekly"

    def test_to_dict(self):
        pm = PortfolioMethodology(allocation_method=AllocationMethod.VOL_PARITY)
        d = pm.to_dict()
        assert d["allocation_method"] == "vp"
        assert d["max_factors_per_pool"] == 7
        assert d["rebalance_frequency"] == "monthly"
        assert "pool_allocation" in d

    def test_pool_allocation_default(self):
        pm = PortfolioMethodology()
        assert "csi500" in pm.pool_allocation
        assert "csi1000" in pm.pool_allocation
        assert "hs300" in pm.pool_allocation
        assert "csi2000" in pm.pool_allocation

    def test_allocation_method_enum_values(self):
        assert AllocationMethod.EQUAL_WEIGHT.value == "ew"
        assert AllocationMethod.VOL_PARITY.value == "vp"
        assert AllocationMethod.RISK_PARITY.value == "risk_parity"
        assert AllocationMethod.MARKOWITZ.value == "markowitz"
        assert AllocationMethod.REGIME_ADAPTIVE.value == "regime_adaptive"

    def test_default_max_pools(self):
        pm = PortfolioMethodology()
        assert pm.max_pools == 4

    def test_default_cost_rate(self):
        pm = PortfolioMethodology()
        assert pm.cost_rate == 0.0015

    def test_default_use_industry_neutral(self):
        pm = PortfolioMethodology()
        assert pm.use_industry_neutral is True

    def test_default_min_weight(self):
        pm = PortfolioMethodology()
        assert pm.min_weight == 0.01
