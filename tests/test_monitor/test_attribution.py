"""Tests for PnLAttribution (Brinson)"""
import pytest
from qsearch.monitor import PnLAttribution


class TestPnLAttribution:
    def test_brinson_basic(self):
        """基本 Brinson 归因"""
        attribution = PnLAttribution()
        result = attribution.attribute(
            period="2025-06",
            pool="hs300",
            portfolio_weights={"tech": 0.6, "finance": 0.4},
            benchmark_weights={"tech": 0.5, "finance": 0.5},
            portfolio_sector_returns={"tech": 0.05, "finance": 0.03},
            benchmark_sector_returns={"tech": 0.04, "finance": 0.02},
            portfolio_total_return=0.042,
            benchmark_total_return=0.03,
        )
        assert abs(result.total_excess_return - 0.012) < 1e-10
        assert isinstance(result.allocation_effect, float)
        assert isinstance(result.selection_effect, float)
        assert isinstance(result.interaction_effect, float)

    def test_perfect_tracking(self):
        """完全跟踪基准"""
        attribution = PnLAttribution()
        result = attribution.attribute(
            period="2025-06",
            pool="hs300",
            portfolio_weights={"tech": 0.5, "finance": 0.5},
            benchmark_weights={"tech": 0.5, "finance": 0.5},
            portfolio_sector_returns={"tech": 0.04, "finance": 0.02},
            benchmark_sector_returns={"tech": 0.04, "finance": 0.02},
            portfolio_total_return=0.03,
            benchmark_total_return=0.03,
        )
        assert abs(result.total_excess_return) < 1e-10
        assert abs(result.allocation_effect) < 1e-10
        assert abs(result.selection_effect) < 1e-10

    def test_sector_contributions(self):
        """行业贡献分解"""
        attribution = PnLAttribution()
        result = attribution.attribute(
            period="2025-06",
            pool="hs300",
            portfolio_weights={"tech": 0.6, "finance": 0.4},
            benchmark_weights={"tech": 0.5, "finance": 0.5},
            portfolio_sector_returns={"tech": 0.05, "finance": 0.03},
            benchmark_sector_returns={"tech": 0.04, "finance": 0.02},
            portfolio_total_return=0.042,
            benchmark_total_return=0.03,
        )
        assert "tech" in result.sector_contributions
        assert "finance" in result.sector_contributions
        tech_contrib = result.sector_contributions["tech"]
        assert "allocation" in tech_contrib
        assert "selection" in tech_contrib
