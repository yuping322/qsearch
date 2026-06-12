"""Tests for RiskBudget"""
import pytest
from qsearch.portfolio import RiskBudget, PortfolioConfig, PortfolioState, Holding


class TestRiskBudget:
    def test_empty_candidates(self):
        rb = RiskBudget()
        filtered, warnings = rb.apply([], PortfolioState(trade_date="2025-01-01", pool="hs300"), "2025-01-01", "hs300")
        assert filtered == []
        assert warnings == []

    def test_max_stock_weight_clip(self):
        rb = RiskBudget()
        candidates = [
            {"stock_code": "000001", "weight": 0.10, "industry": "bank", "adv_20d": 10.0},
            {"stock_code": "000002", "weight": 0.03, "industry": "tech", "adv_20d": 10.0},
        ]
        state = PortfolioState(trade_date="2025-01-01", pool="hs300")
        filtered, warnings = rb.apply(candidates, state, "2025-01-01", "hs300")
        # 000001 should be clipped to 0.05
        assert filtered[0]["weight"] <= 0.05
        assert len(warnings) > 0

    def test_min_stock_weight_remove(self):
        config = PortfolioConfig(min_stock_weight=0.02)
        rb = RiskBudget(config)
        candidates = [
            {"stock_code": "000001", "weight": 0.01, "industry": "bank", "adv_20d": 10.0},
            {"stock_code": "000002", "weight": 0.05, "industry": "tech", "adv_20d": 10.0},
        ]
        state = PortfolioState(trade_date="2025-01-01", pool="hs300")
        filtered, warnings = rb.apply(candidates, state, "2025-01-01", "hs300")
        assert len(filtered) == 1
        assert filtered[0]["stock_code"] == "000002"

    def test_industry_cap(self):
        config = PortfolioConfig(max_industry_weight=0.20, max_stock_weight=0.30)
        rb = RiskBudget(config)
        candidates = [
            {"stock_code": "000001", "weight": 0.15, "industry": "bank", "adv_20d": 10.0},
            {"stock_code": "000002", "weight": 0.10, "industry": "bank", "adv_20d": 10.0},
            {"stock_code": "000003", "weight": 0.05, "industry": "tech", "adv_20d": 10.0},
        ]
        # max_stock_weight=0.30 so no clip; bank total=0.25 > 0.20, should drop 000002
        state = PortfolioState(trade_date="2025-01-01", pool="hs300")
        filtered, warnings = rb.apply(candidates, state, "2025-01-01", "hs300")
        assert len(filtered) == 2
        codes = [c["stock_code"] for c in filtered]
        assert "000002" not in codes
        assert "000001" in codes
        assert "000003" in codes

    def test_renormalize(self):
        rb = RiskBudget()
        candidates = [
            {"stock_code": "000001", "weight": 0.10, "industry": "bank", "adv_20d": 10.0},
            {"stock_code": "000002", "weight": 0.10, "industry": "tech", "adv_20d": 10.0},
        ]
        state = PortfolioState(trade_date="2025-01-01", pool="hs300")
        filtered, _ = rb.apply(candidates, state, "2025-01-01", "hs300")
        total_w = sum(c["weight"] for c in filtered)
        # 不再重新归一化：约束削减的权重视为现金
        # 两个 0.10 都被 clip 到 0.05，总权重 = 0.10
        assert total_w == pytest.approx(0.10)

    def test_turnover_constraint(self):
        config = PortfolioConfig(max_turnover_rate=0.10, max_stock_weight=0.30)
        rb = RiskBudget(config)
        candidates = [
            {"stock_code": "000001", "weight": 0.50, "conviction": 0.9, "industry": "bank", "adv_20d": 10.0},
            {"stock_code": "000002", "weight": 0.50, "conviction": 0.8, "industry": "tech", "adv_20d": 10.0},
        ]
        # max_stock_weight=0.30 so no clip; turnover = (0.50+0.50)/2 = 0.50 > 0.10
        state = PortfolioState(trade_date="2025-01-01", pool="hs300")
        filtered, warnings = rb.apply(candidates, state, "2025-01-01", "hs300")
        # 应该按 conviction 截断
        assert len(filtered) <= 1
