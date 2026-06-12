"""Tests for PortfolioBuilder"""
import pytest
from qsearch.portfolio import (
    PortfolioBuilder, PortfolioConfig, PortfolioState, PortfolioResult,
    TargetOrder, Holding,
)


class MockSignal:
    """模拟 Adaptive Ensemble 的 SignalOutput"""
    def __init__(self, stocks=None, conviction=0.6, status="OK"):
        self.stocks = stocks or []
        self.conviction = conviction
        self.status = status
        self.trade_date = "2025-06-13"
        self.pool = "hs300"


class TestPortfolioBuilder:
    def test_empty_signal(self):
        builder = PortfolioBuilder()
        signal = MockSignal(stocks=[])
        result = builder.build(signal, "hs300", trade_date="2025-06-13")
        assert result.is_empty
        assert result.status == "EMPTY"

    def test_bad_signal_status(self):
        builder = PortfolioBuilder()
        signal = MockSignal(stocks=[{"stock_code": "000001"}], status="POISON_MODE")
        result = builder.build(signal, "hs300", trade_date="2025-06-13")
        assert result.is_empty

    def test_basic_build(self):
        builder = PortfolioBuilder()
        stocks = [
            {"stock_code": "000001", "conviction": 0.8, "close": 10.0},
            {"stock_code": "000002", "conviction": 0.6, "close": 20.0},
            {"stock_code": "000003", "conviction": 0.4, "close": 30.0},
        ]
        signal = MockSignal(stocks=stocks, conviction=0.7)
        result = builder.build(signal, "hs300", trade_date="2025-06-13")
        assert result.status == "OK"
        assert len(result.orders) == 3
        assert result.conviction == 0.7
        # 默认等权
        for o in result.orders:
            assert o.direction == "buy"

    def test_with_portfolio_state(self):
        builder = PortfolioBuilder()
        stocks = [
            {"stock_code": "000001", "conviction": 0.8, "close": 10.0},
        ]
        signal = MockSignal(stocks=stocks, conviction=0.7)
        state = PortfolioState(
            trade_date="2025-06-12",
            pool="hs300",
            holdings={
                "000001": Holding(
                    stock_code="000001", weight=0.1, shares=100,
                    price=10.0, cost_price=9.5, industry="bank",
                    market_cap=1e9, adv_20d=1e8,
                ),
            },
            total_value=100000.0,
        )
        result = builder.build(signal, "hs300", trade_date="2025-06-13", portfolio_state=state)
        assert result.status == "OK"

    def test_force_trade(self):
        """强制交易跳过 TimingGate"""
        config = PortfolioConfig(trade_frequency="weekly", weekly_trade_days=["Monday"])
        builder = PortfolioBuilder(config)
        stocks = [{"stock_code": "000001", "conviction": 0.8, "close": 10.0}]
        signal = MockSignal(stocks=stocks)
        # Thursday, not a trade day, but force=True
        result = builder.build(signal, "hs300", trade_date="2025-06-12", force_trade=True)
        assert result.status == "OK"

    def test_poison_liquidate(self):
        """PoisonGuard liquidate 触发紧急调仓"""
        config = PortfolioConfig(trade_frequency="weekly", weekly_trade_days=["Monday"])
        builder = PortfolioBuilder(config)
        stocks = [{"stock_code": "000001", "conviction": 0.8, "close": 10.0}]
        signal = MockSignal(stocks=stocks)
        # Thursday, not a trade day, but poison_severity=liquidate
        result = builder.build(signal, "hs300", trade_date="2025-06-12", poison_severity="liquidate")
        assert result.status == "OK"
