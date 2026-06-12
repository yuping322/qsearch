"""Tests for TimingGate"""
import pytest
from qsearch.portfolio import TimingGate, PortfolioConfig


class TestTimingGate:
    def test_daily_frequency(self):
        config = PortfolioConfig(trade_frequency="daily")
        tg = TimingGate(config)
        should, reason = tg.should_trade("2025-06-12")
        assert should
        assert "日频" in reason

    def test_weekly_frequency(self):
        config = PortfolioConfig(trade_frequency="weekly", weekly_trade_days=["Monday", "Friday"])
        tg = TimingGate(config)
        # 2025-06-12 is Thursday
        should, reason = tg.should_trade("2025-06-12")
        assert not should
        # 2025-06-13 is Friday
        should2, reason2 = tg.should_trade("2025-06-13")
        assert should2

    def test_force_trade(self):
        tg = TimingGate()
        should, reason = tg.should_trade("2025-06-12", force=True)
        assert should
        assert "强制" in reason

    def test_poison_emergency(self):
        tg = TimingGate()
        should, reason = tg.should_trade("2025-06-12", poison_severity="critical")
        assert should
        assert "PoisonGuard" in reason

        should2, reason2 = tg.should_trade("2025-06-12", poison_severity="liquidate")
        assert should2
        assert "PoisonGuard" in reason2

    def test_validate_session_close_auction(self):
        config = PortfolioConfig(trade_session="close_auction")
        tg = TimingGate(config)
        valid, reason = tg.validate_session("14:58")
        assert valid
        valid2, reason2 = tg.validate_session("10:00")
        assert not valid2

    def test_validate_session_any(self):
        config = PortfolioConfig(trade_session="any")
        tg = TimingGate(config)
        valid, reason = tg.validate_session("10:00")
        assert valid
