"""Tests for qsearch.services.online.decay_monitor — DecayMonitor, DecayAlert, DecayReport.

Covers:
  1. DecayAlert and DecayReport dataclasses
  2. DecayMonitor initialization and empty-zoo edge case
  3. DecayMonitor.run_check with mocked zoo and data provider
  4. DecayMonitor.summarize formatting
  5. Edge cases: None metrics, empty entries, exception handling
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from qsearch.services.online.decay_monitor import (
    DecayAlert,
    DecayMonitor,
    DecayReport,
)


class TestDecayAlert:
    def test_defaults(self):
        alert = DecayAlert(
            expression="rank(close)",
            original_ic=0.05,
            current_ic=-0.02,
            trend=-0.005,
            half_life=30,
        )
        assert alert.expression == "rank(close)"
        assert alert.original_ic == 0.05
        assert alert.current_ic == -0.02
        assert alert.trend == -0.005
        assert alert.half_life == 30
        assert alert.direction_flipped is False

    def test_direction_flipped_true(self):
        alert = DecayAlert(
            expression="rank(close)",
            original_ic=0.05,
            current_ic=-0.02,
            trend=0.001,
            half_life=30,
            direction_flipped=True,
        )
        assert alert.direction_flipped is True


class TestDecayReport:
    def test_defaults(self):
        report = DecayReport()
        assert report.generated_at == ""
        assert report.total_factors == 0
        assert report.alerts == []
        assert report.healthy_count == 0

    def test_with_alerts(self):
        alert = DecayAlert(
            expression="rank(close)",
            original_ic=0.05,
            current_ic=-0.02,
            trend=-0.005,
            half_life=30,
        )
        report = DecayReport(
            generated_at="2025-01-01 12:00:00",
            total_factors=5,
            healthy_count=3,
            alerts=[alert],
        )
        assert len(report.alerts) == 1
        assert report.total_factors == 5


class TestDecayMonitorInit:
    def test_init(self):
        zoo = MagicMock()
        provider = MagicMock()
        monitor = DecayMonitor(zoo, provider)
        assert monitor.zoo is zoo
        assert monitor.provider is provider

    def test_empty_zoo(self):
        zoo = MagicMock()
        zoo._entries = {}
        provider = MagicMock()
        monitor = DecayMonitor(zoo, provider)
        report = monitor.run_check()
        assert report.total_factors == 0
        assert report.alerts == []


class TestDecayMonitorSummarize:
    def test_summarize_healthy(self):
        report = DecayReport(
            generated_at="2025-01-01 12:00:00",
            total_factors=5,
            healthy_count=3,
            alerts=[],
        )
        monitor = DecayMonitor(MagicMock(), MagicMock())
        summary = monitor.summarize(report)
        assert "Healthy: 3" in summary
        assert "Decaying: 0" in summary

    def test_summarize_decaying(self):
        alert = DecayAlert(
            expression="rank(close)",
            original_ic=0.05,
            current_ic=-0.02,
            trend=-0.005,
            half_life=30,
        )
        report = DecayReport(
            generated_at="2025-01-01 12:00:00",
            total_factors=5,
            healthy_count=3,
            alerts=[alert],
        )
        monitor = DecayMonitor(MagicMock(), MagicMock())
        summary = monitor.summarize(report)
        assert "Decaying: 1" in summary
        assert "[DECAY]" in summary
        assert "trend: -0.0050" in summary

    def test_summarize_flipped(self):
        alert = DecayAlert(
            expression="rank(close)",
            original_ic=0.05,
            current_ic=-0.02,
            trend=0.001,
            half_life=30,
            direction_flipped=True,
        )
        report = DecayReport(
            generated_at="2025-01-01 12:00:00",
            total_factors=1,
            healthy_count=0,
            alerts=[alert],
        )
        monitor = DecayMonitor(MagicMock(), MagicMock())
        summary = monitor.summarize(report)
        assert "[FLIP]" in summary

    def test_summarize_empty_report(self):
        report = DecayReport()
        monitor = DecayMonitor(MagicMock(), MagicMock())
        summary = monitor.summarize(report)
        assert "Total factors: 0" in summary


class TestDecayMonitorRunCheck:
    def test_run_check_with_mocked_entries(self):
        """Test run_check with mocked zoo entries that have metrics."""
        zoo = MagicMock()
        entry = MagicMock()
        entry.expression = "rank(close / open)"
        entry.stock_pool = "hs300"
        entry.metrics = {"rank_ic": 0.05, "ic_half_life": 30}
        zoo._entries = {"f1": entry}

        provider = MagicMock()
        provider.load_market_data.return_value = None  # triggers continue

        monitor = DecayMonitor(zoo, provider)
        report = monitor.run_check()
        # When load_market_data returns None, the entry is skipped
        assert report.total_factors == 1
        assert report.healthy_count == 0
        assert len(report.alerts) == 0

    def test_run_check_handles_exception_gracefully(self):
        """Exception in loop should be caught and not crash."""
        zoo = MagicMock()
        bad_entry = MagicMock()
        bad_entry.expression = "bad_expr"
        bad_entry.stock_pool = "hs300"
        bad_entry.metrics = {"rank_ic": 0.05}
        # Make expression access raise
        type(bad_entry).expression = MagicMock(side_effect=Exception("test error"))
        zoo._entries = {"f1": bad_entry}

        provider = MagicMock()
        monitor = DecayMonitor(zoo, provider)
        report = monitor.run_check()
        assert report.total_factors == 1

    def test_run_check_with_none_metrics(self):
        """Entry with None rank_ic should not crash (or 0.0 fallback)."""
        zoo = MagicMock()
        entry = MagicMock()
        entry.expression = "rank(close)"
        entry.stock_pool = "hs300"
        entry.metrics = {"rank_ic": None, "ic_half_life": None}
        zoo._entries = {"f1": entry}

        provider = MagicMock()
        provider.load_market_data.return_value = None

        monitor = DecayMonitor(zoo, provider)
        report = monitor.run_check()
        assert report.total_factors == 1

    def test_run_check_skips_insufficient_data(self):
        """Entry with < 20 data points should be skipped."""
        zoo = MagicMock()
        entry = MagicMock()
        entry.expression = "rank(close)"
        entry.stock_pool = "hs300"
        entry.metrics = {"rank_ic": 0.05, "ic_half_life": 30}
        zoo._entries = {"f1": entry}

        provider = MagicMock()
        # Return small dataframe
        small_df = pd.DataFrame({"close": [10.0] * 5})
        provider.load_market_data.return_value = small_df

        monitor = DecayMonitor(zoo, provider)
        report = monitor.run_check()
        assert report.total_factors == 1
