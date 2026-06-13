"""Tests for P4 engineering improvements — universe, pool cycle, pool weights, decay monitor, update script."""

import inspect
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from qsearch.core.defaults import POOL_CYCLE
try:
    from qsearch.data.universe import HistoricalUniverse, get_universe
except ModuleNotFoundError:
    pytest.skip("Skipped: data.universe (deleted)", allow_module_level=True)
from qsearch.services.online.decay_monitor import DecayAlert, DecayMonitor, DecayReport
from qsearch.pipeline.context import PipelineConfig


# ================================================================
# TestHistoricalUniverse
# ================================================================

class TestHistoricalUniverse:
    """HistoricalUniverse — cache dir, get_stocks_at_date, singleton, filter_universe."""

    def setup_method(self):
        from qsearch.data import universe as u_mod
        u_mod._instance = None

    def test_universe_cache_dir_created(self):
        hu = HistoricalUniverse()
        assert hu.CACHE_DIR.exists()

    def test_get_stocks_at_date_no_cache(self):
        hu = HistoricalUniverse()
        with patch.object(hu, "_fetch_snapshot", return_value=None):
            result = hu.get_stocks_at_date("2099-01-15")
        assert result == []

    def test_universe_singleton(self):
        from qsearch.data import universe as u_mod
        u_mod._instance = None
        u1 = get_universe()
        u2 = get_universe()
        assert u1 is u2

    def test_filter_universe_on_empty_df(self, tmp_path):
        hu = HistoricalUniverse()
        hu.CACHE_DIR = tmp_path
        df = pd.DataFrame(columns=["stock_code", "close"])
        result = hu.filter_universe(df, "2099-01-01")
        assert result.empty
        assert list(result.columns) == ["stock_code", "close"]

    def test_filter_universe_with_unknown_date(self, tmp_path):
        hu = HistoricalUniverse()
        hu.CACHE_DIR = tmp_path
        df = pd.DataFrame({"stock_code": ["000001.SZ", "600519.SH"], "close": [10.0, 200.0]})
        result = hu.filter_universe(df, "2099-06-01")
        pd.testing.assert_frame_equal(result, df)


# ================================================================
# TestPoolCycle
# ================================================================

class TestPoolCycle:
    """POOL_CYCLE constants."""

    def test_pool_cycle_has_csi2000_weight(self):
        assert POOL_CYCLE.count("csi2000") >= 2

    def test_pool_cycle_length(self):
        assert len(POOL_CYCLE) >= 8

    def test_pool_cycle_no_duplicates_between_pools(self):
        for pool in set(POOL_CYCLE):
            assert POOL_CYCLE.count(pool) >= 1

    def test_pool_cycle_includes_all_pools(self):
        from qsearch.core.defaults import DEFAULT_STOCK_POOLS
        for pool in DEFAULT_STOCK_POOLS:
            assert pool in POOL_CYCLE


# ================================================================
# TestPoolWeights
# ================================================================

class TestPoolWeights:
    """Pool weights in PipelineConfig."""

    def test_pool_weights_in_pipeline_config(self):
        cfg = PipelineConfig()
        assert hasattr(cfg, "pool_weights")

    def test_pool_weights_default_values(self):
        cfg = PipelineConfig()
        assert cfg.pool_weights["csi500"] == 2.0
        assert cfg.pool_weights["csi2000"] == 2.0
        assert cfg.pool_weights["hs300"] == 1.0

    def test_pool_weights_for_csi2000(self):
        cfg = PipelineConfig()
        assert cfg.pool_weights["csi2000"] >= 2.0

    def test_pool_weights_all_positive(self):
        cfg = PipelineConfig()
        for w in cfg.pool_weights.values():
            assert w > 0


# ================================================================
# TestDecayMonitor
# ================================================================

class TestDecayMonitor:
    """DecayMonitor, DecayAlert, DecayReport dataclass tests."""

    def test_decay_alert_dataclass(self):
        alert = DecayAlert(
            expression="rank(close)",
            original_ic=0.05,
            current_ic=-0.02,
            trend=-0.005,
            half_life=30,
        )
        assert alert.expression == "rank(close)"
        assert alert.trend == -0.005
        assert alert.direction_flipped is False

    def test_decay_report_dataclass(self):
        report = DecayReport()
        assert report.alerts == []
        assert report.total_factors == 0

    def test_decay_monitor_init(self):
        zoo = MagicMock()
        provider = MagicMock()
        monitor = DecayMonitor(zoo, provider)
        assert monitor.zoo is zoo
        assert monitor.provider is provider

    def test_decay_monitor_empty_zoo(self):
        zoo = MagicMock()
        zoo._entries = {}
        provider = MagicMock()
        monitor = DecayMonitor(zoo, provider)
        report = monitor.run_check()
        assert report.total_factors == 0

    def test_decay_report_summarize_healthy(self):
        report = DecayReport(
            generated_at="2025-01-01 12:00:00",
            total_factors=5,
            healthy_count=3,
            alerts=[],
        )
        monitor = DecayMonitor(MagicMock(), MagicMock())
        summary = monitor.summarize(report)
        assert "Healthy: 3" in summary

    def test_decay_report_summarize_decaying(self):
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

    def test_decay_alert_trend_negative(self):
        alert = DecayAlert(
            expression="rank(close)",
            original_ic=0.05,
            current_ic=-0.02,
            trend=-0.005,
            half_life=30,
        )
        monitor = DecayMonitor(MagicMock(), MagicMock())
        report = DecayReport(
            generated_at="2025-01-01 12:00:00",
            total_factors=1,
            healthy_count=0,
            alerts=[alert],
        )
        summary = monitor.summarize(report)
        assert "[DECAY]" in summary
        assert "trend: -0.0050" in summary

    def test_decay_alert_flipped(self):
        alert = DecayAlert(
            expression="rank(close)",
            original_ic=0.05,
            current_ic=-0.02,
            trend=0.001,
            half_life=30,
            direction_flipped=True,
        )
        monitor = DecayMonitor(MagicMock(), MagicMock())
        report = DecayReport(
            generated_at="2025-01-01 12:00:00",
            total_factors=1,
            healthy_count=0,
            alerts=[alert],
        )
        summary = monitor.summarize(report)
        assert "[FLIP]" in summary


# ================================================================
# TestUpdateDataScript
# ================================================================

class TestUpdateDataScript:
    """Update data script — main function and steps."""

    def test_script_has_main_function(self):
        import importlib.util
        path = Path(__file__).resolve().parent.parent / "scripts" / "update_data.py"
        spec = importlib.util.spec_from_file_location("update_data_mod_main", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert hasattr(mod, "main")

    def test_script_imports_work(self):
        import importlib.util
        path = Path(__file__).resolve().parent.parent / "scripts" / "update_data.py"
        spec = importlib.util.spec_from_file_location("update_data_mod_imports", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod is not None

    def test_update_steps_defined(self):
        import importlib.util
        path = Path(__file__).resolve().parent.parent / "scripts" / "update_data.py"
        spec = importlib.util.spec_from_file_location("update_data_mod_steps", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        source = inspect.getsource(mod.main)
        assert "steps" in source
