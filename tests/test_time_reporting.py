"""Time tracking / pipeline summary reporting tests.

Slimmed-down regression suite for ``TimeTracker.report()`` and
``SmartPipeline._print_summary()``. Focuses on behaviors that can
silently regress (no-crash on edge data, thread safety, integration
with the pipeline) rather than print-format cosmetics.
"""

from __future__ import annotations

import io
import logging
import sys
import threading
import time
from collections import defaultdict
from unittest.mock import MagicMock, patch

import pytest

from qsearch.engine._time_tracker import TimeTracker, get_tracker, report


# ───────────────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────────────


def _reset_tracker():
    import qsearch.engine._time_tracker as tt_mod
    tt_mod._tracker = TimeTracker()


def _capture_stdout(func, *args, **kwargs) -> str:
    captured = io.StringIO()
    old = sys.stdout
    sys.stdout = captured
    try:
        func(*args, **kwargs)
    finally:
        sys.stdout = old
    return captured.getvalue()


def _capture_all(func, *args, **kwargs) -> str:
    """Capture both stdout and root-logger output."""
    stdout_cap = io.StringIO()
    log_cap = io.StringIO()
    old_out = sys.stdout
    old_handlers = logging.getLogger().handlers[:]
    sys.stdout = stdout_cap
    h = logging.StreamHandler(log_cap)
    h.setLevel(logging.DEBUG)
    root = logging.getLogger()
    root.addHandler(h)
    old_level = root.level
    root.setLevel(logging.DEBUG)
    try:
        func(*args, **kwargs)
    finally:
        sys.stdout = old_out
        root.removeHandler(h)
        root.setLevel(old_level)
        for prev in old_handlers:
            if prev not in root.handlers:
                root.addHandler(prev)
    return stdout_cap.getvalue() + "\n" + log_cap.getvalue()


def _make_mock_ctx():
    cfg = MagicMock()
    cfg.stock_pools = ["small_scale"]
    cfg.horizon = 5
    cfg.start_date = "2024-01-01"
    cfg.end_date = "2024-12-31"
    cfg.llm_type = "mock"
    cfg.db_path = ":memory:"
    cfg.smart_skip_diff = True
    cfg.smart_skip_ga = True
    cfg.smart_skip_gate = True
    cfg.smart_theme_file = ""
    cfg.smart_resume = ""
    zoo = MagicMock()
    zoo.__len__ = MagicMock(return_value=0)
    llm = MagicMock()
    llm.generate = MagicMock(return_value="ok")
    ctx = MagicMock()
    ctx.cfg = cfg
    ctx.zoo = zoo
    ctx.llm = llm
    return ctx


# ───────────────────────────────────────────────────────────────────────
# TimeTracker.report() — basic
# ───────────────────────────────────────────────────────────────────────


class TestTimeTrackerBasic:
    def setup_method(self):
        _reset_tracker()

    def test_empty_report_does_not_crash(self):
        out = _capture_all(report)
        assert "无计时数据" in out or "TOTAL" in out

    def test_single_entry_appears_with_total(self):
        get_tracker().record("op", 1.5)
        out = _capture_all(report)
        assert "op" in out
        assert "TOTAL" in out

    def test_entries_sorted_by_total_desc(self):
        tt = get_tracker()
        tt.record("fast", 0.5)
        tt.record("slow", 5.0)
        tt.record("med", 2.0)
        out = _capture_all(report)
        slow_i = out.find("slow")
        med_i = out.find("med")
        fast_i = out.find("fast")
        assert 0 <= slow_i < med_i < fast_i

    def test_percentage_sums(self):
        tt = get_tracker()
        tt.record("a", 3.0)
        tt.record("b", 1.0)
        out = _capture_all(report)
        assert "75" in out  # 3 / (3+1) = 75%


# ───────────────────────────────────────────────────────────────────────
# TimeTracker.report() — edge data (must not crash)
# ───────────────────────────────────────────────────────────────────────


class TestTimeTrackerEdgeCases:
    def setup_method(self):
        _reset_tracker()

    @pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), 0.0001, 3600.0])
    def test_report_handles_extreme_values(self, value):
        get_tracker().record("op", value)
        out = _capture_all(report)
        assert "op" in out
        assert "TOTAL" in out  # no crash → total line still printed

    def test_report_handles_unicode_names(self):
        tt = get_tracker()
        tt.record("中文", 1.0)
        tt.record("🚀", 0.5)
        out = _capture_all(report)
        assert "中文" in out
        assert "🚀" in out

    def test_report_handles_empty_name(self):
        get_tracker().record("", 1.0)
        out = _capture_all(report)
        assert "TOTAL" in out  # no crash


# ───────────────────────────────────────────────────────────────────────
# TimeTracker — thread safety
# ───────────────────────────────────────────────────────────────────────


class TestTimeTrackerThreadSafety:
    def setup_method(self):
        _reset_tracker()

    def test_get_tracker_is_singleton(self):
        assert get_tracker() is get_tracker()

    def test_concurrent_record_does_not_lose_entries(self):
        tt = get_tracker()
        n_threads, per_thread = 8, 200

        def worker():
            for _ in range(per_thread):
                tt.record("hot", 0.001)

        threads = [threading.Thread(target=worker) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(tt._times["hot"]) == n_threads * per_thread

    def test_concurrent_record_and_report_does_not_crash(self):
        tt = get_tracker()
        errors: list[Exception] = []

        def recorder():
            try:
                for _ in range(100):
                    tt.record("c", 0.001)
            except Exception as e:
                errors.append(e)

        def reporter():
            try:
                for _ in range(10):
                    _capture_all(report)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=recorder) for _ in range(4)]
        for t in threads:
            t.start()
        rt = threading.Thread(target=reporter)
        rt.start()
        for t in threads:
            t.join()
        rt.join()
        assert not errors

    def test_measure_context_manager_records_elapsed(self):
        tt = TimeTracker()
        with tt.measure("ctx"):
            time.sleep(0.01)
        assert "ctx" in tt._times
        assert tt._times["ctx"][0] >= 0.01


# ───────────────────────────────────────────────────────────────────────
# SmartPipeline._print_summary() integration
# ───────────────────────────────────────────────────────────────────────


class TestSmartPipelinePrintSummary:
    def setup_method(self):
        _reset_tracker()

    def test_print_summary_renders_phases_and_total(self):
        from qsearch.pipeline.smart_pipeline import SmartPipeline

        sp = SmartPipeline(_make_mock_ctx())
        sp._phase_times = {"P0": 1.0, "P1": 2.0}
        sp.theme_results = {}

        tt = get_tracker()
        tt.record("eval:evaluate_formula", 0.5)
        tt.record("mcts:iteration", 1.5)

        out = _capture_all(sp._print_summary)
        assert "P0" in out
        assert "P1" in out
        assert "eval:evaluate_formula" in out
        assert "mcts:iteration" in out
        assert "TOTAL" in out
