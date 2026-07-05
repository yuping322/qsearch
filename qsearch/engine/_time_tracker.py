"""
TimeTracker — 轻量级计时聚合器

用于全系统各个关键步骤的时间采集和最终汇总报告。
用法:
  tracker = TimeTracker()
  with tracker.measure("llm_call"):
      ...
  tracker.report()  # 打印汇总
"""

from __future__ import annotations

import logging
import time
import threading
from collections import defaultdict

_logger = logging.getLogger(__name__)
_T0: float | None = None  # wall-clock start, set on first use
# BUG-AUDIT (2026-06-08, BUG-TT-DUP-REPORT): ``report()`` is called from
# both ``qsearch/pipeline/smart_pipeline.py:_print_summary`` and
# ``qsearch/pipeline/runner.py`` once the smart run finishes. With the
# module-level ``_tracker`` singleton, the second call would re-print the
# whole table against the same ``_T0`` — making "TOTAL (wall)" look like
# 4+ extra minutes elapsed in
# ``logs/pipeline_20260607_095303.log`` (366.22s → 630.50s with the same
# per-step rows). Guard the body behind a one-shot flag so a second
# ``report()`` becomes a debug-level no-op.
_REPORTED: bool = False
_REPORT_LOCK = threading.Lock()


class TimeTracker:
    """线程安全的计时聚合器"""

    def __init__(self):
        global _T0
        if _T0 is None:
            _T0 = time.time()
        self._lock = threading.Lock()
        # {name: [elapsed_seconds, ...]}
        self._times: dict[str, list[float]] = defaultdict(list)

    def record(self, name: str, elapsed: float):
        """记录一次耗时"""
        with self._lock:
            self._times[name].append(elapsed)

    def measure(self, name: str):
        """上下文管理器: with tracker.measure('xxx'): ..."""
        return _MeasuredBlock(self, name)


class _MeasuredBlock:
    def __init__(self, tracker: TimeTracker, name: str):
        self.tracker = tracker
        self.name = name
        self.start = 0.0

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        elapsed = time.time() - self.start
        self.tracker.record(self.name, elapsed)


# 全局单例 (模块级)
_tracker = TimeTracker()


def get_tracker() -> TimeTracker:
    return _tracker


def _wall_start() -> float:
    global _T0
    if _T0 is None:
        _T0 = time.time()
    return _T0


def report(prefix: str = "  ⏱"):
    """打印所有计时维度的汇总。同一进程内多次调用是幂等的：只有第一次
    会真正打印汇总表, 后续调用记为 debug 日志 (避免在 smart pipeline
    结束 + runner 结束两个调用点都打印 ``TOTAL (wall)``)。"""
    global _REPORTED
    with _REPORT_LOCK:
        if _REPORTED:
            _logger.debug("TimeTracker.report() already emitted — skipping duplicate")
            return
        _REPORTED = True
    if not _tracker._times:
        _logger.info("%s (无计时数据)", prefix)
        return

    _logger.info("")
    _logger.info("%s", "=" * 68)
    _logger.info("  ⏱  全系统耗时明细（挂钟时间）")
    _logger.info("%s", "=" * 68)
    _logger.info("  %-32s %8s %10s %10s %8s", "步骤", "调用次数", "总耗时", "平均耗时", "占比")
    _logger.info("  %-32s %8s %10s %10s %8s", "----", "--------", "--------", "--------", "----")

    # BUG-AUDIT (2026-06-08, BUG-TT-RACE): snapshot ``_tracker._times``
    # under the lock so a concurrent ``record()`` call from another
    # thread cannot resize the dict (or append to an existing value-
    # list) mid-iteration. The previous form read the dict directly
    # and the for-loop below would raise ``RuntimeError: dictionary
    # changed size during iteration`` on any concurrent pipeline run.
    with _tracker._lock:
        all_times = dict(_tracker._times)
    # 计算各步骤汇总
    summary = []
    total_all = 0.0
    for name, vals in all_times.items():
        n = len(vals)
        total = sum(vals)
        avg = total / n if n > 0 else 0.0
        summary.append((name, n, total, avg))
        total_all += total

    wall_elapsed = time.time() - _wall_start()

    # 按总耗时降序排列
    summary.sort(key=lambda x: x[2], reverse=True)

    for name, n, total, avg in summary:
        pct = total / total_all * 100 if total_all > 0 else 0
        _logger.info("  %-32s %8d %8.2fs %8.3fs %7.1f%%", name, n, total, avg, pct)

    _logger.info("  %-32s %8s %10s %10s %8s", "----", "--------", "--------", "--------", "----")
    _logger.info("  %-32s %8s %8.2fs %6.1fmin %8s", "TOTAL (wall)",
                 "—", wall_elapsed, wall_elapsed / 60, "100.0%")
    _logger.info("%s", "=" * 68)
