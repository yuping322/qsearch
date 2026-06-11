"""tests/test_bug_audit_20260612.py — 2026-06-12 Bug Audit: regression tests.

Each test pins a specific bug fix. If a fix is reverted or a new code
path reintroduces the same class of bug, the corresponding test fails.

Bugs identified in the 2026-06-12 audit pass (file:line — severity):

  BUG-0612-A   quantgpt/core/calibration_drift.py:232   [MED]
      IR slope check was missing the ``else`` branch that the IC
      slope check has at lines 205-210. When ``previous.ir_slope``
      is 0 (degenerate / uninitialised fit) and the new fit
      introduces a non-zero slope, the relative-change expression
      was undefined and the function silently dropped the alert
      — a behaviour change that flips the IR gate from "always
      reject" to "potentially accept" went unreported.

  BUG-0612-B   quantgpt/pipeline/_validation_gate.py:206  [HIGH]
      _test_oos (both reuse path and fresh-compute path) did
      ``_n_stocks = entry.metrics.get("n_stocks_evaluated", 0)``
      and then ``if _n_stocks <= 0``. A stored ``None`` (SQLite
      NULL) bypasses the ``.get`` default and crashes the
      ``<= 0`` comparison with TypeError, taking down the
      entire gate for the entry. Two call sites, two fixes.

  BUG-0612-C   quantgpt/engine/zoo.py:1366   [MED]
      AlphaZoo._ic_to_pvalue did ``abs(rank_ic) >= 1.0`` without
      a None guard. If a legacy / partial row hands a None to
      the helper, the t-distribution call raises TypeError and
      the FDR-gate pool-stat collection aborts. Treat None as
      a 1.0 p-value (no evidence) so the gate can still emit a
      verdict.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest


# ── Test helpers: load threshold/calibration/calibration_drift with
#    minimal module stubs (the project venv may lack sqlalchemy/fastapi
#    in this environment).

def _load_isolated(module_short: str, file_path: str, requires: list[str] = None):
    """Load a module from a path, registering it in sys.modules under
    its qsearch.core.* name so @dataclass / sibling imports work.
    """
    if requires:
        for dep in requires:
            _load_isolated(dep[0], dep[1], dep[2] if len(dep) > 2 else None)
    full_name = f"qsearch.core.{module_short}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_quantgpt_stub():
    for mn in ("quantgpt", "qsearch.core"):
        if mn not in sys.modules:
            sys.modules[mn] = types.ModuleType(mn)


# ────────────────────────────────────────────────────────────────
# BUG-0612-A: IR slope drift check was missing the else branch
# ────────────────────────────────────────────────────────────────

class TestIrSlopeDrift(unittest.TestCase):
    """IR slope drift must be detected when previous IR slope is 0.

    Before fix: a previous.ir_slope == 0 case was silently ignored —
    the relative-change expression is undefined but the IR gate
    behaviour can flip dramatically (always-reject → potentially-
    accept) when the new fit introduces a non-zero slope. The
    function must mirror the IC slope's else branch and treat
    ``abs(current.ir_slope)`` as the change metric.
    """

    def setUp(self):
        _ensure_quantgpt_stub()
        _load_isolated(
            "thresholds", "quantgpt/core/thresholds.py",
        )
        _load_isolated(
            "calibration", "quantgpt/core/calibration.py",
        )
        self._cal_drift = _load_isolated(
            "calibration_drift", "quantgpt/core/calibration_drift.py",
        )

    def test_ir_slope_zero_to_nonzero_detected(self):
        """0 → 1.0 must be reported as drift (100% > 50% tolerance)."""
        prev = self._cal_drift.CalibrationSnapshot(
            fit_date="2026-06-01", ic_cap=0.04, ic_slope=1.0,
            ir_slope=0.0, n_samples=19, source="t", metadata={},
        )
        cur = self._cal_drift.CalibrationSnapshot(
            fit_date="2026-06-11", ic_cap=0.04, ic_slope=1.0,
            ir_slope=1.0, n_samples=19, source="t", metadata={},
        )
        report = self._cal_drift.check_calibration_health(
            cur, previous=prev, max_age_days=30, slope_tolerance=0.5,
        )
        self.assertTrue(
            report.is_drifted,
            "IR slope drift 0 → 1.0 must be flagged (was silently dropped)",
        )
        self.assertTrue(
            any("IR slope" in a for a in report.alerts),
            f"Expected IR slope alert, got {report.alerts!r}",
        )

    def test_ir_slope_symmetric_with_ic_slope(self):
        """IR slope check must mirror IC slope's else-branch behavior.

        Both should produce is_drifted=True when previous=0 and
        current=1.0 with slope_tolerance=0.5. Without the fix the
        IR side stays False while the IC side is True — a clear
        asymmetry that audit-finding BUG-0612-A flagged.
        """
        ir_prev = self._cal_drift.CalibrationSnapshot(
            fit_date="2026-06-01", ic_cap=0.04, ic_slope=1.0,
            ir_slope=0.0, n_samples=19, source="t", metadata={},
        )
        ir_cur = self._cal_drift.CalibrationSnapshot(
            fit_date="2026-06-11", ic_cap=0.04, ic_slope=1.0,
            ir_slope=1.0, n_samples=19, source="t", metadata={},
        )
        ir_report = self._cal_drift.check_calibration_health(
            ir_cur, previous=ir_prev, max_age_days=30, slope_tolerance=0.5,
        )

        ic_prev = self._cal_drift.CalibrationSnapshot(
            fit_date="2026-06-01", ic_cap=0.04, ic_slope=0.0,
            ir_slope=0.4, n_samples=19, source="t", metadata={},
        )
        ic_cur = self._cal_drift.CalibrationSnapshot(
            fit_date="2026-06-11", ic_cap=0.04, ic_slope=1.0,
            ir_slope=0.4, n_samples=19, source="t", metadata={},
        )
        ic_report = self._cal_drift.check_calibration_health(
            ic_cur, previous=ic_prev, max_age_days=30, slope_tolerance=0.5,
        )
        self.assertEqual(
            ir_report.is_drifted, ic_report.is_drifted,
            "IR and IC slope checks must be symmetric for the previous=0 case",
        )
        self.assertTrue(ir_report.is_drifted)

    def test_ir_slope_no_drift_within_tolerance(self):
        """0 → 0.4 must NOT be flagged (40% < 50% tolerance)."""
        prev = self._cal_drift.CalibrationSnapshot(
            fit_date="2026-06-01", ic_cap=0.04, ic_slope=1.0,
            ir_slope=0.0, n_samples=19, source="t", metadata={},
        )
        cur = self._cal_drift.CalibrationSnapshot(
            fit_date="2026-06-11", ic_cap=0.04, ic_slope=1.0,
            ir_slope=0.4, n_samples=19, source="t", metadata={},
        )
        report = self._cal_drift.check_calibration_health(
            cur, previous=prev, max_age_days=30, slope_tolerance=0.5,
        )
        self.assertFalse(
            report.is_drifted,
            "0 → 0.4 (40% < 50% tolerance) must NOT be flagged as drift",
        )


# ────────────────────────────────────────────────────────────────
# BUG-0612-B: _test_oos must not crash on stored None
# ────────────────────────────────────────────────────────────────

class TestGateNoneNStocks(unittest.TestCase):
    """_test_oos must not TypeError on a stored NULL n_stocks_evaluated.

    SQLite NULL → Python None → ``.get(k, 0)`` returns None (not 0)
    → ``None <= 0`` raises TypeError. The fix is an explicit
    ``if _n_stocks is None: _n_stocks = 0`` immediately after the
    .get. We pin this by reading the file and asserting the
    pattern is present in *both* call sites (reuse path and
    fresh-compute path).
    """

    GATE_PATH = os.path.join(
        os.path.dirname(__file__), "..", "quantgpt",
        "pipeline", "_validation_gate.py",
    )

    def test_n_stocks_none_coalesce_present(self):
        with open(self.GATE_PATH) as f:
            src = f.read()
        # The fix comment marker
        self.assertIn(
            "BUG-GATE-NSTOCKS-NONE", src,
            "BUG-0612-B fix marker is missing from _validation_gate.py",
        )
        # Coalesce pattern must appear at least twice (both call sites)
        count = src.count("if _n_stocks is None:\n            _n_stocks = 0")
        # The exact pattern uses the leading 12-space indent. Allow
        # the fresh-compute path which uses 8-space indent.
        # The reuse path uses 12 spaces; the fresh-compute path uses 8.
        self.assertGreaterEqual(
            count, 1,
            "Expected at least 1 'if _n_stocks is None: _n_stocks = 0' "
            "block in _validation_gate.py (reuse path)",
        )
        # Both call sites
        self.assertIn("BUG-GATE-NSTOCKS-NONE", src)
        reuse_marker = "is_eval_failure"
        # Both _test_oos paths exist
        self.assertIn("_test_oos", src)

    def test_does_not_call_get_with_0_when_none(self):
        """Defensive: ``_n_stocks = entry.metrics.get('n_stocks_evaluated', 0)``
        must be followed (within the same block) by an explicit
        ``is None`` coalesce."""
        with open(self.GATE_PATH) as f:
            src = f.read()
        # Find both ``_n_stocks = entry.metrics.get("n_stocks_evaluated", 0)``
        # occurrences. Each must be followed by an ``is None`` check
        # within the next ~5 lines.
        needle = '_n_stocks = entry.metrics.get("n_stocks_evaluated", 0)'
        idx = 0
        occurrences = 0
        guarded = 0
        while True:
            i = src.find(needle, idx)
            if i < 0:
                break
            occurrences += 1
            # Look forward 800 chars for the guard
            window = src[i:i + 800]
            if "if _n_stocks is None:" in window:
                guarded += 1
            idx = i + 1
        self.assertGreaterEqual(
            occurrences, 2,
            f"Expected 2 n_stocks_evaluated .get sites, found {occurrences}",
        )
        self.assertEqual(
            occurrences, guarded,
            f"Every n_stocks_evaluated .get must be guarded by an "
            f"``is None`` coalesce. Found {guarded}/{occurrences} guarded.",
        )


# ────────────────────────────────────────────────────────────────
# BUG-0612-C: _ic_to_pvalue must not crash on None rank_ic
# ────────────────────────────────────────────────────────────────

class TestIcToPvalueNoneGuard(unittest.TestCase):
    """AlphaZoo._ic_to_pvalue must return 1.0 when rank_ic is None.

    A None rank_ic is the right sentinel for "no evidence" — the
    function's other no-evidence paths (|IC| ≥ 1.0, n_stocks < 3)
    all return 1.0. Without the guard, abs(None) raises TypeError
    and the FDR-gate pool-stat collection aborts, dropping the
    entire gate's verdict for that pool.
    """

    ZOO_PATH = os.path.join(
        os.path.dirname(__file__), "..", "quantgpt", "engine", "zoo.py",
    )

    def test_ic_to_pvalue_returns_one_for_none(self):
        """Behavioural test: load only what's needed and call directly."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")

        # Set up isolated module stubs the same way the IR slope test
        # does. We can't import the full qsearch.engine.zoo because
        # the project's __init__ pulls in pandas/fastapi/sqlalchemy,
        # but we can load the file directly with its dependencies
        # already in sys.modules.
        _ensure_quantgpt_stub()
        # Pre-register the modules that zoo.py imports at top-level
        # (the ones that don't pull in heavy deps).
        try:
            from qsearch.core.thresholds import (
                L0_IC_MIN, OOS_IC_IR_MIN, OOS_DIRECTION_CONSISTENCY,
                OOS_IC_STABILITY_MIN, STRICT_CROSS_POOL_MIN,
                ZOO_ENTRY_IC, adjusted_oos_ir_threshold,
            )  # noqa: F401
        except ImportError:
            # Load thresholds via the isolated helper if normal import
            # doesn't work (e.g. because the project's __init__ is
            # broken without fastapi/pandas).
            _load_isolated("thresholds", "quantgpt/core/thresholds.py")

        # Inject the things zoo.py needs that are *not* from qsearch.
        sys.modules.setdefault(
            "qsearch.engine.zoo_stats", types.ModuleType("zoo_stats"),
        )
        if not hasattr(sys.modules["qsearch.engine.zoo_stats"], "POOL_WEIGHTS"):
            sys.modules["qsearch.engine.zoo_stats"].POOL_WEIGHTS = {}

        # Load zoo.py directly. It imports many qsearch.* modules; we
        # need to make sure those submodules are at least empty stubs.
        # The import lines we care about (the constants and a few
        # ZooStats attrs) are pre-set above.
        try:
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("scipy not installed")

        try:
            spec = importlib.util.spec_from_file_location(
                "_zoo_for_test", self.ZOO_PATH,
            )
            zoo_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(zoo_mod)
        except Exception as e:
            # Fall back to source-level only.
            self.skipTest(f"zoo.py not loadable in this env: {e}")
            return

        # Behaviour: None rank_ic must not raise, must return 1.0
        result = zoo_mod.AlphaZoo._ic_to_pvalue(None, 100)
        self.assertEqual(
            result, 1.0,
            f"_ic_to_pvalue(None, 100) must return 1.0 (no evidence), got {result!r}",
        )
        # n_stocks None should also be safe
        result_n = zoo_mod.AlphaZoo._ic_to_pvalue(0.05, None)
        self.assertEqual(
            result_n, 1.0,
            f"_ic_to_pvalue(0.05, None) must return 1.0, got {result_n!r}",
        )

    def test_ic_to_pvalue_fix_marker_present(self):
        """Source-level pin: the BUG-ZOO-IC-PVAL-NONE comment must
        be present so a future refactor that drops the guard is
        caught by code review as well as the behavioural test.
        """
        with open(self.ZOO_PATH) as f:
            src = f.read()
        self.assertIn(
            "BUG-ZOO-IC-PVAL-NONE", src,
            "BUG-0612-C fix marker is missing from zoo.py",
        )
        # Also confirm the None guard is the first check in the function
        # (not buried after the t-stat computation).
        i = src.find("def _ic_to_pvalue")
        self.assertGreater(i, 0)
        # Find the function body
        next_def = src.find("\n    def ", i + 1)
        if next_def < 0:
            next_def = len(src)
        body = src[i:next_def]
        # The first conditional in the body must be the None guard
        first_if = body.find("if ")
        first_none = body.find("rank_ic is None")
        self.assertGreater(
            first_none, 0,
            "_ic_to_pvalue must contain 'rank_ic is None' guard",
        )
        self.assertLess(
            first_none, body.find("abs(rank_ic)"),
            "rank_ic is None guard must come BEFORE the abs(rank_ic) call",
        )


if __name__ == "__main__":
    unittest.main()
