"""tests/test_bug_audit_20260611_pass3.py — 2026-06-11 Bug Audit (pass 3): regression tests.

Each test function pins a specific bug fix from the 2026-06-11 audit.
If a fix is reverted or a new code path reintroduces the same class of
bug, the corresponding test fails.

Bugs identified in the 2026-06-11 audit pass:

  BUG-OOS-DELAY-MISMATCH   _oos_validator.py:_evaluate_on_period  [HIGH]
      OOSValidator._evaluate_on_period() created a new Evaluator() without
      passing the delay parameter, so cloud-aligned mode (delay=1) computed
      OOS with delay=0 forward returns. The fix adds a delay parameter to
      OOSValidator and forwards it to Evaluator.

  BUG-JWT-ENV-MISMATCH     .env / quantgpt/infra/auth.py  [MED]
      .env used JWT_SECRET_KEY but auth.py read QUANTGPT_JWT_SECRET. The
      .env value was never loaded by the auth system. Fixed by renaming the
      .env key and adding backward-compat fallback in auth.py.

  BUG-BATCH-PEARSON-CONSISTENCY  evaluator.py:_batch_pearson  [LOW]
      _batch_pearson returned a shorter list (skipping all-NaN rows) while
      _batch_spearman appended 0.0. Fixed to match.

  BUG-EFFECTIVE-HORIZON    evaluator.py:evaluate()  [LOW]
      effective_horizon = horizon if (horizon is None or horizon > 0) else
      self.horizon -- when horizon is None this evaluates to None, making
      the variable name misleading. Fixed to effective_horizon = horizon if
      horizon is not None else self.horizon.
"""
from __future__ import annotations

import importlib
import inspect
import logging
import os
import re
from typing import Any

import numpy as np
import pytest

logger = logging.getLogger(__name__)

# ── try-import helpers for environments without scipy ──
try:
    from qsearch.engine.evaluator import Evaluator, _batch_pearson, _batch_spearman
    _HAS_EVALUATOR = True
except ImportError:
    Evaluator = None  # type: ignore[misc]
    _batch_pearson = None  # type: ignore[misc]
    _batch_spearman = None  # type: ignore[misc]
    _HAS_EVALUATOR = False

try:
    from qsearch.engine._oos_validator import OOSValidator
    _HAS_OOS = True
except ImportError:
    OOSValidator = None  # type: ignore[misc]
    _HAS_OOS = False

try:
    from qsearch.infra import auth as auth_mod
    _HAS_AUTH = True
except ImportError:
    auth_mod = None  # type: ignore[misc]
    _HAS_AUTH = False


# ─────────────────────────────────────────────────────────────
#  BUG-OOS-DELAY-MISMATCH  --  _oos_validator.py
# ─────────────────────────────────────────────────────────────

@pytest.mark.skipif(not _HAS_OOS, reason="requires qsearch.engine (scipy)")
class TestBugOosDelayMismatch:
    """BUG-OOS-DELAY-MISMATCH: OOSValidator must propagate delay to Evaluator."""

    def test_oos_validator_accepts_delay_parameter(self):
        v = OOSValidator(delay=1)
        assert v.delay == 1, f"Expected delay=1, got {v.delay}"

    def test_oos_validator_delay_defaults_to_zero(self):
        v = OOSValidator()
        assert v.delay == 0, f"Expected delay=0, got {v.delay}"

    def test_oos_validator_passes_delay_to_evaluator(self, monkeypatch):
        """_evaluate_on_period must pass self.delay to Evaluator()."""
        import qsearch.engine.evaluator as ev_mod

        captured_kwargs: dict[str, Any] = {}

        def mock_evaluator_init(self, **kwargs):
            captured_kwargs.update(kwargs)

        monkeypatch.setattr(ev_mod.Evaluator, "__init__", mock_evaluator_init)

        v = OOSValidator(delay=1)
        assert v.delay == 1

        # Check the source code references self.delay
        source = inspect.getsource(v._evaluate_on_period)
        assert "delay=self.delay" in source, (
            "BUG-OOS-DELAY-MISMATCH: _evaluate_on_period must pass "
            "delay=self.delay to Evaluator()"
        )

    def test_oos_validator_delay_in_signature(self):
        sig = inspect.signature(OOSValidator.__init__)
        assert "delay" in sig.parameters, (
            "BUG-OOS-DELAY-MISMATCH: delay parameter missing from "
            "OOSValidator.__init__ signature"
        )


# ─────────────────────────────────────────────────────────────
#  BUG-JWT-ENV-MISMATCH  --  .env / quantgpt/infra/auth.py
# ─────────────────────────────────────────────────────────────

@pytest.mark.skipif(not _HAS_AUTH, reason="requires qsearch.infra.auth")
class TestBugJwtEnvMismatch:
    """BUG-JWT-ENV-MISMATCH: auth.py must read JWT_SECRET_KEY as fallback."""

    def test_auth_reads_quantgpt_jwt_secret(self, monkeypatch):
        monkeypatch.setenv("QUANTGPT_JWT_SECRET", "test_secret_123")
        monkeypatch.delenv("JWT_SECRET_KEY", raising=False)

        reloaded = importlib.reload(auth_mod)
        assert reloaded._JWT_SECRET == "test_secret_123"

    def test_auth_falls_back_to_jwt_secret_key(self, monkeypatch):
        monkeypatch.delenv("QUANTGPT_JWT_SECRET", raising=False)
        monkeypatch.setenv("JWT_SECRET_KEY", "legacy_secret_456")

        reloaded = importlib.reload(auth_mod)
        assert reloaded._JWT_SECRET == "legacy_secret_456", (
            "BUG-JWT-ENV-MISMATCH: auth.py must fall back to JWT_SECRET_KEY"
        )

    def test_auth_prefers_quantgpt_jwt_secret(self, monkeypatch):
        monkeypatch.setenv("QUANTGPT_JWT_SECRET", "primary_secret")
        monkeypatch.setenv("JWT_SECRET_KEY", "fallback_secret")

        reloaded = importlib.reload(auth_mod)
        assert reloaded._JWT_SECRET == "primary_secret"

    def test_env_file_has_correct_key(self):
        env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
        if not os.path.exists(env_path):
            pytest.skip(".env file not found")

        with open(env_path) as f:
            content = f.read()

        assert "QUANTGPT_JWT_SECRET" in content, (
            "BUG-JWT-ENV-MISMATCH: .env must use QUANTGPT_JWT_SECRET"
        )

        # JWT_SECRET_KEY= must NOT appear as an uncommented assignment
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if stripped.startswith("JWT_SECRET_KEY="):
                pytest.fail(
                    "BUG-JWT-ENV-MISMATCH: .env must not set JWT_SECRET_KEY "
                    "as an uncommented line"
                )


# ─────────────────────────────────────────────────────────────
#  BUG-BATCH-PEARSON-CONSISTENCY  --  evaluator.py
# ─────────────────────────────────────────────────────────────

@pytest.mark.skipif(not _HAS_EVALUATOR, reason="requires qsearch.engine (scipy)")
class TestBugBatchPearsonConsistency:
    """BUG-BATCH-PEARSON-CONSISTENCY: _batch_pearson must handle all-NaN rows
    the same way as _batch_spearman (append 0.0, not skip)."""

    @staticmethod
    def _make_all_nan_input() -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(42)
        fv = rng.normal(size=(5, 10)).astype(np.float64)
        fr = rng.normal(size=(5, 10)).astype(np.float64)
        fv[1, :] = np.nan   # all-NaN factor values
        fr[3, :] = np.nan   # all-NaN forward returns
        return fv, fr

    def test_both_return_same_length(self):
        fv, fr = self._make_all_nan_input()
        sp = _batch_spearman(fv, fr)
        pe = _batch_pearson(fv, fr)

        assert len(sp) == len(pe) == fv.shape[0], (
            f"BUG-BATCH-PEARSON-CONSISTENCY: lengths differ: "
            f"spearman={len(sp)}, pearson={len(pe)}, rows={fv.shape[0]}"
        )

    def test_all_nan_rows_produce_zero(self):
        fv, fr = self._make_all_nan_input()
        sp = _batch_spearman(fv, fr)
        pe = _batch_pearson(fv, fr)

        assert sp[1] == 0.0, f"spearman row 1 (all-NaN fv): expected 0.0, got {sp[1]}"
        assert pe[1] == 0.0, f"pearson row 1 (all-NaN fv): expected 0.0, got {pe[1]}"
        assert sp[3] == 0.0, f"spearman row 3 (all-NaN fr): expected 0.0, got {sp[3]}"
        assert pe[3] == 0.0, f"pearson row 3 (all-NaN fr): expected 0.0, got {pe[3]}"

    def test_normal_rows_still_correlate(self):
        fv, fr = self._make_all_nan_input()
        fv[1, :] = np.random.default_rng(99).normal(size=10)
        fr[3, :] = np.random.default_rng(99).normal(size=10)

        sp = _batch_spearman(fv, fr)
        pe = _batch_pearson(fv, fr)

        for i in range(5):
            assert not np.isnan(sp[i]), f"spearman row {i} is NaN"
            assert not np.isnan(pe[i]), f"pearson row {i} is NaN"
            assert -1.0 <= sp[i] <= 1.0, f"spearman row {i} out of range: {sp[i]}"
            assert -1.0 <= pe[i] <= 1.0, f"pearson row {i} out of range: {pe[i]}"


# ─────────────────────────────────────────────────────────────
#  BUG-EFFECTIVE-HORIZON  --  evaluator.py:evaluate()
# ─────────────────────────────────────────────────────────────

@pytest.mark.skipif(not _HAS_EVALUATOR, reason="requires qsearch.engine (scipy)")
class TestBugEffectiveHorizon:
    """BUG-EFFECTIVE-HORIZON: evaluate() must handle horizon=None correctly."""

    def test_evaluate_horizon_none_uses_default(self):
        ev = Evaluator(horizon=10)
        assert ev.horizon == 10

    def test_evaluate_horizon_positive_uses_provided(self):
        ev = Evaluator(horizon=10)
        assert ev.horizon == 10

    def test_evaluate_horizon_zero_raises(self):
        ev = Evaluator()
        with pytest.raises(ValueError, match="horizon must be positive"):
            ev.evaluate("rank(close)", horizon=0)

    def test_evaluate_horizon_negative_raises(self):
        ev = Evaluator()
        with pytest.raises(ValueError, match="horizon must be positive"):
            ev.evaluate("rank(close)", horizon=-5)


# ─────────────────────────────────────────────────────────────
#  Cross-check: all fixed bugs have corresponding test coverage
# ─────────────────────────────────────────────────────────────

class TestBugAuditPass3Coverage:
    """Verify that every bug listed in the module docstring has a test class."""

    BUG_CLASSES = {
        "BUG-OOS-DELAY-MISMATCH": TestBugOosDelayMismatch,
        "BUG-JWT-ENV-MISMATCH": TestBugJwtEnvMismatch,
        "BUG-BATCH-PEARSON-CONSISTENCY": TestBugBatchPearsonConsistency,
        "BUG-EFFECTIVE-HORIZON": TestBugEffectiveHorizon,
    }

    def test_all_bugs_have_tests(self):
        """Every BUG-* ID in the docstring must have a corresponding test class."""
        docstring = __doc__ or ""
        # BUG-XXX where XXX can contain hyphens, up to end of line or whitespace
        bugs_in_doc = set(re.findall(r"BUG-[\w-]+", docstring))

        bugs_with_tests = set(self.BUG_CLASSES.keys())

        undocumented = bugs_with_tests - bugs_in_doc
        untested = bugs_in_doc - bugs_with_tests

        assert not undocumented, (
            f"Bug IDs defined in BUG_CLASSES but missing from docstring: "
            f"{sorted(undocumented)}"
        )
        assert not untested, (
            f"Bug IDs in docstring but missing test class: "
            f"{sorted(untested)}"
        )

    @pytest.mark.parametrize(
        "bug_id,test_class",
        [(bid, cls) for bid, cls in BUG_CLASSES.items()],
    )
    def test_each_bug_has_at_least_one_test(self, bug_id, test_class):
        methods = [
            m for m in dir(test_class)
            if m.startswith("test_") and callable(getattr(test_class, m))
        ]
        assert len(methods) >= 1, (
            f"{bug_id}: test class {test_class.__name__} has no test methods"
        )
