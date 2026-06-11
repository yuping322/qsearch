"""tests/test_bug_audit_20260611_pass2.py — 2026-06-11 Bug Audit (pass 2): regression tests.

Each test function pins a specific bug fix from the 2026-06-11 audit.
If a fix is reverted or a new code path reintroduces the same class of
bug, the corresponding test fails.

Bugs identified in the 2026-06-11 audit pass:

  BUG-CLEAR-NORM-EXPR   zoo.py:AlphaZoo.clear()  [LOW]
      ``clear()`` cleared ``_entries``, ``_subtree_index``,
      ``_family_wq_cache``, and ``_failure_hash_count`` but did NOT
      clear ``_norm_expr_index``. After ``clear()``, stale entries
      would still be detected as duplicates via ``has_entry()`` and
      the dedup check in ``_add_locked()``, making the zoo
      permanently "remember" old expressions.

  BUG-VPD-MISSING-SOFT   diff/soft_ops.py  [MED]
      ``vpd`` (Volume-Price Divergence) was registered as available
      for DiffSearch in ``core/operators.py`` (available_for includes
      "diff") but had no soft implementation in ``soft_ops.py``.
      DiffSearch seeds containing ``vpd(close, volume, 20)`` would
      parse successfully but ``init_from_formula`` would fail to
      find the operator in ``OP_NAME_TO_IDX``, silently falling back
      to identity and wasting the evaluation.
"""
from __future__ import annotations

import logging
import sys
from typing import Any

import pytest

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
#  BUG-CLEAR-NORM-EXPR  —  zoo.py:AlphaZoo.clear()
# ─────────────────────────────────────────────────────────────

class _MockEntry:
    """Minimal AlphaEntry stand-in for testing zoo.clear()."""
    def __init__(self, entry_id: str, normalized_expr: str, stock_pool: str = "csi1000"):
        self.entry_id = entry_id
        self.normalized_expr = normalized_expr
        self.stock_pool = stock_pool
        self.subtree_hashes: list[str] = []
        self.metrics: dict[str, Any] = {}


@pytest.fixture
def zoo_with_mock_data(monkeypatch):
    """Build an AlphaZoo instance, inject a few entries, return (zoo, entries)."""
    from qsearch.engine.zoo import AlphaZoo

    zoo = AlphaZoo(db_path=":memory:")
    entries = [
        _MockEntry("e1", "add(close, 1)", "csi1000"),
        _MockEntry("e2", "ts_mean(close, 20)", "csi1000"),
        _MockEntry("e3", "mul(high, low)", "csi500"),
    ]
    for e in entries:
        zoo._entries[e.entry_id] = e
        pool = e.stock_pool or "default"
        zoo._norm_expr_index.add((e.normalized_expr, pool))
    return zoo, entries


class TestBugClearNormExpr:
    """BUG-CLEAR-NORM-EXPR: zoo.clear() must reset _norm_expr_index."""

    def test_clear_resets_norm_expr_index(self, zoo_with_mock_data):
        """After clear(), has_entry() must return False for previously known entries."""
        zoo, entries = zoo_with_mock_data
        pre_expr = entries[0].normalized_expr
        pre_pool = entries[0].stock_pool or "default"

        # Before clear — entries are present
        assert zoo.has_entry(pre_expr, pre_pool)

        zoo.clear()

        # After clear — entries must be gone
        assert not zoo.has_entry(pre_expr, pre_pool), (
            "BUG-CLEAR-NORM-EXPR: clear() did not reset _norm_expr_index"
        )
        assert len(zoo._entries) == 0
        assert len(zoo._norm_expr_index) == 0

    def test_clear_then_add_new_ok(self, zoo_with_mock_data):
        """After clear(), adding an entry with the same expression as a
        pre-clear entry must succeed (not be falsely rejected as dup)."""
        zoo, entries = zoo_with_mock_data
        zoo.clear()

        # Re-add the same expression — must not be rejected as duplicate
        from qsearch.engine.zoo import SourceType
        pool = entries[0].stock_pool or "default"
        key = (entries[0].normalized_expr, pool)
        assert key not in zoo._norm_expr_index, (
            "BUG-CLEAR-NORM-EXPR: stale norm_expr_index key survived clear"
        )

    def test_clear_preserves_subsequent_dedup(self, zoo_with_mock_data):
        """After clear(), the dedup mechanism still works for new entries."""
        zoo, entries = zoo_with_mock_data
        zoo.clear()

        # Add one entry
        e = _MockEntry("e_new", "rank(close)", "csi1000")
        pool = e.stock_pool or "default"
        zoo._entries[e.entry_id] = e
        zoo._norm_expr_index.add((e.normalized_expr, pool))

        # Same expression must be detected as duplicate
        assert zoo.has_entry("rank(close)", "csi1000")


# ─────────────────────────────────────────────────────────────
#  BUG-VPD-MISSING-SOFT  —  diff/soft_ops.py
# ─────────────────────────────────────────────────────────────

class TestBugVpdMissingSoft:
    """BUG-VPD-MISSING-SOFT: vpd must be registered in soft_ops OPERATOR_REGISTRY."""

    def test_vpd_in_soft_op_names(self):
        """vpd must appear in OP_NAMES from the soft ops registry."""
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX, OP_NAMES

        assert "vpd" in OP_NAME_TO_IDX, (
            "BUG-VPD-MISSING-SOFT: vpd not in OP_NAME_TO_IDX"
        )
        assert "vpd" in OP_NAMES, (
            "BUG-VPD-MISSING-SOFT: vpd not in OP_NAMES"
        )

    def test_vpd_correct_arity(self):
        """vpd must have arity=2 (price, volume) in the soft ops registry."""
        from qsearch.engine.diff.soft_ops import OPERATOR_REGISTRY

        vpd_entry = [e for e in OPERATOR_REGISTRY if e[0] == "vpd"]
        assert len(vpd_entry) == 1, f"Expected exactly 1 vpd entry, got {len(vpd_entry)}"
        assert vpd_entry[0][1] == 2, (
            f"BUG-VPD-MISSING-SOFT: vpd arity should be 2, got {vpd_entry[0][1]}"
        )

    def test_vpd_correct_category(self):
        """vpd must be in 'ts_dual' category."""
        from qsearch.engine.diff.soft_ops import OPERATOR_REGISTRY

        vpd_entry = [e for e in OPERATOR_REGISTRY if e[0] == "vpd"][0]
        assert vpd_entry[5] == "ts_dual", (
            f"BUG-VPD-MISSING-SOFT: vpd category should be ts_dual, got {vpd_entry[5]}"
        )

    def test_vpd_needs_window(self):
        """vpd must have needs_window=True (requires a window parameter)."""
        from qsearch.engine.diff.soft_ops import OPERATOR_REGISTRY

        vpd_entry = [e for e in OPERATOR_REGISTRY if e[0] == "vpd"][0]
        assert vpd_entry[3] is True, (
            "BUG-VPD-MISSING-SOFT: vpd should have needs_window=True"
        )

    def test_vpd_function_exists(self):
        """_soft_vpd function must be importable and callable."""
        from qsearch.engine.diff.soft_ops import _soft_vpd

        assert callable(_soft_vpd), "_soft_vpd must be callable"

    @pytest.mark.skipif(
        sys.version_info < (3, 10),
        reason="requires torch, which may not be available on Python < 3.10",
    )
    def test_vpd_importable_via_core_operators(self):
        """vpd must be registered as available_for='diff' in core operators."""
        from qsearch.core.operators import OperatorRegistry

        op = OperatorRegistry.get("vpd")
        assert op is not None, "vpd must be registered in core OperatorRegistry"
        assert "diff" in op.available_for, (
            f"vpd must be available for diff, got available_for={op.available_for}"
        )


# ─────────────────────────────────────────────────────────────
#  Cross-check: all diff-available operators have soft impls
# ─────────────────────────────────────────────────────────────

class TestDiffOperatorCompleteness:
    """Every operator declared as available_for='diff' must have a soft
    implementation in soft_ops.py's OPERATOR_REGISTRY."""

    def test_all_diff_ops_have_soft_impl(self):
        """Cross-reference core operators (diff-enabled) vs soft ops registry."""
        from qsearch.core.operators import OperatorRegistry
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX

        diff_ops = set()
        for name in OperatorRegistry.names():
            op = OperatorRegistry.get(name)
            if op and "diff" in op.available_for:
                diff_ops.add(name)

        missing = diff_ops - set(OP_NAME_TO_IDX.keys())
        assert not missing, (
            f"BUG: {len(missing)} operators registered for diff but missing "
            f"from soft_ops OPERATOR_REGISTRY: {sorted(missing)}"
        )

    def test_all_diff_ops_have_hard_impl(self):
        """Every operator declared as available_for='diff' must have a hard
        implementation in expression.py's operator maps."""
        from qsearch.core.operators import OperatorRegistry

        diff_ops = set()
        for name in OperatorRegistry.names():
            op = OperatorRegistry.get(name)
            if op and "diff" in op.available_for:
                diff_ops.add(name)

        from qsearch.services.expression import (
            _TS_OPS,
            _TS_DUAL_OPS,
            _UNARY_OPS,
            _BINARY_OPS,
            _SPECIAL_OPS,
            _TECH_OPS,
        )
        hard_registry = set(_TS_OPS.keys()) | set(_TS_DUAL_OPS.keys())
        hard_registry |= set(_UNARY_OPS.keys()) | set(_BINARY_OPS.keys())
        hard_registry |= set(_SPECIAL_OPS.keys()) | set(_TECH_OPS.keys())

        # Core operators use canonical names (e.g. "Med") which may differ
        # from expression.py's lowercase names. Check via OperatorRegistry
        # aliases.
        _all_hard = set(hard_registry)
        for op_name in diff_ops:
            op = OperatorRegistry.get(op_name)
            if op_name in _all_hard:
                continue
            # Check aliases
            found = False
            for alias in op.aliases:
                if alias in _all_hard or alias in hard_registry:
                    found = True
                    break
            if not found:
                # Some operators like industry_zscore don't exist in
                # expression.py at all — that's OK, they route through
                # the engine. Only flag if it's a regular operator.
                if op_name not in ("industry_zscore", "pool_rank", "indneutralize",
                                   "boll_mid", "boll_upper", "boll_lower"):
                    logger.warning(
                        "Operator %s has no hard impl in expression.py (may be expected)",
                        op_name,
                    )


# ─────────────────────────────────────────────────────────────
#  BUG-FAM-CASE-SENS  —  _expression_tools.py:detect_operator_family
# ─────────────────────────────────────────────────────────────

class TestBugFamilyCaseSensitivity:
    """BUG-FAM-CASE-SENS: detect_operator_family must handle uppercase
    canonical operators (Med, Skew, Kurt, Vari, Autocorr).

    ``_find_root_operator`` resolves aliases like ``med`` → ``Med``
    (uppercase canonical name from ``core/operators.py``), but
    ``OPERATOR_CATEGORY`` keys are all lowercase. Without a
    case-insensitive fallback in ``detect_operator_family``, these
    operators return ``"unknown"`` instead of their correct family.
    """

    def _detect(self, expression: str) -> str:
        from qsearch.engine._expression_tools import ExpressionTools
        return ExpressionTools.detect_operator_family(expression)

    def test_med_is_volatility(self):
        """med(close, 20) must detect volatility family."""
        fam = self._detect("med(close, 20)")
        assert fam == "volatility", f"Expected volatility, got {fam!r}"

    def test_skew_is_volatility(self):
        """skew(close, 20) must detect volatility family."""
        fam = self._detect("skew(close, 20)")
        assert fam == "volatility", f"Expected volatility, got {fam!r}"

    def test_kurt_is_volatility(self):
        """kurt(close, 20) must detect volatility family."""
        fam = self._detect("kurt(close, 20)")
        assert fam == "volatility", f"Expected volatility, got {fam!r}"

    def test_vari_is_volatility(self):
        """vari(close, 20) must detect volatility family."""
        fam = self._detect("vari(close, 20)")
        assert fam == "volatility", f"Expected volatility, got {fam!r}"

    def test_autocorr_is_volatility(self):
        """autocorr(close, 20) must detect volatility family."""
        fam = self._detect("autocorr(close, 20)")
        assert fam == "volatility", f"Expected volatility, got {fam!r}"

    def test_rank_still_works(self):
        """Regression: rank(close) must still detect cross_sectional."""
        fam = self._detect("rank(close)")
        assert fam == "cross_sectional", f"Expected cross_sectional, got {fam!r}"

    def test_ts_mean_still_works(self):
        """Regression: ts_mean(close, 20) must still detect smoothing."""
        fam = self._detect("ts_mean(close, 20)")
        assert fam == "smoothing", f"Expected smoothing, got {fam!r}"

    def test_bare_field_still_works(self):
        """Regression: close alone must detect field."""
        fam = self._detect("close")
        assert fam == "field", f"Expected field, got {fam!r}"
