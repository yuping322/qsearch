"""Tests for zoo.add() bypass_dedup parameter (Phase 0.1)."""
import pytest
from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
from qsearch.engine._expression_tools import ExpressionTools


def _make_entry(expression: str, rank_ic: float = 0.05, ic_ir: float = 0.5,
                sharpe: float = 1.0, turnover: float = 0.1,
                stock_pool: str = "hs300", metric_path: str = "full",
                n_dates: int = 100, n_stocks: int = 100) -> AlphaEntry:
    """Build a valid AlphaEntry that passes all quality gates including OOS."""
    return AlphaEntry(
        expression=expression,
        normalized_expr=ExpressionTools.normalize_expression(expression),
        operators=ExpressionTools.extract_operators(expression),
        fields=ExpressionTools.extract_fields(expression),
        operator_family=ExpressionTools.detect_operator_family(expression),
        subtree_hashes=ExpressionTools.extract_subtree_hashes(expression),
        nesting_depth=ExpressionTools.count_nesting_depth(expression),
        metrics={
            "rank_ic": rank_ic, "ic_ir": ic_ir, "rank_ir": ic_ir,  # zoo checks rank_ir
            "sharpe": sharpe, "turnover": turnover,
            "n_stocks_evaluated": n_stocks,
            "n_dates_evaluated": n_dates, "metric_path": metric_path,
            "max_industry_weight": 0.1,
            # OOS gates need these to pass (n_dates >= 60 triggers OOS check)
            "oos_rank_ic": abs(rank_ic) * 0.8,  # same sign, reasonable decay
            "oos_ic_ir": abs(ic_ir) * 0.8, "oos_rank_ir": abs(ic_ir) * 0.8,
            "ic_stability": 0.8,
        },
        source=SourceType.MANUAL,
        stock_pool=stock_pool, horizon=10,
    )


class TestBypassDedupBasic:
    """Happy path: bypass_dedup allows insertion of structurally similar expressions."""

    def test_first_insert_normal(self):
        """Normal insert (no bypass) should work for novel expression."""
        zoo = AlphaZoo(":memory:")
        entry = _make_entry("rank(close)")
        assert zoo.add(entry) is True
        assert len(zoo) == 1

    def test_normal_dedup_blocks_duplicate(self):
        """Without bypass_dedup, inserting same expression twice is blocked."""
        zoo = AlphaZoo(":memory:")
        e1 = _make_entry("rank(close)")
        e2 = _make_entry("rank(close)")
        assert zoo.add(e1) is True
        assert zoo.add(e2) is False  # dedup blocks
        assert len(zoo) == 1

    def test_bypass_dedup_allows_duplicate_expression(self):
        """With bypass_dedup=True, duplicate expression IS allowed (same ID → REPLACE)."""
        zoo = AlphaZoo(":memory:")
        e1 = _make_entry("rank(close)", rank_ic=0.05)
        e2 = _make_entry("rank(close)", rank_ic=0.06)  # same ID, different metrics
        assert zoo.add(e1) is True
        # bypass_dedup allows second insert (same ID → INSERT OR REPLACE)
        assert zoo.add(e2, force=True, bypass_dedup=True) is True
        assert len(zoo) == 1  # same ID overwrites

    def test_bypass_dedup_allows_subtree_similar(self):
        """With bypass_dedup=True, structurally similar expression is allowed (force=True to skip FDR)."""
        zoo = AlphaZoo(":memory:")
        # Use expressions with genuinely different normalized forms
        e1 = _make_entry("rank(close) - rank(volume)")
        e2 = _make_entry("rank(close) + rank(volume)")  # different operator but similar subtree
        assert zoo.add(e1) is True
        assert zoo.add(e2, force=True, bypass_dedup=True) is True
        assert len(zoo) == 2

    def test_bypass_dedup_plus_force_bypasses_all_gates(self):
        """bypass_dedup=True + force=True skips everything. Same expr → same ID → REPLACE (count=1)."""
        zoo = AlphaZoo(":memory:")
        e1 = _make_entry("rank(close)", metric_path="mock", rank_ic=999)  # would fail quality gates
        e2 = _make_entry("rank(close)", metric_path="mock", rank_ic=888)  # same ID, different IC
        # First insert: force=True bypasses quality gates, bypass_dedup bypasses dedup
        assert zoo.add(e1, force=True, bypass_dedup=True) is True
        # Second insert: same expr → same ID → INSERT OR REPLACE overwrites (count stays 1)
        assert zoo.add(e2, force=True, bypass_dedup=True) is True
        assert len(zoo) == 1  # same ID = same row, overwritten not duplicated


class TestBypassDedupQualityGates:
    """bypass_dedup only skips dedup — quality gates still apply unless force=True."""

    def test_bypass_dedup_still_checks_quality(self):
        """bypass_dedup=True without force=True still runs quality gates."""
        zoo = AlphaZoo(":memory:")
        # mock metric_path is always rejected by quality gates
        entry = _make_entry("rank(close)", metric_path="mock")
        assert zoo.add(entry, bypass_dedup=True) is False  # quality gate blocks

    def test_bypass_dedup_without_force_checks_mock(self):
        """bypass_dedup + mock → rejected by mock gate."""
        zoo = AlphaZoo(":memory:")
        entry = _make_entry("rank(unique_expr)", metric_path="mock")
        assert zoo.add(entry, bypass_dedup=True) is False

    def test_bypass_dedup_without_force_checks_absurd_ic(self):
        """bypass_dedup + absurd rank_ir → rejected by quality gate."""
        zoo = AlphaZoo(":memory:")
        entry = _make_entry("rank(unique_expr)", ic_ir=999, rank_ic=50)
        # abs(rank_ir) > 10 should be caught by quality gate even without force
        assert zoo.add(entry, bypass_dedup=True) is False

    def test_bypass_dedup_without_force_checks_turnover(self):
        """bypass_dedup + near-zero turnover → rejected."""
        zoo = AlphaZoo(":memory:")
        entry = _make_entry("rank(unique_expr)", turnover=0.0001)
        assert zoo.add(entry, bypass_dedup=True) is False

    def test_bypass_dedup_without_force_checks_coverage(self):
        """bypass_dedup + insufficient n_dates/n_stocks → rejected."""
        zoo = AlphaZoo(":memory:")
        entry = _make_entry("rank(unique_expr)", n_dates=5, n_stocks=5)
        assert zoo.add(entry, bypass_dedup=True) is False

    def test_force_plus_bypass_dedup_bypasses_everything(self):
        """force=True + bypass_dedup=True bypasses ALL gates including FDR."""
        zoo = AlphaZoo(":memory:")
        # Create entry that would fail multiple quality gates
        entry = _make_entry("rank(bad_expr)", metric_path="mock", ic_ir=999, rank_ic=999,
                            turnover=0.0001, n_dates=5, n_stocks=5)
        assert zoo.add(entry, force=True, bypass_dedup=True) is True
        assert len(zoo) == 1


class TestBypassDedupKeyVariable:
    """Regression: 'key' variable must be defined even with bypass_dedup=True."""

    def test_key_defined_with_bypass(self):
        """When bypass_dedup=True, 'key' must be defined for later use at line 733."""
        zoo = AlphaZoo(":memory:")
        entry = _make_entry("rank(test_key_expr)")
        # This should NOT raise "cannot access local variable 'key'"
        result = zoo.add(entry, bypass_dedup=True)
        assert result is True

    def test_key_defined_with_bypass_and_force(self):
        """When both bypass_dedup=True and force=True, 'key' still defined."""
        zoo = AlphaZoo(":memory:")
        entry = _make_entry("rank(test_key_force)", metric_path="mock")
        result = zoo.add(entry, force=True, bypass_dedup=True)
        assert result is True

    def test_multiple_bypass_calls_key_defined(self):
        """Multiple bypass_dedup calls all have 'key' defined (force=True to skip FDR)."""
        zoo = AlphaZoo(":memory:")
        for i in range(5):
            entry = _make_entry(f"rank(test_multi_{i})")
            result = zoo.add(entry, force=True, bypass_dedup=True)
            assert result is True, f"Failed at i={i}"
        assert len(zoo) == 5


class TestBypassDedupEdgeCases:
    """Boundary conditions."""

    def test_empty_expression(self):
        """Empty expression should pass dedup but fail later."""
        zoo = AlphaZoo(":memory:")
        entry = _make_entry("")
        # Expression tools handle empty case; add returns False if expr is invalid
        result = zoo.add(entry, bypass_dedup=True)
        # Either succeeds (if tools accept empty) or fails gracefully (no crash)
        assert isinstance(result, bool)

    def test_very_long_expression(self):
        """Very long expression doesn't crash."""
        zoo = AlphaZoo(":memory:")
        long_expr = "rank(" + "close + " * 100 + "close)"
        entry = _make_entry(long_expr)
        result = zoo.add(entry, bypass_dedup=True)
        # Should not crash, result can be True or False
        assert isinstance(result, bool)

    def test_different_pools_same_expression_bypass(self):
        """Same expression in different pools, bypass_dedup=True on both."""
        zoo = AlphaZoo(":memory:")
        e1 = _make_entry("rank(close)", stock_pool="hs300")
        e2 = _make_entry("rank(close)", stock_pool="csi500")
        assert zoo.add(e1, bypass_dedup=True) is True
        assert zoo.add(e2, bypass_dedup=True) is True
        assert len(zoo) == 2

    def test_rapid_consecutive_bypass_calls(self):
        """10 rapid bypass_dedup=True calls don't crash (force=True to skip FDR)."""
        zoo = AlphaZoo(":memory:")
        for i in range(10):
            entry = _make_entry(f"rank(test_rapid_{i})")
            assert zoo.add(entry, force=True, bypass_dedup=True) is True, f"Failed at i={i}"
        assert len(zoo) == 10
