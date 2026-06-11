"""Tests for KnowledgeLoader's optional zoo parameter (fcntl.flock deadlock fix).

Verifies:
1. External zoo is used instead of opening a second AlphaZoo
2. No lock conflict when external zoo is provided
3. Backward compatibility with zoo=None (default)
4. All stats computed correctly from external zoo
5. External zoo is NOT closed after use
6. Integration: real AlphaZoo (in-memory and file-based) + KnowledgeLoader
"""

import os
import shutil
import tempfile
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from types import SimpleNamespace

from qsearch.engine.zoo import AlphaEntry, AlphaZoo
from qsearch.pipeline.knowledge_loader import (
    KnowledgeLoader,
    MarketSnapshot,
    StructuredKnowledge,
    ZooStatistics,
)


def _entry(expression="", operator_family=None, created_at=None):
    """Create a minimal entry-like object for mock zoo iteration."""
    ns = SimpleNamespace(
        expression=expression,
        operator_family=operator_family,
    )
    if created_at is not None:
        ns.created_at = created_at
    return ns


def _mock_zoo(entries=None, total=0, top_exprs=None):
    """Build a MagicMock zoo whose __iter__ can be consumed multiple times."""
    entries = entries or []
    mock_zoo = MagicMock()
    mock_zoo.__len__ = MagicMock(return_value=total or len(entries))
    mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter(entries))
    mock_zoo.get_top_expressions = MagicMock(return_value=top_exprs or [])
    return mock_zoo


# ═══════════════════════════════════════════════════════════════════════════
#  1. Constructor
# ═══════════════════════════════════════════════════════════════════════════

class TestConstructor:
    """KnowledgeLoader.__init__ with the new zoo parameter."""

    def test_default_zoo_is_none(self):
        loader = KnowledgeLoader("test.db")
        assert loader._zoo is None

    def test_external_zoo_stored(self):
        mock_zoo = MagicMock()
        loader = KnowledgeLoader("test.db", zoo=mock_zoo)
        assert loader._zoo is mock_zoo

    def test_external_zoo_with_default_db_path(self):
        mock_zoo = MagicMock()
        loader = KnowledgeLoader(zoo=mock_zoo)
        assert loader._zoo is mock_zoo
        assert loader.db_path == "alpha_zoo.db"

    def test_none_zoo_preserves_backward_compat(self):
        loader = KnowledgeLoader("test.db", zoo=None)
        assert loader._zoo is None
        assert loader.db_path == "test.db"

    def test_kb_dir_unchanged(self):
        mock_zoo = MagicMock()
        loader = KnowledgeLoader(zoo=mock_zoo)
        assert "knowledge" in loader.kb_dir


# ═══════════════════════════════════════════════════════════════════════════
#  2. _build_zoo_stats — with external zoo
# ═══════════════════════════════════════════════════════════════════════════

class TestBuildZooStatsWithExternalZoo:
    """_build_zoo_stats uses the external zoo when provided."""

    def test_uses_external_zoo_not_new(self):
        """Verify AlphaZoo is NOT instantiated when external zoo is given."""
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=0)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader("test.db", zoo=mock_zoo)

        with patch("qsearch.engine.AlphaZoo") as MockAlphaZoo:
            stats = loader._build_zoo_stats()
            MockAlphaZoo.assert_not_called()

        assert stats.total_factors == 0

    def test_does_not_close_external_zoo(self):
        """External zoo must NOT be closed by _build_zoo_stats."""
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=5)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader("test.db", zoo=mock_zoo)
        loader._build_zoo_stats()

        mock_zoo.close.assert_not_called()

    def test_computes_total_factors(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=42)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        stats = loader._build_zoo_stats()
        assert stats.total_factors == 42

    def test_computes_family_distribution(self):
        entries = [
            _entry(operator_family="mom"),
            _entry(operator_family="mom"),
            _entry(operator_family="vol"),
            _entry(operator_family="cross_sectional"),
            _entry(operator_family=None),
        ]

        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=5)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter(entries))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        stats = loader._build_zoo_stats()

        assert stats.family_distribution["mom"] == 2
        assert stats.family_distribution["vol"] == 1
        assert stats.family_distribution["cross_sectional"] == 1
        assert stats.family_distribution["unknown"] == 1

    def test_saturated_families(self):
        entries = [
            _entry(operator_family="alpha"),
            _entry(operator_family="alpha"),
            _entry(operator_family="alpha"),
            _entry(operator_family="alpha"),
            _entry(operator_family="alpha"),
            _entry(operator_family="beta"),
        ]

        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=6)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter(entries))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        stats = loader._build_zoo_stats()

        assert "alpha" in stats.saturated_families
        assert "beta" not in stats.saturated_families

    def test_under_explored_families(self):
        entries = [
            _entry(operator_family="rare"),
            _entry(operator_family="common"),
            _entry(operator_family="common"),
        ]

        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=3)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter(entries))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        stats = loader._build_zoo_stats()

        assert "rare" in stats.under_explored
        assert "common" not in stats.under_explored

    def test_recent_best(self):
        now = datetime.now()
        recent_entry = _entry(
            expression="rank(close)",
            created_at=(now - timedelta(hours=1)).isoformat(),
        )
        old_entry = _entry(
            expression="rank(volume)",
            created_at=(now - timedelta(days=30)).isoformat(),
        )

        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=2)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([recent_entry, old_entry]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        stats = loader._build_zoo_stats()

        assert "rank(close)" in stats.recent_best
        assert "rank(volume)" not in stats.recent_best

    def test_top_expressions_called(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=0)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=["expr1", "expr2"])

        loader = KnowledgeLoader(zoo=mock_zoo)
        stats = loader._build_zoo_stats()

        mock_zoo.get_top_expressions.assert_called_once_with(k=10, min_rank_ic=0.0)
        assert stats.top_expressions == ["expr1", "expr2"]

    def test_entries_without_created_at_handled(self):
        now = datetime.now()
        entry_with_attr = _entry(
            expression="rank(close)",
            operator_family="test",
            created_at=(now - timedelta(hours=1)).isoformat(),
        )
        entry_without_attr = _entry(expression="rank(volume)", operator_family="test")  # no created_at

        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=2)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([entry_with_attr, entry_without_attr]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        stats = loader._build_zoo_stats()

        assert "rank(close)" in stats.recent_best
        assert len(stats.recent_best) == 1

    def test_exception_in_external_zoo_handled_gracefully(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(side_effect=RuntimeError("DB corrupted"))

        loader = KnowledgeLoader(zoo=mock_zoo)
        stats = loader._build_zoo_stats()

        assert stats.total_factors == 0

    def test_multiple_calls_consistent(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=10)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        s1 = loader._build_zoo_stats()
        s2 = loader._build_zoo_stats()

        assert s1.total_factors == s2.total_factors == 10
        mock_zoo.close.assert_not_called()


# ═══════════════════════════════════════════════════════════════════════════
#  3. _build_zoo_stats — backward compatibility (zoo=None)
# ═══════════════════════════════════════════════════════════════════════════

class TestBuildZooStatsWithoutExternalZoo:
    """_build_zoo_stats with zoo=None must behave exactly as before."""

    def test_creates_new_alpha_zoo(self):
        loader = KnowledgeLoader(":memory:")
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            mock_zoo = MagicMock()
            mock_zoo.__len__ = MagicMock(return_value=7)
            mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
            mock_zoo.get_top_expressions = MagicMock(return_value=[])
            MockZoo.return_value = mock_zoo

            stats = loader._build_zoo_stats()

            MockZoo.assert_called_once()
            assert stats.total_factors == 7

    def test_closes_self_created_zoo(self):
        loader = KnowledgeLoader(":memory:")
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            mock_zoo = MagicMock()
            mock_zoo.__len__ = MagicMock(return_value=0)
            mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
            mock_zoo.get_top_expressions = MagicMock(return_value=[])
            MockZoo.return_value = mock_zoo

            loader._build_zoo_stats()

            mock_zoo.close.assert_called_once()

    def test_zoo_import_failure_returns_defaults(self):
        loader = KnowledgeLoader("test.db")
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            MockZoo.side_effect = ImportError("no engine")
            stats = loader._build_zoo_stats()
        assert stats.total_factors == 0
        assert stats.family_distribution == {}
        assert stats.saturated_families == []
        assert stats.under_explored == []
        assert stats.top_expressions == []
        assert stats.recent_best == []

    def test_empty_zoo_handled(self):
        loader = KnowledgeLoader(":memory:")
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            mock_zoo = MagicMock()
            mock_zoo.__len__ = MagicMock(return_value=0)
            mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
            mock_zoo.get_top_expressions = MagicMock(return_value=[])
            MockZoo.return_value = mock_zoo

            stats = loader._build_zoo_stats()
        assert stats.total_factors == 0

    def test_zoo_with_4000_factors(self):
        """Verify no upper-bound overflow in stats computation."""
        many_entries = [
            _entry(operator_family=f"fam_{i % 20}", created_at=datetime.now().isoformat())
            for i in range(4000)
        ]

        loader = KnowledgeLoader(":memory:")
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            mock_zoo = MagicMock()
            mock_zoo.__len__ = MagicMock(return_value=4000)
            mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter(many_entries))
            mock_zoo.get_top_expressions = MagicMock(return_value=[f"expr_{i}" for i in range(10)])
            MockZoo.return_value = mock_zoo

            stats = loader._build_zoo_stats()
        assert stats.total_factors == 4000
        assert len(stats.family_distribution) == 20
        assert all(v == 200 for v in stats.family_distribution.values())

    def test_zoo_import_failure_does_not_raise(self):
        loader = KnowledgeLoader("test.db")
        with patch("qsearch.engine.AlphaZoo", side_effect=Exception("boom")):
            stats = loader._build_zoo_stats()
        assert stats.total_factors == 0


# ═══════════════════════════════════════════════════════════════════════════
#  4. check_cold_start — with external zoo
# ═══════════════════════════════════════════════════════════════════════════

class TestCheckColdStartWithExternalZoo:
    def test_cold_start_true_below_50(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=10)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        assert loader.check_cold_start() is True

    def test_cold_start_false_at_50(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=50)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        assert loader.check_cold_start() is False

    def test_cold_start_false_above_50(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=100)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        assert loader.check_cold_start() is False

    def test_cold_start_zero(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=0)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        assert loader.check_cold_start() is True

    def test_cold_start_delegates_to_build_zoo_stats(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=25)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        with patch.object(loader, "_build_zoo_stats", wraps=loader._build_zoo_stats) as spy:
            result = loader.check_cold_start()
            spy.assert_called_once()
        assert result is True


# ═══════════════════════════════════════════════════════════════════════════
#  5. build_llm_context — with external zoo
# ═══════════════════════════════════════════════════════════════════════════

class TestBuildLLMContextWithExternalZoo:
    def test_context_contains_zoo_stats(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=100)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=["rank(close)"])

        loader = KnowledgeLoader(zoo=mock_zoo)
        context = loader.build_llm_context()
        assert "Zoo Statistics" in context
        assert "Total factors: 100" in context

    def test_context_contains_family_distribution(self):
        entries = [_entry(operator_family="momentum"), _entry(operator_family="vol")]

        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=2)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter(entries))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        context = loader.build_llm_context()
        assert "momentum" in context
        assert "vol" in context

    def test_context_with_saturated_families(self):
        entries = [_entry(operator_family="mom") for _ in range(5)]

        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=5)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter(entries))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        context = loader.build_llm_context()
        assert "Saturated" in context

    def test_context_shows_top_expressions(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=1)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=["rank(close/vwap-1)", "rank(volume)"])

        loader = KnowledgeLoader(zoo=mock_zoo)
        context = loader.build_llm_context()
        assert "rank(close/vwap-1)" in context

    def test_context_reuses_external_zoo_not_close(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=0)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        loader.build_llm_context()
        loader.build_llm_context()
        loader.build_llm_context()

        mock_zoo.close.assert_not_called()

    def test_context_with_under_explored_families(self):
        entries = [
            _entry(operator_family="rare_tech"),
            _entry(operator_family="common_tech"),
            _entry(operator_family="common_tech"),
        ]

        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=3)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter(entries))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        context = loader.build_llm_context()
        assert "rare_tech" in context


# ═══════════════════════════════════════════════════════════════════════════
#  6. Integration: real AlphaZoo(":memory:") + KnowledgeLoader
# ═══════════════════════════════════════════════════════════════════════════

class TestIntegrationWithRealInMemoryZoo:
    """Integration tests using a real in-memory AlphaZoo (no lock file)."""

    def test_empty_zoo(self):
        zoo = AlphaZoo(":memory:")
        loader = KnowledgeLoader(":memory:", zoo=zoo)
        stats = loader._build_zoo_stats()
        assert stats.total_factors == 0
        assert stats.family_distribution == {}
        zoo.close()

    def _add(self, zoo, expression, operator_family="", stock_pool="hs300", **kw):
        norm = expression.replace(" ", "")
        # rank_ic must be >= ZOO_ENTRY_IC, otherwise the new gate in zoo.add() rejects even with force=True
        default_metrics = {
            "rank_ic": 0.05,
            "ic_mean": 0.05,
            "metric_path": "test",
            "n_stocks_evaluated": 100,
            "n_dates_evaluated": 200,
        }
        # Merge explicit metrics in kw over defaults
        kw_metrics = kw.pop("metrics", None) or {}
        default_metrics.update(kw_metrics)
        entry = AlphaEntry(
            expression=expression,
            normalized_expr=norm,
            operator_family=operator_family,
            stock_pool=stock_pool,
            metrics=default_metrics,
            **kw,
        )
        result = zoo.add(entry, force=True)
        assert result, f"Failed to add: {expression}"

    def test_zoo_with_single_entry(self):
        zoo = AlphaZoo(":memory:")
        self._add(zoo, "rank(close/open-1)", operator_family="cross_sectional")
        assert len(zoo) == 1

        loader = KnowledgeLoader(":memory:", zoo=zoo)
        stats = loader._build_zoo_stats()
        assert stats.total_factors == 1
        assert stats.family_distribution.get("cross_sectional") == 1
        zoo.close()

    def test_zoo_with_multiple_families(self):
        zoo = AlphaZoo(":memory:")
        added = 0
        for fam, expr in [
            ("momentum", "rank(close/open-1)"),
            ("vol", "ts_std(close,20)"),
            ("cross_sectional", "indneutralize(ts_mean(close,10), industry)"),
        ]:
            self._add(zoo, expr, operator_family=fam, stock_pool="csi500")
            added += 1

        loader = KnowledgeLoader(":memory:", zoo=zoo)
        stats = loader._build_zoo_stats()
        assert stats.total_factors == added
        assert stats.family_distribution["momentum"] == 1
        assert stats.family_distribution["vol"] == 1
        assert stats.family_distribution["cross_sectional"] == 1
        assert "cross_sectional" in stats.under_explored
        zoo.close()

    def test_load_all_full_round_trip(self):
        zoo = AlphaZoo(":memory:")
        self._add(zoo, "rank(close/open-1)", operator_family="cross_sectional")

        loader = KnowledgeLoader(":memory:", zoo=zoo)
        kb = loader.load_all()
        assert kb.zoo_stats.total_factors == 1
        assert kb.zoo_stats.family_distribution == {"cross_sectional": 1}
        zoo.close()

    def test_zoo_not_closed_after_use(self):
        zoo = AlphaZoo(":memory:")
        loader = KnowledgeLoader(":memory:", zoo=zoo)
        loader._build_zoo_stats()
        loader.check_cold_start()
        loader.build_llm_context()
        assert len(zoo) == 0  # zoo still usable
        zoo.close()

    def test_multiple_knowledge_loaders_same_zoo(self):
        zoo = AlphaZoo(":memory:")
        self._add(zoo, "rank(close)")

        loader1 = KnowledgeLoader(":memory:", zoo=zoo)
        loader2 = KnowledgeLoader(":memory:", zoo=zoo)

        kb1 = loader1.load_all()
        kb2 = loader2.load_all()
        assert kb1.zoo_stats.total_factors == kb2.zoo_stats.total_factors == 1

        self._add(zoo, "rank(volume)")
        assert len(zoo) == 2
        kb3 = loader1.load_all()
        assert kb3.zoo_stats.total_factors == 2
        zoo.close()

    def test_build_llm_context_with_real_zoo(self):
        zoo = AlphaZoo(":memory:")
        self._add(zoo, "rank(close/open-1)", operator_family="cross_sectional")

        loader = KnowledgeLoader(":memory:", zoo=zoo)
        context = loader.build_llm_context()
        assert "Zoo Statistics" in context
        assert "Total factors: 1" in context
        assert "cross_sectional" in context
        zoo.close()

    def test_zoo_with_rank_ic_metrics(self):
        zoo = AlphaZoo(":memory:")
        self._add(zoo, "rank(close/open-1)", operator_family="cross_sectional",
                  metrics={"rank_ic": 0.05, "ic_ir": 0.6, "metric_path": "full"})

        loader = KnowledgeLoader(":memory:", zoo=zoo)
        stats = loader._build_zoo_stats()
        assert stats.total_factors == 1
        zoo.close()


# ═══════════════════════════════════════════════════════════════════════════
#  7. Integration: real file-based AlphaZoo + KnowledgeLoader (no lock conflict)
# ═══════════════════════════════════════════════════════════════════════════

class TestIntegrationWithFileBasedZoo:
    """Integration tests using a real file-based AlphaZoo (with .lock file).

    This is the core fix: opening two AlphaZoo instances on the same DB file
    should NOT be required when KnowledgeLoader receives an external zoo.
    """

    def _make_temp_db(self):
        tmp = tempfile.mkdtemp(prefix="kl_zoo_test_")
        path = os.path.join(tmp, "test_zoo.db")
        return tmp, path

    def _cleanup(self, tmp):
        shutil.rmtree(tmp, ignore_errors=True)

    def _add(self, zoo, expression, stock_pool="hs300", **kw):
        norm = expression.replace(" ", "")
        # rank_ic must be >= ZOO_ENTRY_IC, otherwise the new gate in zoo.add() rejects even with force=True
        default_metrics = {
            "rank_ic": 0.05,
            "ic_mean": 0.05,
            "metric_path": "test",
            "n_stocks_evaluated": 100,
            "n_dates_evaluated": 200,
        }
        kw_metrics = kw.pop("metrics", None) or {}
        default_metrics.update(kw_metrics)
        entry = AlphaEntry(
            expression=expression,
            normalized_expr=norm,
            stock_pool=stock_pool,
            metrics=default_metrics,
            **kw,
        )
        zoo.add(entry, force=True)

    def test_external_zoo_avoids_lock_conflict(self):
        """The fix: with external zoo, no second AlphaZoo is created, so no lock conflict."""
        tmp, path = self._make_temp_db()
        try:
            zoo = AlphaZoo(path)
            self._add(zoo, "rank(close)")

            loader = KnowledgeLoader(path, zoo=zoo)
            stats = loader._build_zoo_stats()
            assert stats.total_factors == 1
            zoo.close()
        finally:
            self._cleanup(tmp)

    def test_lock_file_does_not_block_external_zoo_usage(self):
        """Lock file exists but external zoo bypasses it."""
        tmp, path = self._make_temp_db()
        try:
            zoo = AlphaZoo(path)
            self._add(zoo, "rank(close)")

            loader = KnowledgeLoader(path, zoo=zoo)
            kb = loader.load_all()
            assert kb.zoo_stats.total_factors == 1
            zoo.close()
        finally:
            self._cleanup(tmp)

    def test_lock_file_present_on_disk_still_ok(self):
        """Even if .lock file is stale on disk, external zoo usage works."""
        tmp, path = self._make_temp_db()
        try:
            zoo = AlphaZoo(path)
            self._add(zoo, "rank(close/open-1)")

            lock_path = path + ".lock"
            assert os.path.exists(lock_path)

            loader = KnowledgeLoader(path, zoo=zoo)
            kb = loader.load_all()
            assert kb.zoo_stats.total_factors == 1

            zoo.close()
            assert not os.path.exists(lock_path)
        finally:
            self._cleanup(tmp)

    def test_stale_lock_file_on_disk_does_not_block(self):
        """Stale .lock file from crashed previous run should not block."""
        tmp, path = self._make_temp_db()
        try:
            stale_lock = path + ".lock"
            with open(stale_lock, "w") as f:
                f.write("99999")

            zoo = AlphaZoo(path)
            self._add(zoo, "rank(volume)")

            loader = KnowledgeLoader(path, zoo=zoo)
            kb = loader.load_all()
            assert kb.zoo_stats.total_factors == 1

            zoo.close()
        finally:
            self._cleanup(tmp)

    def test_external_zoo_works_with_empty_db(self):
        """Empty file-based DB with external zoo."""
        tmp, path = self._make_temp_db()
        try:
            zoo = AlphaZoo(path)
            assert len(zoo) == 0

            loader = KnowledgeLoader(path, zoo=zoo)
            stats = loader._build_zoo_stats()
            assert stats.total_factors == 0
            assert stats.family_distribution == {}
            zoo.close()
        finally:
            self._cleanup(tmp)

    def test_external_zoo_after_close_still_not_closed_by_loader(self):
        """External zoo.close() is called by test, not by KnowledgeLoader."""
        tmp, path = self._make_temp_db()
        try:
            zoo = AlphaZoo(path)

            loader = KnowledgeLoader(path, zoo=zoo)
            loader._build_zoo_stats()

            # zoo is still open (loader didn't close it)
            self._add(zoo, "rank(close)")
            assert len(zoo) == 1

            zoo.close()
        finally:
            self._cleanup(tmp)

    def test_lock_file_does_not_block_external_zoo_usage(self):
        """Lock file exists but external zoo bypasses it."""
        tmp, path = self._make_temp_db()
        try:
            zoo = AlphaZoo(path)
            self._add(zoo, "rank(close)")

            loader = KnowledgeLoader(path, zoo=zoo)
            kb = loader.load_all()
            assert kb.zoo_stats.total_factors == 1
            zoo.close()
        finally:
            self._cleanup(tmp)

    def test_lock_file_present_on_disk_still_ok(self):
        """Even if .lock file is stale on disk, external zoo usage works."""
        tmp, path = self._make_temp_db()
        try:
            zoo = AlphaZoo(path)
            self._add(zoo, "rank(close/open-1)")

            lock_path = path + ".lock"
            assert os.path.exists(lock_path)

            loader = KnowledgeLoader(path, zoo=zoo)
            kb = loader.load_all()
            assert kb.zoo_stats.total_factors == 1

            zoo.close()
            assert not os.path.exists(lock_path)
        finally:
            self._cleanup(tmp)

    def test_stale_lock_file_on_disk_does_not_block(self):
        """Stale .lock file from crashed previous run should not block."""
        tmp, path = self._make_temp_db()
        try:
            stale_lock = path + ".lock"
            with open(stale_lock, "w") as f:
                f.write("99999")

            zoo = AlphaZoo(path)
            self._add(zoo, "rank(volume)")

            loader = KnowledgeLoader(path, zoo=zoo)
            kb = loader.load_all()
            assert kb.zoo_stats.total_factors == 1

            zoo.close()
        finally:
            self._cleanup(tmp)

    def test_without_external_zoo_opens_new_zoo(self):
        """Without external zoo, _build_zoo_stats should open a temporary AlphaZoo (backward compat)."""
        tmp, path = self._make_temp_db()
        try:
            zoo = AlphaZoo(path)
            self._add(zoo, "rank(close)")
            zoo.close()

            loader = KnowledgeLoader(path)
            with patch("qsearch.engine.AlphaZoo") as MockZoo:
                mock_zoo = MagicMock()
                mock_zoo.__len__ = MagicMock(return_value=5)
                mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([_entry(operator_family="test")]))
                mock_zoo.get_top_expressions = MagicMock(return_value=[])
                MockZoo.return_value = mock_zoo

                stats = loader._build_zoo_stats()
                assert stats.total_factors == 5
                MockZoo.assert_called_once_with(path, readonly=True)
                mock_zoo.close.assert_called_once()
        finally:
            self._cleanup(tmp)

    def test_external_zoo_works_with_empty_db(self):
        """Empty file-based DB with external zoo."""
        tmp, path = self._make_temp_db()
        try:
            zoo = AlphaZoo(path)
            assert len(zoo) == 0

            loader = KnowledgeLoader(path, zoo=zoo)
            stats = loader._build_zoo_stats()
            assert stats.total_factors == 0
            assert stats.family_distribution == {}
            zoo.close()
        finally:
            self._cleanup(tmp)

    def test_external_zoo_after_close_still_not_closed_by_loader(self):
        """External zoo.close() is called by test, not by KnowledgeLoader."""
        tmp, path = self._make_temp_db()
        try:
            zoo = AlphaZoo(path)

            loader = KnowledgeLoader(path, zoo=zoo)
            loader._build_zoo_stats()

            # zoo is still open (loader didn't close it)
            self._add(zoo, "rank(close)")
            assert len(zoo) == 1

            zoo.close()
        finally:
            self._cleanup(tmp)


# ═══════════════════════════════════════════════════════════════════════════
#  8. Edge Cases & Error Recovery
# ═══════════════════════════════════════════════════════════════════════════

class TestEdgeCases:
    """Boundary conditions and error paths."""

    def test_zoo_iteration_error_handled(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=100)
        mock_zoo.__iter__ = MagicMock(side_effect=RuntimeError("iteration failed"))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        stats = loader._build_zoo_stats()
        assert stats.total_factors == 100
        assert stats.family_distribution == {}

    def test_get_top_expressions_error_handled(self):
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=10)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(side_effect=ValueError("bad query"))

        loader = KnowledgeLoader(zoo=mock_zoo)
        stats = loader._build_zoo_stats()
        assert stats.total_factors == 10

    def test_zoo_is_none_same_as_not_provided(self):
        loader = KnowledgeLoader("test.db", zoo=None)
        with patch("qsearch.engine.AlphaZoo") as MockZoo:
            mock_zoo = MagicMock()
            mock_zoo.__len__ = MagicMock(return_value=3)
            mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
            mock_zoo.get_top_expressions = MagicMock(return_value=[])
            MockZoo.return_value = mock_zoo

            stats = loader._build_zoo_stats()
            assert stats.total_factors == 3
            MockZoo.assert_called_once()

    def test_alpha_zoo_import_error_with_external_zoo(self):
        """Even if AlphaZoo import fails, external zoo use case is not affected."""
        mock_zoo = MagicMock()
        mock_zoo.__len__ = MagicMock(return_value=42)
        mock_zoo.__iter__ = MagicMock(side_effect=lambda: iter([]))
        mock_zoo.get_top_expressions = MagicMock(return_value=[])

        loader = KnowledgeLoader(zoo=mock_zoo)
        with patch("qsearch.engine.AlphaZoo", side_effect=ImportError("no engine")):
            stats = loader._build_zoo_stats()
        assert stats.total_factors == 42
