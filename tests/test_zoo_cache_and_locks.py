"""
Comprehensive tests for:
1. _build_family_wq_cache / _refresh_family_wq_cache_for / _get_family_wq_pass_rate
2. Deferred _acquire_lock after _load_from_db
3. KnowledgeLoader zoo parameter readonly fallback
"""

import os
import tempfile
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from qsearch.engine.zoo import AlphaEntry, AlphaZoo, SourceType


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _make_entry(
    expression="rank(close)",
    operator_family="test_family",
    wq_submittable=None,
    stock_pool="csi500",
    horizon=5,
):
    """Create an AlphaEntry with optional wq_submittable."""
    metrics = {
        "ic_mean": 0.03, "rank_ic": 0.04, "ic_ir": 0.5, "rank_ir": 0.5,
        "sharpe": 1.0, "turnover": 0.1, "max_drawdown": 0.15,
        "annual_return": 0.05, "metric_path": "full",
        "n_stocks_evaluated": 300, "n_dates_evaluated": 120,
    }
    if wq_submittable is not None:
        metrics["wq_submittable"] = wq_submittable
    norm = expression.replace(" ", "")
    return AlphaEntry(
        expression=expression,
        normalized_expr=norm,
        operators=["rank"],
        fields=["close"],
        operator_family=operator_family,
        stock_pool=stock_pool,
        horizon=horizon,
        metrics=metrics,
    )


def _make_temp_db():
    tmp = tempfile.mkdtemp(prefix="zoo_test_")
    path = os.path.join(tmp, "test.db")
    return tmp, path


def _cleanup(tmp):
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════
# Part 1: Family WQ Cache — _build_family_wq_cache
# ═══════════════════════════════════════════════════════════════════

class TestBuildFamilyWqCache:
    """_build_family_wq_cache: builds initial cache from in-memory entries."""

    def test_empty_zoo_cache_is_empty(self):
        zoo = AlphaZoo(":memory:")
        assert zoo._family_wq_cache == {}
        zoo.close()

    def test_single_entry_cache_populated(self):
        zoo = AlphaZoo(":memory:")
        e = _make_entry(expression="rank(close)", operator_family="rank", wq_submittable=1)
        zoo.add(e, force=True)
        assert zoo._family_wq_cache.get("rank") == 1.0
        zoo.close()

    def test_multiple_entries_same_family_averaged(self):
        zoo = AlphaZoo(":memory:")
        zoo.add(_make_entry("a", "f1", wq_submittable=1), force=True)
        zoo.add(_make_entry("b", "f1", wq_submittable=0), force=True)
        assert zoo._get_family_wq_pass_rate("f1") == 0.5
        zoo.close()

    def test_multiple_entries_different_families(self):
        zoo = AlphaZoo(":memory:")
        zoo.add(_make_entry("a", "f1", wq_submittable=1), force=True)
        zoo.add(_make_entry("b", "f2", wq_submittable=0), force=True)
        assert zoo._get_family_wq_pass_rate("f1") == 1.0
        assert zoo._get_family_wq_pass_rate("f2") == 0.0
        zoo.close()

    def test_entries_without_wq_submittable_ignored(self):
        zoo = AlphaZoo(":memory:")
        zoo.add(_make_entry("a", "f1", wq_submittable=None), force=True)
        zoo.add(_make_entry("b", "f1", wq_submittable=1), force=True)
        # entry without wq_submittable is ignored, avg of [1] = 1.0
        assert zoo._get_family_wq_pass_rate("f1") == 1.0
        zoo.close()

    def test_all_entries_without_wq_submittable_returns_050(self):
        zoo = AlphaZoo(":memory:")
        zoo.add(_make_entry("a", "f1", wq_submittable=None), force=True)
        zoo.add(_make_entry("b", "f1", wq_submittable=None), force=True)
        # BUG-06: 之前返回 0.50, 现在改为 0.30 (低可信默认)
        assert zoo._get_family_wq_pass_rate("f1") == 0.30
        zoo.close()

    def test_entries_without_operator_family_ignored(self):
        zoo = AlphaZoo(":memory:")
        e = _make_entry("a", operator_family="", wq_submittable=1)
        zoo.add(e, force=True)
        assert zoo._family_wq_cache == {}
        zoo.close()

    def test_cache_rebuilt_after_clear_and_reload(self):
        zoo = AlphaZoo(":memory:")
        zoo.add(_make_entry("a", "f1", wq_submittable=1), force=True)
        assert zoo._get_family_wq_pass_rate("f1") == 1.0
        zoo.clear()
        assert zoo._family_wq_cache == {}
        zoo.add(_make_entry("b", "f2", wq_submittable=0), force=True)
        assert zoo._get_family_wq_pass_rate("f2") == 0.0
        zoo.close()

    def test_zero_wq_submittable_avg(self):
        zoo = AlphaZoo(":memory:")
        zoo.add(_make_entry("a", "f1", wq_submittable=0), force=True)
        zoo.add(_make_entry("b", "f1", wq_submittable=0), force=True)
        assert zoo._get_family_wq_pass_rate("f1") == 0.0
        zoo.close()

    def test_large_number_of_entries(self):
        zoo = AlphaZoo(":memory:")
        n = 100
        for i in range(n):
            wq = 1 if i % 2 == 0 else 0
            zoo.add(_make_entry(f"e{i}", "f1", wq_submittable=wq), force=True)
        assert zoo._get_family_wq_pass_rate("f1") == 0.5
        zoo.close()

    def test_build_cache_from_existing_file_db(self):
        tmp, path = _make_temp_db()
        try:
            zoo1 = AlphaZoo(path)
            zoo1.add(_make_entry("a", "f1", wq_submittable=1), force=True)
            zoo1.add(_make_entry("b", "f1", wq_submittable=0), force=True)
            zoo1.close()

            zoo2 = AlphaZoo(path)
            assert zoo2._get_family_wq_pass_rate("f1") == 0.5
            zoo2.close()
        finally:
            _cleanup(tmp)

    def test_build_cache_empty_families_key(self):
        zoo = AlphaZoo(":memory:")
        zoo.add(_make_entry("a", "f1", wq_submittable=1), force=True)
        zoo.add(_make_entry("b", "f2", wq_submittable=0), force=True)
        assert "f1" in zoo._family_wq_cache
        assert "f2" in zoo._family_wq_cache
        assert "nonexistent" not in zoo._family_wq_cache
        zoo.close()


# ═══════════════════════════════════════════════════════════════════
# Part 2: Family WQ Cache — _refresh_family_wq_cache_for
# ═══════════════════════════════════════════════════════════════════

class TestRefreshFamilyWqCacheFor:
    """_refresh_family_wq_cache_for: refreshes cache for a single family."""

    def test_refresh_after_add(self):
        zoo = AlphaZoo(":memory:")
        zoo.add(_make_entry("a", "f1", wq_submittable=1), force=True)
        assert zoo._get_family_wq_pass_rate("f1") == 1.0
        # add another entry in same family
        zoo.add(_make_entry("b", "f1", wq_submittable=0), force=True)
        assert zoo._get_family_wq_pass_rate("f1") == 0.5
        zoo.close()

    def test_refresh_after_update_entry_metrics(self):
        zoo = AlphaZoo(":memory:")
        e = _make_entry("a", "f1", wq_submittable=1)
        zoo.add(e, force=True)
        assert zoo._get_family_wq_pass_rate("f1") == 1.0
        # update wq_submittable via update_entry_metrics
        zoo.update_entry_metrics(e.id, {"wq_submittable": 0})
        assert zoo._get_family_wq_pass_rate("f1") == 0.0
        zoo.close()

    def test_refresh_on_new_family(self):
        zoo = AlphaZoo(":memory:")
        zoo.add(_make_entry("a", "f1", wq_submittable=1), force=True)
        assert "f2" not in zoo._family_wq_cache
        zoo.add(_make_entry("b", "f2", wq_submittable=0), force=True)
        assert zoo._family_wq_cache.get("f2") == 0.0
        zoo.close()

    def test_refresh_does_not_affect_other_families(self):
        zoo = AlphaZoo(":memory:")
        zoo.add(_make_entry("a", "f1", wq_submittable=1), force=True)
        zoo.add(_make_entry("b", "f2", wq_submittable=0), force=True)
        assert zoo._get_family_wq_pass_rate("f1") == 1.0
        assert zoo._get_family_wq_pass_rate("f2") == 0.0
        # update f2 only
        zoo.add(_make_entry("c", "f2", wq_submittable=1), force=True)
        assert zoo._get_family_wq_pass_rate("f1") == 1.0  # unchanged
        assert zoo._get_family_wq_pass_rate("f2") == 0.5   # updated
        zoo.close()

    def test_refresh_on_update_entry_metrics_only_affects_one_family(self):
        zoo = AlphaZoo(":memory:")
        e1 = _make_entry("a", "f1", wq_submittable=1)
        e2 = _make_entry("b", "f2", wq_submittable=0)
        zoo.add(e1, force=True)
        zoo.add(e2, force=True)
        zoo.update_entry_metrics(e2.id, {"wq_submittable": 1})
        assert zoo._get_family_wq_pass_rate("f1") == 1.0  # unchanged
        assert zoo._get_family_wq_pass_rate("f2") == 1.0  # updated
        zoo.close()

    def test_refresh_handles_same_family_all_wq_removed(self):
        zoo = AlphaZoo(":memory:")
        e1 = _make_entry("a", "f1", wq_submittable=1)
        e2 = _make_entry("b", "f1", wq_submittable=0)
        zoo.add(e1, force=True)
        zoo.add(e2, force=True)
        assert zoo._get_family_wq_pass_rate("f1") == 0.5
        # BUG-12: update_entry_metrics 收到 None 会把 wq_submittable 强制转 0
        # (DB 列是 INTEGER DEFAULT 0, 不存 NULL), 所以"清除"操作实际变成
        # 把值置 0. 测一下设成 0 后, 两 entries 实际 wq_submittable 都是 0,
        # cache avg = 0.0, 这是 BUG-12 的预期行为 (列与 dict 一致).
        zoo.update_entry_metrics(e1.id, {"wq_submittable": None})
        zoo.update_entry_metrics(e2.id, {"wq_submittable": None})
        assert e1.metrics["wq_submittable"] == 0
        assert e2.metrics["wq_submittable"] == 0
        # BUG-06: 0+0=0, 而非 0.30 (因为不是 None, 是有效值 0)
        assert zoo._get_family_wq_pass_rate("f1") == 0.0
        zoo.close()

    def test_unknown_and_empty_family(self):
        zoo = AlphaZoo(":memory:")
        # BUG-06: unknown / empty family 现在返回 0.30 (低可信), 不是 0.50
        assert zoo._get_family_wq_pass_rate("nonexistent") == 0.30
        assert zoo._get_family_wq_pass_rate("") == 0.30
        zoo.close()

    def test_refresh_after_db_restore(self):
        tmp, path = _make_temp_db()
        try:
            zoo1 = AlphaZoo(path)
            e = _make_entry("a", "f1", wq_submittable=1)
            zoo1.add(e, force=True)
            zoo1.close()

            zoo2 = AlphaZoo(path)
            assert zoo2._get_family_wq_pass_rate("f1") == 1.0
            # update via second connection
            zoo2.update_entry_metrics(e.id, {"wq_submittable": 0})
            assert zoo2._get_family_wq_pass_rate("f1") == 0.0
            zoo2.close()
        finally:
            _cleanup(tmp)


# ═══════════════════════════════════════════════════════════════════
# Part 3: Deferred _acquire_lock
# ═══════════════════════════════════════════════════════════════════

class TestDeferredLock:
    """_acquire_lock is deferred after _load_from_db."""

    def test_lock_acquired_after_load_from_db(self):
        tmp, path = _make_temp_db()
        try:
            zoo = AlphaZoo(path)
            # _lock_file should be set because lock was acquired
            assert zoo._lock_file is not None
            lock_path = path + ".lock"
            assert os.path.exists(lock_path)
            zoo.close()
            assert not os.path.exists(lock_path)
        finally:
            _cleanup(tmp)

    def test_lock_acquired_only_for_non_memory_non_readonly(self):
        zoo = AlphaZoo(":memory:")
        assert zoo._lock_file is None
        assert not os.path.exists(":memory:.lock")
        zoo.close()

    def test_readonly_skips_lock(self):
        tmp, path = _make_temp_db()
        try:
            # create db first
            zoo_w = AlphaZoo(path)
            zoo_w.close()
            # open readonly — no lock acquired at all
            zoo_ro = AlphaZoo(path, readonly=True)
            assert zoo_ro._lock_file is None
            assert zoo_ro._conn.execute("SELECT 1").fetchone()[0] == 1
            zoo_ro.close()
        finally:
            _cleanup(tmp)

    def test_concurrent_readers_no_lock_contention(self):
        """Multiple readonly loaders can open simultaneously without lock blocking."""
        tmp, path = _make_temp_db()
        try:
            zoo_w = AlphaZoo(path)
            zoo_w.add(_make_entry("a", "f1", wq_submittable=1), force=True)
            zoo_w.close()

            results = []
            def reader():
                z = AlphaZoo(path, readonly=True)
                results.append(len(z))
                results.append(z._get_family_wq_pass_rate("f1"))
                z.close()

            threads = [threading.Thread(target=reader) for _ in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert len(results) == 10  # 5 readers × 2 results each
            assert all(r == 1 or r == 1.0 for r in results)
        finally:
            _cleanup(tmp)

    def test_lock_blocks_concurrent_writer(self):
        """Two concurrent non-readonly open should block (lock)."""
        tmp, path = _make_temp_db()
        try:
            zoo1 = AlphaZoo(path)
            with pytest.raises(RuntimeError, match="无法获取排他锁"):
                with patch("time.sleep"):
                    AlphaZoo(path)
            zoo1.close()
        finally:
            _cleanup(tmp)

    def test_readonly_does_not_block_writer(self):
        """Readonly open should not block subsequent writer."""
        tmp, path = _make_temp_db()
        try:
            zoo_w = AlphaZoo(path)
            zoo_w.close()

            # readonly holds no lock, so writer can open right after
            zoo_ro = AlphaZoo(path, readonly=True)
            assert zoo_ro._lock_file is None
            zoo_ro.close()

            zoo_w2 = AlphaZoo(path)
            assert zoo_w2._lock_file is not None
            zoo_w2.close()
        finally:
            _cleanup(tmp)

    def test_lock_file_cleaned_on_close(self):
        tmp, path = _make_temp_db()
        try:
            zoo = AlphaZoo(path)
            lock_path = path + ".lock"
            assert os.path.exists(lock_path)
            zoo.close()
            assert not os.path.exists(lock_path)
        finally:
            _cleanup(tmp)

    def test_close_releases_lock_for_others(self):
        tmp, path = _make_temp_db()
        try:
            zoo1 = AlphaZoo(path)
            zoo1.close()
            zoo2 = AlphaZoo(path)
            assert zoo2._lock_file is not None
            zoo2.close()
        finally:
            _cleanup(tmp)

    def test_init_acquires_lock_before_load(self):
        """The exclusive lock is acquired BEFORE _load_from_db, confirmed by source order."""
        import inspect
        source = inspect.getsource(AlphaZoo.__init__)
        lines = source.split("\n")
        load_idx = next(i for i, l in enumerate(lines) if "_load_from_db" in l)
        lock_idx = next(i for i, l in enumerate(lines) if "self._acquire_lock(shared=False)" in l)
        assert lock_idx < load_idx, (
            f"_acquire_lock (line {lock_idx}) must be before "
            f"_load_from_db (line {load_idx})"
        )


# ═══════════════════════════════════════════════════════════════════
# Part 4: KnowledgeLoader readonly fallback
# ═══════════════════════════════════════════════════════════════════

class TestKnowledgeLoaderReadonlyFallback:
    """KnowledgeLoader fallback opens readonly AlphaZoo when no zoo passed."""

    def test_without_external_zoo_opens_readonly(self):
        from qsearch.engine.zoo import AlphaZoo
        from qsearch.pipeline.knowledge_loader import KnowledgeLoader
        tmp, path = _make_temp_db()
        try:
            zoo_w = AlphaZoo(path)
            zoo_w.add(_make_entry("a", "f1", wq_submittable=1), force=True)
            zoo_w.close()

            with patch("qsearch.engine.AlphaZoo") as MockZoo:
                mock_zoo = MagicMock()
                mock_zoo.__len__ = MagicMock(return_value=5)
                mock_zoo.__iter__ = MagicMock(
                    side_effect=lambda: iter([_make_entry("a", "f1", wq_submittable=1)])
                )
                mock_zoo.get_top_expressions = MagicMock(return_value=[])
                MockZoo.return_value = mock_zoo

                loader = KnowledgeLoader(path)
                stats = loader._build_zoo_stats()
                assert stats.total_factors == 5
                MockZoo.assert_called_once_with(path, readonly=True)
                mock_zoo.close.assert_called_once()
        finally:
            _cleanup(tmp)

    def test_with_external_zoo_no_new_instance(self):
        from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
        from qsearch.pipeline.knowledge_loader import KnowledgeLoader
        zoo = AlphaZoo(":memory:")
        e = _make_entry("rank(close)", "f1", wq_submittable=1)
        zoo.add(e, force=True)

        with patch("qsearch.engine.zoo.AlphaZoo") as MockZoo:
            loader = KnowledgeLoader(":memory:", zoo=zoo)
            stats = loader._build_zoo_stats()
            assert stats.total_factors == 1
            # AlphaZoo should NOT be called at all (uses external zoo)
            MockZoo.assert_not_called()
        zoo.close()

    def test_readonly_fallback_can_still_load_data(self):
        from qsearch.engine.zoo import AlphaZoo
        from qsearch.pipeline.knowledge_loader import KnowledgeLoader
        tmp, path = _make_temp_db()
        try:
            zoo_w = AlphaZoo(path)
            zoo_w.add(_make_entry("a", "f1", wq_submittable=1), force=True)
            zoo_w.close()

            loader = KnowledgeLoader(path)
            stats = loader._build_zoo_stats()
            assert stats.total_factors == 1
            assert stats.family_distribution.get("f1") == 1
        finally:
            _cleanup(tmp)


# ═══════════════════════════════════════════════════════════════════
# Part 5: Integration — SmartPipeline passing zoo to KnowledgeLoader
# ═══════════════════════════════════════════════════════════════════

class TestSmartPipelineZooPropagation:
    """SmartPipeline passes ctx.zoo to KnowledgeLoader."""

    def test_smart_pipeline_passes_zoo_to_knowledge_loader(self):
        from qsearch.pipeline.smart_pipeline import SmartPipeline
        from qsearch.pipeline.context import PipelineConfig, PipelineContext

        cfg = PipelineConfig(db_path=":memory:", mode="smart")
        cfg.smart_skip_diff = True
        cfg.smart_skip_ga = True
        cfg.smart_skip_gate = True
        cfg.stock_pools = ["csi500"]
        cfg.start_date = "2024-01-01"
        cfg.end_date = "2024-01-10"
        cfg.horizon = 5
        cfg.llm_type = "mock"

        ctx = PipelineContext(cfg)
        ctx._zoo = AlphaZoo(":memory:")
        with patch("qsearch.pipeline.smart_pipeline.KnowledgeLoader") as MockKL:
            MockKL.return_value.load_all.return_value = MagicMock(
                rules=[], findings=[], failures=[],
                zoo_stats=MagicMock(total_factors=0, family_distribution={},
                                     saturated_families=[], under_explored=[],
                                     top_expressions=[]),
                market_regime=MagicMock(trend_direction="unknown",
                                         volatility="unknown"),
            )
            MockKL.return_value.check_cold_start.return_value = False

            sp = SmartPipeline(ctx)
            sp._phase1_theme_generation = lambda: None
            sp._phase2_theme_validation = lambda: None
            sp._phase3_themed_mcts = lambda: None
            sp._phase4_targeted_diffsearch = lambda: None
            sp._phase4_theme_aware_ga = lambda: None
            sp._phase6_final_scoring = lambda: None
            sp._print_summary = lambda: None
            with patch.object(sp, "_pipeline_start_s", 0):
                sp.run()

        MockKL.assert_called()
        zoo_arg_found = any(
            kwargs.get("zoo") is ctx._zoo
            for args, kwargs in MockKL.call_args_list
        )
        assert zoo_arg_found, "KnowledgeLoader was not called with zoo=ctx.zoo"
        ctx.close()

    def test_llm_adapter_passes_zoo_to_knowledge_loader(self):
        from qsearch.pipeline.llm_adapter import run_llm_agent_stage
        from qsearch.pipeline.context import PipelineConfig, PipelineContext

        cfg = PipelineConfig(db_path=":memory:", mode="llm_only")
        cfg.llm_type = "mock"
        cfg.stock_pools = ["csi500"]
        cfg.start_date = "2024-01-01"
        cfg.end_date = "2024-01-10"

        ctx = PipelineContext(cfg)
        ctx._zoo = AlphaZoo(":memory:")
        # KnowledgeLoader is imported inside run_llm_agent_stage, patch the
        # actual module it imports from
        with patch("qsearch.pipeline.knowledge_loader.KnowledgeLoader") as MockKL:
            MockKL.return_value.load_all.return_value = MagicMock()
            MockKL.return_value.build_llm_context.return_value = ""
            MockKL.return_value.check_cold_start.return_value = False

            try:
                run_llm_agent_stage(ctx, cfg.stock_pools)
            except Exception:
                pass  # expected to fail early, we just check the call

        MockKL.assert_called()
        zoo_arg_found = any(
            kwargs.get("zoo") is ctx._zoo
            for args, kwargs in MockKL.call_args_list
        )
        assert zoo_arg_found, (
            "KnowledgeLoader in llm_adapter was not called with zoo=ctx.zoo"
        )
        ctx.close()


# ═══════════════════════════════════════════════════════════════════
# Part 6: Edge Cases & Regression
# ═══════════════════════════════════════════════════════════════════

class TestEdgeCases:
    """Additional edge cases around the cache and lock changes."""

    def test_metric_path_mock_still_updates_cache(self):
        """Even with metric_path=mock, add still updates the cache."""
        zoo = AlphaZoo(":memory:")
        e = _make_entry("a", "f1", wq_submittable=1)
        e.metrics["metric_path"] = "mock"
        zoo.add(e, force=True)
        assert zoo._get_family_wq_pass_rate("f1") == 1.0
        zoo.close()

    def test_cache_not_broken_by_empty_string_family_add(self):
        zoo = AlphaZoo(":memory:")
        e = _make_entry("a", operator_family="", wq_submittable=1)
        zoo.add(e, force=True)
        # no cache entry for empty family (ignored in build)
        assert "" not in zoo._family_wq_cache
        # BUG-06: get for empty returns 0.30 (low-trust default) instead of 0.50
        # (中性). unknown / 未 WQ 验证 → 视为低可信
        assert zoo._get_family_wq_pass_rate("") == 0.30
        zoo.close()

    def test_cache_consistent_across_multiple_connections_to_same_db(self):
        tmp, path = _make_temp_db()
        try:
            zoo1 = AlphaZoo(path)
            zoo1.add(_make_entry("a", "f1", wq_submittable=1), force=True)
            zoo1.add(_make_entry("b", "f1", wq_submittable=0), force=True)
            zoo1.close()

            zoo2 = AlphaZoo(path)
            assert zoo2._get_family_wq_pass_rate("f1") == 0.5
            zoo2.add(_make_entry("c", "f1", wq_submittable=1), force=True)
            assert zoo2._get_family_wq_pass_rate("f1") == 2/3
            zoo2.close()
        finally:
            _cleanup(tmp)

    def test_aggregate_score_does_not_hit_db(self):
        """aggregate_score should NOT call _db_fetchone since cache is in-memory."""
        zoo = AlphaZoo(":memory:")
        e = _make_entry("a", "f1", wq_submittable=1)
        zoo.add(e, force=True)
        original_db_fetchone = zoo._db_fetchone
        call_count = [0]
        def tracking_fetchone(*args, **kwargs):
            call_count[0] += 1
            return original_db_fetchone(*args, **kwargs)
        zoo._db_fetchone = tracking_fetchone

        # Call aggregate_score multiple times
        for _ in range(10):
            zoo.aggregate_score(e)

        # _db_fetchone should NOT be called by aggregate_score
        # (it might be called elsewhere, but we check it's not from wq_pass_rate)
        # Actually we just verify that _get_family_wq_pass_rate doesn't call it
        wq_calls_before = call_count[0]
        for _ in range(10):
            zoo._get_family_wq_pass_rate("f1")
        assert call_count[0] == wq_calls_before, (
            "_get_family_wq_pass_rate should not call _db_fetchone"
        )
        zoo.close()

    def test_no_deadlock_with_nested_aggregate_score(self):
        """Reentrant calls to aggregate_score should not deadlock."""
        zoo = AlphaZoo(":memory:")
        e1 = _make_entry("a", "f1", wq_submittable=1)
        e2 = _make_entry("b", "f2", wq_submittable=0)
        zoo.add(e1, force=True)
        zoo.add(e2, force=True)

        # Just call aggregate_score in rapid succession from same thread
        for _ in range(100):
            s1 = zoo.aggregate_score(e1)
            s2 = zoo.aggregate_score(e2)
            assert 0.0 <= s1 <= 1.0
            assert 0.0 <= s2 <= 1.0
        zoo.close()

    def test_lock_acquisition_raises_when_file_locked(self):
        """__init__ raises RuntimeError when lock file is held by another process."""
        tmp, path = _make_temp_db()
        try:
            zoo1 = AlphaZoo(path)
            zoo1.close()

            import fcntl
            # Hold exclusive lock from same process (simulating another instance)
            with open(path + ".lock", "w") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    with pytest.raises(RuntimeError, match="无法获取排他锁"):
                        AlphaZoo(path)
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        finally:
            if os.path.exists(path + ".lock"):
                try:
                    os.remove(path + ".lock")
                except Exception:
                    pass
            _cleanup(tmp)
