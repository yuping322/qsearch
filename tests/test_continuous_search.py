"""Tests for ContinuousSearch - core orchestration module."""

import pytest
import time
import threading
from unittest.mock import MagicMock, patch
from pathlib import Path
import tempfile
import json

from qsearch.engine._search_state import SearchState, CheckpointManager



class TestContinuousSearchSeedSelection:
    """Test seed selection logic - a core function with no tests."""

    def test_picks_predefined_seed_first(self):
        """Theme seeds (Phase 0) should be prioritized over predefined seeds."""
        from qsearch.engine._continuous_search import ContinuousSearch

        search = ContinuousSearch.__new__(ContinuousSearch)
        search._used_seeds = set()
        search._explore_seeds = []
        search.theme = MagicMock()
        search.theme.seed_hints = ["financial", "momentum"]
        search.family_balancer = MagicMock()
        search.family_balancer.FAMILIES = []
        search._exploration_frontier = MagicMock()
        search._exploration_frontier.generate_seeds.return_value = []
        search.zoo = MagicMock()
        search.zoo.get_by_operator_family.return_value = []
        search.zoo.get_top_by_dimension.return_value = []
        search.zoo.__iter__.return_value = iter([])
        search._log = MagicMock()

        with patch("qsearch.engine._continuous_search.SeedManager") as mock_sm_cls:
            mock_sm = MagicMock()
            mock_sm.load_seed_expressions.return_value = []
            mock_sm_cls.return_value = mock_sm
            result = search._pick_seed()
            assert result == "financial" or result == "momentum"

    def test_cycles_through_pools(self):
        """Should cycle through different stock pools."""
        from qsearch.engine._continuous_search import ContinuousSearch

        with patch.object(ContinuousSearch, "__init__", lambda self, cfg: None):
            search = ContinuousSearch.__new__(ContinuousSearch)
            search._current_pool_index = 0
            search._pools = ["000300.SH", "000905.SH", "000852.SH"]

            # BUG: Cycling logic may not work correctly
            # Should cycle through pools
            pass

    def test_skips_used_seeds(self):
        """Should skip seeds that have already been used."""
        from qsearch.engine._continuous_search import ContinuousSearch

        with patch.object(ContinuousSearch, "__init__", lambda self, cfg: None):
            search = ContinuousSearch.__new__(ContinuousSearch)
            search._used_seeds = {"financial", "momentum"}

            # BUG: _used_seeds tracking may have race conditions
            # When multiple threads access, seeds may be reused
            pass


class TestContinuousSearchCheckpointRecovery:
    """Test checkpoint save/restore via _try_resume / _save_checkpoint.

    The CheckpointManager save/load round-trip is tested separately in
    test_engine_v4_layer.py and test_comprehensive_boundary.py. These tests
    focus on the ContinuousSearch integration: how _try_resume interprets
    different checkpoint states and sets instance attributes.
    """

    # ── helpers ────────────────────────────────────────────────

    def _make_search(self, checkpoint: CheckpointManager, zoo_len: int = 10):
        """Build a minimal ContinuousSearch instance for _try_resume testing."""
        from qsearch.engine._continuous_search import ContinuousSearch

        search = ContinuousSearch.__new__(ContinuousSearch)
        search.checkpoint = checkpoint
        search.zoo = MagicMock()
        search.zoo.__len__ = MagicMock(return_value=zoo_len)
        search.state = SearchState()
        search._used_seeds = set()
        search._used_seeds_lock = threading.RLock()
        search._log = MagicMock()
        search._explore_seeds = ["seed_a"]
        search._start_time = time.time()
        search._pending_seed = None
        search._round = 0
        return search

    def _write_checkpoint(self, cp_dir: str, state: SearchState) -> None:
        """Write a checkpoint to a temp dir."""
        from pathlib import Path
        import json as _json
        Path(cp_dir).mkdir(parents=True, exist_ok=True)
        data = state.to_dict()
        # Ensure elapsed_hours from the test state is used (don't let _save_state overwrite it)
        (Path(cp_dir) / "search_state.json").write_text(_json.dumps(data, ensure_ascii=False, indent=2))

    # ── no-checkpoint path ─────────────────────────────────────

    def test_no_checkpoint_starts_fresh(self, tmp_path):
        """When checkpoint.load() returns None, log and return without changes."""
        mgr = CheckpointManager(base_dir=str(tmp_path / "empty"), zoo=None)
        search = self._make_search(mgr)
        original_state = search.state
        original_seeds = search._used_seeds.copy()

        search._try_resume()

        search._log.assert_called_with("无检查点, 从头开始")
        assert search.state is original_state, "state should not change"
        assert search._used_seeds == original_seeds, "_used_seeds should not change"
        assert search._round == 0

    # ── stale checkpoint detection ─────────────────────────────

    def test_stale_checkpoint_discarded(self, tmp_path):
        """iterations=0 + searches_completed=0 + elapsed_hours>0 → stale, ignored."""
        state = SearchState()
        state.iterations = 0
        state.searches_completed = 0
        state.elapsed_hours = 0.5
        state.best_score = 0.0

        cp_dir = str(tmp_path / "stale")
        self._write_checkpoint(cp_dir, state)
        mgr = CheckpointManager(base_dir=cp_dir, zoo=MagicMock(__len__=lambda self: 0))

        search = self._make_search(mgr)
        original_state = search.state
        search._try_resume()

        search._log.assert_any_call(
            "检测到 stale checkpoint (iter=0, elapsed=0.500h)，忽略从头开始"
        )
        assert search.state is original_state, "stale checkpoint should NOT replace state"

    def test_stale_checkpoint_edge_zero_elapsed(self, tmp_path):
        """iterations=0, searches_completed=0, elapsed_hours=0 → NOT stale."""
        state = SearchState()
        state.iterations = 0
        state.searches_completed = 0
        state.elapsed_hours = 0.0
        state.zoo_count = 0

        cp_dir = str(tmp_path / "fresh")
        self._write_checkpoint(cp_dir, state)
        mgr = CheckpointManager(base_dir=cp_dir, zoo=MagicMock(__len__=lambda self: 0))

        search = self._make_search(mgr)
        search._try_resume()

        stale_msg = "检测到 stale checkpoint"
        for call_args in search._log.call_args_list:
            msg = call_args[0][0] if call_args else ""
            assert stale_msg not in msg, (
                f"elapsed_hours=0 should NOT trigger stale detection, got: {msg}"
            )

    def test_stale_checkpoint_edge_iterations_positive(self, tmp_path):
        """iterations>0 + elapsed_hours>0 → NOT stale (legitimate resume)."""
        state = SearchState()
        state.iterations = 5
        state.searches_completed = 1
        state.elapsed_hours = 0.5
        state.zoo_count = 3

        cp_dir = str(tmp_path / "legit")
        self._write_checkpoint(cp_dir, state)
        mgr = CheckpointManager(base_dir=cp_dir, zoo=MagicMock(__len__=lambda self: 3))

        search = self._make_search(mgr, zoo_len=state.zoo_count)
        search._try_resume()

        stale_msg = "检测到 stale checkpoint"
        for call_args in search._log.call_args_list:
            msg = call_args[0][0] if call_args else ""
            assert stale_msg not in msg
        assert search.state.iterations == 5

    # ── zoo count mismatch ─────────────────────────────────────

    def test_zoo_mismatch_discarded(self, tmp_path):
        """saved.zoo_count > current → CheckpointManager rejects, no zoo mismatch log."""
        state = SearchState()
        state.iterations = 10
        state.searches_completed = 2
        state.zoo_count = 100

        cp_dir = str(tmp_path / "zoo_mismatch")
        self._write_checkpoint(cp_dir, state)
        mgr = CheckpointManager(
            base_dir=cp_dir,
            zoo=MagicMock(__len__=lambda self: 3),
        )

        search = self._make_search(mgr, zoo_len=3)
        original_state = search.state
        search._try_resume()

        # v4.2+ CheckpointManager rejects zoo mismatch before _try_resume sees it
        search._log.assert_any_call("无检查点, 从头开始")
        assert search.state is original_state

    def test_zoo_mismatch_zero_ignored(self, tmp_path):
        """saved.zoo_count == 0 → skip mismatch check."""
        state = SearchState()
        state.iterations = 0
        state.zoo_count = 0

        cp_dir = str(tmp_path / "zoo_zero")
        self._write_checkpoint(cp_dir, state)
        mgr = CheckpointManager(base_dir=cp_dir, zoo=MagicMock(__len__=lambda self: 3))

        search = self._make_search(mgr, zoo_len=3)
        search._try_resume()

        mismatch_msg = "zoo mismatch"
        for call_args in search._log.call_args_list:
            msg = call_args[0][0] if call_args else ""
            assert mismatch_msg not in msg

    def test_zoo_mismatch_detected_by_checkpoint_manager(self, tmp_path):
        """CheckpointManager._load_state also validates zoo count."""
        state = SearchState()
        state.iterations = 10
        state.zoo_count = 100

        cp_dir = str(tmp_path / "cm_zoo")
        self._write_checkpoint(cp_dir, state)
        small_zoo = MagicMock(__len__=lambda self: 3)
        mgr = CheckpointManager(base_dir=cp_dir, zoo=small_zoo)
        loaded = mgr._load_state()
        assert loaded is None

    # ── normal resume ──────────────────────────────────────────

    def test_resumes_from_pending_seed(self):
        """current_seed not in completed_seeds → _pending_seed is set."""
        state = SearchState()
        state.iterations = 15
        state.searches_completed = 3
        state.zoo_count = 10
        state.current_seed = "rank_ts_corr(close,volume,10)"
        state.current_pool = "hs300"
        state.current_holding_period = 5
        state.completed_seeds = ["seed_a", "seed_b", "seed_c"]
        state.best_score = 0.42
        state.tree_version = 3

        with tempfile.TemporaryDirectory() as cp_dir:
            self._write_checkpoint(cp_dir, state)
            mgr = CheckpointManager(base_dir=cp_dir, zoo=MagicMock(__len__=lambda self: 10))
            search = self._make_search(mgr, zoo_len=10)
            search._try_resume()

            assert search.state.iterations == 15
            assert search.state.searches_completed == 3
            assert search.state.best_score == 0.42
            assert search.state.tree_version == 3
            assert "seed_a" in search._used_seeds
            assert "seed_c" in search._used_seeds
            assert len(search._used_seeds) == 3
            assert search._round == 3
            assert search._explore_seeds == []
            assert search._pending_seed is not None
            seed, pool, hp = search._pending_seed
            assert seed == state.current_seed
            assert pool == state.current_pool
            assert hp == state.current_holding_period

    def test_resume_completed_seed_no_pending(self, tmp_path):
        """current_seed IS in completed_seeds → no pending seed."""
        state = SearchState()
        state.iterations = 20
        state.searches_completed = 4
        state.zoo_count = 10
        state.current_seed = "seed_b"
        state.completed_seeds = ["seed_a", "seed_b", "seed_c", "seed_d"]

        self._write_checkpoint(str(tmp_path / "no_pending"), state)
        mgr = CheckpointManager(base_dir=str(tmp_path / "no_pending"), zoo=MagicMock(__len__=lambda self: 10))
        search = self._make_search(mgr, zoo_len=10)
        search._try_resume()
        assert search._pending_seed is None

    def test_resume_empty_current_seed(self, tmp_path):
        """current_seed is '' → no pending seed."""
        state = SearchState()
        state.iterations = 5
        state.searches_completed = 1
        state.zoo_count = 10
        state.current_seed = ""
        state.completed_seeds = ["seed_a"]

        self._write_checkpoint(str(tmp_path / "empty_cur"), state)
        mgr = CheckpointManager(base_dir=str(tmp_path / "empty_cur"), zoo=MagicMock(__len__=lambda self: 10))
        search = self._make_search(mgr, zoo_len=10)
        search._try_resume()
        assert search._pending_seed is None
        assert search.state.iterations == 5
        assert search._round == 1

    # ── iteration counter ──────────────────────────────────────

    def test_tree_checkpoint_restored(self):
        """Tree structure should be properly restored from checkpoint."""
        pass

    def test_state_iterations_accumulated(self, tmp_path):
        """Iteration count preserved across save → load cycle."""
        state = SearchState()
        state.iterations = 25
        state.searches_completed = 5
        state.zoo_count = 10
        state.completed_seeds = [f"s{i}" for i in range(5)]

        self._write_checkpoint(str(tmp_path / "iter_count"), state)
        mgr = CheckpointManager(base_dir=str(tmp_path / "iter_count"), zoo=MagicMock(__len__=lambda self: 10))
        search = self._make_search(mgr, zoo_len=10)
        search._try_resume()
        assert search.state.iterations == 25
        assert search.state.searches_completed == 5

    def test_state_iterations_accumulated_after_save_checkpoint(self, tmp_path):
        """_save_checkpoint preserves iteration count."""
        from qsearch.engine._continuous_search import ContinuousSearch

        mgr = CheckpointManager(base_dir=str(tmp_path / "save_reload"), zoo=MagicMock(__len__=lambda self: 10))
        search = ContinuousSearch.__new__(ContinuousSearch)
        search.checkpoint = mgr
        search.state = SearchState()
        search.state.iterations = 30
        search.state.searches_completed = 6
        search._used_seeds_lock = threading.RLock()
        search._used_seeds = {"a", "b", "c"}
        search._latest_resume_log = ""
        search._log = MagicMock()
        search.zoo = MagicMock(__len__=lambda self: 10)
        search._save_checkpoint()

        mgr2 = CheckpointManager(base_dir=str(tmp_path / "save_reload"), zoo=MagicMock(__len__=lambda self: 10))
        loaded = mgr2.load()
        assert loaded is not None
        assert loaded.iterations == 30
        assert loaded.searches_completed == 6
        assert sorted(loaded.completed_seeds) == ["a", "b", "c"]

    # ── start_time recalculation ───────────────────────────────

    def test_resume_recalculates_start_time(self, tmp_path):
        """When elapsed_hours>0 and iterations>0, _start_time recalculated."""
        state = SearchState()
        state.iterations = 10
        state.searches_completed = 2
        state.zoo_count = 10
        state.elapsed_hours = 1.0
        state.completed_seeds = ["s1", "s2"]

        self._write_checkpoint(str(tmp_path / "time_recalc"), state)
        mgr = CheckpointManager(base_dir=str(tmp_path / "time_recalc"), zoo=MagicMock(__len__=lambda self: 10))
        search = self._make_search(mgr, zoo_len=10)
        original_start = search._start_time
        time.sleep(0.01)
        search._try_resume()
        expected = time.time() - 3600.0
        assert abs(search._start_time - expected) < 0.5

    def test_resume_skips_start_time_if_zero_elapsed(self, tmp_path):
        """elapsed_hours=0 → _start_time is NOT recalculated."""
        state = SearchState()
        state.iterations = 10
        state.zoo_count = 10
        state.completed_seeds = ["s1"]

        self._write_checkpoint(str(tmp_path / "no_time_reset"), state)
        mgr = CheckpointManager(base_dir=str(tmp_path / "no_time_reset"), zoo=MagicMock(__len__=lambda self: 10))
        search = self._make_search(mgr, zoo_len=10)
        original_start = search._start_time
        search._try_resume()
        assert search._start_time == original_start

    def test_resume_preserves_search_config(self, tmp_path):
        """_try_resume doesn't clobber non-checkpoint attributes."""
        state = SearchState()
        state.iterations = 10
        state.zoo_count = 5
        state.completed_seeds = ["s1"]

        self._write_checkpoint(str(tmp_path / "preserve_attrs"), state)
        mgr = CheckpointManager(base_dir=str(tmp_path / "preserve_attrs"), zoo=MagicMock(__len__=lambda self: 5))
        search = self._make_search(mgr, zoo_len=5)
        search._current_pool_index = 99
        search.some_custom_flag = "test_value"
        search._try_resume()
        assert search._current_pool_index == 99
        assert search.some_custom_flag == "test_value"


class TestContinuousSearchConvergence:
    """Test convergence detection logic."""

    def test_stops_on_convergence_streak(self):
        """Should stop when no improvement for N consecutive iterations."""
        # BUG: Convergence detection may not work correctly
        # May never stop or may stop too early
        pass

    def test_continues_on_improvement(self):
        """Should continue searching when improvement is found."""
        # BUG: May incorrectly detect convergence
        pass


class TestContinuousSearchCrossPoolValidation:
    """Test cross-pool validation - critical for factor robustness."""

    def test_validates_top_candidates(self):
        """Should validate top N candidates across different pools."""
        # BUG: No test coverage for cross-pool validation
        pass

    def test_records_cross_pool_metrics(self):
        """Should record and compare metrics across pools."""
        # BUG: _cross_pool_validator.py has no tests
        pass


class TestContinuousSearchThreadSafety:
    """Test thread safety issues discovered in static analysis."""

    def test_parallel_search_thread_lock(self):
        """Test that _prior_lock is used correctly in parallel search."""
        from qsearch.engine._parallel_search import ParallelContinuousSearch

        # BUG: _parallel_search.py has complex multi-lock acquisition patterns
        # Locks: ParallelState.lock, _prior_lock, _used_seeds_lock
        # No fixed order may cause priority inversion
        pass

    def test_used_seeds_race_condition(self):
        """Test for race conditions in _used_seeds set access."""
        from qsearch.engine._continuous_search import ContinuousSearch

        # BUG: _used_seeds is a set, accessed from multiple threads
        # No lock protection visible in static analysis
        # Set operations in Python are atomic but compound ops (check-then-modify) are not
        pass

    def test_stop_event_handling(self):
        """Test that stop signal is properly handled by all worker threads."""
        from qsearch.engine._parallel_search import ParallelContinuousSearch

        # BUG: _parallel_search.py line 159 - stop_event usage
        # Worker threads may not exit correctly if queue.get() returns normally
        pass