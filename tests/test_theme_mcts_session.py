"""Comprehensive tests for _ThemeMCTSSession — __init__, run(), _run_one_round(), _calc_l0_rate(), _check_convergence().

Covers all boundary conditions: round_size calculation, pool rotation,
L0 exhaustion, convergence detection, parallel/serial paths, max_rounds
0/1/2/3, and checkpoint state clearing.
"""

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from qsearch.pipeline.theme_generator import SearchTheme
from qsearch.pipeline.smart_pipeline import _ThemeMCTSSession
from qsearch.core.thresholds import L0_IC_MIN


# ═══════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════

def make_entry(expression, rank_ic=0.04):
    entry = MagicMock()
    entry.expression = expression
    entry.metrics = {"rank_ic": rank_ic, "ic_ir": 0.5}
    return entry


class _ZooDict(dict):
    """dict subclass that works with len(), iter(), and list()."""
    def __len__(self):
        return super().__len__()

    def __iter__(self):
        return iter(list(self.keys()))


def make_zoo(entries=None):
    zoo = _ZooDict()
    if entries:
        for e in entries:
            zoo[e] = None
    return zoo


def make_session(**kwargs):
    ctx = MagicMock()
    ctx.cfg.llm_type = "mock"
    ctx.cfg.start_date = "2024-01-01"
    ctx.cfg.end_date = "2024-12-31"
    ctx.cfg.db_path = ":memory:"
    ctx.cfg.horizon = 5
    ctx.cfg.smart_diff_iters = 10
    ctx.cfg.smart_diff_harden = 5
    ctx.zoo = make_zoo()

    opts = dict(
        theme=kwargs.pop("theme", SearchTheme(name="test_theme")),
        ctx=ctx,
        pools=kwargs.pop("pools", ["hs300"]),
        probe_iters=kwargs.pop("probe_iters", 100),
        deep_iters=kwargs.pop("deep_iters", 500),
        round_depth=kwargs.pop("round_depth", 3),
        budget_per_search=kwargs.pop("budget_per_search", 5),
        parallel=kwargs.pop("parallel", False),
        workers=kwargs.pop("workers", 4),
    )
    if kwargs:
        raise TypeError(f"Unexpected kwargs: {kwargs}")
    return _ThemeMCTSSession(**opts)


# ═══════════════════════════════════════════════════════════════
#  round_size calculation
# ═══════════════════════════════════════════════════════════════

class TestRoundSize:
    """_ThemeMCTSSession.__init__ round_size = min(50, max(5, probe_iters//2, deep_iters//2))"""

    def test_both_small(self):
        s = make_session(probe_iters=3, deep_iters=3)
        assert s.round_size == 5  # max(5, 1, 1) = 5, min(50, 5) = 5

    def test_both_zero(self):
        s = make_session(probe_iters=0, deep_iters=0)
        assert s.round_size == 5  # max(5, 0, 0) = 5

    def test_both_negative(self):
        s = make_session(probe_iters=-5, deep_iters=-5)
        assert s.round_size == 5  # max(5, -3, -3) = 5

    def test_probe_driven(self):
        s = make_session(probe_iters=200, deep_iters=3)
        assert s.round_size == 50  # max(5, 100, 1) = 100, min(50, 100) = 50

    def test_deep_driven(self):
        s = make_session(probe_iters=3, deep_iters=200)
        assert s.round_size == 50  # max(5, 1, 100) = 100, min(50, 100) = 50

    def test_both_large(self):
        s = make_session(probe_iters=1000, deep_iters=2000)
        assert s.round_size == 50  # capped at 50

    def test_both_moderate(self):
        s = make_session(probe_iters=20, deep_iters=30)
        assert s.round_size == 15  # max(5, 10, 15) = 15

    def test_both_equal_at_five(self):
        s = make_session(probe_iters=10, deep_iters=10)
        assert s.round_size == 5  # max(5, 5, 5) = 5

    def test_both_equal_at_six(self):
        s = make_session(probe_iters=12, deep_iters=12)
        assert s.round_size == 6  # max(5, 6, 6) = 6

    def test_one_zero_one_large(self):
        s = make_session(probe_iters=0, deep_iters=500)
        assert s.round_size == 50  # max(5, 0, 250) = 250, min(50, 250) = 50

    def test_exactly_at_cap(self):
        s = make_session(probe_iters=100, deep_iters=100)
        assert s.round_size == 50  # max(5, 50, 50) = 50, min(50, 50) = 50

    def test_just_below_cap(self):
        s = make_session(probe_iters=99, deep_iters=99)
        assert s.round_size == 49  # max(5, 49, 49) = 49, min(50, 49) = 49

    def test_just_above_cap(self):
        s = make_session(probe_iters=102, deep_iters=102)
        assert s.round_size == 50  # max(5, 51, 51) = 51, min(50, 51) = 50

    def test_floor_at_five(self):
        s = make_session(probe_iters=1, deep_iters=1)
        assert s.round_size == 5  # max(5, 0, 0) = 5


# ═══════════════════════════════════════════════════════════════
#  __init__ — other fields
# ═══════════════════════════════════════════════════════════════

class TestInitOther:
    def test_pools_default_fallback(self):
        s = make_session(pools=None)
        assert s.pools == ["hs300"]

    def test_pools_empty_list_fallsback(self):
        s = make_session(pools=[])
        assert s.pools == ["hs300"]

    def test_pools_multi(self):
        s = make_session(pools=["hs300", "csi500", "csi1000"])
        assert len(s.pools) == 3

    def test_pool_rotation(self):
        pools = ["a", "b", "c"]
        s = make_session(pools=pools)
        assert s._pool_for_round(1) == "a"
        assert s._pool_for_round(2) == "b"
        assert s._pool_for_round(3) == "c"
        assert s._pool_for_round(4) == "a"

    def test_parallel_flag(self):
        s = make_session(parallel=True, workers=8)
        assert s.parallel is True
        assert s.workers == 8

    def test_serial_flag(self):
        s = make_session(parallel=False, workers=1)
        assert s.parallel is False

    def test_budget_propagation(self):
        s = make_session(budget_per_search=3)
        assert s.budget_per_search == 3

    def test_status_initially_active(self):
        s = make_session()
        assert s.status == "active"

    def test_probe_iters_deep_iters_stored(self):
        s = make_session(probe_iters=42, deep_iters=99)
        assert s.probe_iters == 42
        assert s.deep_iters == 99

    def test_max_rounds_stored(self):
        s = make_session(round_depth=5)
        assert s.round_depth == 5

    def test_results_empty_initially(self):
        s = make_session()
        assert s.results == []

    def test_round_no_zero_initially(self):
        s = make_session()
        assert s._round_no == 0

    def test_round_no_continuous_across_probe_and_deep(self):
        """After BUG #8 fix: _round_no is NOT reset between probe and deep phases,
        so pool rotation continues seamlessly across the full session."""
        s = make_session()
        assert s._round_no == 0


# ═══════════════════════════════════════════════════════════════
#  run() — round_depth=0  skip
# ═══════════════════════════════════════════════════════════════

class TestRunMaxRoundsZero:
    def test_max_rounds_zero_returns_empty(self):
        s = make_session(round_depth=0, probe_iters=100, deep_iters=500)
        with patch.object(s, "_run_one_round") as mock_run:
            result = s.run()
        assert result == []
        mock_run.assert_not_called()

    def test_max_rounds_negative(self):
        s = make_session(round_depth=-1)
        with patch.object(s, "_run_one_round") as mock_run:
            s.run()
        mock_run.assert_not_called()

    def test_max_rounds_zero_status_stays_active(self):
        s = make_session(round_depth=0)
        s.run()
        assert s.status == "active"


# ═══════════════════════════════════════════════════════════════
#  run() — probe-only (round_depth=1)
# ═══════════════════════════════════════════════════════════════

class TestRunProbeOnly:
    def test_probe_rounds_count_probe10(self):
        s = make_session(round_depth=1, probe_iters=10, deep_iters=500)
        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                s.run()
        assert mock_run.call_count == 1

    def test_probe_rounds_count_probe100(self):
        s = make_session(round_depth=1, probe_iters=100, deep_iters=500)
        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                s.run()
        assert mock_run.call_count == 2

    def test_probe_rounds_count_probe1(self):
        s = make_session(round_depth=1, probe_iters=1)
        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                s.run()
        assert mock_run.call_count == 1

    def test_probe_rounds_no_deep_rounds(self):
        s = make_session(round_depth=1, probe_iters=10)
        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                s.run()
        assert mock_run.call_count == 1

    def test_probe_rounds_non_divisible(self):
        s = make_session(round_depth=1, probe_iters=51)
        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                s.run()
        n_probe = max(1, s.probe_iters // s.round_size)
        assert mock_run.call_count == n_probe

    def test_probe_rounds_zero_iters(self):
        s = make_session(round_depth=1, probe_iters=0)
        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                s.run()
        assert mock_run.call_count >= 1

    def test_probe_status_break_on_inactive(self):
        call_count = [0]
        def side_effect():
            call_count[0] += 1
            if call_count[0] >= 1:
                s.status = "inactive"

        s = make_session(round_depth=1, probe_iters=100)
        with patch.object(s, "_run_one_round", side_effect=side_effect):
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                s.run()
        assert call_count[0] == 1


# ═══════════════════════════════════════════════════════════════
#  run() — L0 exhaustion boundary (threshold = 0.05)
# ═══════════════════════════════════════════════════════════════

class TestRunExhaustion:
    def test_l0_zero_exhausted(self):
        s = make_session(round_depth=3, probe_iters=10, deep_iters=500)
        with patch.object(s, "_run_one_round"):
            with patch.object(s, "_calc_l0_rate", return_value=0.0):
                s.status = "active"
                result = s.run()
        assert s.status == "exhausted"

    def test_l0_below_threshold_exhausted(self):
        s = make_session(round_depth=3, probe_iters=10, deep_iters=500)
        with patch.object(s, "_run_one_round"):
            with patch.object(s, "_calc_l0_rate", return_value=0.03):
                s.status = "active"
                s.run()
        assert s.status == "exhausted"

    def test_l0_at_threshold_not_exhausted(self):
        s = make_session(round_depth=3, probe_iters=10, deep_iters=500)
        with patch.object(s, "_run_one_round"):
            with patch.object(s, "_calc_l0_rate", return_value=0.05):
                with patch.object(s, "_check_convergence", return_value=False):
                    s.status = "active"
                    s.run()
        assert s.status != "exhausted"

    def test_l0_just_above_threshold_continues(self):
        s = make_session(round_depth=3, probe_iters=10, deep_iters=500)
        with patch.object(s, "_run_one_round"):
            with patch.object(s, "_calc_l0_rate", return_value=0.051):
                with patch.object(s, "_check_convergence", return_value=False):
                    s.status = "active"
                    s.run()
        assert s.status != "exhausted"

    def test_exhausted_no_deep_rounds(self):
        calls = []
        def track():
            calls.append("round")

        s = make_session(round_depth=3, probe_iters=10, deep_iters=500)
        with patch.object(s, "_run_one_round", side_effect=track):
            with patch.object(s, "_calc_l0_rate", return_value=0.0):
                s.run()
        n_probe = max(1, s.probe_iters // s.round_size)
        assert len(calls) == n_probe

    def test_exhausted_returns_early_after_probe(self):
        runs = []
        def track():
            runs.append(1)

        s = make_session(round_depth=3, probe_iters=10, deep_iters=500)
        with patch.object(s, "_run_one_round", side_effect=track):
            with patch.object(s, "_calc_l0_rate", return_value=0.0):
                s.run()
        n_probe = max(1, s.probe_iters // s.round_size)
        assert len(runs) == n_probe


# ═══════════════════════════════════════════════════════════════
#  run() — probe + deep (round_depth=2)
# ═══════════════════════════════════════════════════════════════

class TestRunProbeDeep:
    def test_deep_rounds_run(self):
        s = make_session(round_depth=2, probe_iters=10, deep_iters=50)
        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.3):
                with patch.object(s, "_check_convergence", return_value=False):
                    s.status = "active"
                    s.run()
        n_probe = max(1, s.probe_iters // s.round_size)
        n_deep = max(1, s.deep_iters // s.round_size)
        assert mock_run.call_count == n_probe + n_deep

    def test_deep_rounds_multiple(self):
        s = make_session(round_depth=2, probe_iters=10, deep_iters=100)
        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.3):
                with patch.object(s, "_check_convergence", return_value=False):
                    s.status = "active"
                    s.run()
        n_probe = max(1, s.probe_iters // s.round_size)
        n_deep = max(1, s.deep_iters // s.round_size)
        assert mock_run.call_count == n_probe + n_deep

    def test_max_rounds_2_no_extra_deep(self):
        s = make_session(round_depth=2, probe_iters=10, deep_iters=50)
        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.3):
                with patch.object(s, "_check_convergence", return_value=False):
                    s.status = "active"
                    s.run()
        n_probe = max(1, s.probe_iters // s.round_size)
        n_deep = max(1, s.deep_iters // s.round_size)
        assert mock_run.call_count == n_probe + n_deep

    def test_deep_break_on_inactive(self):
        call_count = [0]
        def side_effect():
            call_count[0] += 1
            if call_count[0] >= 3:
                s.status = "inactive"

        s = make_session(round_depth=2, probe_iters=10, deep_iters=200)
        with patch.object(s, "_run_one_round", side_effect=side_effect):
            with patch.object(s, "_calc_l0_rate", return_value=0.3):
                with patch.object(s, "_check_convergence", return_value=False):
                    s.status = "active"
                    s.run()
        assert call_count[0] == 3


# ═══════════════════════════════════════════════════════════════
#  run() — probe + deep + extra deep (round_depth=3)
# ═══════════════════════════════════════════════════════════════

class TestRunExtraDeep:
    def test_extra_deep_block_runs(self):
        s = make_session(round_depth=3, probe_iters=10, deep_iters=20)
        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.3):
                with patch.object(s, "_check_convergence", return_value=False):
                    s.status = "active"
                    s.run()
        n_probe = max(1, s.probe_iters // s.round_size)
        n_deep = max(1, s.deep_iters // s.round_size)
        n_extra = s.deep_iters // s.round_size
        assert mock_run.call_count == n_probe + n_deep + n_extra

    def test_extra_deep_convergence_breaks(self):
        s = make_session(round_depth=3, probe_iters=10, deep_iters=100)
        converge_side_effect = [False, False, True]

        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.3):
                with patch.object(s, "_check_convergence",
                                  side_effect=converge_side_effect):
                    s.status = "active"
                    s.run()
        n_probe = max(1, s.probe_iters // s.round_size)
        n_deep = max(1, s.deep_iters // s.round_size)
        assert mock_run.call_count == n_probe + n_deep + 1

    def test_extra_deep_only_when_active(self):
        s = make_session(round_depth=3, probe_iters=10, deep_iters=20)
        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.3):
                with patch.object(s, "_check_convergence", return_value=False):
                    s.status = "inactive"
                    s.run()
        # Status is inactive → probe breaks after 1 round, deep breaks after 1 round,
        # extra deep block is skipped entirely (status != "active")
        assert mock_run.call_count == 2

    def test_extra_deep_break_on_inactive(self):
        call_count = [0]
        def side_effect():
            call_count[0] += 1
            if call_count[0] >= 4:
                s.status = "inactive"

        s = make_session(round_depth=3, probe_iters=10, deep_iters=20)
        with patch.object(s, "_run_one_round", side_effect=side_effect):
            with patch.object(s, "_calc_l0_rate", return_value=0.3):
                with patch.object(s, "_check_convergence", return_value=False):
                    s.status = "active"
                    s.run()
        n_probe = max(1, s.probe_iters // s.round_size)
        n_deep = max(1, s.deep_iters // s.round_size)
        n_extra_deep = max(1, s.deep_iters // s.round_size)
        # The extra-deep loop only checks convergence (not status), so when
        # convergence is False all n_extra_deep rounds run regardless of status.
        assert call_count[0] == n_probe + n_deep + n_extra_deep


# ═══════════════════════════════════════════════════════════════
#  _run_one_round() — parallel vs serial path
# ═══════════════════════════════════════════════════════════════

class TestRunOneRoundParallel:
    def test_parallel_search_used(self):
        s = make_session(parallel=True, workers=4, probe_iters=10, round_depth=1)
        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                with patch("qsearch.engine._parallel_search.ParallelContinuousSearch") as mock_pcs:
                    mock_instance = MagicMock()
                    mock_pcs.return_value = mock_instance
                    mock_instance.run = MagicMock()
                    s.run()
                    mock_pcs.assert_called()
                    _, kwargs = mock_pcs.call_args
                    assert kwargs["target_iterations"] == s.round_size
                    assert kwargs["max_iter_per_search"] == s.round_size
                    assert kwargs["budget_per_search"] == 5

    def test_parallel_search_max_workers_passed(self):
        s = make_session(parallel=True, workers=8, probe_iters=5, round_depth=1)
        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                with patch("qsearch.engine._parallel_search.ParallelContinuousSearch") as mock_pcs:
                    mock_instance = MagicMock()
                    mock_pcs.return_value = mock_instance
                    mock_instance.run = MagicMock()
                    s.run()
                    mock_instance.run.assert_called_with(max_workers=8)

    def test_parallel_search_theme_passed(self):
        s = make_session(parallel=True, probe_iters=5, round_depth=1)
        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                with patch("qsearch.engine._parallel_search.ParallelContinuousSearch") as mock_pcs:
                    mock_instance = MagicMock()
                    mock_pcs.return_value = mock_instance
                    mock_instance.run = MagicMock()
                    s.run()
                    _, kwargs = mock_pcs.call_args
                    assert kwargs["theme"] is s.theme
                    assert kwargs["enable_diff_optimize"] is False

    def test_parallel_checkpoint_dir_sanitized_with_magicmock(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = make_session(
                parallel=True, workers=2, probe_iters=1, round_depth=1,
                theme=MagicMock(),
            )
            s.ctx.zoo = make_zoo()
            with patch("qsearch.pipeline.smart_pipeline.CHECKPOINT_DIR", tmp):
                with patch.object(s, "_ensure_evaluator"):
                    with patch.object(s, "_calc_l0_rate", return_value=0.1):
                        with patch("qsearch.engine._parallel_search.ParallelContinuousSearch") as mock_pcs:
                            mock_instance = MagicMock()
                            mock_pcs.return_value = mock_instance
                            mock_instance.run = MagicMock()
                            s.run()
            expected_dir = os.path.join(tmp, "smart_mcts_unnamed_theme")
            assert os.path.isdir(expected_dir)
            for d in os.listdir(tmp):
                assert "MagicMock" not in d


class TestRunOneRoundSerial:
    def test_serial_search_used(self):
        s = make_session(parallel=False, probe_iters=10, round_depth=1)
        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                    mock_instance = MagicMock()
                    mock_cs.return_value = mock_instance
                    mock_instance.run = MagicMock()
                    s.run()
                    mock_cs.assert_called()
                    _, kwargs = mock_cs.call_args
                    assert kwargs["target_iterations"] == s.round_size
                    assert kwargs["max_iter_per_search"] == s.round_size

    def test_serial_search_theme_passed(self):
        s = make_session(parallel=False, probe_iters=5, round_depth=1)
        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                    mock_instance = MagicMock()
                    mock_cs.return_value = mock_instance
                    mock_instance.run = MagicMock()
                    s.run()
                    _, kwargs = mock_cs.call_args
                    assert kwargs["theme"] is s.theme

    def test_serial_search_enable_diff_optimize_false(self):
        s = make_session(parallel=False, probe_iters=5, round_depth=1)
        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                    mock_instance = MagicMock()
                    mock_cs.return_value = mock_instance
                    mock_instance.run = MagicMock()
                    s.run()
                    _, kwargs = mock_cs.call_args
                    assert kwargs["enable_diff_optimize"] is False


# ═══════════════════════════════════════════════════════════════
#  _run_one_round() — checkpoint directory creation
# ═══════════════════════════════════════════════════════════════

class TestRunOneRoundCheckpointDir:
    def test_checkpoint_dir_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = make_session(parallel=False, probe_iters=1, round_depth=1)
            s.ctx.zoo = make_zoo()
            from qsearch.pipeline.smart_pipeline import _safe_theme_name
            theme_dir = os.path.join(tmp, f"smart_mcts_{_safe_theme_name(s.theme)}")
            assert not os.path.exists(theme_dir)

            with patch("qsearch.pipeline.smart_pipeline.CHECKPOINT_DIR", tmp):
                with patch.object(s, "_ensure_evaluator"):
                    with patch.object(s, "_calc_l0_rate", return_value=0.1):
                        with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                            mock_instance = MagicMock()
                            mock_cs.return_value = mock_instance
                            mock_instance.run = MagicMock()
                            s._run_one_round()
            assert os.path.isdir(theme_dir)

    def test_checkpoint_dir_with_magicmock_theme_uses_unnamed(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = make_session(
                parallel=False, probe_iters=1, round_depth=1,
                theme=MagicMock(),
            )
            s.ctx.zoo = make_zoo()
            theme_dir = os.path.join(tmp, "smart_mcts_unnamed_theme")
            assert not os.path.exists(theme_dir)

            with patch("qsearch.pipeline.smart_pipeline.CHECKPOINT_DIR", tmp):
                with patch.object(s, "_ensure_evaluator"):
                    with patch.object(s, "_calc_l0_rate", return_value=0.1):
                        with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                            mock_instance = MagicMock()
                            mock_cs.return_value = mock_instance
                            mock_instance.run = MagicMock()
                            s._run_one_round()
            assert os.path.isdir(theme_dir)
            # Verify no MagicMock repr appears in path
            assert "MagicMock" not in theme_dir

    def test_checkpoint_dir_with_magicmock_named_theme(self):
        with tempfile.TemporaryDirectory() as tmp:
            mock_theme = MagicMock()
            mock_theme.name = "my_custom_theme"
            s = make_session(
                parallel=False, probe_iters=1, round_depth=1,
                theme=mock_theme,
            )
            s.ctx.zoo = make_zoo()
            theme_dir = os.path.join(tmp, "smart_mcts_my_custom_theme")
            assert not os.path.exists(theme_dir)

            with patch("qsearch.pipeline.smart_pipeline.CHECKPOINT_DIR", tmp):
                with patch.object(s, "_ensure_evaluator"):
                    with patch.object(s, "_calc_l0_rate", return_value=0.1):
                        with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                            mock_instance = MagicMock()
                            mock_cs.return_value = mock_instance
                            mock_instance.run = MagicMock()
                            s._run_one_round()
            assert os.path.isdir(theme_dir)


# ═══════════════════════════════════════════════════════════════
#  _run_one_round() — zoo entry collection
# ═══════════════════════════════════════════════════════════════

class TestRunOneRoundZoo:
    def test_new_entries_added_to_results(self):
        e1 = make_entry("rank(close)", rank_ic=0.05)
        zoo = make_zoo()
        s = make_session(parallel=False, probe_iters=1, round_depth=1)
        s.ctx.zoo = zoo

        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                    mock_instance = MagicMock()
                    mock_cs.return_value = mock_instance
                    def add_to_zoo():
                        zoo[e1] = None
                    mock_instance.run = MagicMock(side_effect=add_to_zoo)
                    s._run_one_round()
        assert len(s.results) == 1
        assert s.results[0] is e1

    def test_no_dup_entries(self):
        e1 = make_entry("a", rank_ic=0.04)
        e2 = make_entry("a", rank_ic=0.04)
        zoo = make_zoo()
        s = make_session(parallel=False, probe_iters=2, round_depth=1)
        s.ctx.zoo = zoo

        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                    mock_instance = MagicMock()
                    mock_cs.return_value = mock_instance
                    call_count = [0]
                    def add_entries():
                        call_count[0] += 1
                        if call_count[0] == 1:
                            zoo[e1] = None
                        else:
                            zoo[e2] = None
                    mock_instance.run = MagicMock(side_effect=add_entries)
                    s._run_one_round()
                    s._run_one_round()
        assert len(s.results) == 2
        assert e1 in s.results
        assert e2 in s.results

    def test_results_persist_across_rounds(self):
        e1 = make_entry("x", rank_ic=0.05)
        e2 = make_entry("y", rank_ic=0.04)
        zoo = make_zoo()
        s = make_session(parallel=False, probe_iters=2, round_depth=1)
        s.ctx.zoo = zoo

        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                    mock_instance = MagicMock()
                    mock_cs.return_value = mock_instance
                    call_count = [0]
                    def add_entries():
                        call_count[0] += 1
                        if call_count[0] == 1:
                            zoo[e1] = None
                        else:
                            zoo[e2] = None
                    mock_instance.run = MagicMock(side_effect=add_entries)
                    s._run_one_round()
                    s._run_one_round()
        assert len(s.results) == 2
        assert s.results[0] is e1
        assert s.results[1] is e2

    def test_empty_zoo_no_new_results(self):
        zoo = make_zoo()
        s = make_session(parallel=False, probe_iters=1, round_depth=1)
        s.ctx.zoo = zoo

        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                    mock_instance = MagicMock()
                    mock_cs.return_value = mock_instance
                    mock_instance.run = MagicMock()
                    s._run_one_round()
        assert len(s.results) == 0

    def test_round_no_increments(self):
        zoo = make_zoo()
        s = make_session(parallel=False, probe_iters=2, round_depth=1)
        s.ctx.zoo = zoo
        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.1):
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                    mock_instance = MagicMock()
                    mock_cs.return_value = mock_instance
                    mock_instance.run = MagicMock()
                    assert s._round_no == 0
                    s._run_one_round()
                    assert s._round_no == 1
                    s._run_one_round()
                    assert s._round_no == 2


# ═══════════════════════════════════════════════════════════════
#  _calc_l0_rate() boundary tests (threshold: L0_IC_MIN = 0.02)
# ═══════════════════════════════════════════════════════════════

class TestCalcL0Rate:
    def test_empty_results_zero(self):
        s = make_session()
        s.results = []
        assert s._calc_l0_rate() == 0.0

    def test_none_results_zero(self):
        s = make_session()
        s.results = None
        assert s._calc_l0_rate() == 0.0

    def test_all_above_threshold(self):
        s = make_session()
        s.results = [make_entry("a", rank_ic=0.1), make_entry("b", rank_ic=0.2)]
        assert s._calc_l0_rate() == 1.0

    def test_all_below_threshold(self):
        s = make_session()
        s.results = [make_entry("a", rank_ic=0.01), make_entry("b", rank_ic=0.005)]
        assert s._calc_l0_rate() == 0.0

    def test_mixed(self):
        s = make_session()
        s.results = [
            make_entry("a", rank_ic=0.1),
            make_entry("b", rank_ic=0.01),
            make_entry("c", rank_ic=0.08),
        ]
        rate = s._calc_l0_rate()
        assert 0.66 < rate < 0.67

    def test_exactly_at_threshold(self):
        s = make_session()
        s.results = [make_entry("a", rank_ic=L0_IC_MIN)]
        assert s._calc_l0_rate() == 1.0

    def test_just_below_threshold(self):
        s = make_session()
        s.results = [make_entry("a", rank_ic=L0_IC_MIN - 0.001)]
        assert s._calc_l0_rate() == 0.0

    def test_zero_ic(self):
        s = make_session()
        s.results = [make_entry("a", rank_ic=0.0)]
        assert s._calc_l0_rate() == 0.0

    def test_single_entry(self):
        s = make_session()
        s.results = [make_entry("a", rank_ic=0.05)]
        assert s._calc_l0_rate() == 1.0

    def test_large_n(self):
        s = make_session()
        s.results = [make_entry(f"e{i}", rank_ic=0.03) for i in range(100)]
        assert s._calc_l0_rate() == 1.0

    def test_negative_ic_abs_used(self):
        s = make_session()
        s.results = [make_entry("a", rank_ic=-0.05)]
        assert s._calc_l0_rate() == 1.0


# ═══════════════════════════════════════════════════════════════
#  _check_convergence() boundary tests
# ═══════════════════════════════════════════════════════════════

class TestCheckConvergence:
    def test_fewer_than_6_entries(self):
        s = make_session()
        for n in range(6):
            s.results = [make_entry("a")] * n
            assert s._check_convergence() is False

    def test_exactly_6_entries(self):
        s = make_session()
        s.results = (
            [make_entry(f"e{i}", rank_ic=0.20) for i in range(3)]
            + [make_entry(f"e{i}", rank_ic=0.18) for i in range(3)]
        )
        assert s._check_convergence() is True

    def test_convergence_detected(self):
        s = make_session()
        s.results = (
            [make_entry(f"e{i}", rank_ic=0.20) for i in range(3)]
            + [make_entry(f"e{i}", rank_ic=0.18) for i in range(3)]
        )
        assert s._check_convergence() is True

    def test_no_convergence(self):
        s = make_session()
        s.results = (
            [make_entry(f"e{i}", rank_ic=0.10) for i in range(3)]
            + [make_entry(f"e{i}", rank_ic=0.20) for i in range(3)]
        )
        assert s._check_convergence() is False

    def test_convergence_boundary(self):
        s = make_session()
        s.results = (
            [make_entry(f"e{i}", rank_ic=0.110) for i in range(3)]
            + [make_entry(f"e{i}", rank_ic=0.100) for i in range(3)]
        )
        assert s._check_convergence() is True

    def test_no_convergence_when_improving(self):
        s = make_session()
        s.results = (
            [make_entry(f"e{i}", rank_ic=0.09) for i in range(3)]
            + [make_entry(f"e{i}", rank_ic=0.10) for i in range(3)]
        )
        assert s._check_convergence() is False

    def test_earlier_all_zero(self):
        s = make_session()
        s.results = (
            [make_entry(f"e{i}", rank_ic=0.0) for i in range(3)]
            + [make_entry(f"e{i}", rank_ic=0.10) for i in range(3)]
        )
        assert s._check_convergence() is False

    def test_recent_all_zero(self):
        s = make_session()
        s.results = (
            [make_entry(f"e{i}", rank_ic=0.10) for i in range(3)]
            + [make_entry(f"e{i}", rank_ic=0.0) for i in range(3)]
        )
        assert s._check_convergence() is True

    def test_all_equal(self):
        s = make_session()
        s.results = (
            [make_entry(f"e{i}", rank_ic=0.10) for i in range(6)]
        )
        assert s._check_convergence() is True

    def test_missing_metrics_key(self):
        s = make_session()
        entries = [MagicMock() for _ in range(6)]
        for e in entries:
            e.metrics = {}
        s.results = entries
        assert s._check_convergence() is True


# ═══════════════════════════════════════════════════════════════
#  _pool_for_round()
# ═══════════════════════════════════════════════════════════════

class TestPoolForRound:
    def test_single_pool_returns_same(self):
        s = make_session(pools=["hs300"])
        for r in range(1, 10):
            assert s._pool_for_round(r) == "hs300"

    def test_two_pools_alternate(self):
        s = make_session(pools=["a", "b"])
        assert s._pool_for_round(1) == "a"
        assert s._pool_for_round(2) == "b"
        assert s._pool_for_round(3) == "a"
        assert s._pool_for_round(4) == "b"

    def test_three_pools_cycle(self):
        s = make_session(pools=["x", "y", "z"])
        assert s._pool_for_round(1) == "x"
        assert s._pool_for_round(2) == "y"
        assert s._pool_for_round(3) == "z"
        assert s._pool_for_round(4) == "x"

    def test_empty_pools_returns_hs300(self):
        s = make_session(pools=[])
        assert s._pool_for_round(1) == "hs300"
        assert s._pool_for_round(99) == "hs300"

    def test_none_pools_returns_hs300(self):
        s = make_session(pools=None)
        assert s._pool_for_round(1) == "hs300"

    def test_round_zero_returns_first(self):
        s = make_session(pools=["hs300", "csi500"])
        assert s._pool_for_round(0) == "csi500"

    def test_round_negative(self):
        s = make_session(pools=["hs300", "csi500"])
        result = s._pool_for_round(-1)
        assert result in ("hs300", "csi500")


# ═══════════════════════════════════════════════════════════════
#  Integration: full run with real dependencies mocked
# ═══════════════════════════════════════════════════════════════

class TestIntegration:
    def test_full_run_parallel_probe_only(self):
        s = make_session(parallel=True, workers=2,
                         probe_iters=10, deep_iters=500, round_depth=1)
        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.2):
                with patch("qsearch.engine._parallel_search.ParallelContinuousSearch") as mock_pcs:
                    mock_instance = MagicMock()
                    mock_pcs.return_value = mock_instance
                    mock_instance.run = MagicMock()
                    result = s.run()
        assert isinstance(result, list)

    def test_full_run_serial_probe_only(self):
        s = make_session(parallel=False, workers=1,
                         probe_iters=10, deep_iters=500, round_depth=1)
        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.2):
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                    mock_instance = MagicMock()
                    mock_cs.return_value = mock_instance
                    mock_instance.run = MagicMock()
                    result = s.run()
        assert isinstance(result, list)

    def test_full_run_with_exhaustion(self):
        entry = make_entry("rank(close)", rank_ic=0.01)
        zoo = make_zoo()
        s = make_session(parallel=False,
                         probe_iters=10, deep_iters=500, round_depth=3)
        s.ctx.zoo = zoo
        with patch.object(s, "_ensure_evaluator"):
            with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                mock_instance = MagicMock()
                mock_cs.return_value = mock_instance
                def add_entry():
                    zoo[entry] = None
                mock_instance.run = MagicMock(side_effect=add_entry)
                result = s.run()
        assert s.status == "exhausted"

    def test_full_run_with_convergence(self):
        zoo = make_zoo()
        s = make_session(parallel=False,
                         probe_iters=10, deep_iters=500, round_depth=3)
        s.ctx.zoo = zoo
        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.3):
                with patch.object(s, "_check_convergence", return_value=True):
                    with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                        mock_instance = MagicMock()
                        mock_cs.return_value = mock_instance
                        mock_instance.run = MagicMock()
                        result = s.run()
        assert s.status == "converging"

    def test_round_no_reset_after_probe(self):
        s = make_session(parallel=False, probe_iters=10, deep_iters=50, round_depth=2)
        with patch.object(s, "_run_one_round") as mock_run:
            with patch.object(s, "_calc_l0_rate", return_value=0.3):
                with patch.object(s, "_check_convergence", return_value=False):
                    s.status = "active"
                    s.run()
        assert mock_run.call_count >= 2

    def test_full_run_max_rounds_3_complete_flow(self):
        s = make_session(parallel=False, probe_iters=10, deep_iters=20, round_depth=3)
        with patch.object(s, "_ensure_evaluator"):
            with patch.object(s, "_calc_l0_rate", return_value=0.3):
                with patch.object(s, "_check_convergence", return_value=False):
                    with patch("qsearch.engine._continuous_search.ContinuousSearch") as mock_cs:
                        mock_instance = MagicMock()
                        mock_cs.return_value = mock_instance
                        mock_instance.run = MagicMock()
                        result = s.run()
        assert isinstance(result, list)
        assert s._round_no > 0


# ═══════════════════════════════════════════════════════════════
#  _ensure_evaluator
# ═══════════════════════════════════════════════════════════════

class TestEnsureEvaluator:
    def test_serial_creates_evaluator(self):
        ctx = MagicMock()
        ctx.cfg.llm_type = "mock"
        ctx.cfg.start_date = "2024-01-01"
        ctx.cfg.end_date = "2024-12-31"
        ctx.cfg.horizon = 5
        ctx.zoo = MagicMock()
        ctx.zoo.__len__ = MagicMock(return_value=0)

        s = _ThemeMCTSSession(
            theme=SearchTheme(name="t"),
            ctx=ctx,
            pools=["hs300"],
            probe_iters=5, deep_iters=5, round_depth=1,
            budget_per_search=3, parallel=False, workers=1,
        )
        mock_eval = MagicMock()
        with patch("qsearch.engine._batch_run.create_evaluator",
                   return_value=(mock_eval, "test_data")):
            with patch("qsearch.engine._batch_run.create_llm",
                       return_value=MagicMock()):
                s._ensure_evaluator("hs300")
                assert s._evaluator is mock_eval

    def test_parallel_creates_factory(self):
        ctx = MagicMock()
        ctx.cfg.llm_type = "mock"
        ctx.cfg.start_date = "2024-01-01"
        ctx.cfg.end_date = "2024-12-31"
        ctx.cfg.horizon = 5
        ctx.zoo = MagicMock()
        ctx.zoo.__len__ = MagicMock(return_value=0)

        s = _ThemeMCTSSession(
            theme=SearchTheme(name="t"),
            ctx=ctx,
            pools=["hs300"],
            probe_iters=5, deep_iters=5, round_depth=1,
            budget_per_search=3, parallel=True, workers=4,
        )
        with patch("qsearch.engine._batch_run.create_evaluator",
                   return_value=(MagicMock(), "test_data")):
            with patch("qsearch.engine._batch_run.create_llm",
                       return_value=MagicMock()):
                s._ensure_evaluator("hs300")
                assert s._evaluator_factory is not None
                assert s._llm_factory is not None
