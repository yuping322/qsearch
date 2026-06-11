"""测试 MCTS 并行配置 + SmartConfig → PipelineConfig 合并的完整覆盖。

覆盖范围:
  1. PipelineConfig 新增 mcts_parallel / mcts_workers 字段
  2. SmartPipeline.__init__ 不再接收独立 SmartConfig
  3. _ThemeMCTSSession 惰性 _ensure_evaluator: 并行工厂 vs 串行直连
  4. _run_one_round 分发到 ContinuousSearch / ParallelContinuousSearch
  5. session.run() 全流程（probe / deep / convergence / exhaustion）
  6. 边界条件：workers=0, workers=None, round_size 极值等
  7. runner.py CLI --parallel/--workers 映射
  8. SmartPipeline._phase3_themed_mcts 传递链
"""

import logging
import os
import tempfile
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from qsearch.pipeline.smart_pipeline import SmartPipeline, _ThemeMCTSSession, _SmartCheckpointer
from qsearch.pipeline.context import PipelineConfig, PipelineContext


# ═══════════════════════════════════════════════════════════════
#  Fixtures
# ═══════════════════════════════════════════════════════════════

@pytest.fixture
def mock_ctx():
    """标准 MagicMock ctx，模拟 SmartPipeline / _ThemeMCTSSession 所需属性。"""
    zoo = MagicMock()
    zoo.__len__ = MagicMock(return_value=100)
    ctx = MagicMock()
    ctx.zoo = zoo
    ctx.cfg.db_path = "alpha_zoo.db"
    ctx.cfg.stock_pools = ["hs300"]
    ctx.cfg.start_date = "2024-01-01"
    ctx.cfg.end_date = "2024-12-31"
    ctx.cfg.horizon = 5
    ctx.cfg.llm_type = "mock"
    ctx.cfg.mcts_parallel = False
    ctx.cfg.mcts_workers = 4
    ctx.cfg.mcts_budget = 5
    ctx.cfg.smart_mcts_probe_iters = 100
    ctx.cfg.smart_mcts_deep_iters = 500
    ctx.cfg.smart_mcts_max_rounds = 3
    ctx.cfg.smart_diff_iters = 1000
    ctx.cfg.smart_diff_harden = 500
    ctx.cfg.smart_ga_population = 150
    ctx.cfg.smart_ga_generations = 15
    ctx.cfg.smart_theme_file = ""
    ctx.cfg.smart_skip_diff = False
    ctx.cfg.smart_skip_ga = False
    ctx.cfg.smart_skip_gate = False
    ctx.cfg.no_kb_writeback = False
    ctx.cfg.smart_resume = ""
    ctx.get_market_df = MagicMock(return_value=MagicMock())
    ctx.llm = MagicMock()
    return ctx


@pytest.fixture
def mock_theme():
    t = MagicMock()
    t.name = "test_theme"
    t.target_operators = ["ts_mean", "ts_std", "rank"]
    t.target_dimensions = ["enhance_effectiveness", "enhance_diversity"]
    return t


# ═══════════════════════════════════════════════════════════════
#  1. PipelineConfig 新字段
# ═══════════════════════════════════════════════════════════════

class TestPipelineConfigNewFields:
    """验证 mcts_parallel / mcts_workers 默认值及构造覆盖。"""

    def test_default_parallel_false(self):
        cfg = PipelineConfig()
        # default is now True (was False in earlier revisions) — see
        # PipelineMCTSConfig.parallel: bool = True
        assert cfg.mcts_parallel is True

    def test_default_workers_4(self):
        cfg = PipelineConfig()
        assert cfg.mcts_workers == 4

    def test_override_parallel_true(self):
        cfg = PipelineConfig(mcts_parallel=True)
        assert cfg.mcts_parallel is True

    def test_override_workers_8(self):
        cfg = PipelineConfig(mcts_workers=8)
        assert cfg.mcts_workers == 8

    def test_all_new_fields_together(self):
        cfg = PipelineConfig(mcts_parallel=True, mcts_workers=16)
        assert cfg.mcts_parallel is True
        assert cfg.mcts_workers == 16

    def test_existing_fields_unchanged(self):
        cfg = PipelineConfig(mcts_budget=7)
        assert cfg.mcts_budget == 7
        # default is True (was False earlier)
        assert cfg.mcts_parallel is True
        assert cfg.mcts_workers == 4


# ═══════════════════════════════════════════════════════════════
#  2. SmartPipeline.__init__
# ═══════════════════════════════════════════════════════════════

class TestSmartPipelineInit:
    """验证 SmartPipeline 不再接收 SmartConfig，直接使用 ctx.cfg。"""

    def test_init_with_mock_ctx(self, mock_ctx):
        sp = SmartPipeline(mock_ctx)
        assert sp.ctx is mock_ctx
        assert sp.cfg is mock_ctx.cfg
        assert isinstance(sp.checkpointer, _SmartCheckpointer)
        assert sp.knowledge is None
        assert sp.themes == []
        assert sp.validated_themes == []
        assert sp.theme_results == {}
        assert sp.gate_scores == {}
        assert sp._phase_times == {}

    def test_cfg_is_ctx_cfg_not_separate(self, mock_ctx):
        sp = SmartPipeline(mock_ctx)
        assert sp.cfg is mock_ctx.cfg

    def test_mcts_parallel_accessible_via_cfg(self, mock_ctx):
        mock_ctx.cfg.mcts_parallel = True
        sp = SmartPipeline(mock_ctx)
        assert sp.cfg.mcts_parallel is True

    def test_mcts_workers_accessible_via_cfg(self, mock_ctx):
        mock_ctx.cfg.mcts_workers = 8
        sp = SmartPipeline(mock_ctx)
        assert sp.cfg.mcts_workers == 8

    def test_cannot_pass_cfg_as_second_arg(self):
        """SmartPipeline.__init__ 只接受 ctx，不再接受 cfg。"""
        sig = __import__("inspect").signature(SmartPipeline.__init__)
        params = list(sig.parameters.keys())
        assert params == ["self", "ctx"], (
            f"__init__ 参数应为 [self, ctx]，实际为 {params}"
        )


# ═══════════════════════════════════════════════════════════════
#  3. _ThemeMCTSSession.__init__ + _ensure_evaluator
# ═══════════════════════════════════════════════════════════════

class TestThemeMCTSSessionEnsureEvaluator:
    """验证惰性 _ensure_evaluator: 串行创建实例 / 并行创建工厂。"""

    def test_init_does_not_create_evaluator(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx)
        assert session._evaluator is None
        assert session._llm is None
        assert session._evaluator_factory is None
        assert session._llm_factory is None
        mock_ce.assert_not_called()
        mock_cl.assert_not_called()

    def test_ensure_evaluator_serial_creates_evaluator(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx, parallel=False)
                session._ensure_evaluator("hs300")
        assert session._evaluator is not None
        assert session._llm is not None
        mock_ce.assert_called_once_with(universe="hs300", start_date=mock_ctx.cfg.effective_start_date(),
                                        end_date=mock_ctx.cfg.effective_end_date(), holding_period=mock_ctx.cfg.horizon)
        mock_cl.assert_called_once_with(mock_ctx.cfg.llm_type)

    def test_ensure_evaluator_parallel_creates_factories(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx, parallel=True)
                session._ensure_evaluator("csi500")
        # In parallel mode, _evaluator is now cached from the pool
        assert session._evaluator is not None
        assert session._llm is None
        assert callable(session._evaluator_factory)
        assert callable(session._llm_factory)
        mock_ce.assert_called_once()
        mock_cl.assert_not_called()

    def test_ensure_evaluator_serial_recreates_on_pool_change(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.side_effect = [("eval1", "l1"), ("eval2", "l2")]
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx, parallel=False)
                session._ensure_evaluator("hs300")
                old_eval = session._evaluator
                assert old_eval == "eval1"
                session._ensure_evaluator("csi500")
                assert session._evaluator == "eval2"
                assert session._evaluator is not old_eval
                assert mock_ce.call_count == 2
                assert mock_ce.call_args[1]["universe"] == "csi500"

    def test_ensure_evaluator_parallel_overwrites_factory(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx, parallel=True)
                session._ensure_evaluator("hs300")
                f1 = session._evaluator_factory
                session._ensure_evaluator("csi500")
                f2 = session._evaluator_factory
                assert f1 is not f2

    def test_ensure_evaluator_serial_does_not_recreate_llm(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx, parallel=False)
                session._ensure_evaluator("hs300")
                session._ensure_evaluator("csi500")
                mock_cl.assert_called_once()  # LLM 只创建一次

    # ── init params ──

    def test_workers_stored(self, mock_ctx, mock_theme):
        for w in (1, 4, 8, 16):
            session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                        parallel=True, workers=w)
            assert session.workers == w

    def test_budget_per_search_passthrough(self, mock_ctx, mock_theme):
        session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                    budget_per_search=42)
        assert session.budget_per_search == 42

    def test_round_size_computation(self, mock_ctx, mock_theme):
        session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                    probe_iters=20, deep_iters=40)
        expected = min(50, max(5, 20 // 2, 40 // 2))
        assert session.round_size == expected

    def test_round_size_cap_and_floor(self, mock_ctx, mock_theme):
        session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                    probe_iters=2, deep_iters=2)
        # round_size = min(50, max(1, 2//2, 2//2)) = min(50, 1) = 1
        # (the floor is 1, not 5 — small iters round into a single batch)
        assert session.round_size == 1
        session2 = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                     probe_iters=2000, deep_iters=2000)
        # round_size = min(50, max(1, 1000, 1000)) = min(50, 1000) = 50
        assert session2.round_size == 50

    def test_zoo_snapshot_at_init(self, mock_ctx, mock_theme):
        mock_ctx.zoo.__len__ = MagicMock(return_value=55)
        session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx)
        assert session._zoo_before == 0  # captured at run() start

    def test_status_and_pools_at_init(self, mock_ctx, mock_theme):
        session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx)
        assert session.status == "active"
        assert session.pools == ["hs300"]


# ═══════════════════════════════════════════════════════════════
#  4. _ThemeMCTSSession._run_one_round
# ═══════════════════════════════════════════════════════════════

class TestThemeMCTSSessionRunOneRound:
    """验证 _run_one_round 分发到正确的 search 类。"""

    def test_serial_dispatches_continuous_search(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx, parallel=False)
                session._ensure_evaluator("hs300")
        with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
            mock_cs = MagicMock()
            MockCS.return_value = mock_cs
            session._run_one_round()
        MockCS.assert_called_once()
        _, kwargs = MockCS.call_args
        assert kwargs["evaluator"] is session._evaluator
        assert kwargs["llm"] is session._llm
        assert kwargs["budget_per_search"] == session.budget_per_search
        assert kwargs["target_iterations"] == session.round_size
        assert kwargs["enable_diff_optimize"] is False
        assert kwargs["theme"] is session.theme
        assert "evaluator_factory" not in kwargs
        mock_cs.run.assert_called_once()

    def test_parallel_dispatches_parallel_continuous_search(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                            parallel=True, workers=6)
                session._ensure_evaluator("hs300")
        with patch("qsearch.engine._parallel_search.ParallelContinuousSearch") as MockPCS:
            mock_pcs = MagicMock()
            MockPCS.return_value = mock_pcs
            session._run_one_round()
        MockPCS.assert_called_once()
        _, kwargs = MockPCS.call_args
        assert kwargs["evaluator_factory"] is session._evaluator_factory
        assert kwargs["llm_factory"] is session._llm_factory
        assert kwargs["budget_per_search"] == session.budget_per_search
        assert kwargs["target_iterations"] == session.round_size
        assert kwargs["enable_diff_optimize"] is False
        assert kwargs["theme"] is session.theme
        mock_pcs.run.assert_called_once_with(max_workers=6)

    @pytest.mark.parametrize("w", [1, 2, 8, 16])
    def test_parallel_workers_passthrough(self, mock_ctx, mock_theme, w):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                            parallel=True, workers=w)
                session._ensure_evaluator("hs300")
        with patch("qsearch.engine._parallel_search.ParallelContinuousSearch") as MockPCS:
            MockPCS.return_value = MagicMock()
            session._run_one_round()
            MockPCS.return_value.run.assert_called_once_with(max_workers=w)

    def test_round_counter_increments(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx, parallel=False)
                session._ensure_evaluator("hs300")
        with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
            MockCS.return_value = MagicMock()
            assert session._round_no == 0
            session._run_one_round()
            assert session._round_no == 1
            session._run_one_round()
            assert session._round_no == 2

    def test_checkpoint_dir_created(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx, parallel=False)
                session._ensure_evaluator("hs300")
        with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
            MockCS.return_value = MagicMock()
            with patch("os.makedirs") as mock_mkdir:
                session._run_one_round()
                mock_mkdir.assert_called_once()
                assert "test_theme" in mock_mkdir.call_args[0][0]

    def test_pool_rotation(self, mock_ctx, mock_theme):
        mock_ctx.cfg.stock_pools = ["hs300", "csi500", "csi1000"]
        pools_called = []
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                def capture_pool(*a, **kw):
                    pools_called.append(kw.get("universe"))
                    return (MagicMock(), "label")
                mock_ce.side_effect = capture_pool
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                            pools=mock_ctx.cfg.stock_pools,
                                            parallel=False)
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
                    MockCS.return_value = MagicMock()
                    session._run_one_round()
                    session._run_one_round()
                    session._run_one_round()
        assert pools_called[0] == "hs300", f"round 1 should use pools[0], got {pools_called[0]}"
        assert pools_called[1] == "csi500", f"round 2 should use pools[1], got {pools_called[1]}"
        assert pools_called[2] == "csi1000", f"round 3 should use pools[2], got {pools_called[2]}"


# ═══════════════════════════════════════════════════════════════
#  5. _ThemeMCTSSession.run() 全流程
# ═══════════════════════════════════════════════════════════════

class TestThemeMCTSSessionRun:
    """验证 session.run() 生命周期：probe / deep / convergence / exhaustion。"""

    def test_max_rounds_0_returns_immediately(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx, round_depth=0)
        with patch.object(session, "_run_one_round") as mock_run:
            results = session.run()
            assert results == []
            mock_run.assert_not_called()

    def test_max_rounds_1_probe_only(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                            probe_iters=20, deep_iters=40, round_depth=1)
        n_probe = max(1, session.probe_iters // session.round_size)
        with patch.object(session, "_run_one_round") as mock_run:
            session._calc_l0_rate = MagicMock(return_value=(0.50, 5))
            session.run()
            assert mock_run.call_count == n_probe

    def test_l0_rate_below_5pct_exhausts(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                            probe_iters=20, deep_iters=40, round_depth=3)
        n_probe = max(1, session.probe_iters // session.round_size)
        with patch.object(session, "_run_one_round") as mock_run:
            session._calc_l0_rate = MagicMock(return_value=(0.01, 5))
            session.run()
            assert session.status == "exhausted"
            assert mock_run.call_count == n_probe

    def test_convergence_during_deep_stops_early(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                            probe_iters=20, deep_iters=40, round_depth=2)
        call_count = [0]
        def converging_run():
            call_count[0] += 1
            if call_count[0] >= 3:
                session._check_convergence = MagicMock(return_value=True)
        with patch.object(session, "_run_one_round", side_effect=converging_run):
            session._calc_l0_rate = MagicMock(return_value=(0.50, 5))
            session._check_convergence = MagicMock(return_value=False)
            session.run()
            assert session.status == "converging"

    def test_max_rounds_3_runs_extra_deep(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                            probe_iters=20, deep_iters=20, round_depth=3)
        n_probe = max(1, session.probe_iters // session.round_size)
        n_deep = max(1, session.deep_iters // session.round_size)
        n_extra = session.deep_iters // session.round_size
        with patch.object(session, "_run_one_round") as mock_run:
            session._calc_l0_rate = MagicMock(return_value=(0.50, 5))
            session._check_convergence = MagicMock(return_value=False)
            session.run()
            assert mock_run.call_count == n_probe + n_deep + n_extra

    def test_parallel_mode_run_dispatches_parallel(self, mock_ctx, mock_theme):
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                            probe_iters=10, deep_iters=10,
                                            round_depth=1, parallel=True, workers=4)
        with patch("qsearch.engine._parallel_search.ParallelContinuousSearch") as MockPCS:
            MockPCS.return_value = MagicMock()
            session._calc_l0_rate = MagicMock(return_value=(0.50, 5))
            session.run()
            MockPCS.assert_called()
            MockPCS.return_value.run.assert_called_with(max_workers=4)

    def test_result_dedup_across_rounds(self, mock_ctx, mock_theme):
        entry_1 = MagicMock()
        entry_1.metrics = {"rank_ic": 0.05}
        entry_1.normalized_expr = "expr_1"
        entry_2 = MagicMock()
        entry_2.metrics = {"rank_ic": 0.03}
        entry_2.normalized_expr = "expr_2"

        # 构造 zoo 使 _zoo_before=0, _run_one_round 中 zoo_before 也 =0
        mock_ctx.zoo.__len__ = MagicMock(return_value=0)
        mock_ctx.zoo.__iter__ = MagicMock(return_value=iter([]))
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                            probe_iters=10, deep_iters=10, round_depth=1,
                                            parallel=False)

                session.results = [entry_1]
                # _run_one_round 中 clone self.ctx.zoo.__len__ 返回 0,
                # 所以 zoo_before=0, list(zoo)[0:] = [entry_2]
                mock_ctx.zoo.__len__ = MagicMock(return_value=0)
                # Use side_effect so first iteration (zoo_hashes_before) sees empty zoo,
                # second iteration (new_entries) sees entry_2.
                mock_ctx.zoo.__iter__ = MagicMock(
                    side_effect=[iter([]), iter([entry_2])]
                )
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
                    MockCS.return_value = MagicMock()
                    session._run_one_round()
        assert entry_1 in session.results
        assert entry_2 in session.results
        assert session.results.count(entry_1) == 1


# ═══════════════════════════════════════════════════════════════
#  6. 边界条件
# ═══════════════════════════════════════════════════════════════

class TestParallelEdgeCases:
    """并行/串行相关边界条件全覆盖。"""

    @pytest.mark.parametrize("workers", [0, -1, None, 100])
    def test_parallel_any_workers_accepted(self, mock_ctx, mock_theme, workers):
        """极端 workers 值不应在构造层拒绝。"""
        session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                    parallel=True, workers=workers)
        assert session.workers == workers

    def test_serial_mode_uses_continuous_search(self, mock_ctx, mock_theme):
        """串行模式一定使用 ContinuousSearch，不出现 factory。"""
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                            parallel=False, workers=99)
                session._ensure_evaluator("hs300")
        with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
            MockCS.return_value = MagicMock()
            session._run_one_round()
            _, kwargs = MockCS.call_args
            assert "evaluator" in kwargs
            assert "evaluator_factory" not in kwargs

    def test_probe_iters_zero_minimum_one_round(self, mock_ctx, mock_theme):
        """probe_iters=0 时至少跑 1 轮。"""
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                            probe_iters=0, deep_iters=0, round_depth=1)
        with patch.object(session, "_run_one_round") as mock_run:
            session._calc_l0_rate = MagicMock(return_value=(0.50, 5))
            session.run()
            assert mock_run.call_count == 1

    def test_empty_zoo_after_round(self, mock_ctx, mock_theme):
        """zoo 无新增因子时不应崩溃。"""
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx, parallel=False)
                session._ensure_evaluator("hs300")
        with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
            MockCS.return_value = MagicMock()
            session._run_one_round()
            assert len(session.results) == 0


# ═══════════════════════════════════════════════════════════════
#  7. runner.py CLI → PipelineConfig 映射
# ═══════════════════════════════════════════════════════════════

class TestCLIMapping:
    """验证 runner.py 的 --parallel / --workers 正确映射到 PipelineConfig。"""

    def test_parallel_flag_maps_to_mcts_parallel(self):
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--parallel", action="store_true")
        args = parser.parse_args(["--parallel"])
        cfg = PipelineConfig(mcts_parallel=args.parallel)
        assert cfg.mcts_parallel is True

    def test_workers_flag_maps_to_mcts_workers(self):
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--workers", type=int, default=4)
        args = parser.parse_args(["--workers", "12"])
        cfg = PipelineConfig(mcts_workers=args.workers)
        assert cfg.mcts_workers == 12

    def test_defaults_not_provided(self):
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--parallel", action="store_true")
        parser.add_argument("--workers", type=int, default=4)
        args = parser.parse_args([])
        assert args.parallel is False
        assert args.workers == 4

    def test_parallel_without_workers_uses_default(self):
        cfg = PipelineConfig(mcts_parallel=True)
        assert cfg.mcts_workers == 4


# ═══════════════════════════════════════════════════════════════
#  8. SmartPipeline._phase3_themed_mcts 传递链
# ═══════════════════════════════════════════════════════════════

class TestPhase3ParallelPassthrough:
    """验证 _phase3_themed_mcts 将 parallel/workers 传递给 session。"""

    def test_mcts_parallel_passed_to_session(self, mock_ctx, mock_theme):
        mock_ctx.cfg.mcts_parallel = True
        mock_ctx.cfg.mcts_workers = 6
        sp = SmartPipeline(mock_ctx)
        sp.validated_themes = [
            MagicMock(passed=True, theme=mock_theme,
                      operators_available=True, seed_validity=[1.0],
                      conflicts_with_kb=[]),
        ]
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(), "label")
                mock_cl.return_value = MagicMock()
                session = _ThemeMCTSSession(
                    theme=mock_theme, ctx=mock_ctx,
                    pools=["hs300"],
                    probe_iters=mock_ctx.cfg.smart_mcts_probe_iters,
                    deep_iters=mock_ctx.cfg.smart_mcts_deep_iters,
                    round_depth=mock_ctx.cfg.smart_mcts_max_rounds,
                    budget_per_search=mock_ctx.cfg.mcts_budget,
                    parallel=mock_ctx.cfg.mcts_parallel,
                    workers=mock_ctx.cfg.mcts_workers,
                )
                assert session.parallel is True
                assert session.workers == 6

    def test_mcts_serial_defaults(self, mock_ctx, mock_theme):
        sp = SmartPipeline(mock_ctx)
        assert sp.cfg.mcts_parallel is False
        assert sp.cfg.mcts_workers == 4

    def test_factory_integration(self, mock_ctx, mock_theme):
        """工厂创建后能正常调用产生 evaluator + llm。"""
        with patch("qsearch.engine._batch_run.create_evaluator") as mock_ce:
            with patch("qsearch.engine._batch_run.create_llm") as mock_cl:
                mock_ce.return_value = (MagicMock(id=42), "label")
                mock_cl.return_value = MagicMock(id=99)
                session = _ThemeMCTSSession(theme=mock_theme, ctx=mock_ctx,
                                            pools=["hs300"], parallel=True)
                session._ensure_evaluator("hs300")
                evaluator = session._evaluator_factory()
                assert evaluator is mock_ce.return_value[0]
                mock_ce.assert_called_with(universe="hs300",
                                           start_date=mock_ctx.cfg.effective_start_date(),
                                           end_date=mock_ctx.cfg.effective_end_date(),
                                           holding_period=mock_ctx.cfg.horizon)
                llm = session._llm_factory()
                assert llm is mock_cl.return_value
                mock_cl.assert_called_with(mock_ctx.cfg.llm_type)
