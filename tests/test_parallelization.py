"""
并行化改造综合测试 — 覆盖 TimeTracker / Evaluator.clone() /
AsyncDeepSeekClient / _batch_run 并行模式 / smart pipeline 加速验证
"""

import asyncio
import io
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

# ═══════════════════════════════════════════════════════════
# 1. TimeTracker 单元测试
# ═══════════════════════════════════════════════════════════

class TestTimeTracker:
    def test_record_and_summary(self):
        from qsearch.engine._time_tracker import TimeTracker
        tt = TimeTracker()
        tt.record("a", 1.0)
        tt.record("a", 2.0)
        tt.record("b", 3.0)
        assert len(tt._times["a"]) == 2
        assert len(tt._times["b"]) == 1
        assert sum(tt._times["a"]) == 3.0

    def test_measure_context_manager(self):
        from qsearch.engine._time_tracker import TimeTracker
        tt = TimeTracker()
        with tt.measure("ctx"):
            time.sleep(0.01)
        assert 0.01 <= tt._times["ctx"][0] <= 0.05

    def test_thread_safety(self):
        from qsearch.engine._time_tracker import TimeTracker
        tt = TimeTracker()
        def worker():
            for _ in range(100):
                tt.record("concurrent", 0.001)

        threads = []
        for _ in range(4):
            import threading
            t = threading.Thread(target=worker)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()

        assert len(tt._times["concurrent"]) == 400

    def test_report_no_crash(self, caplog):
        from qsearch.engine._time_tracker import TimeTracker
        import logging
        caplog.set_level(logging.INFO, logger="qsearch.engine._time_tracker")
        tt = TimeTracker()
        tt.record("x", 1.0)
        import qsearch.engine._time_tracker as tt_mod
        old = tt_mod._tracker
        tt_mod._tracker = tt
        tt_mod.report()
        tt_mod._tracker = old

        output = caplog.text
        assert "x" in output
        assert "总耗时" in output


# ═══════════════════════════════════════════════════════════
# 2. Evaluator.clone() 单元测试
# ═══════════════════════════════════════════════════════════

class TestEvaluatorClone:
    def test_clone_keeps_same_config(self):
        from qsearch.engine.evaluator import Evaluator
        e1 = Evaluator(
            universe="hs300",
            start_date="2024-01-01",
            end_date="2024-12-31",
            horizon=10,
            use_mock_fallback=True,
        )
        e2 = e1.clone()
        assert e2.universe == e1.universe == "hs300"
        assert e2.horizon == e1.horizon == 10
        assert e2.start_date == e1.start_date
        assert e2.end_date == e1.end_date
        assert e2.use_mock_fallback == e1.use_mock_fallback

    def test_clone_has_independent_state(self):
        from qsearch.engine.evaluator import Evaluator
        e1 = Evaluator(use_mock_fallback=True)
        e2 = e1.clone()

        # Before data load, both should be unloaded
        assert e1._data_loaded == e2._data_loaded

        # Simulate independent data loading
        # Each clone loads its own data
        e1._data_loaded = True
        assert e2._data_loaded == False  # independent

    def test_clone_with_mock_evaluator(self):
        """Clone a mock evaluator and run a simple evaluation."""
        from qsearch.engine.evaluator import Evaluator
        e1 = Evaluator(use_mock_fallback=True)
        e2 = e1.clone()

        from qsearch.engine.zoo import AlphaZoo
        from qsearch.engine.llm.client import MockLLM

        zoo = AlphaZoo(":memory:")
        llm = MockLLM()

        entry = e2.evaluate("rank(close / open - 1)", zoo=zoo, llm_client=llm)
        assert entry is not None
        assert "rank_ic" in entry.metrics
        assert entry.expression == "rank(close / open - 1)"

    def test_clone_thread_safety(self):
        """Run evaluate() on clones from different threads."""
        from qsearch.engine.evaluator import Evaluator
        from qsearch.engine.zoo import AlphaZoo
        from qsearch.engine.llm.client import MockLLM

        base = Evaluator(use_mock_fallback=True)
        zoo = AlphaZoo(":memory:")
        llm = MockLLM()

        results = []

        def worker(idx):
            clone = base.clone()
            entry = clone.evaluate(
                f"rank(close / open - 1) + {idx * 0.01}",
                zoo=zoo, llm_client=llm,
            )
            results.append((idx, entry))

        with ThreadPoolExecutor(max_workers=4) as ex:
            futures = [ex.submit(worker, i) for i in range(5)]
            for f in futures:
                f.result()

        assert len(results) == 5


# ═══════════════════════════════════════════════════════════
# 3. AsyncDeepSeekClient 测试
# ═══════════════════════════════════════════════════════════

class TestAsyncDeepSeekClientPromptBuilding:
    """测试 AsyncDeepSeekClient 的 prompt 构建逻辑 (不调用真实 API)"""

    @pytest.fixture
    def client(self):
        try:
            from qsearch.engine.llm.async_client import AsyncDeepSeekClient
        except ImportError:
            pytest.skip("Skipped: async_client (deleted)")
            return
        # Create instance but don't use real API
        c = AsyncDeepSeekClient(api_key="test-key", max_concurrent=5)
        # Prevent actual API calls by setting max_retries=0
        c.max_retries = 0
        return c

    @pytest.mark.asyncio
    async def test_cost_report_sync(self, client):
        """cost_report 是同步方法，不应抛出异常"""
        report = client.cost_report()
        assert isinstance(report, dict)
        assert "total_calls" in report
        assert report["total_calls"] == 0

    @pytest.mark.asyncio
    async def test_generate_portrait_context_building(self, client):
        """验证 generate_portrait 的 context → prompt 构建"""
        context = {
            'current_formula': 'rank(close/open-1)',
            'refinement_dimension': 'effectiveness',
            'few_shot_examples': ['rank(ts_corr(close,volume,10))'],
            'forbidden_structures': ['ts_skewness'],
        }
        # Mock the _call method to verify prompt
        original_call = client._call

        async def mock_call(system, user, temperature=1.0, max_tokens=4096):
            assert "rank(close/open-1)" in system
            assert "effectiveness" in system
            assert "rank(ts_corr(close,volume,10))" in system
            assert "ts_skewness" in system
            return '{"name":"test","logic":"test logic","pseudo_code":"rank(close)","param_sets":[{"W1":5}]}'

        client._call = mock_call
        try:
            portrait = await client.generate_portrait(context)
            assert portrait.name == "test"
            assert portrait.pseudo_code == "rank(close)"
        finally:
            client._call = original_call

    @pytest.mark.asyncio
    async def test_batch_generate_portraits_parsing(self, client):
        """验证 batch_generate_portraits 的 JSON 数组解析"""

        async def mock_call(system, user, temperature=1.0, max_tokens=4096):
            return json.dumps([
                {"name": "A", "logic": "logA", "pseudo_code": "rank(a)", "param_sets": [{"W1": 5}]},
                {"name": "B", "logic": "logB", "pseudo_code": "rank(b)", "param_sets": [{"W1": 10}]},
            ])

        original_call = client._call
        client._call = mock_call
        try:
            result = await client.batch_generate_portraits({}, n=2)
            assert len(result) == 2
            assert result[0].name == "A"
            assert result[1].pseudo_code == "rank(b)"
        finally:
            client._call = original_call

    @pytest.mark.asyncio
    async def test_batch_generate_portraits_empty_on_parse_fail(self, client):
        """JSON 解析失败时应返回空列表"""

        async def mock_call(system, user, temperature=1.0, max_tokens=4096):
            return "not valid json"

        original_call = client._call
        client._call = mock_call
        try:
            result = await client.batch_generate_portraits({}, n=3)
            assert result == []
        finally:
            client._call = original_call

    @pytest.mark.asyncio
    async def test_propose_parameters_fallback(self, client):
        """propose_parameters 在 LLM 返回无效 JSON 时应回退为默认值"""

        async def mock_call(system, user, temperature=1.0, max_tokens=4096):
            return "invalid json"

        original_call = client._call
        client._call = mock_call
        try:
            result = await client.propose_parameters("rank(close, W1) + ts_mean(open, W2)")
            assert len(result) == 3
            assert "W1" in result[0]
            assert "W2" in result[0]
        finally:
            client._call = original_call

    @pytest.mark.asyncio
    async def test_evaluate_overfitting_downgrade(self, client):
        """evaluate_overfitting 在 parse 失败时应返回默认值 50.0"""

        async def mock_call(system, user, temperature=1.0, max_tokens=4096):
            return "not a number"

        original_call = client._call
        client._call = mock_call
        try:
            score = await client.evaluate_overfitting("rank(close)", {"rank_ic": 0.05})
            assert score == 50.0
        finally:
            client._call = original_call

    @pytest.mark.asyncio
    async def test_evaluate_interpretability_heuristic_downgrade(self, client):
        """evaluate_interpretability 在 LLM 失败时降级为启发式"""

        async def mock_call(system, user, temperature=1.0, max_tokens=4096):
            raise Exception("API error")

        original_call = client._call
        client._call = mock_call
        try:
            score = await client.evaluate_interpretability("rank(close)")
            # Heuristic fallback: simple formula should score ~70
            assert 50 <= score <= 100
        finally:
            client._call = original_call

    @pytest.mark.asyncio
    async def test_combined_evaluation_fallback(self, client):
        """合并评估失败后应降级为分步调用"""

        call_count = 0

        async def mock_call(system, user, temperature=1.0, max_tokens=4096):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return "garbage"  # combined call fails
            if call_count == 2:
                return "85"  # overfitting
            if call_count == 3:
                return "60"  # interpretability
            return "0"

        original_call = client._call
        client._call = mock_call
        try:
            of, interp = await client.evaluate_overfitting_and_interpretability("rank(close)")
            assert of == 85.0
            assert interp == 60.0
            assert call_count == 3  # combined failed + 2 separate calls
        finally:
            client._call = original_call

    @pytest.mark.asyncio
    async def test_semaphore_limits_concurrency(self, client):
        """验证 Semaphore 限制并发数 (mock _get_client 保留 _call 内 semaphore)"""
        client.max_concurrent = 2
        client._semaphore = asyncio.Semaphore(2)

        in_flight = 0
        max_in_flight = 0
        lock = asyncio.Lock()

        class _MockAsyncCompletions:
            async def create(self, *a, **kw):
                nonlocal in_flight, max_in_flight
                async with lock:
                    in_flight += 1
                    max_in_flight = max(max_in_flight, in_flight)
                await asyncio.sleep(0.05)
                async with lock:
                    in_flight -= 1
                class _Choice:
                    class _Msg:
                        content = "ok"
                        reasoning_content = None
                    message = _Msg()
                    def __init__(self): pass
                class _Resp:
                    choices = [_Choice()]
                    usage = None
                    def __init__(self): pass
                return _Resp()

        class _MockChat:
            completions = _MockAsyncCompletions()

        class _MockClient:
            chat = _MockChat()

        original_get_client = client._get_client
        client._get_client = lambda: _MockClient()
        try:
            tasks = [client._call("sys", "user") for _ in range(10)]
            await asyncio.gather(*tasks)
            assert max_in_flight <= 2, f"max_in_flight={max_in_flight}, expected ≤2"
        finally:
            client._get_client = original_get_client


# ═══════════════════════════════════════════════════════════
# 4. _batch_run.py 并行模式测试
# ═══════════════════════════════════════════════════════════

class TestBatchRunParallel:
    # ── Custom Evaluator subclass that returns non-zero mock metrics ──
    # This passes both the MCTS threshold and AlphaZoo quality gate
    class _NonZeroMockEvaluator:
        """Duck-typed evaluator that returns valid-looking metrics.
        Used instead of Evaluator() to bypass quality gates in mock mode.
        """
        from qsearch.engine.evaluator import Evaluator as _BaseEval

        class NonZeroEval(_BaseEval):
            def _compute_mock_metrics(self, formula="", error_category=None):
                return {
                    "ic_mean": 0.02, "rank_ic": 0.03,
                    "ic_ir": 0.5, "rank_ir": 0.4,
                    "sharpe": 1.2, "turnover": 0.3,
                    "max_drawdown": 0.05, "annual_return": 0.05,
                    "ic_win_rate": 0.55,
                    "metric_path": "full",
                    "n_stocks_evaluated": 100, "n_dates_evaluated": 50,
                    "ic_half_life": 15.0, "max_industry_weight": 0.1,
                    "oos_rank_ic": 0.01, "oos_ic_ir": 0.2, "ic_stability": 0.8,
                }
            def get_data_info(self):
                return {"universe": "test", "is_mock": False,
                        "n_stocks": 100, "start_date": "2024-01-01",
                        "end_date": "2024-12-31", "horizon": 5}

        @classmethod
        def create(cls):
            return cls.NonZeroEval(use_mock_fallback=True)

    def test_run_single_seed_worker(self):
        """_run_single_seed_worker 能正确运行单个种子搜索"""
        from qsearch.engine._batch_run import _run_single_seed_worker

        evaluator = self._NonZeroMockEvaluator.create()
        result = _run_single_seed_worker(
            seed="rank(close/open-1)", label="test_A",
            budget=2, evaluator=evaluator, llm_type="mock",
            stock_pool="demo", holding_period=5,
        )
        label, seed, zoo_i, entries, mcts = result
        assert label == "test_A"
        assert seed == "rank(close/open-1)"
        assert len(zoo_i) > 0
        assert mcts is not None

    def test_run_seeds_parallel(self):
        """run_seeds_parallel 能并行运行所有种子"""
        from qsearch.engine._batch_run import run_seeds_parallel, SEEDS

        evaluator = self._NonZeroMockEvaluator.create()

        results = run_seeds_parallel(
            seeds=SEEDS[:3],  # only 3 seeds for speed
            budget=2,
            evaluator=evaluator,
            llm_type="mock",
            stock_pool="demo",
            holding_period=5,
            max_workers=3,
        )

        assert len(results) == 3
        for label, seed, zoo_i, mcts in results:
            assert label in [s[1] for s in SEEDS[:3]]
            assert len(zoo_i) > 0

    def test_parallel_results_merge_into_zoo(self):
        """并行搜索的结果应能正确合并到持久化 zoo"""
        from qsearch.engine._batch_run import run_seeds_parallel, SEEDS
        from qsearch.engine.zoo import AlphaZoo

        evaluator = self._NonZeroMockEvaluator.create()
        zoo = AlphaZoo(":memory:")

        results = run_seeds_parallel(
            seeds=SEEDS[:2], budget=2, evaluator=evaluator,
            llm_type="mock", stock_pool="demo", holding_period=5, max_workers=2,
        )

        total_merged = 0
        for label, seed, zoo_i, mcts in results:
            for e in zoo_i:
                if zoo.add(e):
                    total_merged += 1

        assert total_merged > 0
        assert len(zoo) == total_merged

    def test_async_deepseek_client_importable(self):
        """验证 AsyncDeepSeekClient 可导入且构造不报错"""
        try:
            from qsearch.engine.llm.async_client import AsyncDeepSeekClient
        except ImportError:
            pytest.skip("Skipped: async_client (deleted)")
            return
        c = AsyncDeepSeekClient(api_key="test")
        assert c.model is not None
        assert c._semaphore is not None
        report = c.cost_report()
        assert report["total_calls"] == 0


# ═══════════════════════════════════════════════════════════
# 5. 智能管线并行配置验证
# ═══════════════════════════════════════════════════════════

class TestSmartPipelineParallelConfig:
    """验证 smart pipeline 的并行配置正确传递到搜索层"""

    def test_pipeline_config_has_parallel_fields(self):
        from qsearch.pipeline.context import PipelineConfig
        cfg = PipelineConfig(
            mcts_parallel=True,
            mcts_workers=4,
        )
        assert cfg.mcts_parallel is True
        assert cfg.mcts_workers == 4

    def test_pipeline_runner_parses_parallel_args(self):
        """验证 _build_config 的 mode/pools_str 参数映射"""
        from qsearch.pipeline.runner import _build_config

        # smart mode with custom pools
        cfg = _build_config("smart", "hs300,csi500")
        assert cfg.mode == "smart"
        assert "hs300" in cfg.stock_pools
        assert "csi500" in cfg.stock_pools

        # mock mode applies overrides
        cfg_mock = _build_config("mock", "")
        assert cfg_mock.mode == "mock"
        assert cfg_mock.llm_type == "mock"
        assert cfg_mock.llm_type == "mock"

        # PipelineConfig can set parallel fields directly
        from qsearch.core.config.pipeline import PipelineConfig
        pcfg = PipelineConfig()
        pcfg.mcts_parallel = True
        pcfg.mcts_workers = 8
        assert pcfg.mcts_parallel is True
        assert pcfg.mcts_workers == 8

    def test_theme_mcts_session_passes_parallel_to_searcher(self):
        """验证 _ThemeMCTSSession 的 parallel 设置传给 ParallelContinuousSearch"""
        from unittest.mock import patch, MagicMock

        # Create a minimal mock context
        mock_ctx = MagicMock()
        mock_ctx.cfg.llm_type = "mock"
        mock_ctx.cfg.start_date = "2024-01-01"
        mock_ctx.cfg.end_date = "2024-12-31"
        mock_ctx.cfg.db_path = ":memory:"
        mock_ctx.zoo = MagicMock()

        from qsearch.pipeline.smart_pipeline import _ThemeMCTSSession
        mock_theme = MagicMock()
        mock_theme.name = "test_theme"
        session = _ThemeMCTSSession(
            theme=mock_theme,
            ctx=mock_ctx,
            pools=["hs300"],
            probe_iters=2,
            deep_iters=2,
            round_depth=1,
            budget_per_search=2,
            parallel=True,
            workers=4,
        )

        assert session.parallel is True
        assert session.workers == 4

        # Verify the parallel flag causes ParallelContinuousSearch import
        # The import is inside _run_one_round() using absolute from .._parallel_search
        with patch("qsearch.engine._parallel_search.ParallelContinuousSearch") as mock_pcs:
            mock_instance = MagicMock()
            mock_pcs.return_value = mock_instance

            session.run()
            mock_pcs.assert_called()
            _, kwargs = mock_pcs.call_args
            assert "target_iterations" in kwargs


# ═══════════════════════════════════════════════════════════
# 6. 边界条件测试
# ═══════════════════════════════════════════════════════════

class TestEdgeCases:
    def test_empty_seeds_list(self):
        """空种子列表不应报错"""
        from qsearch.engine._batch_run import run_seeds_parallel
        from qsearch.engine.evaluator import Evaluator

        evaluator = Evaluator(use_mock_fallback=True)
        results = run_seeds_parallel(
            seeds=[], budget=2, evaluator=evaluator,
            llm_type="mock", stock_pool="demo", holding_period=5, max_workers=2,
        )
        assert results == []

    def test_single_seed(self):
        """单个种子的并行模式应正常工作"""
        from qsearch.engine._batch_run import run_seeds_parallel
        from qsearch.engine.evaluator import Evaluator

        evaluator = Evaluator(use_mock_fallback=True)
        results = run_seeds_parallel(
            seeds=[("rank(close/open-1)", "single")],
            budget=2, evaluator=evaluator,
            llm_type="mock", stock_pool="demo", holding_period=5, max_workers=1,
        )
        assert len(results) == 1

    def test_invalid_seed_skipped(self):
        """无效种子应被跳过"""
        from qsearch.engine._batch_run import run_seeds_parallel, SEEDS
        from qsearch.engine.evaluator import Evaluator
        from qsearch.engine._expression_tools import ExpressionTools

        evaluator = Evaluator(use_mock_fallback=True)

        # Add an invalid seed
        seeds = list(SEEDS[:2]) + [("invalid@@@formula!!!", "invalid_seed")]
        results = run_seeds_parallel(
            seeds=seeds, budget=2, evaluator=evaluator,
            llm_type="mock", stock_pool="demo", holding_period=5, max_workers=2,
        )
        # Invalid seed should be skipped silently
        assert len(results) == 2

    def test_workers_greater_than_seeds(self):
        """workers > seeds 时不应报错 (should handle gracefully)"""
        from qsearch.engine._batch_run import run_seeds_parallel
        from qsearch.engine.evaluator import Evaluator

        evaluator = Evaluator(use_mock_fallback=True)
        results = run_seeds_parallel(
            seeds=[("rank(close/open-1)", "A")],
            budget=2, evaluator=evaluator,
            llm_type="mock", stock_pool="demo", holding_period=5, max_workers=10,
        )
        assert len(results) == 1

    def test_evaluator_clone_with_no_provider(self):
        """没有 DataProvider 时 clone 不应报错"""
        from qsearch.engine.evaluator import Evaluator
        e = Evaluator(use_mock_fallback=True)
        c = e.clone()
        assert c is not None
        assert c.provider is None

    def test_timing_report_empty(self, caplog):
        """没有计时数据时 report 不应报错"""
        from qsearch.engine._time_tracker import TimeTracker
        import logging
        caplog.set_level(logging.INFO, logger="qsearch.engine._time_tracker")
        tt = TimeTracker()

        import qsearch.engine._time_tracker as tt_mod
        old = tt_mod._tracker
        tt_mod._tracker = tt
        tt_mod.report()
        tt_mod._tracker = old

        output = caplog.text
        assert "无计时数据" in output or "耗时明细" in output


# ═══════════════════════════════════════════════════════════
# 7. 完整管线集成测试 (mock 模式下跑 smart pipeline)
# ═══════════════════════════════════════════════════════════

@pytest.mark.skipif(
    not os.environ.get("QUANTGPT_RUN_INTEGRATION"),
    reason="Integration test. Set QUANTGPT_RUN_INTEGRATION=1 to run.",
)
class TestSmartPipelineIntegration:
    """验证 smart pipeline 在 mock 模式下能完整跑通且并行参数生效"""

    def test_smart_pipeline_mock_serial(self):
        """smart pipeline serial mode should complete without error"""
        from qsearch.pipeline.context import PipelineConfig, PipelineContext

        cfg = PipelineConfig(
            mode="smart",
            llm_type="mock",
            smart_n_themes=1,
            smart_mcts_probe_iters=2,
            smart_mcts_deep_iters=2,
            smart_mcts_max_rounds=1,
            smart_skip_diff=True,
            smart_skip_ga=True,
            smart_skip_gate=True,
            mcts_parallel=False,
            mcts_workers=1,
            stock_pools=["small_scale"],
            no_kb_writeback=True,
        )
        ctx = PipelineContext(cfg)
        from qsearch.pipeline.smart_pipeline import SmartPipeline
        sp = SmartPipeline(ctx)
        # Should not raise
        sp.run()
        ctx.close()
        assert True

    def test_smart_pipeline_mock_parallel(self):
        """smart pipeline parallel mode should complete without error"""
        from qsearch.pipeline.context import PipelineConfig, PipelineContext

        cfg = PipelineConfig(
            mode="smart",
            llm_type="mock",
            smart_n_themes=1,
            smart_mcts_probe_iters=2,
            smart_mcts_deep_iters=2,
            smart_mcts_max_rounds=1,
            smart_skip_diff=True,
            smart_skip_ga=True,
            smart_skip_gate=True,
            mcts_parallel=True,
            mcts_workers=2,
            stock_pools=["small_scale"],
            no_kb_writeback=True,
        )
        ctx = PipelineContext(cfg)
        from qsearch.pipeline.smart_pipeline import SmartPipeline
        sp = SmartPipeline(ctx)
        sp.run()
        ctx.close()
        assert True
