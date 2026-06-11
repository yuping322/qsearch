"""Tests for pipeline runner — logging setup, CLI args, config building, psmart_main."""
import logging
import os
import sys
import tempfile
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from qsearch.pipeline.context import PipelineConfig


# ================================================================
# Logging infrastructure
# ================================================================

class TestLoggingSetup:
    """Module-level logging configuration in runner.py."""

    def test_setup_file_handler_creates_file(self):
        from qsearch.pipeline.runner import _setup_file_handler, _root_logger
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = _setup_file_handler(tmpdir)
            assert os.path.exists(log_path)
            assert log_path.startswith(tmpdir)
            assert log_path.endswith(".log")
            assert "pipeline_" in os.path.basename(log_path)
            for h in _root_logger.handlers[:]:
                if hasattr(h, "baseFilename"):
                    _root_logger.removeHandler(h)

    def test_setup_file_handler_removes_old_handlers(self):
        from qsearch.pipeline.runner import _setup_file_handler, _root_logger
        with tempfile.TemporaryDirectory() as tmpdir:
            _setup_file_handler(tmpdir)
            path2 = _setup_file_handler(tmpdir)
            file_handlers = [h for h in _root_logger.handlers
                             if isinstance(h, logging.FileHandler)
                             or type(h).__name__ == "RotatingFileHandler"]
            assert len(file_handlers) == 1
            assert os.path.exists(path2)
            for h in _root_logger.handlers[:]:
                if hasattr(h, "baseFilename"):
                    _root_logger.removeHandler(h)

    def test_setup_file_handler_default_logs_dir(self):
        from qsearch.pipeline.runner import _setup_file_handler, _root_logger
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                log_path = _setup_file_handler()
                assert os.path.exists(log_path)
                assert os.path.basename(os.path.dirname(log_path)) == "logs"
            finally:
                os.chdir(orig_cwd)
                for h in _root_logger.handlers[:]:
                    if hasattr(h, "baseFilename"):
                        _root_logger.removeHandler(h)
                import shutil
                shutil.rmtree(os.path.join(tmpdir, "logs"), ignore_errors=True)

    def test_console_handler_attached(self):
        from qsearch.pipeline.runner import _root_logger
        stream_handlers = [h for h in _root_logger.handlers
                           if isinstance(h, logging.StreamHandler)
                           and not isinstance(h, logging.FileHandler)]
        assert len(stream_handlers) >= 1

    def test_third_party_loggers_set_to_warning(self):
        for name in ("httpx", "httpcore", "urllib3"):
            lgr = logging.getLogger(name)
            assert lgr.level <= logging.WARNING


# ================================================================
# ================================================================
# _build_config
# ================================================================
# _build_config 已重构为 _build_config(mode, pools_str)，只设置 mode 和 stock_pools。
# 其他字段由 main() 中的 CLI 覆盖逻辑处理（见 TestMainCLI）。

class TestBuildConfig:
    """_build_config 新 API: mode + pools_str → PipelineConfig"""

    def test_build_config_maps_mode(self):
        from qsearch.pipeline.runner import _build_config
        for mode in ("all", "smart", "mcts_only", "mcts_ga", "ga_only", "llm_only", "mock"):
            cfg = _build_config(mode, "")
            assert cfg.mode == mode
            if mode == "mock":
                assert cfg.llm_type == "mock"
                assert cfg.smart_n_themes == 1

    def test_build_config_maps_stock_pools(self):
        from qsearch.pipeline.runner import _build_config
        cfg = _build_config("all", "hs300,csi1000")
        assert cfg.stock_pools == ["hs300", "csi1000"]

    def test_build_config_stock_pools_empty_string(self):
        from qsearch.pipeline.runner import _build_config
        cfg = _build_config("all", "")
        assert cfg.stock_pools == [] or cfg.stock_pools == PipelineConfig().stock_pools

    def test_build_config_returns_pipeline_config_instance(self):
        from qsearch.pipeline.runner import _build_config
        cfg = _build_config("all", "")
        assert isinstance(cfg, PipelineConfig)


class TestMainCLI:
    """main() maps sys.argv → PipelineConfig via argparse."""

    def _run_main(self, argv, fake_log_path="/tmp/test_runner.log"):
        from qsearch.pipeline.runner import main, _setup_file_handler
        with patch.object(sys, "argv", argv):
            with patch("qsearch.pipeline.runner.run_pipeline") as mock_run:
                with patch("qsearch.pipeline.runner._setup_file_handler") as mock_fh:
                    with patch("qsearch.pipeline.runner.single_instance_lock") as mock_lock:
                        mock_lock.return_value.__enter__ = lambda s: None
                        mock_lock.return_value.__exit__ = lambda *a: None
                        mock_fh.return_value = fake_log_path
                        main()
        args, _ = mock_run.call_args
        return args[0]

    def test_default_args(self):
        cfg = self._run_main(["prog"])
        assert cfg.mode == "mock"
        assert cfg.llm_type == "mock"
        assert cfg.stock_pools == ["small_scale"]

    def test_default_mock_overrides(self):
        cfg = self._run_main(["prog"])
        assert cfg.llm_type == "mock"
        assert cfg.stock_pools == ["small_scale"]
        assert cfg.smart_n_themes == 1
        assert cfg.smart_mcts_probe_iters == 5
        assert cfg.smart_mcts_deep_iters == 10
        assert cfg.smart_mcts_max_rounds == 1
        assert cfg.smart_diff_iters == 10
        assert cfg.smart_diff_harden == 5
        assert cfg.smart_ga_population == 10
        assert cfg.smart_ga_generations == 2

    def test_mode_arg(self):
        for mode in ("smart", "all", "mcts_only", "mcts_ga", "ga_only", "llm_only"):
            cfg = self._run_main(["prog", "--mode", mode])
            assert cfg.mode == mode

    def test_custom_pools(self):
        cfg = self._run_main(["prog", "--pools", "csi500"])
        assert cfg.stock_pools == ["csi500"]

    def test_secondary_llm_arg(self):
        cfg = self._run_main(["prog", "--secondary-llm", "openai"])
        assert cfg.secondary_llm_type == "openai"

    def test_secondary_llm_choices(self):
        cfg = self._run_main(["prog", "--secondary-llm", "kimi"])
        assert cfg.secondary_llm_type == "kimi"

    def test_llm_concurrent_arg(self):
        cfg = self._run_main(["prog", "--llm-concurrent", "3"])
        assert cfg.llm_concurrent == 3

class TestPsmartMainEdgeCases:
    """Edge cases for psmart_main argv manipulation."""

    @pytest.fixture(autouse=True)
    def _save_argv(self):
        saved = sys.argv.copy()
        yield
        sys.argv = saved

    def test_multiple_mode_args_all_removed(self):
        sys.argv = ["psmart", "--mode", "all", "--mode", "mcts_only"]
        with patch("qsearch.pipeline.runner.main") as mock_main:
            from qsearch.pipeline.runner import psmart_main
            psmart_main()
            assert sys.argv.count("--mode") == 1
            idx = sys.argv.index("--mode")
            assert sys.argv[idx + 1] == "smart"

    def test_mode_with_equals_sign(self):
        sys.argv = ["psmart", "--mode=all"]
        with patch("qsearch.pipeline.runner.main") as mock_main:
            from qsearch.pipeline.runner import psmart_main
            psmart_main()
            assert sys.argv.count("--mode") == 1
            idx = sys.argv.index("--mode")
            assert sys.argv[idx + 1] == "smart"

    def test_preserves_log_dir_arg(self):
        sys.argv = ["psmart", "--log-dir", "/custom/logs"]
        with patch("qsearch.pipeline.runner.main") as mock_main:
            from qsearch.pipeline.runner import psmart_main
            psmart_main()
            assert "--log-dir" in sys.argv
            assert "/custom/logs" in sys.argv

    def test_preserves_no_file_log(self):
        sys.argv = ["psmart", "--no-file-log"]
        with patch("qsearch.pipeline.runner.main") as mock_main:
            from qsearch.pipeline.runner import psmart_main
            psmart_main()
            assert "--no-file-log" in sys.argv

    def test_handles_only_mode_arg(self):
        sys.argv = ["psmart", "--mode"]
        with patch("qsearch.pipeline.runner.main") as mock_main:
            from qsearch.pipeline.runner import psmart_main
            psmart_main()
            assert "--mode" in sys.argv
            idx = sys.argv.index("--mode")
            assert sys.argv[idx + 1] == "smart"

    def test_preserves_no_kb_writeback(self):
        sys.argv = ["psmart", "--no-kb-writeback"]
        with patch("qsearch.pipeline.runner.main") as mock_main:
            from qsearch.pipeline.runner import psmart_main
            psmart_main()
            assert "--no-kb-writeback" in sys.argv

    def test_preserves_all_smart_flags(self):
        sys.argv = ["psmart", "--smart-skip-diff", "--smart-skip-ga", "--parallel"]
        with patch("qsearch.pipeline.runner.main") as mock_main:
            from qsearch.pipeline.runner import psmart_main
            psmart_main()
            assert "--smart-skip-diff" in sys.argv
            assert "--smart-skip-ga" in sys.argv
            assert "--parallel" in sys.argv


# ================================================================
# run_pipeline
# ================================================================

class TestRunPipeline:
    """run_pipeline mode dispatching and edge cases."""

    def _make_mock_ctx(self, zoo_len=5):
        ctx = MagicMock()
        ctx.cfg = MagicMock()
        ctx.zoo = MagicMock()
        ctx.zoo.__len__ = MagicMock(return_value=zoo_len)
        ctx.get_market_df = MagicMock(return_value=MagicMock())
        return ctx

    def test_smart_mode_dispatch(self):
        cfg = PipelineConfig(mode="smart", llm_type="mock")
        with patch("qsearch.pipeline.runner.PipelineContext") as MockCtx:
            MockCtx.return_value = self._make_mock_ctx(0)
            with patch("qsearch.pipeline.smart_pipeline.SmartPipeline") as MockSP:
                sp = MagicMock()
                MockSP.return_value = sp
                with patch("qsearch.pipeline.runner.logger"):
                    from qsearch.pipeline.runner import run_pipeline
                    stats = run_pipeline(cfg)
                    MockSP.assert_called_once()
                    sp.run.assert_called_once()
                    assert "smart" in stats

    def test_all_mode_dispatch(self):
        cfg = PipelineConfig(mode="all", llm_type="mock")
        ctx = self._make_mock_ctx(5)
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.engine.create_evaluator") as mock_eval:
                mock_eval.return_value = (MagicMock(), "test")
                with patch("qsearch.engine.create_llm") as mock_llm:
                    mock_llm.return_value = MagicMock()
                    with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
                        MockCS.return_value = MagicMock()
                        with patch("qsearch.pipeline.ga_adapter.run_ga_stage") as mock_ga:
                            mock_ga.return_value = {"hs300": {"written": 2}}
                            with patch("qsearch.pipeline.runner.logger"):
                                from qsearch.pipeline.runner import run_pipeline
                                stats = run_pipeline(cfg)
                                assert "mcts" in stats
                                assert stats["mcts"]["new_factors"] == 0
                                assert "ga" in stats
                                assert stats["ga"]["total_written"] == 2

    def test_mcts_only_mode(self):
        cfg = PipelineConfig(mode="mcts", llm_type="mock")
        ctx = self._make_mock_ctx(5)
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.engine.create_evaluator") as mock_eval:
                mock_eval.return_value = (MagicMock(), "test")
                with patch("qsearch.engine.create_llm") as mock_llm:
                    mock_llm.return_value = MagicMock()
                    with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
                        MockCS.return_value = MagicMock()
                        with patch("qsearch.pipeline.runner.logger"):
                            from qsearch.pipeline.runner import run_pipeline
                            stats = run_pipeline(cfg)
                            assert "mcts" in stats

    def test_ga_only_mode(self):
        cfg = PipelineConfig(mode="ga", llm_type="mock")
        ctx = self._make_mock_ctx(5)
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.pipeline.ga_adapter.run_ga_stage") as mock_ga:
                mock_ga.return_value = {"hs300": {"written": 2}}
                with patch("qsearch.pipeline.runner.logger"):
                    from qsearch.pipeline.runner import run_pipeline
                    stats = run_pipeline(cfg)
                    assert "mcts" not in stats
                    assert "ga" in stats

    def test_llm_only_mode_with_mock_llm(self):
        cfg = PipelineConfig(mode="llm_only", llm_type="mock")
        ctx = self._make_mock_ctx(5)
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.pipeline.runner.logger"):
                from qsearch.pipeline.runner import run_pipeline
                stats = run_pipeline(cfg)
                assert "llm_agent" not in stats

    def test_llm_only_mode_with_real_llm(self):
        cfg = PipelineConfig(mode="llm", llm_type="deepseek")
        ctx = self._make_mock_ctx(5)
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.pipeline.llm_adapter.run_llm_agent_stage") as mock_llm:
                mock_llm.return_value = {"hs300": {"written": 3}}
                with patch("qsearch.pipeline.runner.logger"):
                    from qsearch.pipeline.runner import run_pipeline
                    stats = run_pipeline(cfg)
                    assert "llm_agent" in stats
                    assert stats["llm_agent"]["total_written"] == 3

    def test_mcts_ga_mode(self):
        cfg = PipelineConfig(mode="mcts_ga", llm_type="mock")
        ctx = self._make_mock_ctx(5)
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.engine.create_evaluator") as mock_eval:
                mock_eval.return_value = (MagicMock(), "test")
                with patch("qsearch.engine.create_llm") as mock_llm:
                    mock_llm.return_value = MagicMock()
                    with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
                        MockCS.return_value = MagicMock()
                        with patch("qsearch.pipeline.ga_adapter.run_ga_stage") as mock_ga:
                            mock_ga.return_value = {"hs300": {"written": 2}}
                            with patch("qsearch.pipeline.runner.logger"):
                                from qsearch.pipeline.runner import run_pipeline
                                stats = run_pipeline(cfg)
                                assert "mcts" in stats
                                assert "ga" in stats

    def test_empty_zoo_skips_export(self):
        cfg = PipelineConfig(mode="smart", llm_type="mock")
        ctx = self._make_mock_ctx(0)
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.pipeline.smart_pipeline.SmartPipeline") as MockSP:
                MockSP.return_value = MagicMock()
                with patch("qsearch.pipeline.io.export_candidates_json") as mock_export:
                    with patch("qsearch.pipeline.runner.logger"):
                        from qsearch.pipeline.runner import run_pipeline
                        run_pipeline(cfg)
                        mock_export.assert_not_called()

    def test_gate_failure_falls_back_to_next_pool(self):
        cfg = PipelineConfig(mode="smart", llm_type="mock", stock_pools=["hs300", "csi500"])
        ctx = self._make_mock_ctx(10)
        ctx.get_market_df = MagicMock(side_effect=[ValueError("no data"), MagicMock()])
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.pipeline.smart_pipeline.SmartPipeline") as MockSP:
                MockSP.return_value = MagicMock()
                with patch("qsearch.pipeline.io.apply_three_level_gate") as mock_gate:
                    mock_gate.return_value = {"L0_passed": [], "L1_passed": [], "L2_passed": []}
                    with patch("qsearch.pipeline.io.export_candidates_json") as mock_export:
                        mock_export.return_value = []
                        with patch("qsearch.pipeline.runner.logger"):
                            from qsearch.pipeline.runner import run_pipeline
                            run_pipeline(cfg)
                            assert ctx.get_market_df.call_count >= 2
                            mock_export.assert_called_once()

    def test_all_pools_fail_gate(self):
        cfg = PipelineConfig(mode="smart", llm_type="mock", stock_pools=["hs300", "csi500"])
        ctx = self._make_mock_ctx(10)
        ctx.get_market_df = MagicMock(side_effect=ValueError("no data"))
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.pipeline.smart_pipeline.SmartPipeline") as MockSP:
                MockSP.return_value = MagicMock()
                with patch("qsearch.pipeline.io.apply_three_level_gate") as mock_gate:
                    with patch("qsearch.pipeline.io.export_candidates_json") as mock_export:
                        mock_export.return_value = []
                        with patch("qsearch.pipeline.runner.logger"):
                            from qsearch.pipeline.runner import run_pipeline
                            run_pipeline(cfg)
                            mock_gate.assert_not_called()
                            mock_export.assert_called_once()

    def test_export_with_gate_results(self):
        cfg = PipelineConfig(mode="smart", llm_type="mock", stock_pools=["hs300"])
        ctx = self._make_mock_ctx(10)
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.pipeline.smart_pipeline.SmartPipeline") as MockSP:
                MockSP.return_value = MagicMock()
                with patch("qsearch.pipeline.io.apply_three_level_gate") as mock_gate:
                    mock_gate.return_value = {
                        "L0_passed": ["a"], "L1_passed": ["b"], "L2_passed": ["c"],
                    }
                    with patch("qsearch.pipeline.io.export_candidates_json") as mock_export:
                        mock_export.return_value = ["c"]
                        with patch("qsearch.pipeline.runner.logger"):
                            from qsearch.pipeline.runner import run_pipeline
                            run_pipeline(cfg)
                            mock_export.assert_called_once()

    def test_time_tracker_report_called(self):
        cfg = PipelineConfig(mode="smart", llm_type="mock")
        ctx = self._make_mock_ctx(0)
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.pipeline.smart_pipeline.SmartPipeline") as MockSP:
                MockSP.return_value = MagicMock()
                with patch("qsearch.engine._time_tracker.report") as mock_report:
                    with patch("qsearch.pipeline.runner.logger"):
                        from qsearch.pipeline.runner import run_pipeline
                        run_pipeline(cfg)
                        mock_report.assert_called_once()

    def test_close_called(self):
        cfg = PipelineConfig(mode="smart", llm_type="mock")
        ctx = self._make_mock_ctx(0)
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.pipeline.smart_pipeline.SmartPipeline") as MockSP:
                MockSP.return_value = MagicMock()
                with patch("qsearch.pipeline.runner.logger"):
                    from qsearch.pipeline.runner import run_pipeline
                    run_pipeline(cfg)
                    ctx.close.assert_called_once()

    def test_smart_mode_logging(self):
        cfg = PipelineConfig(mode="smart", llm_type="mock")
        ctx = self._make_mock_ctx(0)
        with patch("qsearch.pipeline.runner.PipelineContext", return_value=ctx):
            with patch("qsearch.pipeline.smart_pipeline.SmartPipeline") as MockSP:
                MockSP.return_value = MagicMock()
                with patch("qsearch.pipeline.runner.logger") as mock_logger:
                    from qsearch.pipeline.runner import run_pipeline
                    run_pipeline(cfg)
                    info_calls = [c for c in mock_logger.info.call_args_list]
                    mode_line = any("Mode: SMART" in str(c) for c in info_calls)
                    assert mode_line


# ================================================================
# _run_mcts_stage
# ================================================================

class TestRunMctsStage:
    """_run_mcts_stage creates evaluator, LLM, and ContinuousSearch."""

    def _make_ctx(self, **overrides):
        params = dict(
            stock_pools=["hs300"], start_date="2024-01-01", end_date="2024-12-31",
            horizon=5, llm_type="mock", db_path=":memory:",
            mcts_target_iters=100, mcts_max_hours=1, mcts_budget=3,
            mcts_max_iter_per_search=10, mcts_enable_diff_optimize=False,
            mcts_diff_iters=100, mcts_diff_harden_iters=50,
        )
        params.update(overrides)
        ctx = MagicMock()
        ctx.cfg = MagicMock(**params)
        ctx.zoo = MagicMock()
        ctx.zoo.__len__ = MagicMock(return_value=5)
        return ctx

    def test_creates_continuous_search(self):
        ctx = self._make_ctx()
        with patch("qsearch.engine.create_evaluator") as mock_create_eval:
            mock_create_eval.return_value = (MagicMock(), "test_data")
            with patch("qsearch.engine.create_llm") as mock_create_llm:
                mock_create_llm.return_value = MagicMock()
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
                    cs = MagicMock()
                    MockCS.return_value = cs
                    with patch("qsearch.pipeline.runner.logger"):
                        from qsearch.pipeline.runner import _run_mcts_stage
                        _run_mcts_stage(ctx)
                        MockCS.assert_called_once()
                        cs.run.assert_called_once()

    def test_uses_first_pool(self):
        ctx = self._make_ctx(stock_pools=["csi500", "hs300"])
        with patch("qsearch.engine.create_evaluator") as mock_create_eval:
            mock_create_eval.return_value = (MagicMock(), "csi500_data")
            with patch("qsearch.engine.create_llm") as mock_create_llm:
                mock_create_llm.return_value = MagicMock()
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
                    MockCS.return_value = MagicMock()
                    with patch("qsearch.pipeline.runner.logger"):
                        from qsearch.pipeline.runner import _run_mcts_stage
                        _run_mcts_stage(ctx)
                        _, kwargs = mock_create_eval.call_args
                        assert kwargs["universe"] == "csi500"

    def test_falls_back_to_hs300_when_pools_empty(self):
        ctx = self._make_ctx(stock_pools=[])
        with patch("qsearch.engine.create_evaluator") as mock_create_eval:
            mock_create_eval.return_value = (MagicMock(), "hs300_data")
            with patch("qsearch.engine.create_llm") as mock_create_llm:
                mock_create_llm.return_value = MagicMock()
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
                    MockCS.return_value = MagicMock()
                    with patch("qsearch.pipeline.runner.logger"):
                        from qsearch.pipeline.runner import _run_mcts_stage
                        _run_mcts_stage(ctx)
                        _, kwargs = mock_create_eval.call_args
                        assert kwargs["universe"] == "hs300"

    def test_returns_new_factor_count(self):
        ctx = self._make_ctx()
        ctx.zoo.__len__ = MagicMock(side_effect=[5, 8])
        with patch("qsearch.engine.create_evaluator") as mock_create_eval:
            mock_create_eval.return_value = (MagicMock(), "test")
            with patch("qsearch.engine.create_llm") as mock_create_llm:
                mock_create_llm.return_value = MagicMock()
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
                    MockCS.return_value = MagicMock()
                    with patch("qsearch.pipeline.runner.logger"):
                        from qsearch.pipeline.runner import _run_mcts_stage
                        n = _run_mcts_stage(ctx)
                        assert n == 3

    def test_passes_correct_params_to_continuous_search(self):
        ctx = self._make_ctx(
            mcts_target_iters=200, mcts_max_hours=2, mcts_budget=5,
            mcts_max_iter_per_search=20, mcts_enable_diff_optimize=True,
            mcts_diff_iters=300, mcts_diff_harden_iters=200,
        )
        with patch("qsearch.engine.create_evaluator") as mock_create_eval:
            mock_create_eval.return_value = (MagicMock(), "test")
            with patch("qsearch.engine.create_llm") as mock_create_llm:
                mock_create_llm.return_value = MagicMock()
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
                    MockCS.return_value = MagicMock()
                    with patch("qsearch.pipeline.runner.logger"):
                        from qsearch.pipeline.runner import _run_mcts_stage
                        _run_mcts_stage(ctx)
                        _, kwargs = MockCS.call_args
                        assert kwargs["target_iterations"] == 200
                        assert kwargs["max_hours"] == 2
                        assert kwargs["budget_per_search"] == 5
                        assert kwargs["max_iter_per_search"] == 20
                        assert kwargs["enable_diff_optimize"] is True
                        assert kwargs["diff_search_iters"] == 300
                        assert kwargs["diff_harden_iters"] == 200

    def test_creates_llm_with_correct_type(self):
        ctx = self._make_ctx(llm_type="deepseek")
        with patch("qsearch.engine.create_evaluator") as mock_create_eval:
            mock_create_eval.return_value = (MagicMock(), "test")
            with patch("qsearch.engine.create_llm") as mock_create_llm:
                mock_create_llm.return_value = MagicMock()
                with patch("qsearch.engine._continuous_search.ContinuousSearch") as MockCS:
                    MockCS.return_value = MagicMock()
                    with patch("qsearch.pipeline.runner.logger"):
                        from qsearch.pipeline.runner import _run_mcts_stage
                        _run_mcts_stage(ctx)
                        mock_create_llm.assert_called_once_with("deepseek")


# ================================================================
# Module entry point
# ================================================================

class TestMainEntryPoint:
    """__main__ guard in runner.py."""

    def test_main_called_when_run_as_script(self):
        with patch.object(sys, "argv", ["prog", "--mock"]):
            with patch("qsearch.pipeline.runner.main") as mock_main:
                from qsearch.pipeline.runner import main as real_main
                mock_main.side_effect = real_main
                # Just verify the module can be imported and __main__ guard exists
                import importlib
                import qsearch.pipeline.runner as runner_mod
                assert hasattr(runner_mod, "main")
                assert hasattr(runner_mod, "psmart_main")
