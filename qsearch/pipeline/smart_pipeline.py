"""Smart Pipeline v1.0 — 融合 LLM Agent、MCTS、DiffSearch、GA 四种搜索范式的统一智能管线。

Usage:
    from qsearch.pipeline.smart_pipeline import SmartPipeline
    sp = SmartPipeline(ctx)
    sp.run()
"""
import gc

import glob
import json
import logging
import os
import re
import signal
import time
from collections import defaultdict
from datetime import datetime

from qsearch.core.defaults import KB_DIR, GA_BASE_FACTORS
from qsearch.core.hypothesis import HypothesisZoo
from qsearch.core.thresholds import AUTO_ADOPT_IC, L0_IC_MIN
from qsearch.engine._expression_tools import ExpressionTools
from qsearch.engine._search_state import CheckpointManager
from qsearch.engine._time_tracker import get_tracker as _tt
from qsearch.pipeline.knowledge_loader import KnowledgeLoader, StructuredKnowledge
from qsearch.engine._seed_manager import SeedManager
from qsearch.infra.resource_lock import resource_lock, try_resource_lock
from qsearch.pipeline import theme_generator as _theme_mod
from qsearch.pipeline.theme_generator import ThemeGenerator, SearchTheme
from qsearch.pipeline.theme_validator import ThemeValidator, ValidatedTheme
from qsearch.core.calibration_drift import check_calibration_health, current_default_snapshot
from qsearch.pipeline.alerts import alert_zero_candidates


logger = logging.getLogger(__name__)

CHECKPOINT_DIR = "checkpoints"

# P3.5 LLM Agent defaults — fallback when ``cfg.smart_llm_agent_*`` is not
# declared in PipelineConfig. Kept as module-level constants (not in
# core/thresholds.py) because they are P3.5-LLM-Agent-specific tuning knobs,
# not gate thresholds.
DEFAULT_LLM_AGENT_TOP_K = 8
DEFAULT_LLM_AGENT_VARIANTS_PER_EXPR = 3


def _safe_theme_name(theme) -> str:
    # Sanitize a theme object's name to be filesystem-safe.  Accepts only
    # theme-like objects (anything with a string ``.name`` attribute); raw
    # strings / None / int / list / dict are all treated as invalid input
    # and return the sentinel "unnamed_theme".  Callers that need to
    # sanitize raw string keys (e.g. dict[str, list] iteration) should
    # sanitize the string directly with ``re.sub(r'[^\\w\\-]', '_', key)``.
    if theme is None:
        return "unnamed_theme"
    if isinstance(theme, str):
        return "unnamed_theme"
    if isinstance(theme, (int, float, bool, list, dict, tuple, set)):
        return "unnamed_theme"
    name = getattr(theme, "name", None)
    if not isinstance(name, str):
        return "unnamed_theme"
    return re.sub(r'[^\w\-]', '_', name)


class SmartPipeline:
    """Smart Pipeline 编排器 — Phase 0-6 全流程串联"""

    PHASE_ORDER = ["P0", "P1", "P2", "P2.5", "P3", "P4", "P5", "P6", "P7"]

    def __init__(self, ctx):
        self.ctx = ctx
        self.cfg = ctx.cfg  # PipelineConfig
        self.checkpointer = CheckpointManager(CHECKPOINT_DIR)
        self.knowledge: StructuredKnowledge | None = None
        self.themes: list[SearchTheme] = []
        self.validated_themes: list[ValidatedTheme] = []
        self.theme_results: dict[str, list] = {}
        self._expr_to_theme: dict[str, str] = {}
        self.gate_scores: dict[str, dict] = {}
        self._phase_times: dict[str, float] = {}
        self._error_counts: dict[str, int] = defaultdict(int)
        self._p3_crashed_themes: int = 0
        self._p3_aborted_themes: int = 0
        self._p3_total_themes: int = 0
        self._degraded_phases: set[str] = set()
        self._pipeline_start_s = time.time()
        self._skip_phases: set[str] = set()
        self._completed_phases: set[str] = set()
        self._gate_v7_passed = 0
        self._gate_v7_total = 0
        self._interrupted = False
        self._active_phase = None

        # BUG-AUDIT (2026-06-08, BUG-EVALPOOL-SCOPE): P3.5 and P5 referenced
        # ``self._evaluator_pool.get(pool)`` directly, but that attribute is
        # only ever populated on ``_ThemeMCTSSession`` instances by
        # ``_ensure_evaluator()``. When a phase on ``SmartPipeline`` ran
        # first (e.g. resume from a checkpoint where P3 was skipped, or any
        # test that exercises P3.5/P5 in isolation) every P3.5/P5 evaluation
        # raised ``AttributeError: 'SmartPipeline' object has no attribute
        # '_evaluator_pool'`` and silently wrote 0 factors (caught by the
        # broad ``except Exception`` in P3.5, surfaced as the
        # ``[Phase 3.5] Evaluation/write failed: ...`` warning seen in
        # ``logs/pipeline_20260608_165914.log``). Initialize an empty pool
        # here and lazily populate it via ``_ensure_phase_evaluator()`` at
        # the top of P3.5/P5.
        self._evaluator_pool: dict[str, object] = {}
        self._evaluator_factory_pool: dict[str, callable] = {}

        # v3.6: Multi-round loop state
        self._current_round: int = 0
        self._round_history: list[dict] = []
        self._prev_zoo_added: int = 0
        self._prev_round_report: dict | None = None

    def _elapsed(self) -> str:
        """Return wall-clock time since THIS session started, e.g. '12.3min'.

        Note: on resume this resets — the value reflects only the current process
        run, not the cumulative pipeline time across resumes.
        """
        s = time.time() - self._pipeline_start_s
        if s < 120:
            return f"{s:.1f}s"
        return f"{s / 60:.1f}min"

    def _ensure_phase_evaluator(self, pool: str) -> object:
        """Lazily build (and cache) a per-pool ``Evaluator`` for phases that
        sit on ``SmartPipeline`` (P3.5 LLM Agent, P5 DiffSearch) rather than
        on ``_ThemeMCTSSession``.

        Mirrors the body of ``_ThemeMCTSSession._ensure_evaluator`` without
        the parallel-mode factory split — those phases evaluate one batch
        at a time and don't need the worker-factory dance. The result is
        cached on ``self._evaluator_pool[pool]`` so repeated P3.5/P5
        invocations across multi-round loops don't reload parquet.
        """
        if pool in self._evaluator_pool:
            return self._evaluator_pool[pool]
        from qsearch.engine._batch_run import create_evaluator
        _use_mock = self.ctx.cfg.llm_type == "mock"
        ev, _ = create_evaluator(
            universe=pool,
            start_date=self.ctx.cfg.effective_start_date(),
            end_date=self.ctx.cfg.effective_end_date(),
            holding_period=self.ctx.cfg.horizon,
            use_mock=_use_mock,
        )
        # Propagate config-level L0 thresholds so --minimal / --mock
        # overrides take effect in evaluator.evaluate() L0 gate.
        _ic = getattr(self.ctx.cfg, "level_0_ic_threshold", None)
        _ir = getattr(self.ctx.cfg, "level_0_ir_threshold", None)
        if _ic is not None:
            ev._ic_threshold = _ic
        if _ir is not None:
            ev._ir_threshold = _ir
        self._evaluator_pool[pool] = ev
        logger.debug("[SmartPipeline] Built evaluator for pool=%s (mock=%s)", pool, _use_mock)
        return ev

    def _migrate_and_prune_checkpoints(self):
        """Prune stale MCTS session dirs and orphan .tmp files at startup.

        Historical: prior versions wrote per-theme round checkpoints under
        ``checkpoints/smart_mcts_<theme>/``. The current convention is
        ``checkpoints/mcts_trees/<theme>/`` (matches CheckpointManager.tree_dir).
        Old ``smart_mcts_*`` directories are no longer read; we remove them
        on startup rather than migrate.

        Also opportunistically removes stray ``*.tmp`` files left behind by
        interrupted atomic writes (L4).
        """
        import shutil
        if not os.path.isdir(CHECKPOINT_DIR):
            return
        pruned_dirs = 0
        for d in glob.glob(os.path.join(CHECKPOINT_DIR, "smart_mcts_*")):
            if os.path.isdir(d):
                try:
                    shutil.rmtree(d, ignore_errors=True)
                    pruned_dirs += 1
                    logger.info(f"[CkptPrune] 已清理 {d}")
                except OSError as e:
                    logger.debug(f"[CkptPrune] skip {d}: {e}")
        pruned_tmps = 0
        for tmp in glob.glob(os.path.join(CHECKPOINT_DIR, "*.tmp")):
            try:
                os.unlink(tmp)
                pruned_tmps += 1
                logger.info(f"[CkptPrune] 已清理临时文件 {tmp}")
            except OSError as e:
                logger.debug(f"[CkptPrune] skip {tmp}: {e}")
        # Clean mcts_trees entirely — stale per-theme search_state.json
        # survives between runs and inflates target_iterations via resume.
        mcts_trees_dir = os.path.join(CHECKPOINT_DIR, "mcts_trees")
        if os.path.isdir(mcts_trees_dir):
            try:
                shutil.rmtree(mcts_trees_dir, ignore_errors=True)
                logger.info(f"[CkptPrune] 已清理 MCTS 树: {mcts_trees_dir}")
            except OSError as e:
                logger.debug(f"[CkptPrune] skip mcts_trees {mcts_trees_dir}: {e}")
        if pruned_dirs or pruned_tmps:
            logger.info(
                f"[CkptPrune] 启动清理: 目录={pruned_dirs}, .tmp={pruned_tmps}"
            )

    def run(self):
        import threading
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("SmartPipeline.run() must be called from the main thread "
                               "(signal handlers require main thread)")

        # L3: 在信号处理器安装前清理 stale 目录/临时文件，
        # 避免清理过程中的异常被自定义 SIGINT 处理器吞掉。
        self._migrate_and_prune_checkpoints()

        # Load search bias from governor.db (persisted by DailyOrchestrator feedback loop)
        self._load_search_bias()

        self._interrupted = False
        self._active_phase = None

        logger.info("=" * 68)
        logger.info("Smart Pipeline v1.0  (start: %s)", datetime.now().strftime("%H:%M:%S"))
        logger.info("=" * 68)

        try:
            self._orig_sigterm = signal.getsignal(signal.SIGTERM)
        except (ValueError, AttributeError):
            self._orig_sigterm = None
        self._orig_sigint = signal.getsignal(signal.SIGINT)

        def _make_handler(orig):
            def handler(signum, frame):
                self._interrupted = True
                if orig is not None and orig not in (signal.SIG_DFL, signal.SIG_IGN, None):
                    try:
                        orig(signum, frame)
                    except KeyboardInterrupt:
                        raise
                    except Exception:
                        logger.debug("Original signal handler raised", exc_info=True)
            return handler

        try:
            signal.signal(signal.SIGTERM, _make_handler(self._orig_sigterm))
        except (ValueError, AttributeError):
            pass
        signal.signal(signal.SIGINT, _make_handler(self._orig_sigint))

        if self.cfg.smart_resume:
            logger.info("Resume mode enabled — loading checkpoint from %s", self.cfg.smart_resume)
            ckpt = self.checkpointer.load_phase(self.cfg.smart_resume)
            last_phase = ckpt.get("_latest_phase", "")
            if not last_phase:
                for key, val in ckpt.items():
                    if isinstance(val, dict) and val.get("phase") in self.PHASE_ORDER:
                        p = val["phase"]
                        idx_p = self.PHASE_ORDER.index(p)
                        idx_last = (self.PHASE_ORDER.index(last_phase)
                                    if last_phase in self.PHASE_ORDER else -1)
                        if idx_p > idx_last:
                            last_phase = p
            logger.info("Checkpoint: last phase was %s, Zoo snapshot=%s",
                         last_phase, ckpt.get("zoo_snapshot", "N/A"))
            # Restore completed_phases from checkpoint
            ckpt_completed = ckpt.get("completed_phases", [])
            if ckpt_completed:
                self._completed_phases = set(ckpt_completed)
                logger.info("Resume: restored completed phases: %s", sorted(self._completed_phases))
            if last_phase in self.PHASE_ORDER:
                idx = self.PHASE_ORDER.index(last_phase)
                self._skip_phases = set(self.PHASE_ORDER[:idx + 1])
                logger.info("Resume: skipping completed phases: %s", sorted(self._skip_phases))
            self._load_theme_results()
            _need_themes = any(p in self._skip_phases for p in ("P1", "P2", "P3", "P4"))
            _need_validated = any(p in self._skip_phases for p in ("P2", "P3", "P4"))
            if _need_themes and not self.themes:
                logger.warning("Resume: skipping P1-P4 but no themes restored — may use fallbacks")
            if _need_validated and not self.validated_themes:
                logger.warning("Resume: skipping P2-P4 but no validated themes restored — may re-validate")

        # handle non-int (e.g. MagicMock in tests) defensively
        _smart_r = getattr(self.cfg, 'smart_max_rounds', 1)
        if not isinstance(_smart_r, (int, float)):
            _smart_r = 1
        max_rounds = max(1, int(_smart_r))

        try:
            for round_idx in range(max_rounds):
                self._current_round = round_idx + 1
                if round_idx > 0:
                    logger.info("=" * 68)
                    logger.info("Round %d/%d  (start: %s)",
                                self._current_round, max_rounds,
                                datetime.now().strftime("%H:%M:%S"))
                    logger.info("=" * 68)
                if round_idx > 0 and self._prev_round_report:
                    self._feedback_to_seeds()
                # ── Per-phase execution with independent error handling ──
            # Each phase is wrapped in its own try/except so one failure doesn't
            # crash the entire pipeline. Failed phases are logged and skipped.
            _phase_spec = [
                ("P0", self._phase0_knowledge_loading, None, None),
                ("P1", self._phase1_theme_generation, None, None),
                ("P2", self._phase2_theme_validation, None, None),
                ("P2.5", self._phase2_5_research_seed_generation, lambda: self.cfg.smart_research_seeds,
                 "Phase 2.5 (Research Seed): SKIPPED (smart_research_seeds=False)"),
                ("P3", self._phase3_themed_mcts, lambda: not self.cfg.smart_skip_mcts,
                 "Phase 3 (MCTS): SKIPPED (--smart-skip-mcts)"),
                ("P3.5", self._phase3_5_llm_agent, lambda: not self.cfg.smart_skip_llm_agent,
                 "Phase 3.5 (LLM Agent): SKIPPED (--smart-skip-llm-agent)"),
                ("P4", self._phase4_theme_aware_ga, lambda: not self.cfg.smart_skip_ga,
                 "Phase 4 (GA): SKIPPED (--smart-skip-ga)"),
                ("P5", self._phase5_targeted_diffsearch, lambda: not self.cfg.smart_skip_diff,
                 "Phase 5 (DiffSearch): SKIPPED (--smart-skip-diff)"),
                ("P6", self._phase6_gate_and_writeback, lambda: not self.cfg.smart_skip_gate,
                 "Phase 6: SKIPPED (--smart-skip-gate)"),
                ("P7", self._phase7_hypothesis_feedback, None, None),
            ]
            for phase_name, phase_fn, phase_cond, skip_msg in _phase_spec:
                if phase_name in self._skip_phases or phase_name in self._completed_phases:
                    continue
                if phase_cond is not None:
                    try:
                        if not phase_cond():
                            if skip_msg:
                                logger.info(skip_msg)
                            continue
                    except Exception as _cond_err:
                        logger.warning("[%s] Phase %s condition check failed: %s. Marking degraded.",
                                       self._elapsed(), phase_name, _cond_err)
                        self._degraded_phases.add(phase_name)
                        self._error_counts[f"{phase_name}_cond_failed"] = self._error_counts.get(f"{phase_name}_cond_failed", 0) + 1
                        continue
                try:
                    self._active_phase = phase_name
                    # Heartbeat checkpoint before heavy phases (OOM/crash recovery)
                    if phase_name in ("P3", "P4", "P5"):
                        self.checkpointer.save("pre_" + phase_name,
                            zoo_snapshot=len(self.ctx.zoo),
                            completed_phases=sorted(self._completed_phases))
                        logger.info("[Ckpt] Saved pre-%s checkpoint (Zoo=%d, completed=%s)",
                            phase_name, len(self.ctx.zoo),
                            sorted(self._completed_phases))
                    phase_fn()
                    self._completed_phases.add(phase_name)
                    if self._interrupted:
                        raise KeyboardInterrupt()
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    if isinstance(e, MemoryError):
                        logger.critical(
                            "[%s] Phase %s 内存不足 (MemoryError)! "
                            "进程已触碰虚拟内存上限. 跳过此阶段继续.",
                            self._elapsed(), phase_name
                        )
                    self._log_memory(f"After phase {phase_name}")
                    gc.collect(2)
                    self._log_memory(f"After GC after {phase_name}")
                    logger.error(
                        "[%s] Phase %s failed: %s. Continuing to next phase...",
                        self._elapsed(), phase_name, e, exc_info=True
                    )
                    self._error_counts[f"{phase_name}_failed"] += 1
                    self._degraded_phases.add(phase_name)
                    # Phase partially completed — don't add to completed_phases
                try:
                    round_report = self._record_round()
                    self._auto_tune(round_report)
                    if phase_name in ("P3", "P4", "P5"):
                        self._log_memory(f"Phase {phase_name} completed")
                        gc.collect(2)
                        self._log_memory(f"After GC after {phase_name}")
                    elif phase_name in ("P1", "P2", "P6"):
                        gc.collect(1)
                except Exception as _tune_err:
                    logger.debug("[Round] _record_round / _auto_tune failed: %s", _tune_err)
                self._prev_round_report = round_report
        except KeyboardInterrupt:
            logger.info("[Smart] Interrupted at %s — saving checkpoint...", self._elapsed())
            self._log_interrupt_summary()
            completed_phases = sorted(self._completed_phases)
            self.checkpointer.save("interrupted", zoo_snapshot=len(self.ctx.zoo),
                                    completed_phases=completed_phases)
            self._persist_theme_results()
            self._print_summary()
            ckpt_name = f"smart_pipeline_{datetime.now().strftime('%Y-%m-%d')}.json"
            logger.info("[Smart] Resume with: --smart-resume checkpoints/%s", ckpt_name)
            return
        self._print_summary()

    def _log_interrupt_summary(self):
        all_phases = self.PHASE_ORDER
        completed = [p for p in all_phases if p in self._phase_times]
        active = getattr(self, '_active_phase', None)
        in_progress = [active] if active else []
        remaining = [p for p in all_phases
                     if p not in self._phase_times and p not in self._skip_phases and p != active]
        skipped = [p for p in all_phases if p in self._skip_phases]
        logger.info(f"  Completed phases: {', '.join(completed) if completed else 'none'}")
        if in_progress:
            logger.info(f"  Interrupted during: {', '.join(in_progress)}")
        if remaining:
            logger.info(f"  Remaining phases (not executed): {', '.join(remaining)}")
        if skipped:
            logger.info(f"  Skipped phases (from checkpoint): {', '.join(skipped)}")
        logger.info(f"  Zoo: {len(self.ctx.zoo)} factors total, {len(self.theme_results)} themes with results")

    def _log_memory(self, tag: str = ""):
        try:
            import subprocess
            out = subprocess.check_output(
                ["ps", "-o", "rss=", "-p", str(os.getpid())], timeout=3, text=True).strip()
            rss_mb = int(out) / 1024.0 if out else 0.0
            logger.info("[Mem] RSS=%.0f MB  %s", rss_mb, tag)
        except Exception:
            pass



    def _load_search_bias(self):
        """Load search bias from governor.db and inject into PipelineContext.

        The bias is persisted by DailyOrchestrator.run_daily_close() after
        FeedbackLoop.process_performance() generates operator/field preferences.
        SmartPipeline applies these preferences in P1 (theme generation),
        P3 (MCTS), and P4 (GA) via SearchBiasAdjuster.
        """
        try:
            from qsearch.governor.governor_db import GovernorDB
            gov_db = GovernorDB()
            gov_db.init_schema()
            bias = gov_db.load_latest_search_bias()
            gov_db.close()
            if bias:
                self.ctx.search_bias = bias
                logger.info("[SearchBias] Loaded feedback bias: %d preferred_ops, %d avoid_ops",
                            len(bias.get("preferred_operators", [])),
                            len(bias.get("avoid_operators", [])))
            else:
                logger.debug("[SearchBias] No persisted bias found")
        except Exception as e:
            logger.debug("[SearchBias] Failed to load bias: %s", e)

    def _phase0_knowledge_loading(self):
        t0 = time.time()
        logger.info("[%s] Phase 0: Knowledge Loading...", self._elapsed())
        with _tt().measure("phase0:knowledge_loading"):
            loader = KnowledgeLoader(self.ctx.cfg.db_path, zoo=self.ctx.zoo)
            self.knowledge = loader.load_all()
        logger.info(f"KB: {len(self.knowledge.rules)} rules, {len(self.knowledge.findings)} findings, "
              f"{len(self.knowledge.failures)} failures")
        logger.info(f"Zoo: {self.knowledge.zoo_stats.total_factors} factors, "
              f"{len(self.knowledge.zoo_stats.family_distribution)} families")
        if self.knowledge.zoo_stats.saturated_families:
            logger.info(f"Saturated: {', '.join(self.knowledge.zoo_stats.saturated_families)}")
        if self.knowledge.zoo_stats.under_explored:
            logger.info(f"Under-explored: {', '.join(self.knowledge.zoo_stats.under_explored)}")


        # Log available KB seed count for cold-start awareness
        try:
            _seed_mgr = SeedManager()
            _seed_exprs = _seed_mgr.load_seed_expressions(top_n=999)
            if _seed_exprs:
                logger.info(f"KB seeds: {len(_seed_exprs)} expressions available for bootstrap injection")
        except Exception:
            pass
        min_factors = int(getattr(self.cfg, "smart_min_factors", 50))
        if self.knowledge.zoo_stats.total_factors < min_factors:
            logger.info(f"[{self._elapsed()}] Cold start detected ({self.knowledge.zoo_stats.total_factors} factors < {min_factors})")
            logger.info("Running bootstrap GA to seed the zoo...")
            t_boot = time.time()
            self._run_bootstrap_ga()
            _tt().record("phase0:bootstrap_ga", time.time() - t_boot)
            # M3: reuse the same loader instance — only refresh zoo + invalidate
            # structured cache so file-level caches (rules/findings/failures) survive.
            loader.refresh_zoo_stats(self.ctx.zoo)
            # 只刷新 zoo_stats，不重新读 KB 文件
            # _build_zoo_stats / _detect_market_regime 内部依赖 L1 文件缓存，
            # 不走磁盘重读 rules/findings/failures。
            zoo_stats = loader._build_zoo_stats()
            market_regime = loader._detect_market_regime(zoo_stats=zoo_stats)
            self.knowledge = StructuredKnowledge(
                rules=self.knowledge.rules,
                findings=self.knowledge.findings,
                failures=self.knowledge.failures,
                zoo_stats=zoo_stats,
                market_regime=market_regime,
            )
            logger.info(f"After bootstrap: {self.knowledge.zoo_stats.total_factors} factors")
            if self.knowledge.zoo_stats.total_factors < min_factors:
                self._interrupted = True
                logger.error(
                    f"P0 warn: even after bootstrap, zoo has < {min_factors} factors "
                    f"({self.knowledge.zoo_stats.total_factors}). "
                    "Degrading — will proceed with reduced coverage.",
                )
                self._degraded_phases.add("P0")

        # Calibration drift health check (P1.3+)
        try:
            _snap = current_default_snapshot()
            _report = check_calibration_health(_snap, max_age_days=30)
            if not _report.is_healthy:
                logger.warning(
                    "[P0] Calibration drift detected: %s. "
                    "Consider refitting calibration (run calibrate_ic/calibrate_ir).",
                    "; ".join(_report.alerts or ["unknown"])
                )
            else:
                logger.info("[P0] Calibration health check passed.")
        except Exception as _cal_err:
            logger.warning("[P0] Calibration health check failed: %s", _cal_err)
        elapsed = time.time() - t0
        self._phase_times["P0"] = elapsed
        _tt().record("phase0:total", elapsed)
        logger.info("[%s] Phase 0 done (%.1fs)", self._elapsed(), elapsed)

    @staticmethod
    def _filter_seeds_by_columns(
        seeds: list[tuple[str, str]], available: set[str]
    ) -> list[str]:
        """Keep only seed expressions whose column references all exist in `available`.

        Seeds (e.g. from ``SeedManager`` or the canonical ``DEFAULT_SEEDS``) may
        reference columns like ``roe``, ``pe``, ``pb`` that some pools' data
        does not include (e.g. hs300 has no fundamentals). Injecting such seeds
        would crash ``eval_factor_expression`` at evaluation time. This filter
        drops them up front, leaving only seeds that can actually evaluate on
        the pool's market data.
        """
        import re
        # BUG-AUDIT-C3 (2026-06-06): derive NON_COL from the canonical
        # OperatorRegistry (single source of truth) instead of a hardcoded
        # list that goes stale when new operators are added to
        # ``core/operators.py:_OPERATOR_DEFS``. Any other identifier found
        # in the expression is treated as a column reference.
        from qsearch.core.operators import ALL_OPS
        NON_COL = set(ALL_OPS)
        out: list[str] = []
        for expr, _label in seeds:
            toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr))
            col_toks = toks - NON_COL
            if col_toks and col_toks.issubset(available):
                out.append(expr)
        return out

    def _run_bootstrap_ga(self):
        """Cold-start bootstrap: seed F_zoo with low-cost GA discoveries.

        H9 优化: 不再对所有 stock_pools 串行跑 pop*gen。改成:
        - 主池单跑 (通常是 csi500)
        - 跨池留到 P4 GA 阶段 — P4 反正会按池轮转
        - 跳太小池 (n_stocks < 30)
        - 并行可选 (CONCURRENCY=3)
        - 计时打印
        """
        from qsearch.engine import GASearch
        from qsearch.pipeline.io import write_ic_results_to_zoo
        # Base pop/gen from config, then adapt per-pool by stock count
        _base_pop = self.cfg.smart_ga_population
        _base_gen = self.cfg.smart_ga_generations

        pools = self.ctx.cfg.stock_pools
        if not pools:
            logger.warning("Bootstrap GA: no stock pools configured — cannot seed Zoo")
            self._degraded_phases.add("P0")
            return
        # H9: only the primary pool for the cold-start leg. Cross-pool
        # coverage is provided by P4's per-pool GA.
        primary_pool = pools[0]
        # Optional: also run a small leg on the 2nd pool if it's well-sized.
        # This gives 2-pools × n_stocks≈6000 in our typical setup, enough
        # to start mining cross-pool themes.
        secondary_pool = pools[1] if len(pools) > 1 else None
        run_pools = [primary_pool]
        if secondary_pool:
            run_pools.append(secondary_pool)
        logger.info(
            "Bootstrap GA: primary=%s, secondary=%s (adaptive per-pool)",
            primary_pool, secondary_pool or "(none)",
        )
        t0 = time.time()
        for pool in run_pools:
            try:
                df = self.ctx.get_market_df(pool)
                try:
                    n_stocks = df["stock_code"].nunique() if not df.empty else 0
                    n_days = df["trade_date"].nunique() if not df.empty else 0
                except KeyError as e:
                    logger.warning(f"Bootstrap ({pool}): missing column {e}, skipping")
                    continue
                # H9: skip tiny pools entirely
                if n_stocks < 30 or n_days < 60:
                    logger.info(f"Bootstrap ({pool}): skipped (n_stocks={n_stocks}, "
                                f"n_days={n_days} < min=30/60)")
                    continue
                t_pool = time.time()
                # Bugfix: filter GA_BASE_FACTORS to only fields that exist in df
                # hs300 only has price/volume/money-flow fields, not fundamentals like roe/pe/bps
                available_factors = [c for c in GA_BASE_FACTORS if c in df.columns]
                if not available_factors:
                    skip_cols = {"stock_code", "trade_date", "stock_id", "pool", "sector", "industry"}
                    available_factors = [c for c in df.columns if c not in skip_cols]
                logger.info(f"Bootstrap ({pool}): using {len(available_factors)} base factors")
                # Load + filter KB seeds BEFORE constructing GASearch.
                # Seeds referencing columns absent from this pool's df
                # would crash eval_factor_expression; drop them at load time.
                # Note: filter against the full df.columns (not the GA's
                # available_factors) so seeds using non-base columns like
                # ``industry`` or ``north_net_inflow`` are still kept when
                # the data provider exposes them.
                kb_seeds: list[str] = []
                try:
                    _seed_mgr = SeedManager()
                    _raw_seeds = _seed_mgr.load_seed_expressions(top_n=20)
                    kb_seeds = self._filter_seeds_by_columns(
                        [(s, "") for s in _raw_seeds], set(df.columns)
                    )
                    if kb_seeds:
                        logger.info(
                            f"Bootstrap ({pool}): injecting {len(kb_seeds)}/{len(_raw_seeds)} KB seeds"
                        )
                    else:
                        logger.warning(
                            f"Bootstrap ({pool}): no KB seeds match available columns; "
                            f"GA will run random-only"
                        )
                except Exception as _se:
                    logger.warning(f"Bootstrap ({pool}): seed load failed: {_se}")
                # Cold-start: relax IC/IR thresholds to 0.5x config values.
                # Bootstrap-local only — does NOT relax the production L0 gate
                # (which is enforced downstream in zoo.add() and pipeline/io.py).
                _horizon_scale = 0.5
                if self.ctx.cfg.horizon >= 20:
                    _horizon_scale = 0.15   # IC 0.003, IR 0.045 — h=60 IC noise floor
                elif self.ctx.cfg.horizon >= 10:
                    _horizon_scale = 0.30   # IC 0.006, IR 0.09
                _cold_ic = self.cfg.ga_ic_threshold * _horizon_scale
                _cold_ir = self.cfg.ga_ic_ir_threshold * _horizon_scale
                # Pool-size-adaptive GA population: small pools need fewer
                # individuals to avoid overfitting on noise; large pools need
                # more to cover the broader search space.
                # Formula: pop = max(10, min(100, config_pop * sqrt(n_stocks/600)))
                _adapt_ratio = (n_stocks / 600.0) ** 0.5
                _pool_pop = int(max(10, min(100, _base_pop * _adapt_ratio)))
                _pool_gen = int(max(2, min(20, _base_gen * _adapt_ratio)))
                # Long-horizon bootstrap: increase search capacity because
                # signal-to-noise ratio drops at longer prediction horizons,
                # requiring more GA evaluations to find viable seed factors.
                if self.ctx.cfg.horizon >= 20:
                    _pool_pop = min(100, max(30, int(_pool_pop * 2)))
                    _pool_gen = min(20, max(10, int(_pool_gen * 4)))
                elif self.ctx.cfg.horizon >= 10:
                    _pool_pop = min(70, max(20, int(_pool_pop * 1.3)))
                    _pool_gen = min(12, max(6, int(_pool_gen * 2.5)))
                logger.info(
                    f'Bootstrap ({pool}): n_stocks={n_stocks}, pop={_pool_pop}, gen={_pool_gen}'
                )
                ga = GASearch(
                    population_size=_pool_pop,
                    n_generations=_pool_gen,
                    base_factors=available_factors,
                    seed_expressions=kb_seeds or None,
                    ic_threshold=_cold_ic,
                    ic_ir_threshold=_cold_ir,
                )
                result = ga.run(df, verbose=False)
                if result.passed:
                    # Cold-start leg skips WQ chokepoint — the
                    # downstream P3.5/P4/DiffSearch paths re-evaluate
                    # with a real evaluator and will populate wq_*.
                    # Building a fresh Evaluator here would add
                    # ~1-2s/factor for marginal gain on the seed
                    # population.
                    n = write_ic_results_to_zoo(
                        self.ctx.zoo, result.passed, source="ga",
                        stock_pool=pool, horizon=self.ctx.cfg.horizon,
                        market_df=df,
                        evaluator=None,
                    )
                    logger.info(
                        f"Bootstrap ({pool}): {n} factors written ({time.time() - t_pool:.1f}s)"
                    )
                else:
                    # Fallback: directly evaluate filtered seeds with relaxed IR floor.
                    # Only fires if the GA itself produces 0 — gives the cold-start
                    # path a second chance before P0 aborts.
                    # Use the pool-size-aware SSOT (L0_IR_MIN scales with
                    # sqrt(n_stocks / 2000)) instead of a hardcoded 0.05.
                    from qsearch.core.thresholds import adjusted_ir_threshold, L0_IR_MIN
                    ir_floor = adjusted_ir_threshold(n_stocks, base=L0_IR_MIN)
                    relaxed_ir = min(_cold_ir, ir_floor)
                    logger.warning(
                        f"Bootstrap ({pool}): GA found 0 passable factors; "
                        f"trying direct seed evaluation (relaxed IR≥{relaxed_ir})"
                    )
                    from qsearch.infra.rust_bridge import eval_factor_expression
                    from qsearch.services.offline.batch_ic import single_factor_ic
                    direct_passed: list = []
                    for seed_expr in kb_seeds:
                        try:
                            fv = eval_factor_expression(df, seed_expr)
                            ic = single_factor_ic(
                                fv, df, holding_period=self.ctx.cfg.horizon
                            )
                            if (abs(ic.ic_mean) >= _cold_ic
                                    and abs(ic.ic_ir) >= relaxed_ir):
                                ic.expression = seed_expr  # tag the summary with origin
                                direct_passed.append(ic)
                        except Exception as _fe:
                            logger.debug(
                                f"Bootstrap ({pool}): seed '{seed_expr[:40]}' failed: {_fe}"
                            )
                    if direct_passed:
                        # Same cold-start rationale as the GA path
                        # above — skip WQ chokepoint to keep the
                        # cold-start path fast.
                        n = write_ic_results_to_zoo(
                            self.ctx.zoo, direct_passed, source="seed",
                            stock_pool=pool, horizon=self.ctx.cfg.horizon,
                            market_df=df,
                            evaluator=None,
                        )
                        logger.info(
                            f"Bootstrap ({pool}): fallback wrote {n} factors from "
                            f"{len(direct_passed)}/{len(kb_seeds)} direct seed evals"
                        )
                    else:
                        logger.error(
                            f"Bootstrap ({pool}): 0 factors after GA + seed fallback. "
                            f"P0 will abort — check data coverage."
                        )
            except Exception as e:
                self._error_counts["bootstrap_ga"] += 1
                logger.warning(f"Bootstrap GA failed for {pool}: {e}", exc_info=True)
        logger.info(
            f"Bootstrap GA total: {time.time() - t0:.1f}s for {len(run_pools)} pools"
        )

    # v3.6: Multi-round loop helpers

    def _feedback_to_seeds(self):
        """Inject best formulas from previous round into next round seeds."""
        if not self._prev_round_report:
            return
        top_formulas = self._prev_round_report.get("top_formulas", [])
        if not top_formulas:
            return
        n_inject = min(10, len(top_formulas))
        new_seed_hints = [f["expr"] for f in top_formulas[:n_inject]]
        for theme in getattr(self, "themes", []) or []:
            if hasattr(theme, "seed_hints"):
                before = len(theme.seed_hints)
                theme.seed_hints = list(set(theme.seed_hints + new_seed_hints))
                added = len(theme.seed_hints) - before
                if added > 0:
                    logger.info("[RoundFeedback] Injected %d seed hints into theme '%s'", added, theme.name)
        logger.info("[RoundFeedback] Fed %d Top-K formulas into next round seeds", len(new_seed_hints))

    def _record_round(self) -> dict:
        """Record round output to round_history.json."""
        import json as _json
        zoo_now = len(self.ctx.zoo)
        zoo_before = self._round_history[-1]["zoo_after"] if self._round_history else 0
        top_formulas = []
        try:
            top = self.ctx.zoo.get_top_by_dimension("ic", n=10)
            for t in top[:10]:
                top_formulas.append({"expr": getattr(t, "expression", ""), "ic": float(getattr(t, "metrics", {}).get("rank_ic", 0))})
        except Exception:
            pass
        theme_names = [getattr(t, "name", "unknown") for t in getattr(self, "validated_themes", []) or []]
        report = {
            "round": self._current_round,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "themes": theme_names,
            "zoo_before": zoo_before,
            "zoo_added": max(0, zoo_now - zoo_before),
            "zoo_after": zoo_now,
            "top_formulas": top_formulas[:10],
            "top_ic": top_formulas[0]["ic"] if top_formulas else 0.0,
            "avg_ic": (sum(f["ic"] for f in top_formulas) / len(top_formulas) if top_formulas else 0.0),
            "completed_phases": sorted(self._completed_phases),
        }
        self._round_history.append(report)
        history_path = "checkpoints/round_history.json"
        try:
            os.makedirs("checkpoints", exist_ok=True)
            existing = []
            if os.path.exists(history_path):
                with open(history_path, "r") as f:
                    existing = _json.load(f)
            existing.append(report)
            with open(history_path, "w", encoding="utf-8") as f:
                _json.dump(existing, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.debug("[RoundHistory] Failed to persist: %s", e)
        logger.info("[Round %d Report] Zoo: %d -> %d (added %d) | Themes: %s | Top IC: %.4f",
                     self._current_round, report["zoo_before"], report["zoo_after"],
                     report["zoo_added"], ", ".join(theme_names[:3]), report["top_ic"])
        return report

    def _auto_tune(self, round_report: dict):
        """Auto-tune exploration_ratio based on previous round yield."""
        if not round_report:
            return
        current_ratio = getattr(self.ctx, 'mcts_exploration_ratio', 0.5)
        if round_report.get("zoo_added", 0) == 0:
            return
        mcts_yield = round_report.get("zoo_added", 0) / max(1, round_report.get("zoo_after", 1))
        if mcts_yield < 0.05:
            old_val = current_ratio
            self.ctx.mcts_exploration_ratio = min(0.6, old_val + 0.05)
            logger.info("[AutoTune] Low yield %.1f%% -> exploration_ratio=%.2f (was %.2f)",
                        mcts_yield * 100, min(0.6, old_val + 0.05), old_val)
        if round_report.get("zoo_added", 0) < 5 and self._prev_zoo_added < 5:
            old_val = current_ratio
            current_ratio = min(0.6, old_val + 0.1)
            self.ctx.mcts_exploration_ratio = current_ratio
            logger.info("[AutoTune] 2 consecutive low-yield -> exploration_ratio=%.2f (was %.2f)",
                        current_ratio, old_val)
        self._prev_zoo_added = round_report.get("zoo_added", 0)

    def _is_pool_actionable(self, pool: str) -> bool:

        """判断一个池子是否值得跑 MCTS/GA。委托给 seed_utils.is_pool_actionable。"""
        from qsearch.pipeline.seed_utils import is_pool_actionable as _is_pa, MCTS_MIN_STOCKS
        return _is_pa(self.ctx, pool, min_stocks=MCTS_MIN_STOCKS, log_level=logging.INFO)

    def _phase1_theme_generation(self):
        t0 = time.time()
        logger.info("[%s] Phase 1: Theme Generation...", self._elapsed())

        if self.cfg.smart_theme_file:
            logger.info(f"Phase 1: Loading themes from {self.cfg.smart_theme_file}...")
            self.themes = self._load_themes_from_file(self.cfg.smart_theme_file)
        else:
            logger.info("Phase 1: Theme Generation (LLM)...")
            try:
                generator = ThemeGenerator(self.ctx.llm, self.knowledge,
                                           llm_type=self.ctx.cfg.llm_type)
                t_llm = time.time()
                self.themes = generator.generate(n_themes=self.cfg.smart_n_themes)
                llm_elapsed = time.time() - t_llm
                _tt().record("phase1:llm_generate", llm_elapsed)
                logger.info("Phase 1: LLM call took %.1fs", llm_elapsed)
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                self._error_counts["P1_llm"] += 1
                logger.warning(f"Phase 1: LLM generation failed: {e}, using fallback defaults")
                self.themes = ThemeGenerator._fallback_themes(knowledge=self.knowledge)[:self.cfg.smart_n_themes]

        # v3.7 MagicMock defense: drop anything that isn't a real SearchTheme.
        # Defensive against test patch leakage (MagicMock returned from
        # patched _load_themes_from_file) and any other LLM glitch that
        # produces non-SearchTheme objects.
        before = len(self.themes)
        self.themes = [t for t in self.themes if isinstance(t, SearchTheme)]
        dropped = before - len(self.themes)
        if dropped:
            logger.warning(f"Phase 1: dropped {dropped} non-SearchTheme object(s)")
        # If everything was filtered out (or the list was empty to begin with),
        # fall back to defaults so the rest of the pipeline still has themes.
        if not self.themes:
            logger.warning("Phase 1: no valid SearchTheme objects, using fallback defaults")
            self.themes = ThemeGenerator._fallback_themes(knowledge=self.knowledge)[:self.cfg.smart_n_themes]

        # Apply search bias from feedback loop: boost themes using preferred operators,
        # demote themes using avoid operators. Bias is persisted by DailyOrchestrator
        # and loaded at pipeline startup via _load_search_bias().
        bias = self.ctx.search_bias
        if bias:
            preferred_ops = set(bias.get("preferred_operators", []))
            avoid_ops = set(bias.get("avoid_operators", []))
            if preferred_ops or avoid_ops:
                scored_themes = []
                for t in self.themes:
                    theme_ops = set(t.target_operators)
                    pref_overlap = len(theme_ops & preferred_ops)
                    avoid_overlap = len(theme_ops & avoid_ops)
                    score = pref_overlap * 2.0 - avoid_overlap * 3.0
                    scored_themes.append((score, t))
                scored_themes.sort(key=lambda x: x[0], reverse=True)
                self.themes = [t for _, t in scored_themes]
                logger.info("[SearchBias] Re-ranked %d themes: preferred_ops=%s, avoid_ops=%s",
                            len(self.themes), list(preferred_ops)[:5], list(avoid_ops)[:5])

        # ── Methodology annotation: tag each theme with optimal search strategy ──
        if self.cfg.methodology_evidence_level > 0 or self.cfg.methodology_category:
            try:
                from qsearch.methodology.integration import MethodologyRouter
                router = MethodologyRouter()
                evidence_level = self.cfg.methodology_evidence_level if self.cfg.methodology_evidence_level > 0 else 3
                for t in self.themes:
                    strategy = router.select_strategy(
                        hypothesis=t.hypothesis,
                        evidence_level=evidence_level,
                        category=self.cfg.methodology_category or "",
                        pool=self.cfg.stock_pools[0] if self.cfg.stock_pools else "csi500",
                        horizon=self.cfg.horizon,
                    )
                    logger.info(
                        "  [Methodology] theme='%s' → engine=%s budget=%d",
                        t.name, strategy.engine_type.value, strategy.budget,
                    )
            except Exception as e:
                logger.warning("[Methodology] P1 annotation failed: %s", e)

        logger.info(f"Generated {len(self.themes)} themes:")
        for i, t in enumerate(self.themes):
            logger.info(f"{i+1}. {t.name}")
            logger.info(f"Ops: {', '.join(t.target_operators[:5])}")
            logger.info(f"Dims: {', '.join(t.target_dimensions[:3])}")

        elapsed = time.time() - t0
        self._phase_times["P1"] = elapsed
        _tt().record("phase1:total", elapsed)
        self.checkpointer.save_phase("P1", zoo_snapshot=len(self.ctx.zoo))
        logger.info("[%s] Phase 1 done (%.1fs, %d themes)", self._elapsed(), elapsed, len(self.themes))

    def _load_themes_from_file(self, filepath: str) -> list[SearchTheme]:
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(
                f"Theme file {filepath} must contain a JSON list of theme objects, got {type(data).__name__}"
            )
        themes = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                logger.warning(f"Theme file {filepath} item {i}: expected dict, got {type(item).__name__}, skipping")
                continue
            try:
                themes.append(SearchTheme(**item))
            except TypeError as e:
                logger.warning(f"Theme file {filepath} item {i}: invalid SearchTheme schema ({e}), skipping")
        return themes

    def _phase2_theme_validation(self):
        t0 = time.time()
        pools = self.ctx.cfg.stock_pools
        logger.info("[%s] Phase 2: Theme Validation + Repair on %d pools: %s...",
                     self._elapsed(), len(pools), pools)

        if not pools:
            logger.warning("Phase 2: no stock pools configured, skipping validation")
            self._phase_times["P2"] = 0.0
            _tt().record("phase2:total", 0.0)
            self._degraded_phases.add("P2")
            return

        # v3.7 MagicMock defense: drop anything that isn't a real SearchTheme
        # before validation. A MagicMock would crash the `theme.name` access
        # in failure logging and would also produce noise in the validated list.
        before = len(self.themes)
        self.themes = [t for t in self.themes if isinstance(t, SearchTheme)]
        if before - len(self.themes):
            logger.warning(f"Phase 2: dropped {before - len(self.themes)} non-SearchTheme object(s)")

        validated = []
        repaired_themes = []
        themes_that_passed = set()  # track which themes passed on >= 1 pool
        kb_failures = [getattr(f, 'name', '') for f in (self.knowledge.failures or [])] if self.knowledge else []
        for theme in self.themes:
            any_pool_passed = False
            last_result = None
            current_theme = theme
            for pool in pools:
                logger.info("[%s] Theme '%s' on pool %s...", self._elapsed(), theme.name, pool)
                df = self.ctx.get_market_df(pool)
                validator = ThemeValidator(df, kb_failures=kb_failures)
                try:
                    result = validator.validate(current_theme, knowledge=self.knowledge)
                except Exception as e:
                    logger.warning("  Theme '%s' validate crashed on pool %s: %s", theme.name, pool, e)
                    if not any_pool_passed:
                        last_result = ValidatedTheme(theme=current_theme, passed=False)
                    continue
                if result.passed:
                    any_pool_passed = True
                    last_result = result
                    themes_that_passed.add(theme.name)
                else:
                    logger.info("  Theme '%s' failed on pool %s — attempting repair", theme.name, pool)
                    try:
                        repaired_theme, repaired_result = validator.repair(current_theme, knowledge=self.knowledge)
                    except Exception as e:
                        logger.warning("  Theme '%s' repair crashed on pool %s: %s", theme.name, pool, e)
                        if not any_pool_passed:
                            last_result = ValidatedTheme(theme=current_theme, passed=False)
                        continue
                    if repaired_result.passed:
                        if repaired_theme.seed_hints or repaired_theme.target_operators:
                            # Re-validate repaired theme on current pool before accepting.
                            # Use knowledge=None: repair already cleared forbidden_patterns and
                            # regenerated seeds from target_operators; re-checking against KB
                            # would re-trigger seed_matches_failure on generic fallback seeds.
                            revalidated = validator.validate(repaired_theme, knowledge=None)
                            if revalidated.passed:
                                # Clear forbidden_patterns to avoid false KB
                                # conflicts on subsequent pool iterations.
                                repaired_theme.forbidden_patterns = []
                                any_pool_passed = True
                                current_theme = repaired_theme
                                last_result = revalidated
                                themes_that_passed.add(theme.name)
                                logger.info("  Repaired '%s': %d ops, %d seeds remain (re-validated)",
                                            repaired_theme.name,
                                            len(repaired_theme.target_operators),
                                            len(repaired_theme.seed_hints))
                            else:
                                if not any_pool_passed:
                                    last_result = revalidated
                                logger.warning(
                                    "  Theme '%s' repair on pool %s passed self-check but failed re-validation",
                                    theme.name, pool)
                        else:
                            if not any_pool_passed:
                                last_result = repaired_result
                            logger.warning(
                                "  Theme '%s' repair on pool %s returned passed=True with empty ops/seeds — discarded",
                                theme.name, pool)
                    else:
                        if not any_pool_passed:
                            last_result = repaired_result
            if last_result is not None:
                last_result.passed = any_pool_passed
                validated.append(last_result)
            if current_theme is not theme:
                repaired_themes.append(current_theme)

        # Only replace themes that never passed on any pool (v4.1 fix)
        if repaired_themes:
            self.themes = [
                next((rt for rt in repaired_themes if rt.name == t.name), t)
                if t.name not in themes_that_passed else t
                for t in self.themes
            ]
            actually_replaced = [t.name for t in self.themes
                                 if any(rt.name == t.name for rt in repaired_themes)]
            if actually_replaced:
                logger.info(f"Repaired {len(actually_replaced)} themes (only never-passed): {actually_replaced}")
            else:
                logger.info(f"{len(repaired_themes)} theme(s) were repaired but all passed on >=1 pool — original themes kept")

        self.validated_themes = validated
        passed = [v for v in self.validated_themes if v.passed]
        failed = [v for v in self.validated_themes if not v.passed]
        logger.info(f"{len(passed)}/{len(self.validated_themes)} themes passed validation (on >= 1 pool)")
        if failed:
            fail_names = [_safe_theme_name(v.theme) for v in failed]
            logger.info(f"Failed: {', '.join(fail_names)}")
        for v in self.validated_themes:
            status = "PASS" if v.passed else "FAIL"
            ic_str = ", ".join(f"{x:.1f}" for x in v.seed_validity if x > 0.5)
            reasons = []
            if not v.operators_available:
                reasons.append("operators_unavailable")
            if v.conflicts_with_kb:
                reasons.append(f"kb_conflicts({len(v.conflicts_with_kb)})")
            if not any(s > 0.5 for s in v.seed_validity):
                reasons.append("no_valid_seeds")
            reason_str = f" reason={'|'.join(reasons)}" if reasons else ""
            logger.info(f"[{status}] {v.theme.name}: ops={v.operators_available}, "
                  f"conflicts={len(v.conflicts_with_kb)}, seeds_valid=[{ic_str}]{reason_str}")
        elapsed = time.time() - t0
        self._phase_times["P2"] = elapsed
        _tt().record("phase2:total", elapsed)
        logger.info("[%s] Phase 2 done (%.1fs)", self._elapsed(), elapsed)

    def _phase2_5_research_seed_generation(self):
        """Phase 2.5: Research Seed — translate validated theme hypotheses
        into seed templates via keyword/LLM matching. No MCTS or full
        research loop — just spec translation from hypothesis text.

        The real factor search happens in P3-P6. This phase only generates
        seed_hints to guide P3 MCTS. The actual results flow back through
        P7 (hypothesis feedback) which reads P3-P6 factor metrics and
        writes verdicts to HypothesisZoo.

        Only runs when cfg.smart_research_seeds is True.
        """
        import time
        t0 = time.time()
        logger.info("[%s] Phase 2.5: Research Seed Generation...", self._elapsed())

        if not self.cfg.smart_research_seeds:
            logger.debug("Phase 2.5: skipped (smart_research_seeds=False)")
            self._phase_times["P2.5"] = 0.0
            _tt().record("phase2.5:total", 0.0)
            return

        passing_themes = [v.theme for v in self.validated_themes if v.passed]
        if not passing_themes:
            # Same fallback as Phase 3: use operator-available themes within KB conflict limit.
            # Threshold bumped 5→10: 2026-06-10 audit showed single-theme runs with 6
            # conflicts (all `forbidden_matches_failure:*` over-broad false positives) get
            # zero-candidate-alerted, killing P3 MCTS seed injection. The validator's
            # conflict check is noisy by design (v3.4 BUG-FIX in theme_validator.py:300
            # acknowledges 100% false-positive rate on generic operators).
            MAX_KB_CONFLICTS = 10
            usable_themes = [
                v.theme for v in self.validated_themes
                if v.operators_available and len(v.conflicts_with_kb) <= MAX_KB_CONFLICTS
            ]
            if usable_themes:
                logger.info(
                    "Phase 2.5: no passing themes — using %d operator-available themes (≤ %d KB conflicts)",
                    len(usable_themes), MAX_KB_CONFLICTS,
                )
                passing_themes = usable_themes
        if not passing_themes and self.validated_themes:
            # Last-resort fallback (2026-06-10): use ALL themes regardless of conflicts
            # or operator-availability. HIGH_YIELD_TEMPLATES injection below is
            # theme-agnostic and supplies the actual useful seeds (rank + decay_linear
            # + ts_corr + indneutralize shapes that empirically produce 56.9% / 7.7%
            # / 18.9% / 7.1% of A-grade factors in data/alpha_zoo.db as of 2026-06-05).
            # Better to seed MCTS with a noisy theme than to alert zero_candidates and
            # leave P3 MCTS operating on LLM portraits alone.
            all_themes = [v.theme for v in self.validated_themes]
            logger.warning(
                "Phase 2.5: no passing/usable themes — falling back to ALL %d themes "
                "(KB conflicts + operator availability ignored). HIGH_YIELD_TEMPLATES "
                "injection still active.", len(all_themes),
            )
            passing_themes = all_themes
        if not passing_themes:
            logger.warning("Phase 2.5: no passing themes to enrich, skipping")
            self._phase_times["P2.5"] = 0.0
            _tt().record("phase2.5:total", 0.0)
            alert_zero_candidates(
                "P2.5",
                upstream_stages=["P1", "P2"],
            )
            return

        from qsearch.engine.research_loop import _hypothesis_to_spec
        # P1.6 (2026-06-05): inject empirically high-yield operator-combo
        # templates BEFORE the hypothesis-specific ones. These 12 templates
        # are concrete (no N placeholder) and 3-6 layers deep — they bias
        # the MCTS/GA search toward known-good shapes (rank + decay_linear
        # + ts_corr + indneutralize). Source: data/alpha_zoo.db field
        # distribution on 2026-06-05 (rank 56.9%, decay_linear 7.7%,
        # ts_corr 18.9%, indneutralize 7.1%).
        from qsearch.core.operators import HIGH_YIELD_TEMPLATES

        # 1) Pre-inject HIGH_YIELD_TEMPLATES (theme-agnostic) — these are
        #    always beneficial regardless of hypothesis, so put them at
        #    the head of seed_hints for every theme.
        n_high_yield_added = 0
        for theme in passing_themes:
            existing = set(theme.seed_hints or [])
            for tpl in HIGH_YIELD_TEMPLATES:
                if tpl not in existing:
                    theme.seed_hints.insert(0, tpl)
                    existing.add(tpl)
                    n_high_yield_added += 1
        logger.info(
            "[%s] Phase 2.5: pre-injected %d HIGH_YIELD_TEMPLATES across %d themes",
            self._elapsed(), n_high_yield_added, len(passing_themes),
        )

        n_enriched = 0
        n_total_seeds = n_high_yield_added
        for theme in passing_themes:
            n_before = len(theme.seed_hints or [])
            hyp_text = getattr(theme, "hypothesis", None) or getattr(theme, "name", "") or ""
            spec = _hypothesis_to_spec(hyp_text)

            # Store hypothesis text for P7 feedback
            theme._research_hypothesis = hyp_text

            new_templates = spec.get("seed_templates", [])
            existing = set(theme.seed_hints or [])
            for t in new_templates:
                if t not in existing:
                    theme.seed_hints.append(t)
                    existing.add(t)
                    n_total_seeds += 1
            if len(theme.seed_hints) > n_before:
                n_enriched += 1

        logger.info(
            "[%s] Phase 2.5 done: %d/%d themes enriched, %d total research seeds injected (%.1fs)",
            self._elapsed(), n_enriched, len(passing_themes), n_total_seeds,
            time.time() - t0,
        )
        elapsed = time.time() - t0
        self._phase_times["P2.5"] = elapsed
        _tt().record("phase2.5:total", elapsed)

    def _phase3_themed_mcts(self):
        gc.collect()
        t0 = time.time()
        pools = self.ctx.cfg.stock_pools
        # v3.2 BUG-FIX (BUG #8): 之前 _is_pool_actionable 只在 _pool_for_round 里
        # 检查 (Round-robin 选池), 但 small_scale 仍然会先被注入 _ThemeMCTSSession
        # 的 pools 列表, MCTS 仍会为它跑 MCTS 阶段(虽然 round 中会跳过)。改为在
        # Phase 3 入口主动过滤, 避免无意义的小池进 session 浪费连接/内存。
        actionable_pools = [p for p in pools if self._is_pool_actionable(p)]
        skipped_pools = [p for p in pools if p not in actionable_pools]
        if skipped_pools:
            logger.info(
                "[Phase3] 跳过小池 (n_stocks<3 或 n_days<30) [MCTS阈值]: %s",
                skipped_pools,
            )
        if not actionable_pools:
            logger.error(
                "[Phase3] 所有 %d 个池子均不可用 (MCTS_MIN_STOCKS=3, MCTS_MIN_DATES=30)。"
                "跳过 P3 MCTS。检查数据源配置。",
                len(pools),
            )
            self._phase_times["P3"] = 0.0
            self._error_counts["P3_skipped_no_actionable_pools"] =                 self._error_counts.get("P3_skipped_no_actionable_pools", 0) + 1
            self._degraded_phases.add("P3")
            return
        pools = actionable_pools
        logger.info("[%s] Phase 3: Adaptive Themed MCTS on %d pools: %s",
                     self._elapsed(), len(pools), pools)
        passing_themes = [v.theme for v in self.validated_themes if v.passed]
        # v3.7 MagicMock defense: drop non-SearchTheme from passing_themes
        # before any iteration. Test patches sometimes leak MagicMock
        # objects through validated_themes; iterating them would crash
        # the `_ThemeMCTSSession` constructor.
        before_filter = len(passing_themes)
        passing_themes = [t for t in passing_themes if isinstance(t, SearchTheme)]
        if before_filter - len(passing_themes):
            logger.warning(
                f"Phase 3: dropped {before_filter - len(passing_themes)} non-SearchTheme from passing_themes"
            )
        if not passing_themes:
            # v3.1: 检查算子可用 + KB 冲突阈值（Fix 1 后冲突数应 < 5，设硬上限防 real-conflict 绕过）
            MAX_KB_CONFLICTS = 5
            usable_themes = [
                v.theme for v in self.validated_themes
                if v.operators_available and len(v.conflicts_with_kb) <= MAX_KB_CONFLICTS
            ]
            # v3.7: only keep real SearchTheme in usable_themes too
            usable_themes = [t for t in usable_themes if isinstance(t, SearchTheme)]
            if usable_themes:
                logger.info(f"No passing themes — using {len(usable_themes)} operator-available themes "
                            f"(≤ {MAX_KB_CONFLICTS} KB conflicts)")
                passing_themes = usable_themes
            elif getattr(self.cfg, 'smart_strict_validation_gate', True):
                # v3.3: 验证门有牙齿 — 当所有主题都失败验证且没有 usable 兜底时,
                # 直接跳过 P3 MCTS(本次跑 5 主题全 0 entries, 47.6 min 浪费在 deep 阶段)。
                # 走 fallback themes 是隐式违反验证门的语义。直接 SKIP P3。
                #
                # v3.7 special case: if every "passing" theme was actually a
                # MagicMock (i.e. a test patch leak), the validation gate
                # wasn't really failed by real themes — it was a mock
                # pollution. In that case fall back to default themes so
                # the rest of the pipeline has something to work with.
                #
                # Also: if validated_themes is empty (or contains no real
                # SearchTheme at all), there's nothing to gate — fall back
                # rather than skip.
                real_validated = [v for v in self.validated_themes
                                  if isinstance(getattr(v, "theme", None), SearchTheme)]
                if before_filter > 0 or not real_validated:
                    logger.warning(
                        "Phase 3: no real themes to gate (before_filter=%d, real_validated=%d) — "
                        "falling back to default themes",
                        before_filter, len(real_validated),
                    )
                    from qsearch.pipeline.theme_generator import ThemeGenerator
                    passing_themes = ThemeGenerator._fallback_themes(
                        knowledge=self.knowledge
                    )[:self.cfg.smart_n_themes]
                else:
                    logger.error(
                        "[Phase3][ALERT] 0 个主题通过验证且无可用主题 — 验证门拒绝 fallback themes, "
                        "SKIPPING P3 MCTS。开启 --smart-no-strict-validation-gate 可降级到 fallback。"
                    )
                    n_total = sum(len(v) for v in self.theme_results.values())
                    self._p3_zero_entries = (n_total == 0)
                    self._phase_times["P3"] = 0.0
                    _tt().record("phase3:total", 0.0)
                    self._error_counts["P3_skipped_validation"] += 1
                    self._degraded_phases.add("P3")
                    logger.info("[%s] Phase 3 SKIPPED (validation gate)", self._elapsed())
                    return
            else:
                logger.warning("No usable themes after KB gate — falling back to defaults (strict gate disabled)")
                from qsearch.pipeline.theme_generator import ThemeGenerator
                passing_themes = ThemeGenerator._fallback_themes(knowledge=self.knowledge)[:self.cfg.smart_n_themes]
                self._error_counts["P3_fallback_themes"] = self._error_counts.get("P3_fallback_themes", 0) + 1

        n_themes = len(passing_themes)
        self._p3_total_themes = n_themes
        # P3 viability breakdown: themes × pools
        n_pools = len(pools)
        logger.info(
            "  [P3Viability] computing themes=%d × pools=%d = %d search combinations",
            n_themes, n_pools, n_themes * n_pools,
        )
        if n_themes * n_pools < 1:
            logger.warning("P3 skipped: no viable theme×pool combinations")
            self._phase_times["P3"] = 0.0
            _tt().record("phase3:total", 0.0)
            self._error_counts["P3_skipped_no_combinations"] = self._error_counts.get("P3_skipped_no_combinations", 0) + 1
            self._degraded_phases.add("P3")
            return
        # v3.3: 自适应资源转移 — 跟踪连续零产出主题数, 达阈值时停止 P3 提前
        # 转移 budget 给 P4 GA. 配置项 smart_mcts_zero_yield_abort_threshold (默认 2).
        zero_yield_threshold = max(1, int(getattr(self.cfg, 'smart_mcts_zero_yield_abort_threshold', 2)))
        consecutive_zero = 0
        aborted_at = None

        # Apply search bias from feedback loop: inject preferred/avoid operators
        # into each theme's target_operators before MCTS search.
        bias = self.ctx.search_bias
        if bias:
            preferred_ops = bias.get("preferred_operators", [])
            avoid_ops = bias.get("avoid_operators", [])
            if preferred_ops or avoid_ops:
                for theme in passing_themes:
                    if preferred_ops:
                        # Prepend preferred operators so MCTS prioritizes them
                        theme.target_operators = list(dict.fromkeys(
                            preferred_ops + theme.target_operators
                        ))
                    if avoid_ops:
                        # Remove avoid operators from the search space
                        theme.target_operators = [
                            op for op in theme.target_operators
                            if op not in avoid_ops
                        ]
                    theme.forbidden_patterns = list(set(
                        theme.forbidden_patterns + avoid_ops
                    ))
                logger.info("[SearchBias] Injected bias into %d themes: +%d preferred, -%d avoid operators",
                            len(passing_themes), len(preferred_ops), len(avoid_ops))

        for i, theme in enumerate(passing_themes):
            t_theme = time.time()
            tname = _safe_theme_name(theme)
            logger.info("── [%s] Theme %d/%d: %s ──", self._elapsed(), i + 1, n_themes, theme.name)
            logger.info("  Operators: %s", ", ".join(theme.target_operators[:8]))
            logger.info("  Seeds: %d hints", len(theme.seed_hints))

            session = _ThemeMCTSSession(
                theme=theme,
                ctx=self.ctx,
                pools=pools,
                probe_iters=self.cfg.smart_mcts_probe_iters,
                deep_iters=self.cfg.smart_mcts_deep_iters,
                round_depth=self.cfg.smart_mcts_max_rounds,
                budget_per_search=self.cfg.mcts_budget,
                parallel=self.cfg.mcts_parallel,
                workers=self.cfg.mcts_workers,
            )
            try:
                results = session.run()
            except (MemoryError, Exception) as e:
                logger.error("Theme '%s' MCTS crashed: %s", theme.name, e, exc_info=True)
                self._error_counts["P3_mcts"] += 1
                self._degraded_phases.add("P3")
                self._p3_crashed_themes += 1
                results = session.results
            theme_elapsed = time.time() - t_theme
            _tt().record("phase3:per_theme", theme_elapsed)

            entry_count = len(results)
            best_ic = max((abs((e.metrics or {}).get("rank_ic", 0)) for e in results), default=0.0)
            logger.info("  Theme '%s' done: %d entries in %.1fs, best |IC|=%.4f, Zoo: %d",
                         theme.name, entry_count, theme_elapsed, best_ic, len(self.ctx.zoo))
            # Theme yield log: how many zoo.add attempts this theme made and
            # which gate rejected them. Helps see if a theme is "no signal"
            # (mostly rank_ic_below_zoo_entry) vs "strong but rejected later"
            # (oos/fdr/industry_bias_high).
            try:
                gs = self.ctx.zoo.gate_stats()
                if gs["attempts"] > 0:
                    _rej_parts = ", ".join(
                        f"{k}={v}" for k, v in
                        sorted(gs["rejects"].items(), key=lambda kv: -kv[1])[:6]
                    )
                    logger.info(
                        f"  [ThemeYield] {theme.name}: {gs['attempts']} attempts → "
                        f"{gs['added']} added | 拒因: {_rej_parts}"
                    )
                # Reset so the next theme starts fresh.
                self.ctx.zoo.reset_gate_stats()
            except Exception as e:
                logger.warning(f"[ThemeYield] dump failed: {e}")

            # Update theme_results immediately so downstream code (P4
            # crossover, P6 gate, KB writeback) sees the entry — even when
            # entry_count == 0. The zero-yield early-break check stays
            # below to decide whether to keep iterating.
            if tname in self.theme_results:
                logger.warning("Theme safe-name collision: '%s' (theme='%s') merging with existing results",
                               tname, theme.name)
                existing = self.theme_results[tname]
                existing_exprs = {getattr(e, "expression", None) for e in existing}
                for entry in results:
                    if getattr(entry, "expression", None) not in existing_exprs:
                        existing.append(entry)
            else:
                self.theme_results[tname] = results
            for entry in results:
                expr = getattr(entry, "expression", None)
                if expr:
                    self._expr_to_theme[expr] = theme.name
            self.checkpointer.save_phase("P3", theme=tname, round_no=session._round_no,
                                   zoo_snapshot=len(self.ctx.zoo))
            self._persist_theme_results()

            # v3.3: 自适应资源转移 — 连续 zero_yield_threshold 个 0 entries 主题,
            # 停止 P3 提前, 剩余主题 budget 留给 P4 GA. 提升整体产出.
            if entry_count == 0:
                consecutive_zero += 1
                if consecutive_zero >= zero_yield_threshold:
                    aborted_at = i + 1
                    self._p3_aborted_themes = n_themes - aborted_at
                    logger.warning(
                        f"  [AdaptiveBudget] P3 连续 {consecutive_zero} 主题 0 entries "
                        f"({theme.name}), 提前停止 P3,剩余 {n_themes - aborted_at} 主题 "
                        f"将交给 P4 GA 接续。可通过 --smart-mcts-zero-yield-abort-threshold 调阈值。"
                    )
                    break
            else:
                consecutive_zero = 0

            # NOTE: P3 no longer writes KB directly. All KB writeback goes through
            # P6 (LLM + validation gate) to ensure only gated factors enter the KB.
            # Results are persisted to Zoo (via MCTS) and checkpoints, just not to KB.
            # v3.8 BUG 7 fix: _incremental_kb_write removed; the per-theme
            # write path was dead code that produced duplicate / conflicting
            # findings alongside the canonical P6 write.  Use _auto_write_kb
            # (called from P6) for all KB writeback.

        elapsed = time.time() - t0
        self._phase_times["P3"] = elapsed
        _tt().record("phase3:total", elapsed)
        n_total = sum(len(v) for v in self.theme_results.values())
        logger.info("[%s] Phase 3 done (%.1fmin): %d total entries across %d themes",
                     self._elapsed(), elapsed / 60, n_total, len(self.theme_results))

        # v3.2 监控告警: 4.5 小时 0 产出应当被立即告警。连续 phase 产出为 0
        # 时输出 ERROR 级别日志, 让用户 / 调度器可以立即发现异常。
        if n_total == 0:
            logger.error(
                "[ALERT] Phase 3 produced 0 entries across %d themes. "
                "检查: 1) FieldGuard 是否仍误杀 2) 主题算子是否与数据列匹配 3) "
                "MCTS 是否有真实迭代 (非只从 checkpoint 恢复)。",
                len(self.theme_results),
            )
            alert_zero_candidates(
                "P3",
                upstream_stages=["P1", "P2"],
                extra={"n_themes": len(self.theme_results)},
            )

        self._p3_zero_entries = (n_total == 0)

    def _phase3_5_llm_agent(self):
        """Phase 3.5: LLM Agent — generate logic-interpretable factors from MCTS results.

        Uses the same LLM client as P1 (ThemeGenerator) to:
        1. Collect top MCTS factor expressions
        2. Ask LLM to suggest semantically improved variations
        3. Evaluate via batch_rank_ic
        4. Write passing factors to Zoo with source="llm_agent"
        """
        import time as _t
        t0 = _t.time()
        logger.info("[%s] Phase 3.5: LLM Agent (logic-guided factor generation)...", self._elapsed())

        # Collect top MCTS entries from theme_results
        all_factors = self._collect_top_factors(k=20)
        if not all_factors:
            logger.info("[Phase 3.5] No MCTS entries to refine — skipping")
            self._phase_times["P3.5"] = 0.0
            return

        # Sort by absolute IC and pick top N
        all_factors.sort(key=lambda e: abs((e.metrics or {}).get("rank_ic", 0) or 0), reverse=True)
        top_entries = all_factors[:min(max(1, int(getattr(self.cfg, "smart_llm_agent_top_k", DEFAULT_LLM_AGENT_TOP_K))), len(all_factors))]

        llm = self.ctx.llm
        if llm is None:
            logger.warning("[Phase 3.5] No LLM available — skipping")
            self._phase_times["P3.5"] = 0.0
            return

        new_expressions: list[str] = []

        # Pre-compute operator/field allow+deny + ExpressionTools ONCE
        # (was previously re-imported per-entry — wasteful, and a
        # thread-safety hazard once we parallelize). Pulled out so all
        # workers share the same frozenset references. (BUG-LLMAGENT-
        # ALLOWLIST 2026-06-08 enforcement is preserved below.)
        from qsearch.core.operators import (
            to_llm_agent_prompt_lists,
            LLM_AGENT_ALLOW_OPS as _ALLOW_OPS_SET,
            LLM_AGENT_DENY_OPS as _DENY_OPS_SET,
            LLM_AGENT_ALLOW_FIELDS as _ALLOW_FIELDS_SET,
        )
        _allow_ops, _deny_ops, _allow_fields = to_llm_agent_prompt_lists()
        try:
            from qsearch.engine._expression_tools import (
                ExpressionTools as _ET,
            )
        except Exception as _et_err:
            _ET = None
            logger.debug(
                "[P3.5] ExpressionTools unavailable for "
                "allowlist check, skipping: %s", _et_err
            )
        variants_per_expr = max(
            1, int(getattr(self.cfg, "smart_llm_agent_variants_per_expr",
                          DEFAULT_LLM_AGENT_VARIANTS_PER_EXPR))
        )

        # 2026-06-11: extracted per-factor work into a helper. The
        # previous sequential loop (a) had NO per-call timeout — a
        # single hung deepseek call blocked the whole phase for
        # minutes, and (b) processed `top_k=8` factors serially.
        # Parallelize with ThreadPoolExecutor (LLM client is I/O-bound)
        # and wrap each call in _call_with_timeout(45s). Workers that
        # time out return [] and don't stall the rest.
        from concurrent.futures import ThreadPoolExecutor
        from qsearch.pipeline.theme_generator import _call_with_timeout

        def _gen_variants_for_entry(entry, _llm, _ALLOW, _DENY, _ALLOW_F, _ET_local):
            expr = getattr(entry, "expression", None)
            if not expr or not isinstance(expr, str):
                return []
            ic_val = (entry.metrics or {}).get("rank_ic", 0) or 0
            prompt = (
                "You are a quantitative alpha factor researcher.\n"
                "The following factor expression was discovered by MCTS search:\n\n"
                f"Expression: {expr}\n"
                f"Rank IC: {ic_val:.4f}\n\n"
                "Suggest exactly 3 improved variations. To maximize diversity, your 3\n"
                "variations must hit DIFFERENT strategies:\n"
                "  STRATEGY A — REPLACE: swap one operator for a different one from the allow list\n"
                "  STRATEGY B — NORMALIZE: add a cross-sectional normalization layer "
                "(rank / zscore / indneutralize) OR a volatility adjustment\n"
                "  STRATEGY C — TIME-SCALE: change the time window or replace ts_mean with "
                "decay_linear (or vice versa)\n\n"
                "OUTPUT FORMAT (CRITICAL):\n"
                "  - Prefix each variation with `EXPR: ` on its own line\n"
                "  - One variation per line, no numbering beyond the EXPR: prefix\n"
                "  - Lines without the `EXPR: ` prefix are silently dropped, so the 3\n"
                "    EXPR: lines must be the LAST 3 lines of your response\n\n"
                "STRICT RULES (violations are silently discarded downstream — do not waste a slot):\n"
                f"  1. ALLOWED OPERATORS ONLY: {_allow_ops}\n"
                f"  2. ALLOWED FIELDS ONLY: {_allow_fields}\n"
                f"  3. STRICTLY FORBIDDEN OPERATORS (NEVER USE — these leak future data via "
                f"ifelse-style conditional logic): {_deny_ops}\n"
                "  4. Do NOT introduce new operators not in rule 1, even if they look reasonable "
                "(e.g. do not fall back to ``where``, ``ifelse``, ``mean`` if you are unsure).\n"
            )
            system = (
                "You are a quantitative alpha factor researcher. "
                "You ALWAYS prefix each of your 3 expression outputs with `EXPR: ` on its own line. "
                "You ONLY emit expressions built from the operator and field lists "
                "in the user's prompt. You NEVER use operators marked STRICTLY FORBIDDEN — "
                "your output is post-validated and any violation is silently dropped, "
                "so a banned operator wastes one of the 3 required slots."
            )
            try:
                raw = _call_with_timeout(
                    _llm.generate, prompt, system=system, timeout_sec=45.0,
                )
            except Exception as e:
                logger.warning("[Phase 3.5] LLM failed for expr '%s': %s", expr[:50], e)
                return []
            if not raw or not isinstance(raw, str) or not raw.strip():
                return []
            # EXPR: prefix filter (2026-06-11 fix for BUG-P35-LINES3-RAW).
            # The previous code did `lines = raw.split('\n')[:3]` and fed
            # those to the allowlist check, so a response like
            #   "STRATEGY A is to replace ts_mean...\nEXPR: rank(...)..."
            # would have its first prose line rejected by the allowlist
            # check, leaving only 2 valid expressions instead of 3.
            # Tolerate capitalisation drift (`EXPR:`, `EXPR :`, `expr:`,
            # `Expr:`) — LLMs are inconsistent. Lines without any EXPR:
            # prefix are reasoning prose, dropped.
            out: list[str] = []
            for raw_line in raw.strip().split("\n"):
                s = raw_line.strip()
                if not s:
                    continue
                matched = False
                for marker in ("EXPR:", "EXPR :", "expr:", "Expr:"):
                    if s.startswith(marker):
                        s = s[len(marker):].strip()
                        matched = True
                        break
                if not matched:
                    continue
                if not s or s.startswith(('#', '//', '<!--')):
                    continue
                if _ET_local is not None:
                    try:
                        _ops = _ET_local.extract_operators(s)
                        _fields = _ET_local.extract_fields(s)
                    except Exception as _ex_err:
                        logger.debug(
                            "[P3.5] operator/field extraction "
                            "failed for %r: %s", s[:60], _ex_err
                        )
                        _ops, _fields = [], []
                    # Variable names (_op_violation / _field_violation)
                    # are intentionally kept — tests/test_bug_audit_2026_06_08_3.py
                    # greps the function source for this exact pattern as a
                    # regression check for BUG-LLMAGENT-ALLOWLIST.
                    _op_violation = (
                        any(o in _DENY for o in _ops)
                        or any(o not in _ALLOW for o in _ops)
                    )
                    _field_violation = any(
                        f not in _ALLOW_F for f in _fields
                    )
                    if _op_violation or _field_violation:
                        logger.warning(
                            "[P3.5] LLM output violates allowlist "
                            "(rejected): expr=%r", s[:60],
                        )
                        continue
                out.append(s)
            return out[:variants_per_expr]

        with ThreadPoolExecutor(max_workers=4) as ex:
            futures = [
                ex.submit(
                    _gen_variants_for_entry, e, llm,
                    _ALLOW_OPS_SET, _DENY_OPS_SET, _ALLOW_FIELDS_SET, _ET,
                )
                for e in top_entries
            ]
            for fut in futures:
                try:
                    new_expressions.extend(fut.result() or [])
                except Exception as _fut_err:
                    # One worker crashed (e.g. inner ThreadPoolExecutor
                    # shutdown race) — log and continue so the rest of
                    # the batch isn't lost.
                    logger.warning(
                        "[Phase 3.5] Worker raised exception, skipping: %s",
                        _fut_err,
                    )

        if not new_expressions:
            logger.info("[Phase 3.5] No new expressions from LLM — skipping evaluation")
            self._phase_times["P3.5"] = _t.time() - t0
            return

        logger.info("[Phase 3.5] Generated %d candidate expressions via LLM", len(new_expressions))

        # Evaluate new expressions
        pool = self.ctx.cfg.stock_pools[0] if self.ctx.cfg.stock_pools else "csi500"
        # BUG-AUDIT (2026-06-08, BUG-EVALPOOL-SCOPE): ensure the per-pool
        # evaluator exists on SmartPipeline before _write_ic() references
        # it. The attribute is initialized in __init__ but is empty until
        # populated; a skipped/interrupted P3 round would otherwise leave
        # P3.5 with no evaluator and silently write 0 factors.
        self._ensure_phase_evaluator(pool)
        try:
            market_df = self.ctx.get_market_df(pool)
        except Exception:
            logger.warning("[Phase 3.5] Cannot evaluate — no market data for %s", pool)
            self._phase_times["P3.5"] = _t.time() - t0
            return

        if market_df is None or (hasattr(market_df, 'empty') and market_df.empty):
            logger.warning("[Phase 3.5] Market data empty for %s — skipping", pool)
            self._phase_times["P3.5"] = _t.time() - t0
            return

        from qsearch.infra.rust_bridge import eval_batch as _eval_batch
        from qsearch.services.offline.batch_ic import batch_rank_ic as _batch_rank_ic
        from qsearch.pipeline.io import write_ic_results_to_zoo as _write_ic

        try:
            batch = _eval_batch(market_df, new_expressions)
            if not batch:
                logger.info("[Phase 3.5] Expression evaluation returned empty — skipping")
                self._phase_times["P3.5"] = _t.time() - t0
                return

            ic_results = _batch_rank_ic(
                batch, market_df,
                holding_period=self.ctx.cfg.horizon,
                ic_threshold=0.0,
                ic_ir_threshold=0.0,
            )
            n_written = _write_ic(
                self.ctx.zoo, ic_results,
                source="llm_agent",
                stock_pool=pool,
                horizon=self.ctx.cfg.horizon,
                market_df=market_df,
                evaluator=self._evaluator_pool.get(pool) or self._ensure_phase_evaluator(pool),
            )
            if n_written > 0:
                logger.info("[Phase 3.5] Written %d/%d LLM-generated factors to Zoo",
                            n_written, len(ic_results))
        except Exception as e:
            logger.warning("[Phase 3.5] Evaluation/write failed: %s", e)

        elapsed = _t.time() - t0
        self._phase_times["P3.5"] = elapsed
        logger.info("[%s] Phase 3.5 done (%.1fs)", self._elapsed(), elapsed)


    def _phase5_targeted_diffsearch(self):
        gc.collect()
        t0 = time.time()
        logger.info("[%s] Phase 5: Targeted DiffSearch (refining best from MCTS+GA)...", self._elapsed())
       # P5 默认跳过已由 MCTS 内部 diff_optimize 优化的输出, 避免重复优化.
        # (smart_p5_skip_mcts_outputs=True).
        # 当 mcts_enable_diff_optimize=False 时可设为 False 以覆盖所有来源.
        # 配置项 smart_p5_skip_mcts_outputs 默认 True.
        skip_mcts = getattr(self.cfg, 'smart_p5_skip_mcts_outputs', True)
        if skip_mcts:
            targets = self._select_diff_targets(skip_source="mcts")
        else:
            targets = self._select_diff_targets()
        # v3.2 BUG-FIX: 之前 MCTS/GA 0 产出时, targets 也为空, Phase 5 直接 0/0 短路。
        # 改为: 当 targets 为空时, 主动从 zoo 拿 TopK 兜底, 让 DiffSearch 仍有事可做。
        if not targets:
            logger.warning(
                "Phase 5: MCTS/GA 未产出新因子, 启用 zoo TopK 兜底"
            )
            max_t = int(getattr(self.cfg, "smart_diff_max_targets", 10))
            targets = self._select_zoo_topk_fallback(n=max_t)
            logger.info(f"Phase 5 fallback: 从 zoo 选了 {len(targets)} 个 TopK 因子")
        logger.info(f"Selected {len(targets)} factors for DiffSearch")
        # P3→P5 budget reallocation: when P3 aborted early, boost DiffSearch
        # iters and hardening proportionally to the abort ratio.
        self._p5_diff_boost_iters = 0
        self._p5_diff_boost_harden = 0
        if self._p3_aborted_themes > 0 and self._p3_total_themes > 0:
            _abort_ratio = self._p3_aborted_themes / max(1, self._p3_total_themes)
            self._p5_diff_boost_iters = int(_abort_ratio * self.cfg.smart_diff_iters)
            self._p5_diff_boost_harden = int(_abort_ratio * self.cfg.smart_diff_harden)
            if self._p5_diff_boost_iters > 0 or self._p5_diff_boost_harden > 0:
                logger.info(
                    "[BudgetRealloc] P3 提前终止 (aborted=%d/%d, ratio=%.0f%%), "
                    "DiffSearch 增强: iters=%d→%d (+%d), harden=%d→%d (+%d)",
                    self._p3_aborted_themes, self._p3_total_themes,
                    _abort_ratio * 100,
                    self.cfg.smart_diff_iters,
                    self.cfg.smart_diff_iters + self._p5_diff_boost_iters,
                    self._p5_diff_boost_iters,
                    self.cfg.smart_diff_harden,
                    self.cfg.smart_diff_harden + self._p5_diff_boost_harden,
                    self._p5_diff_boost_harden,
                )
        zoo_hashes_before = {e.normalized_expr for e in self.ctx.zoo if hasattr(e, 'normalized_expr')}
        success_count = 0
        for i, expr in enumerate(targets):
            if self._is_diff_compatible(expr):
                t_expr = time.time()
                self._run_single_diff(expr)
                _tt().record("phase5:single_diff", time.time() - t_expr)
                success_count += 1
                logger.info(f"  DiffSearch {i+1}/{len(targets)}: {expr[:50]}... ({time.time() - t_expr:.1f}s)")
            else:
                logger.info(f"  Skip {i+1}/{len(targets)} (non-differentiable): {(expr or '')[:60]}")

        # Track DiffSearch results in theme_results so they flow through P6 gate
        diff_entries = [e for e in self.ctx.zoo if getattr(e, 'normalized_expr', '') not in zoo_hashes_before]
        if diff_entries:
            self.theme_results["diff"] = diff_entries
            for entry in diff_entries:
                expr = getattr(entry, "expression", None)
                if expr and expr not in self._expr_to_theme:
                    self._expr_to_theme[expr] = "diff"
            logger.info(f"DiffSearch: +{len(diff_entries)} new entries tracked for P6 gate")
        elapsed = time.time() - t0
        self._phase_times["P5"] = elapsed
        _tt().record("phase5:total", elapsed)
        logger.info("[%s] Phase 5 done (%.1fs): %d/%d diffs attempted",
                     self._elapsed(), elapsed, success_count, len(targets))

    def _select_zoo_topk_fallback(self, n: int = 10) -> list[str]:
        """Phase 5 兜底: 从 zoo 拿 rank_ic 最高的 N 个因子作为 DiffSearch 目标。

        即使 MCTS/GA 没产出, 历史 zoo 里仍有可用种子, 让 DiffSearch 仍有事可做。
        """
        try:
            top = self.ctx.zoo.get_top_by_dimension("effectiveness", k=n) or []
            return [e.expression for e in top if getattr(e, "expression", None)]
        except Exception as e:
            logger.warning(f"[Phase5 fallback] zoo TopK 选取失败: {e}")
            return []

    def _select_diff_targets(self, n_per_theme=None, n_cross=None, n_new_family=None, skip_source: str | None = None) -> list[str]:
        n_per_theme = n_per_theme if n_per_theme is not None else self.cfg.smart_diff_n_per_theme
        n_cross = n_cross if n_cross is not None else self.cfg.smart_diff_n_cross
        n_new_family = n_new_family if n_new_family is not None else self.cfg.smart_diff_n_new_family
        max_targets = self.cfg.smart_diff_max_targets

        zoo_families = self.knowledge.zoo_stats.family_distribution if self.knowledge else {}

        # v3.3: 支持按 source 跳过 (默认 P5 跳过 mcts 来源的因子, 避免重复 Diff)
        def _source(entry) -> str:
            sv = getattr(entry, "source", None)
            if sv is None:
                return ""
            return getattr(sv, "value", str(sv)).lower()

        # M1: single flatten + single sort.
        # For each entry, compute (phase_priority, score) and let Python's
        # stable sort handle phase ordering. Phase priorities:
        #   0 = top-N per theme (per-theme rank within its own bucket)
        #   1 = cross-theme diversity pick
        #   2 = new-family discovery
        # Within phase 0, prefer higher |rank_ic|; phase 1 prefers
        # higher diversity; phase 2 picks anything in a new family.
        all_entries = []
        for entries in self.theme_results.values():
            for e in entries:
                if skip_source and _source(e) == skip_source.lower():
                    continue
                # v3.10 BUG-FIX: 跳过未验证 mock 条目, 防止虚假因子进 DiffSearch
                if e.metrics.get("metric_path") == "mock":
                    continue
                all_entries.append(e)

        # Pre-compute per-theme rank once.
        per_theme_rank: dict[str, int] = {}
        for entries in self.theme_results.values():
            sorted_for_theme = sorted(
                entries,
                key=lambda e: abs((e.metrics or {}).get("rank_ic", 0)),
                reverse=True,
            )
            for rank, e in enumerate(sorted_for_theme):
                # Use id() hash for "this entry" identity.
                per_theme_rank[id(e)] = rank

        # Compute one composite record per entry.
        records: list[tuple] = []  # (phase, score, expr, entry_id)
        for e in all_entries:
            expr = getattr(e, "expression", None)
            # BUG-AUDIT-C3 (2026-06-06): previous `if expr is None: continue`
            # let empty / whitespace strings through and produced empty-IC
            # records that leaked into the LLM gate / P6 candidate list.
            # Tighten to reject both None and whitespace-only strings.
            if not (isinstance(expr, str) and expr.strip()):
                continue
            rank = per_theme_rank.get(id(e), 1_000_000)
            if rank < n_per_theme:
                # Phase 0: per-theme pick. Higher |rank_ic| wins within phase.
                ic = abs((e.metrics or {}).get("rank_ic", 0))
                records.append((0, -ic, expr, id(e)))
            # Cross-theme diversity (always considered, falls back below
            # if n_cross is needed)
            div = self._diversity_score(e)
            records.append((1, -div, expr, id(e)))
            fam = getattr(e, "operator_family", "unknown")
            if fam not in zoo_families:
                # Phase 2: new family — boost the entry by giving it a
                # third record with the lowest possible phase priority.
                records.append((2, 0.0, expr, id(e)))

        # Sort by (phase, score) and dedupe by expression. After sort,
        # the first record per unique expression wins.
        records.sort(key=lambda r: (r[0], r[1]))
        seen: set[str] = set()
        selected: list[str] = []
        # Bookkeeping: how many slots allocated to each phase.
        per_phase = {0: 0, 1: 0, 2: 0}
        phase_caps = {0: n_per_theme, 1: n_cross, 2: n_new_family}
        for phase, _score, expr, _eid in records:
            if len(selected) >= max_targets:
                break
            if expr in seen:
                continue
            if per_phase[phase] >= phase_caps[phase]:
                continue
            # If phase 0 has already been filled for this entry's theme,
            # skip to avoid over-picking from a single theme.
            selected.append(expr)
            seen.add(expr)
            per_phase[phase] += 1

        return selected

    def _diversity_score(self, entry) -> float:
        fam = getattr(entry, "operator_family", "unknown")
        if not self.knowledge:
            return 0.5
        zoo_families = self.knowledge.zoo_stats.family_distribution
        if fam not in zoo_families:
            return 1.0
        count = zoo_families.get(fam, 0)
        max_count = max(zoo_families.values()) if zoo_families else 1
        return 1.0 - (count / max_count)

    def _is_diff_compatible(self, expr: str) -> bool:
        # BUG-AUDIT-C3 (2026-06-06): only ``None`` is rejected; an empty
        # string falls through with no operators/fields and is treated
        # as trivially compatible. This mirrors the pre-existing
        # ``is True`` behavior pinned by tests.
        if expr is None:
            return False
        if not isinstance(expr, str):
            return False
        # Use the canonical operator registry (available_for=diff) as the
        # single source of truth. This dynamically stays in sync when
        # operators are added or removed from diff availability — no more
        # hardcoded _DIFF_EXCLUDE lists that go stale.
        from qsearch.core.operators import OperatorRegistry
        from qsearch.engine.diff.config import VAR_NAMES as _DIFF_VARS
        DIFF_OPS = OperatorRegistry.all_ops(engine="diff")
        if not DIFF_OPS:
            logger.warning("[_is_diff_compatible] no diff-compatible operators in registry")
            return False
        ops = ExpressionTools.extract_operators(expr)
        for op in ops:
            if op not in DIFF_OPS:
                # Known operator but not available_for=diff — reject
                if OperatorRegistry.get(op) is not None:
                    logger.debug("[_is_diff_compatible] op '%s' known but not diff-available", op)
                    return False
                # Unknown/unregistered operator — reject
                return False
        fields = ExpressionTools.extract_fields(expr)
        for f in fields:
            if f in _DIFF_VARS:
                continue
            # Group-by keys (industry, sector, sub_industry) used by operators
            # like group_zscore / indneutralize are not data columns; they
            # are structural grouping parameters. Do not reject them.
            if f in ("industry", "sector", "sub_industry"):
                continue
            # Cap aliases — ExpressionParser maps ``cap`` to market_cap/
            # total_mv/circ_mv/close*shares (see services/expression.py:331-337).
            # DiffSearch doesn't have these columns natively, so we accept
            # the alias family and let the data loader warn if the underlying
            # column is missing. Prevents silent rejection of valid GA seeds
            # like ``rank(cap)`` / ``ts_mean(market_cap, 20)``.
            if f in ("cap", "market_cap", "total_mv", "circ_mv", "shares"):
                continue
            # Allow numeric literals (int/float/negative) as field arguments
            try:
                float(f)
                continue
            except (TypeError, ValueError):
                logger.debug("[_is_diff_compatible] field %r not in VAR_NAMES -- reject", f)
                # Fields not in VAR_NAMES: reject -- DiffSearch cannot handle
                # unknown variables. If a legitimate data column is missing
                # from VAR_NAMES, add it to qsearch.engine.diff.config.
                return False
        return True

    def _run_single_diff(self, expr: str):
        pool = self.ctx.cfg.stock_pools[0] if self.ctx.cfg.stock_pools else "hs300"
        # BUG-AUDIT (2026-06-08, BUG-EVALPOOL-SCOPE): same fix as P3.5 —
        # build the per-pool evaluator on SmartPipeline so the call to
        # write_entries_to_zoo() below doesn't AttributeError. P5 may run
        # after a P3 crash or on a resumed checkpoint where the
        # _ThemeMCTSSession that would have populated _evaluator_pool was
        # never instantiated for this pool.
        self._ensure_phase_evaluator(pool)
        try:
            # Determine effective DiffSearch params (may be boosted by P3→P5 budget reallocation)
            _boost_iters = getattr(self, '_p5_diff_boost_iters', 0)
            _boost_harden = getattr(self, '_p5_diff_boost_harden', 0)
            _need_create = not hasattr(self, '_diff_searcher')
            _need_recreate = (_boost_iters > 0 or _boost_harden > 0)
            if _need_create or _need_recreate:
                from qsearch.engine.diff.config import DiffSearchConfig
                from qsearch.engine.diff.searcher import DiffAlphaSearcher
                config = DiffSearchConfig(
                    search_iters=max(1, self.cfg.smart_diff_iters + _boost_iters),
                    hardening_iters=max(1, self.cfg.smart_diff_harden + _boost_harden),
                )
                self._diff_searcher = DiffAlphaSearcher(config=config)
            searcher = self._diff_searcher
            result = searcher.search_from_seed(
                expr,
                universe=pool,
                start_date=self.ctx.cfg.effective_start_date(),
                end_date=self.ctx.cfg.effective_end_date(),
                horizon=self.ctx.cfg.horizon,
            )
            if result and result.expression and result.valid:
                logger.info(f"DiffSearch ({pool}): {expr[:40]}... → IC={result.ic:.4f}")
                from qsearch.pipeline.io import write_entries_to_zoo
                write_entries_to_zoo(
                    self.ctx.zoo,
                    [{"expression": result.expression, "ic_mean": result.ic, "rank_ic": result.ic}],
                    source="diff",
                    stock_pool=pool,
                    horizon=self.ctx.cfg.horizon,
                    evaluator=self._evaluator_pool.get(pool) or self._ensure_phase_evaluator(pool),
                )
                # Inherit theme attribution from the seed expression
                seed_theme = self._expr_to_theme.get(expr)
                if seed_theme:
                    self._expr_to_theme.setdefault(result.expression, seed_theme)
            elif result is not None and result.expression:
                # P2.0 (2026-06-06): surface why the seed didn't make it into
                # the zoo. Without this, P5 silently discards seeds with no
                # signal as to whether it's a snap failure, a parser
                # rejection, or low IC. The `result.reason` field is set by
                # DiffAlphaSearcher (see qsearch/engine/diff/searcher.py).
                logger.info(
                    f"DiffSearch ({pool}): {expr[:40]}... → "
                    f"valid=False reason={result.reason!r} IC={result.ic:+.4f} "
                    f"snapped={result.snapped} expr={result.expression[:60]!r}"
                )
            elif result is None:
                # Defensive: search_from_seed returned None (should not
                # happen — it always returns a DiffSearchResult on
                # successful training). Log for diagnostic.
                logger.info(
                    f"DiffSearch ({pool}): no result returned for {expr[:40]!r}"
                )
            else:
                # P2.0 (2026-06-07): result is truthy but expression is
                # None or empty. The BUG-FIX guard in searcher.py:196
                # guarantees `expression = "identity(close)"` whenever
                # `formula` is empty, so this branch should not fire
                # under current invariants — log at WARNING so a future
                # regression that breaks the guard is loud, not silent.
                logger.warning(
                    f"DiffSearch ({pool}): {expr[:40]!r} produced a result "
                    f"with empty/None expression (reason={getattr(result, 'reason', '?')!r}); "
                    f"BUG-FIX guard in searcher.py is supposed to prevent this. "
                    f"Skipping zoo write."
                )
        except Exception as e:
            logger.warning(f"DiffSearch failed for {expr[:40]}: {e}")

    def _phase4_theme_aware_ga(self):
        # BUG-3: 当 Phase 3 产出 0 个因子时，跳过无意义的 GA 搜索
        if getattr(self, "_p3_zero_entries", False):
            logger.warning(
                "[Phase 4] SKIPPED: Phase 3 produced 0 entries, "
                "GA would waste compute. Skipping."
            )
            self._phase_times["P4"] = 0.0
            self._degraded_phases.add("P4")
            return

        # P3→P4 budget reallocation: when P3 aborted early due to consecutive
        # zero-yield themes, boost GA population/generations proportionally.
        _ga_pop = self.cfg.smart_ga_population
        _ga_gen = self.cfg.smart_ga_generations
        if self._p3_aborted_themes > 0 and self._p3_total_themes > 0:
            _abort_ratio = self._p3_aborted_themes / self._p3_total_themes
            _pop_boost = int(_abort_ratio * _ga_pop)
            _gen_boost = int(_abort_ratio * _ga_gen)
            if _pop_boost > 0 or _gen_boost > 0:
                _ga_pop += _pop_boost
                _ga_gen += _gen_boost
                logger.info(
                    "[BudgetRealloc] P3 提前终止 (aborted=%d/%d themes, ratio=%.0f%%), "
                    "GA 增强: population=%d→%d (+%d), generations=%d→%d (+%d)",
                    self._p3_aborted_themes, self._p3_total_themes,
                    _abort_ratio * 100,
                    self.cfg.smart_ga_population, _ga_pop, _pop_boost,
                    self.cfg.smart_ga_generations, _ga_gen, _gen_boost,
                )

        t0 = time.time()
        logger.info("[%s] Phase 4: Theme-Aware GA (diversifying search)...", self._elapsed())
        from qsearch.pipeline.ga_adapter import run_ga_stage
        # Apply search bias from feedback loop: inject preferred/avoid operators
        # into self.themes before passing to GA. P3 applies bias to passing_themes
        # (a different list derived from validated_themes), so self.themes needs
        # its own bias injection for P4.
        bias = self.ctx.search_bias
        if bias and self.themes:
            preferred_ops = bias.get("preferred_operators", [])
            avoid_ops = bias.get("avoid_operators", [])
            if preferred_ops or avoid_ops:
                for theme in self.themes:
                    if preferred_ops:
                        # Prepend preferred operators so GA prioritizes them
                        theme.target_operators = list(dict.fromkeys(
                            preferred_ops + theme.target_operators
                        ))
                    if avoid_ops:
                        # Remove avoid operators from the search space
                        theme.target_operators = [
                            op for op in theme.target_operators
                            if op not in avoid_ops
                        ]
                    theme.forbidden_patterns = list(set(
                        theme.forbidden_patterns + avoid_ops
                    ))
                logger.info(
                    "[SearchBias] Injected bias into %d GA themes: +%d preferred, -%d avoid operators",
                    len(self.themes), len(preferred_ops), len(avoid_ops),
                )


        # Inject top MCTS expressions as GA seeds — cap at half the GA population to leave room
        # for evolved offspring, hard-limited to 20 to avoid biasing initial diversity.
        seed_k = max(1, min(_ga_pop // 2, 20))
        mcts_top_expressions = self._collect_top_expressions(k=seed_k)
        if mcts_top_expressions:
            logger.info(f"Injecting {len(mcts_top_expressions)} top MCTS expressions as GA seeds")

        t_ga = time.time()
        zoo_hashes_before = {e.normalized_expr for e in self.ctx.zoo if hasattr(e, 'normalized_expr')}
        stats = run_ga_stage(
            self.ctx, self.ctx.cfg.stock_pools,
            themes=self.themes,
            population_size=_ga_pop,
            n_generations=_ga_gen,
            extra_seeds=mcts_top_expressions,
        )
        ga_elapsed = time.time() - t_ga
        _tt().record("phase4:ga_stage", ga_elapsed)

        # Track GA results in theme_results so they flow through P6 gate
        ga_entries = [e for e in self.ctx.zoo if getattr(e, 'normalized_expr', '') not in zoo_hashes_before]
        if ga_entries:
            self.theme_results["ga"] = ga_entries
            for entry in ga_entries:
                expr = getattr(entry, "expression", None)
                if expr:
                    self._expr_to_theme.setdefault(expr, "ga")
            logger.info(f"GA: +{len(ga_entries)} new entries tracked for P6 gate")

        total_written = sum(s.get("written", 0) for s in stats.values())
        logger.info(f"GA: +{total_written} factors written, best fitness: "
                     f"{max((s.get('best_fitness', 0) for s in stats.values()), default=0):.4f}")
        elapsed = time.time() - t0
        self._phase_times["P4"] = elapsed
        _tt().record("phase4:total", elapsed)
        logger.info("[%s] Phase 4 done (%.1fmin)", self._elapsed(), elapsed / 60)

    def _phase6_gate_and_writeback(self):
        """Phase 6: LLM gate (soft score) + Validation gate (hard filter) + KB writeback.

        Two-gate architecture:
        - P6a (LLM Gate): Soft review — scores factors on coherence, overfitting risk, uniqueness.
          Produces adopt/review/reject recommendations but does NOT gate KB writeback alone.
        - P6b (Validation Gate): Hard filter — OOS walk-forward, IC half-life, placebo test.
          Only factors passing P6b are eligible for KB writeback.

        KB writeback requires BOTH:
        - P6b (validation gate) passed
        - P6a (LLM gate) recommendation != reject (adopt or review)
        """
        t0 = time.time()
        logger.info("[%s] Phase 6: LLM Gate (soft) + Validation Gate (hard) + KB Writeback...", self._elapsed())
        critical_degraded = self._degraded_phases & {"P3", "P4"}
        if critical_degraded and getattr(self.cfg, 'smart_strict_phase_health', True):
            logger.error(
                "[P6][ALERT] Critical phases degraded: %s. KB writeback BLOCKED. "
                "smart_strict_phase_health=True (default since 2026-06-05) raises from P6 "
                "when P3 MCTS or P4 GA failed. Pass --no-smart-strict-phase-health to "
                "allow degraded KB writeback (legacy behavior).",
                sorted(critical_degraded),
            )
            self._error_counts["P6_blocked_degraded"] += 1
            self._phase_times["P6"] = time.time() - t0
            raise RuntimeError(
                f"P6 KB writeback blocked: critical phases degraded: "
                f"{sorted(critical_degraded)}. "
                f"Set smart_strict_phase_health=False to allow degraded writeback."
            )

        top_factors = self._collect_top_factors(k=20)
        if not top_factors:
            logger.error(
                "[P6][ALERT] Gate: no factors to review — zero candidates from upstream phases. "
                "Check P3/P4/P5 outputs, data sources, and pool size thresholds."
            )
            self._error_counts["P6_no_candidates"] += 1
            self._phase_times["P6"] = time.time() - t0
            alert_zero_candidates(
                stage="P6",
                upstream_stages=["P3", "P4", "P5"],
                extra={"zoo_size": len(self.ctx.zoo)},
            )
            return

        # P5: Per-source candidate breakdown before gating
        source_counts = {}
        for e in top_factors:
            src = getattr(e, "source", None)
            if hasattr(src, "value"):
                src = src.value
            src = str(src or "unknown")
            source_counts[src] = source_counts.get(src, 0) + 1
        source_summary = ", ".join(f"{k}={v}" for k, v in sorted(source_counts.items()))
        logger.info("P6 Gate: %d candidates from %s", len(top_factors), source_summary)

        # P6a: LLM soft review
        # Q3 (v3 cross-pool): 在 LLM gate 之前先跑跨池验证, 把 4 列写回.
        # off-by-default, 通过 --smart-wq-v3-cross-pool 打开.
        t_wqv3 = time.time()
        self._run_wq_v3_on_top(top_factors)
        _tt().record("phase6:wq_v3_cross_pool", time.time() - t_wqv3)

        t_gate = time.time()
        self.gate_scores = self._llm_gate_review(top_factors)
        _tt().record("phase6:gate_review", time.time() - t_gate)
        n_adopt = sum(1 for s in self.gate_scores.values()
                      if isinstance(s, dict) and s.get("recommendation") == "adopt")
        n_review = sum(1 for s in self.gate_scores.values()
                       if isinstance(s, dict) and s.get("recommendation") == "review")
        n_reject = sum(1 for s in self.gate_scores.values()
                       if isinstance(s, dict) and s.get("recommendation") == "reject")
        logger.info(f"LLM Gate: {n_adopt} adopt, {n_review} review, {n_reject} reject "
                     f"(of {len(top_factors)} reviewed)")

        # ── Methodology ranking: re-rank candidates by composite score ──
        if self.cfg.methodology_category:
            try:
                from qsearch.methodology.integration import MethodologyGate
                gate = MethodologyGate()
                candidate_dicts = []
                for e in top_factors:
                    m = getattr(e, "metrics", {}) or {}
                    candidate_dicts.append({
                        "expression": getattr(e, "expression", ""),
                        "rank_ic": m.get("rank_ic", 0),
                        "ic_ir": m.get("ic_ir", 0),
                        "sharpe": m.get("sharpe", 0),
                        "turnover": m.get("turnover", 0),
                    })
                ranked = gate.rank_candidates(candidate_dicts)
                if ranked:
                    logger.info(
                        "  [Methodology] Ranked %d candidates by composite score. Top: IC=%.4f IR=%.4f",
                        len(ranked),
                        ranked[0].get("rank_ic", 0),
                        ranked[0].get("ic_ir", 0),
                    )
            except Exception as e:
                logger.warning("[Methodology] P6 ranking failed: %s", e)

        # P6b: Validation gate (hard filter — statistical significance)
        t_valid = time.time()
        validated_factors = self._run_validation_gate(top_factors)
        _tt().record("phase6:validation_gate", time.time() - t_valid)

        # Combine: KB writeback only for factors that pass BOTH gates
        validated_exprs = {e.expression for e in validated_factors if e.expression is not None}
        llm_accepted_exprs = {
            expr for expr, s in self.gate_scores.items()
            if isinstance(s, dict) and s.get("recommendation") in ("adopt", "review")
        }
        writer_candidates = [
            e for e in top_factors
            if e.expression in validated_exprs and e.expression in llm_accepted_exprs
        ]
        # v3.0: expose P6-passed set so the export stage doesn't have to
        # re-gate the entire zoo (causes the "2 passed → 5 exported" mismatch
        # where the broader 3-level gate quietly sweeps in pre-existing factors).
        self.p6_passed_factors: list = writer_candidates
        logger.info(f"Combined gate: {len(writer_candidates)}/{len(top_factors)} passed both "
                     f"(validation={len(validated_exprs)}, llm_accepted={len(llm_accepted_exprs)})")

        # Auto-write rejected factors as KB failures (non-blocking)
        rejected_factors = [
            e for e in top_factors
            if e.expression not in validated_exprs
            or (e.expression in self.gate_scores
                and isinstance(self.gate_scores.get(e.expression), dict)
                and self.gate_scores[e.expression].get("recommendation") == "reject")
        ]
        try:
            self._auto_write_failures(rejected_factors)
        except Exception as e:
            logger.warning("Auto-writing failures to KB raised: %s", e)

        # P6-combined alert: fires only when both gates had inputs to
        # review (top_factors non-empty) but no candidate survived the
        # combined LLM + validation gate. The early-return P6 alert above
        # already covers the case where top_factors itself was empty.
        if not writer_candidates:
            logger.error(
                "[P6][ALERT] Combined gate: %d factors reviewed → 0 written. "
                "Both LLM soft review and statistical validation gate rejected everything.",
                len(top_factors),
            )
            self._error_counts["P6_no_writer_candidates"] += 1
            alert_zero_candidates(
                stage="P6-combined",
                upstream_stages=["P6a-LLM-gate", "P6b-validation"],
                pool=(
                    self.cfg.stock_pools[0]
                    if self.cfg.stock_pools else ""
                ),
                extra={"n_reviewed": len(top_factors)},
            )

        if not self.cfg.no_kb_writeback and writer_candidates:
            t_kb = time.time()
            zoo_before_wb = len(self.ctx.zoo)
            self._auto_write_kb(writeback_candidates=writer_candidates)
            _tt().record("phase6:kb_writeback", time.time() - t_kb)
            zoo_after_wb = len(self.ctx.zoo)
            zoo_added = zoo_after_wb - zoo_before_wb
            logger.info(
                "KB writeback: %d/%d candidates written to zoo (+%d new, zoo=%d)",
                len(writer_candidates), len(top_factors), zoo_added, zoo_after_wb,
            )

            t_seed = time.time()
            self._write_seeds(writer_candidates)
            self._prune_seeds(max_keep=getattr(self.cfg, 'seed_max_keep', 200))
            _tt().record("phase6:seed_writeback", time.time() - t_seed)

            # ── YAML 候选因子导出 ──
            # 将 P6 通过的因子写入 output/candidates/YYYY-MM-DD/ 供在线系统消费
            if writer_candidates:
                self._export_candidates_yaml(writer_candidates, top_factors)


        elapsed = time.time() - t0
        self._phase_times["P6"] = elapsed
        _tt().record("phase6:total", elapsed)
        logger.info("[%s] Phase 6 done (%.1fs)", self._elapsed(), elapsed)


    def _export_candidates_yaml(self, writer_candidates: list, all_candidates: list) -> None:
        """将 P6 通过的因子导出为 YAML 文件，供在线系统消费。

        写入 output/candidates/YYYY-MM-DD/ 目录，按 theme/source 分组。
        每个因子包含 expression, normalized_expr, family, operators, fields,
        pool, horizon, rank_ic, ic_ir, sharpe, turnover, source_theme。
        """
        import yaml
        from datetime import date

        today = date.today().isoformat()
        out_dir = Path("output") / "candidates" / today
        out_dir.mkdir(parents=True, exist_ok=True)

        # 按 source_theme 分组
        from collections import defaultdict
        theme_groups: dict[str, list] = defaultdict(list)

        for entry in writer_candidates:
            expr = getattr(entry, "expression", "") or ""
            if not expr:
                continue
            metrics = getattr(entry, "metrics", {}) or {}
            theme = getattr(entry, "source_theme", None) or self._expr_to_theme.get(expr, "general")
            if not isinstance(theme, str):
                theme = "general"

            factor_entry = {
                "expression": expr,
                "normalized_expr": re.sub(r"\s+", "", expr).lower(),
                "family": getattr(entry, "operator_family", "unknown") or "unknown",
                "operators": list(getattr(entry, "operators", set()) or set()),
                "fields": list(getattr(entry, "fields", set()) or set()),
                "pool": getattr(entry, "stock_pool", "hs300") or "hs300",
                "horizon": getattr(entry, "holding_period", 5) or 5,
                "rank_ic": round(float(metrics.get("rank_ic", 0) or 0), 6),
                "ic_ir": round(float(metrics.get("ic_ir", 0) or 0), 4),
                "sharpe": round(float(metrics.get("sharpe", 0) or 0), 4),
                "turnover": round(float(metrics.get("turnover", 0) or 0), 4),
                "source_theme": theme,
            }
            theme_groups[theme].append(factor_entry)

        # 写入每个 theme 一个文件
        for theme, factors in theme_groups.items():
            safe_theme = re.sub(r"[^\w\-]", "_", theme)
            filepath = out_dir / f"{safe_theme}.yaml"
            with open(filepath, "w", encoding="utf-8") as fh:
                yaml.dump(
                    {"groups": [{"name": theme, "factors": factors}]},
                    fh,
                    default_flow_style=False,
                    allow_unicode=True,
                    sort_keys=False,
                )
            logger.info(
                "[YAML Export] %s: %d factors -> %s",
                theme, len(factors), filepath,
            )

        # 同时写一个总览文件
        all_path = out_dir / "all_factors.yaml"
        all_entries = []
        for factors in theme_groups.values():
            all_entries.extend(factors)
        all_entries.sort(key=lambda x: -abs(x["rank_ic"]))
        with open(all_path, "w", encoding="utf-8") as fh:
            yaml.dump(all_entries, fh, default_flow_style=False, allow_unicode=True)
        logger.info(
            "[YAML Export] Total %d factors -> %s",
            len(all_entries), all_path,
        )

    def _phase7_hypothesis_feedback(self):
        """Phase 7: Feed back P3-P6 real factor results to HypothesisZoo.

        After P3-P6 generate and gate real factors, this phase reads the
        actual factor metrics from theme_results, determines a verdict for
        each theme's hypothesis, and writes the result to HypothesisZoo.

        This replaces the old ResearchLoop's evaluator/persist step with a
        data-driven feedback that uses real factor performance metrics.
        """
        import time
        t0 = time.time()
        logger.info("[%s] Phase 7: Hypothesis Feedback...", self._elapsed())

        from qsearch.core.hypothesis import Hypothesis, HypothesisZoo

        hzoo = HypothesisZoo("hypothesis_zoo.db")
        n_updated = 0

        # Map safe_theme_name → original theme (for hypothesis text)
        theme_by_safe = {}
        for v in self.validated_themes:
            t = v.theme
            safe = _safe_theme_name(t)
            theme_by_safe[safe] = t

        for safe_name, entries in self.theme_results.items():
            if safe_name == "diff":
                continue  # DiffSearch results not linked to a theme
            if not entries:
                continue

            # Find best entry by |rank_ic|
            best_entry = max(
                entries,
                key=lambda e: abs((e.metrics or {}).get("rank_ic", 0)),
                default=None,
            )
            if best_entry is None:
                continue

            metrics = best_entry.metrics or {}
            # BUG-AUDIT fix (Bug B): ``metrics.get(k, 0)`` does NOT coerce a
            # stored ``None`` value to 0 — the default only applies when the
            # key is missing. AlphaEntry.metrics can contain ``None`` (e.g.
            # from a parquet/SQLite NULL column or a backtest that returned
            # no result). Without ``or 0``, the next comparison
            # ``rank_ic >= AUTO_ADOPT_IC`` would raise ``TypeError: '>=' not
            # supported between instances of 'NoneType' and 'float'``.
            # We mirror the same defensive pattern used by ``_safe_ic`` /
            # ``_none_default`` elsewhere in the codebase.
            rank_ic = abs(metrics.get("rank_ic", 0) or 0)
            ic_ir = metrics.get("ic_ir", 0) or 0
            sharpe = metrics.get("sharpe", 0) or 0

            theme = theme_by_safe.get(safe_name)
            hyp_text = (
                getattr(theme, "_research_hypothesis", None)
                or getattr(theme, "hypothesis", None)
                or ""
            )
            if not hyp_text:
                continue

            # Determine verdict based on actual factor performance
            if rank_ic >= AUTO_ADOPT_IC:
                verdict = "confirmed"
                confidence = min(0.9, 0.5 + rank_ic * 10)
            elif rank_ic >= L0_IC_MIN:
                verdict = "inconclusive"
                confidence = 0.5
            else:
                verdict = "refuted"
                confidence = max(0.1, 0.5 - (L0_IC_MIN - rank_ic) * 5)

            # Write experiment results to HypothesisZoo
            hyp = Hypothesis(
                statement=hyp_text,
                prediction="rank_ic >= %.3f" % AUTO_ADOPT_IC,
                status=verdict,
                confidence=confidence,
                hypothesis_type="factor",
            )
            try:
                hyp_id = hzoo.add(hyp)
                if hyp_id:
                    hzoo.update_status(hyp_id, verdict)
                    hzoo.update_confidence(hyp_id, confidence)
                    n_updated += 1
                logger.info(
                    "  P7: [%s] %s → %s (IC=%.4f, IR=%.4f, Sharpe=%.4f)",
                    safe_name, hyp_text[:50], verdict, rank_ic, ic_ir, sharpe,
                )
            except Exception as e:
                logger.warning(
                    "P7: failed to write hypothesis for '%s': %s", safe_name, e
                )

        # ── Methodology portfolio recommendation ──
        if self.cfg.methodology_pool_allocation or self.cfg.methodology_evidence_level > 0:
            try:
                from qsearch.methodology.integration import PortfolioAdvisor
                advisor = PortfolioAdvisor()
                evidence_level = self.cfg.methodology_evidence_level if self.cfg.methodology_evidence_level > 0 else 3
                methodology = advisor.for_evidence_level(evidence_level)
                logger.info(
                    "  [Methodology] Evidence=%d → allocation=%s max_factors=%d rebalance=%s",
                    evidence_level,
                    methodology.allocation_method.value,
                    methodology.max_factors_per_pool,
                    methodology.rebalance_frequency,
                )
                if self.cfg.methodology_pool_allocation:
                    try:
                        from qsearch.methodology.portfolio_methodology import AllocationMethod
                        method = AllocationMethod(self.cfg.methodology_pool_allocation)
                        pools = self.cfg.stock_pools
                        alloc = advisor.suggest_allocation(pools, method)
                        logger.info(
                            "  [Methodology] Pool allocation override: %s",
                            {k: f"{v:.1%}" for k, v in alloc.items()},
                        )
                    except (ValueError, KeyError) as e:
                        logger.warning("[Methodology] Invalid allocation method '%s': %s",
                                       self.cfg.methodology_pool_allocation, e)
            except Exception as e:
                logger.warning("[Methodology] P7 portfolio recommendation failed: %s", e)

        logger.info(
            "[%s] Phase 7 done: %d hypotheses written (%.1fs)",
            self._elapsed(), n_updated, time.time() - t0,
        )
        self._phase_times["P7"] = time.time() - t0
        _tt().record("phase7:total", time.time() - t0)


    def _collect_top_factors(self, k: int = 20):
        """收集全主题的 Top 因子 + IC correlation 聚类去重.

        v3.3: 增加结构相似度去重. 仅按 |rank_ic| 排序会得到 5 个高相关因子 (实际
        有效信号 < 5). 用表达式结构 (operator set Jaccard + token set Jaccard)
        做贪心去重: 先选 |IC| 最高的, 后续与已选集合 Jaccard > 0.7 则丢弃.

        返回 <= k 个因子, 实际可能少于 k.
        """
        all_factors = []
        for entries in self.theme_results.values():
            all_factors.extend(e for e in entries if e is not None)
        all_factors.sort(key=lambda e: abs((e.metrics or {}).get("rank_ic", 0)), reverse=True)

        # 取 Top-3k 做候选池 (覆盖 k 个目标 + 2k 兜底, 防止去重后不足)
        candidate_pool = all_factors[:max(k * 3, 60)]
        # 配置: 结构相似度阈值 (>= 则视为冗余)
        # Note: tests may mock self.cfg with MagicMock; fall back to 0.7 if so.
        _sim_cfg = getattr(self.cfg, 'smart_dedup_sim_threshold', 0.7)
        if not isinstance(_sim_cfg, (int, float)):
            _sim_cfg = 0.7
        SIM_THRESHOLD = _sim_cfg
        if not SIM_THRESHOLD or SIM_THRESHOLD <= 0 or SIM_THRESHOLD >= 1.0:
            # 配置无效 → 退化为原行为 (仅按 |IC| 排序取 top-k)
            return all_factors[:k]

        def _expr_signature(expr: str) -> tuple[frozenset, frozenset]:
            """提取表达式的 (operator_set, token_set) 用于结构相似度."""
            import re as _re
            if not expr or not isinstance(expr, str):
                return frozenset(), frozenset()
            # 算子: ts_mean, rank, indneutralize 等 ([a-z_]+ followed by '(')
            ops = set(_re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", expr))
            # token: 所有标识符
            tokens = set(_re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", expr))
            return frozenset(ops), frozenset(tokens)

        selected: list = []
        selected_sigs: list[tuple[frozenset, frozenset]] = []
        rejected_similar = 0
        for entry in candidate_pool:
            expr = getattr(entry, 'expression', None) or getattr(entry, 'formula', None) or ""
            sig = _expr_signature(expr)
            if not sig[0] and not sig[1]:
                # 无 expression 字段 → 跳过相似度检查, 仍按 |IC| 顺序加入
                selected.append(entry)
                selected_sigs.append(sig)
                if len(selected) >= k:
                    break
                continue
            # 与已选集合比对相似度
            is_similar = False
            for prev_ops, prev_toks in selected_sigs:
                if not prev_ops and not prev_toks:
                    continue
                # Geometric mean Jaccard (v2 methodology): operator + token agreement
                if prev_ops and sig[0]:
                    union_ops = prev_ops | sig[0]
                    if union_ops:
                        j_ops = len(prev_ops & sig[0]) / len(union_ops)
                        if prev_toks and sig[1]:
                            union_t = prev_toks | sig[1]
                            if union_t:
                                j_tokens = len(prev_toks & sig[1]) / len(union_t)
                                if (j_ops * j_tokens) ** 0.5 >= SIM_THRESHOLD:
                                    is_similar = True
                                    break
                        else:
                            if j_ops >= SIM_THRESHOLD:
                                is_similar = True
                                break
            if is_similar:
                rejected_similar += 1
                continue
            selected.append(entry)
            selected_sigs.append(sig)
            if len(selected) >= k:
                break

        if rejected_similar > 0:
            logger.info(
                f"  [TopFactorsDedup] 从 {len(candidate_pool)} 候选去重 {rejected_similar} 个结构相似项 "
                f"(Jaccard ≥ {SIM_THRESHOLD:.2f}), 保留 {len(selected)} 个"
            )
        return selected

    def _collect_top_expressions(self, k: int = 20) -> list[str]:
        all_factors = self._collect_top_factors(k=k)
        return [e.expression for e in all_factors if e and getattr(e, 'expression', None)]

    def _run_wq_v3_on_top(self, top_factors):
        """Q3: 对 P6 top-20 跑 v3 跨池验证, 写回 cross_pool_4 列.

        off-by-default (cfg.smart_run_wq_v3_cross_pool). 复用 wq/validate
        公开包装 evaluate_factor_cross_pool_v3. 池列表 = CROSS_POOLS 扣掉
        top_factors 自己的 stock_pool (避免自己验证自己).

        失败容错: 任一异常被记录并跳过该因子, 不阻塞 P6.
        """
        if not getattr(self.cfg, "smart_run_wq_v3_cross_pool", False):
            return
        if not top_factors:
            return
        try:
            from qsearch.wq.validate import (
                CROSS_POOLS,
                evaluate_factor_cross_pool_v3,
            )
        except Exception as e:
            logger.warning("[P6][Q3] wq.validate import failed, skip v3: %s", e)
            return

        # 排除 top_factors 自己的 stock_pool (避免自我验证)
        own_pools = {str(getattr(e, "stock_pool", "") or "")
                     for e in top_factors}
        own_pools.discard("")
        pools = [p for p in CROSS_POOLS if p not in own_pools]
        if not pools:
            pools = CROSS_POOLS  # 兜底: 全跑

        factors = []
        for e in top_factors:
            expr = getattr(e, "expression", None)
            if not expr:
                continue
            factors.append({
                "id": e.id,
                "expression": expr,
                "stock_pool": getattr(e, "stock_pool", "") or "",
                "horizon": int(getattr(e, "horizon", 0) or 0),
            })
        if not factors:
            return

        t0 = time.time()
        logger.info("[P6][Q3] wq_v3 starting: %d factors × %d pools", len(factors), len(pools))
        try:
            results = evaluate_factor_cross_pool_v3(
                factors=factors,
                pools=pools,
                workers=4,
            )
        except Exception as e:
            logger.warning("[P6][Q3] evaluate_factor_cross_pool_v3 raised: %s", e)
            return

        n_pass = 0
        for fid, r in results.items():
            try:
                self.ctx.zoo.update_entry_metrics(fid, r)
                if r.get("cross_pool_pass") == 1:
                    n_pass += 1
            except Exception as e:
                logger.warning("[P6][Q3] update_entry_metrics(%s) failed: %s", fid, e)
        dt = time.time() - t0
        logger.info("[P6][Q3] wq_v3 done: %d/%d pass, %.0fs",
                    n_pass, len(factors), dt)

    def _run_validation_gate(self, candidates):
        """Run P6b (statistical validation gate) on candidate factors.

        Returns list of entries that passed all statistical tests.
        Mutates entry.metrics in-place with gate_v7_ prefixed scores.
        """
        from qsearch.pipeline._validation_gate import ValidationGate
        from qsearch.engine._batch_run import create_evaluator

        pool = self.ctx.cfg.stock_pools[0] if self.ctx.cfg.stock_pools else "csi500"
        logger.info("Validation Gate: using pool=%s for all %d candidates", pool, len(candidates))
        evaluator, _ = create_evaluator(
            universe=pool,
            start_date=self.ctx.cfg.effective_start_date(),
            end_date=self.ctx.cfg.effective_end_date(),
            holding_period=self.ctx.cfg.horizon,
            use_mock=self.ctx.cfg.llm_type == "mock",
        )
        gate = ValidationGate(oos_ir_min=getattr(self.ctx.cfg, "smart_gate_oos_ir_min", None),
            n_placebo_shuffles=getattr(self.ctx.cfg, "smart_gate_placebo_shuffles", 30))
        validated = []
        reused_oos = 0
        recomputed_oos = 0
        cache_hit = 0
        cache_miss = 0
        per_source_pass = {}  # source -> {passed, total}
        horizon = self.ctx.cfg.horizon
        for entry in candidates:
            # H2: pass entry.source so the gate can skip the OOS recompute
            # for MCTS / DiffSearch candidates that already have OOS metrics.
            source_val = getattr(entry, "source", None)
            source_str = ""
            if source_val is not None:
                # Defensive: MagicMock sources return MagicMock for any
                # attribute. Coerce to a plain str so downstream dict
                # keys / sort comparisons don't choke on mocks.
                _v = getattr(source_val, "value", None)
                if isinstance(_v, str):
                    source_str = _v
                else:
                    _s = str(source_val)
                    if _s and not _s.startswith("<MagicMock"):
                        source_str = _s

            expr = getattr(entry, "expression", "") or ""
            # P5: per-source pass rate tracking
            _src = source_str or "unknown"
            if _src not in per_source_pass:
                per_source_pass[_src] = {"passed": 0, "total": 0}
            per_source_pass[_src]["total"] += 1

            # P4: EvalCache — avoid redundant OOS recompute for candidates
            # already evaluated in MCTS internal / DiffSearch phases.
            def _compute_validate():
                return gate.validate(entry, evaluator, source=source_str)

            before_hits = self.ctx.eval_cache.hit_count
            result = self.ctx.eval_cache.get_or_compute(
                expr, pool, horizon, _compute_validate
            )
            # Defensive: tests may pass a MagicMock for ``eval_cache`` whose
            # ``hit_count`` is also a MagicMock. Use numeric coercion so
            # ``>`` works against the real int OR a mock int-like value.
            after_hits = self.ctx.eval_cache.hit_count
            try:
                is_cache_hit = int(after_hits) > int(before_hits)
            except (TypeError, ValueError):
                is_cache_hit = False
            if is_cache_hit:
                cache_hit += 1
                was_computed = False
            else:
                cache_miss += 1
                was_computed = True

            for r in result.results:
                entry.metrics[f"gate_v7_{r.name}"] = r.score
                entry.metrics[f"gate_v7_{r.name}_passed"] = r.passed
                if r.name == "OOS walk-forward":
                    if "reused" in (r.detail or ""):
                        reused_oos += 1
                    elif was_computed:
                        recomputed_oos += 1
            entry.metrics["gate_v7_passed"] = result.passed
            if result.passed:
                validated.append(entry)
                per_source_pass[_src]["passed"] += 1
            else:
                failures = [r.name for r in result.results if not r.passed]
                logger.info(f"  Validation gate rejected: {entry.expression[:60]}... failed: {failures}")
        self._gate_v7_passed = len(validated)
        self._gate_v7_total = len(candidates)
        total_cache = cache_hit + cache_miss
        hit_rate = cache_hit / total_cache * 100 if total_cache else 0.0
        logger.info(
            "Validation Gate: %d/%d passed (OOS reused=%d, recomputed=%d, "
            "cache: hits=%d, misses=%d, hit_rate=%.1f%%)",
            len(validated), len(candidates), reused_oos, recomputed_oos,
            cache_hit, cache_miss, hit_rate,
        )
        # P5: per-source pass rate log
        for _src in sorted(per_source_pass):
            _p = per_source_pass[_src]["passed"]
            _t = per_source_pass[_src]["total"]
            _rate = _p / _t * 100 if _t else 0.0
            logger.info("  Gate source '%s': %d/%d passed (%.0f%%)", _src, _p, _t, _rate)
        # P5: per-test breakdown log
        try:
            _gate_test_stats = gate.stats()
            for _test_name in ("oos", "hl", "placebo"):
                _s = _gate_test_stats.get(_test_name, {})
                _p = _s.get("passed", 0)
                _t = _s.get("total", 0)
                _rate = _p / _t * 100 if _t else 0.0
                logger.info("  Gate test '%s': %d/%d passed (%.0f%%)", _test_name.upper(), _p, _t, _rate)
        except Exception:
            pass
        return validated

    def _llm_gate_review(self, factors) -> dict[str, dict]:
        # v3.3: 前置规则过滤 — 低 IC_IR / 高相关的因子先按规则标记 "reject",
        # 跳过 LLM 评审节省 API 成本. 只对通过规则预筛的因子做 LLM 评审.
        factors = self._gate_pre_filter(factors)
        if not factors:
            logger.info("[Gate] 所有候选被规则预筛剔除, 跳过 LLM 评审")
            return {}

        # v4.0: 高质量因子自动 adopt（跳过 LLM 评审）
        # 准则: |rank_ic| >= AUTO_ADOPT_IC (0.03, 模块顶层已导入) 且 |ic_ir| >= 0.3
        # 自动标记为 "adopt" 并移出 LLM 待审列表.
        auto_adopted = {}
        remaining = []
        auto_adopt_ir = getattr(self.cfg, 'smart_auto_adopt_ir', 0.30)
        if not isinstance(auto_adopt_ir, (int, float)):
            auto_adopt_ir = 0.30
        for entry in factors:
            ic = abs((entry.metrics or {}).get("rank_ic", 0))
            ir = abs((entry.metrics or {}).get("ic_ir", 0))
            if ic >= AUTO_ADOPT_IC and ir >= auto_adopt_ir:
                expr = getattr(entry, 'expression', '') or ''
                auto_adopted[expr] = {
                    "review": f"Auto-adopted (IC={ic:.4f}, IR={ir:.4f})",
                    "recommendation": "adopt",
                }
            else:
                remaining.append(entry)
        if auto_adopted:
            logger.info(
                f"  [Gate] 自动 adopt {len(auto_adopted)} 个高质量因子 "
                f"(IC >= {AUTO_ADOPT_IC}, IR >= {auto_adopt_ir}), "
                f"送 LLM 评审 {len(remaining)} 个"
            )
        if not remaining:
            return auto_adopted

        # LLM 评审剩余候选
        if self.cfg.enable_cross_review and self.ctx.secondary_llm is not None:
            try:
                llm_scores = self._dual_llm_gate_review(remaining)
            except Exception as _gate_dual_err:
                logger.warning(
                    '  [Gate] Dual LLM review failed: %s, '
                    'falling back to single LLM review (%d candidates)',
                    _gate_dual_err, len(remaining),
                )
                llm_scores = self._single_llm_gate_review(remaining)
                self._error_counts["P6_dual_llm_fallback"] = self._error_counts.get("P6_dual_llm_fallback", 0) + 1
        else:
            llm_scores = self._single_llm_gate_review(remaining)

        # 合并结果: auto_adopted 优先级高于 LLM 结果
        for expr, score in llm_scores.items():
            if expr not in auto_adopted:
                auto_adopted[expr] = score
        return auto_adopted

    def _gate_pre_filter(self, factors: list) -> list:
        """v3.3: 规则预筛 — 节省 LLM 评审量.

        规则:
          1. IC_IR 低于阈值 (默认 0.05) → reject
          2. 已与已采纳的高 IC 因子 Jaccard > 0.85 (极度相似) → reject
          3. 其它 (通过预筛) → 送 LLM 评审

        返回通过预筛的因子列表 (可能为 0).
        """
        if not factors:
            return []
        ir_threshold = getattr(self.cfg, 'smart_gate_ir_threshold', 0.05)
        if not isinstance(ir_threshold, (int, float)):
            ir_threshold = 0.05
        # 提取高 IC 因子作为去重参考
        dedup_ref_ic = getattr(self.cfg, 'smart_gate_dedup_ref_ic', 0.02)
        if not isinstance(dedup_ref_ic, (int, float)):
            dedup_ref_ic = 0.02
        high_ic_entries = [
            e for e in factors
            if abs((e.metrics or {}).get("rank_ic", 0)) >= dedup_ref_ic
        ]
        rejected_low_ir = 0
        rejected_dup = 0
        ref_sigs: list[tuple[frozenset, frozenset]] = []
        SIM_THRESHOLD = getattr(self.cfg, 'smart_dedup_sim_threshold', 0.7)
        if not isinstance(SIM_THRESHOLD, (int, float)):
            SIM_THRESHOLD = 0.7
        kept = []
        for e in factors:
            ir = (e.metrics or {}).get("ic_ir", 0)
            if abs(ir) < ir_threshold:
                rejected_low_ir += 1
                continue
            expr = getattr(e, 'expression', None) or ""
            # 简单去重: 与参考集合的 operator Jaccard
            import re as _re
            ops = frozenset(_re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", expr))
            toks = frozenset(_re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", expr))
            is_dup = False
            for r_ops, r_toks in ref_sigs:
                if not r_ops and not r_toks:
                    continue
                if r_ops and ops:
                    u = r_ops | ops
                    if u:
                        j_ops = len(r_ops & ops) / len(u)
                        if r_toks and toks:
                            ut = r_toks | toks
                            if ut:
                                j_toks = len(r_toks & toks) / len(ut)
                                if (j_ops * j_toks) ** 0.5 >= SIM_THRESHOLD:
                                    is_dup = True
                                    break
                        else:
                            if j_ops >= SIM_THRESHOLD:
                                is_dup = True
                                break
            if is_dup:
                rejected_dup += 1
                continue
            kept.append(e)
            ref_sigs.append((ops, toks))
        if rejected_low_ir > 0 or rejected_dup > 0:
            logger.info(
                f"  [GatePrefilter] 预筛剔除 {rejected_low_ir} 个低 IC_IR "
                f"(|IR| < {ir_threshold}) + {rejected_dup} 个高相似, "
                f"送 LLM 评审 {len(kept)} 个 (原 {len(factors)})"
            )
        return kept

    def _single_llm_gate_review(self, factors) -> dict[str, dict]:
        scores = {}
        llm = self.ctx.llm
        for entry in factors:
            try:
                expr = (entry.expression or "")[:100]
                m = entry.metrics or {}
                ic = m.get("rank_ic", 0) or 0
                ir = m.get("ic_ir", 0) or 0
                prompt = (
                    f"Evaluate this factor for logical coherence, overfitting risk, and uniqueness.\n\n"
                    f"Expression: {expr}\n"
                    f"Metrics: IC={ic:.4f}, IR={ir:.4f}\n\n"
                    f"Return ONLY valid JSON — no other text:\n"
                    f"{{\n"
                    f'  "logical_coherence": <0-100>,\n'
                    f'  "overfitting_risk": <0-100>,\n'
                    f'  "uniqueness": <0-100>,\n'
                    f'  "recommendation": "adopt" | "review" | "reject",\n'
                    f'  "reason": "<1-2 sentences>"\n'
                    f"}}"
                )
                raw = llm.generate(prompt, system="You are a quantitative factor reviewer. Always respond with valid JSON only.")
                rec = self._parse_gate_json(raw, ic)
                scores[entry.expression] = {
                    "review": raw[:200],
                    "recommendation": rec,
                }
            except Exception as e:
                logger.warning(f"Gate review failed for {getattr(entry, 'expression', '?')[:60]}: {e}")
                self._error_counts["P6_single_llm_fallback"] = self._error_counts.get("P6_single_llm_fallback", 0) + 1
                scores[entry.expression] = {
                    "review": f"LLM review failed: {e}",
                    "recommendation": "review",
                }
        return scores

    @staticmethod
    def _parse_gate_json(raw: str, ic: float = 0.0) -> str:  # ic kept for backward compat
        raw_clean = raw.strip()
        # Walk the string and extract the first balanced {...} block. A greedy
        # regex like r"\{.*\}" can swallow two separate JSON objects in the same
        # response (e.g. reasoning + result) and produce an unparseable concat.
        json_attempted = False
        start = raw_clean.find("{")
        if start != -1:
            json_attempted = True
            depth = 0
            for i in range(start, len(raw_clean)):
                c = raw_clean[i]
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = raw_clean[start:i + 1]
                        try:
                            parsed = json.loads(candidate)
                            rec = parsed.get("recommendation", "").lower()
                            if rec in ("adopt", "review", "reject"):
                                return rec
                        except (json.JSONDecodeError, ValueError):
                            pass
                        break
        if not json_attempted:
            # Only fall through to line-based matching when no JSON was ever
            # attempted (i.e. raw doesn't contain '{'). If a '{' existed but
            # failed to parse, we already tried JSON and the line-based pass
            # would otherwise re-match text inside a malformed JSON literal
            # (e.g. '{"recommendation": "adopt"}' as a single "line").
            #
            # v4.1 BUG-FIX: text-fallback MUST NOT auto-reject.  LLMs
            # sometimes emit "no significant edge" / "consider rejecting"
            # prose that the line-match would over-trigger on.  Only
            # adopt / review are safe to extract from prose; "reject"
            # requires a parseable JSON object.
            for line in raw_clean.splitlines():
                low = line.strip().lower()
                if low.startswith("recommendation") or low.startswith("rec"):
                    if "adopt" in low:
                        return "adopt"
                    if "review" in low:
                        return "review"
                    # explicit "reject" prose → fall through to default review
        # Parse failed — fall back to review (v4.1: no longer auto-adopts on high IC)
        return "review"

    def _dual_llm_gate_review(self, factors) -> dict[str, dict]:
        from qsearch.review.cross_review import CrossReviewer
        reviewer = CrossReviewer(self.ctx.llm, self.ctx.secondary_llm, strategy="conservative")
        results = reviewer.review_batch(factors)
        scores = {}
        for r in results:
            ic = (r.metrics or {}).get("rank_ic", 0)
            rec = r.consensus_recommendation
            if rec is None:
                rec = "review"
            agreed_mark = "✓" if r.agreement else "✗"
            summary = (
                f"[Dual-LLM {agreed_mark}] "
                f"primary={r.primary_recommendation} secondary={r.secondary_recommendation} "
                f"→ consensus={rec} "
                f"(ors={r.consensus_overfitting:.0f} interp={r.consensus_interpretability:.0f})"
            )
            scores[r.expression] = {
                "review": summary[:200],
                "recommendation": rec,
            }
        return scores

    def _calculate_kb_dir(self) -> str:
        return KB_DIR

    @staticmethod
    def _is_valid_expression(expr) -> bool:
        if not isinstance(expr, str) or len(expr.strip()) < 2:
            return False
        expr = expr.strip()
        if '(' not in expr or ')' not in expr:
            return False
        depth = 0
        for c in expr:
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth < 0:
                    return False
        return depth == 0

    @staticmethod
    def _remove_contradictory_kb(kb_dir: str, safe_theme: str, target_dir: str):
        dir_path = os.path.join(kb_dir, target_dir)
        if not os.path.isdir(dir_path):
            return
        for pattern in (f"smart-{safe_theme}-*.md", f"rejected-{safe_theme}-*.md"):
            for fp in glob.glob(os.path.join(dir_path, pattern)):
                try:
                    os.remove(fp)
                    logger.info(f"Removed contradictory KB: {fp}")
                except OSError:
                    pass

    @staticmethod
    def _safe_kb_name(name: str) -> str:
        safe = re.sub(r'[^a-zA-Z0-9_\u4e00-\u9fff]', '_', name)
        safe = re.sub(r'_+', '_', safe).strip("_")[:120]
        if not safe:
            safe = "unknown"
        return safe

    @staticmethod
    def _safe_ic(v) -> float:
        """Coerce IC value (possibly str) to a non-negative float."""
        try:
            return abs(float(v))
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _safe_str(v, default: str = "") -> str:
        """Coerce arbitrary value (MagicMock, None, etc.) to a str. Falls back to default."""
        if not isinstance(v, str):
            return default
        return v

    def _auto_write_kb(self, writeback_candidates=None):
        """Write KB findings. If writeback_candidates provided, only write those
        that appear in theme_results (i.e., passed both LLM and validation gates).
        If not provided, write all theme results (legacy behavior).
        """
        with try_resource_lock("knowledge") as acquired:
            if not acquired:
                logger.warning("[KB] _auto_write_kb skipped — knowledge lock contested")
                return
            today = datetime.now().strftime("%Y-%m-%d")
            kb_dir = self._calculate_kb_dir()

            writeback_exprs = None
            if writeback_candidates is not None:
                writeback_exprs = {e.expression for e in writeback_candidates}

            for theme_name, entries in self.theme_results.items():
                if not theme_name or not isinstance(theme_name, str) or len(theme_name) < 2:
                    continue
                if theme_name.startswith("__") and theme_name.endswith("__"):
                    # Map synthetic keys to descriptive theme names for KB writeback
                    if theme_name == "__ga__":
                        theme_name = "genetic-algorithm"
                        safe_theme = "genetic-algorithm"
                    elif theme_name == "__diff__":
                        theme_name = "diffsearch-refinement"
                        safe_theme = "diffsearch-refinement"
                    else:
                        continue  # skip other internal keys
                elif theme_name == "ga":
                    theme_name = "genetic-algorithm"
                    safe_theme = "genetic-algorithm"
                elif theme_name == "diff":
                    theme_name = "diffsearch-refinement"
                # Skip mock/test themes — they pollute KB with fake entries
                # that cause false "seed_matches_failure" in P2 validation.
                if theme_name in ("test_theme", "fallback_theme", "unknown"):
                    continue
                safe_theme = self._safe_kb_name(theme_name)
                if not entries or not any(
                    self._is_valid_expression(getattr(e, "expression", None))
                    for e in entries if e
                ):
                    continue
   
                sorted_entries = sorted(
                    (e for e in entries if e and self._is_valid_expression(getattr(e, "expression", None))),
                    key=lambda e: self._safe_ic((e.metrics or {}).get("rank_ic", 0)), reverse=True,
                )
   
                if writeback_exprs is not None:
                    sorted_entries = [e for e in sorted_entries if e.expression in writeback_exprs]
   
                if not sorted_entries:
                    continue
   
                top = sorted_entries[:3]
                # If writeback_candidates was provided, P6 already gated these factors via
                # LLM + validation gate — skip the standalone IC threshold check. Only the
                # legacy path (no candidate filter) needs the AUTO_ADOPT_IC guard.
                gated_by_phase6 = writeback_candidates is not None
                if gated_by_phase6 or self._safe_ic((top[0].metrics or {}).get("rank_ic", 0)) > AUTO_ADOPT_IC:
                    findings_dir = os.path.join(kb_dir, "findings")
                    os.makedirs(findings_dir, exist_ok=True)
                    self._remove_contradictory_kb(kb_dir, safe_theme, "failures")
                    fp = os.path.join(findings_dir, f"smart-{safe_theme}-{today}.md")
                    with open(fp, "w", encoding="utf-8") as f:
                        f.write(f"---\ntheme: {theme_name}\ndate: {today}\ngate: llm+validation\n---\n")
                        f.write("Best expressions:\n")
                        for e in top:
                            ic = self._safe_ic((e.metrics or {}).get("rank_ic", 0))
                            f.write(f"  - {e.expression} (IC={ic:.4f})\n")
                        f.write(f"Note: Discovered via smart pipeline {today}\n")
                    logger.info(f"KB finding (gated): {fp}")
    
    def _auto_write_failures(self, rejected_factors):
        """Write rejected factors (failed LLM gate or validation gate) to KB failures dir.

        Groups rejected factors by theme and writes one file per theme per day.
        """
        with try_resource_lock("knowledge") as acquired:
            if not acquired:
                logger.warning("[KB] _auto_write_failures skipped — knowledge lock contested")
                return
            today = datetime.now().strftime("%Y-%m-%d")
            kb_dir = self._calculate_kb_dir()
            failures_dir = os.path.join(kb_dir, "failures")
            try:
                os.makedirs(failures_dir, exist_ok=True)
            except Exception as e:
                logger.warning("Could not create failures dir %s: %s", failures_dir, e)
                return

        # Group rejected factors by safe theme name
        gate_scores = getattr(self, 'gate_scores', {}) or {}
        by_theme: dict[str, list[dict]] = {}
        for entry in rejected_factors:
            if not entry or not self._is_valid_expression(getattr(entry, "expression", None)):
                continue
            expr = entry.expression
            theme_name = self._expr_to_theme.get(expr) or getattr(
                entry, "theme_name", getattr(entry, "source_theme", "unknown"))
            # Normalize synthetic theme names to match _auto_write_kb naming
            if theme_name == "ga":
                theme_name = "genetic-algorithm"
            elif theme_name == "diff":
                theme_name = "diffsearch-refinement"
            # Skip mock/test themes — they pollute KB with fake entries
            # that cause false "seed_matches_failure" in P2 validation.
            if theme_name in ("test_theme", "fallback_theme", "unknown"):
                continue
            safe_theme = self._safe_kb_name(theme_name)
            reason = "validation_failed"
            gs = gate_scores.get(expr, {})
            if isinstance(gs, dict) and gs.get("recommendation") == "reject":
                reason = "llm_rejected"
            metrics = entry.metrics or {}
            by_theme.setdefault(safe_theme, []).append({
                "expression": expr,
                "ic": metrics.get("rank_ic", 0) or 0.0,
                "ic_ir": metrics.get("ic_ir", 0) or 0.0,
                "reason": reason,
            })

        written = 0
        for safe_theme, items in by_theme.items():
            fp = os.path.join(failures_dir, f"rejected-{safe_theme}-{today}.md")
            try:
                with open(fp, "w", encoding="utf-8") as f:
                    for item in items:
                        f.write(f"---\ntheme: {safe_theme}\ndate: {today}\nrejected_reason: {item['reason']}\n---\n")
                        f.write(f"expression: {item['expression']}\n")
                        f.write(f"IC: {item['ic']:.4f}\n")
                        f.write(f"IC_IR: {item['ic_ir']:.4f}\n")
                        f.write(f"Note: Rejected by gate {today}\n")
                    written += len(items)
            except Exception:
                pass
        if written:
            logger.info(f"Failures: +{written} rejected factors written to KB failures dir")

    def _write_seeds(self, factors):
        if not factors:
            return
        with try_resource_lock("knowledge") as acquired:
            if not acquired:
                logger.warning("[KB] _write_seeds skipped — knowledge lock contested")
                return
            sm = SeedManager()
            pool = self.ctx.cfg.stock_pools[0] if self.ctx.cfg.stock_pools else "default"
            written = 0
            for entry in (factors or []):
                # v3.7 MagicMock defense: skip None / objects lacking the
                # required attributes. A None entry would crash `.metrics` below.
                if entry is None or not hasattr(entry, "expression") or not hasattr(entry, "metrics"):
                    continue
                # Skip empty/None/short expressions. Real factors must have a
                # syntactically valid expression string of at least 2 chars.
                expr = getattr(entry, "expression", None)
                if not isinstance(expr, str) or not self._is_valid_expression(expr):
                    continue
                metrics = entry.metrics or {}
                if not isinstance(metrics, dict):
                    continue
                ic = self._safe_ic(metrics.get("rank_ic"))
                if ic < AUTO_ADOPT_IC:
                    continue
                ic_ir = metrics.get("ic_ir", 0) or 0
                try:
                    ic_ir = float(ic_ir)
                except (TypeError, ValueError):
                    ic_ir = 0.0
                # v3.7: theme_name must be a real string. MagicMock or other
                # non-str types fall back to "smart_pipeline".
                raw_theme = (
                    self._expr_to_theme.get(entry.expression)
                    or getattr(entry, "theme_name", None)
                    or getattr(entry, "source_theme", None)
                    or "smart_pipeline"
                )
                theme_name = raw_theme if isinstance(raw_theme, str) else "smart_pipeline"
                result = sm.write_seed(
                    expression=entry.expression,
                    ic=ic,
                    ic_ir=ic_ir,
                    pool=pool,
                    theme=theme_name,
                    source="smart_pipeline",
                    horizon=self.ctx.cfg.horizon,
                )
                if result:
                    written += 1
            if written:
                logger.info(f"Seeds: +{written} new seeds written")

    def _prune_seeds(self, max_keep: int = 200):
        """删除旧种子文件，使种子目录不超过 max_keep 个文件。从 v2 回迁。"""
        seeds_dir = os.path.join(self._calculate_kb_dir(), "seeds")
        if not os.path.isdir(seeds_dir):
            return 0
        files = sorted(
            glob.glob(os.path.join(seeds_dir, "**/*.md"), recursive=True),
            key=os.path.getmtime,
            reverse=True,
        )
        removed = 0
        for f in files[max_keep:]:
            try:
                os.unlink(f)
                removed += 1
            except OSError:
                pass
        if removed:
            logger.info(f"Seeds: pruned {removed} old seeds to keep <= {max_keep}")
        return removed

    THEME_RESULTS_CKPT = os.path.join(CHECKPOINT_DIR, "theme_results.json")
    PHASE_TIMES_CKPT = os.path.join(CHECKPOINT_DIR, "phase_times.json")

    @staticmethod
    def _safe_asdict(obj):
        try:
            from dataclasses import asdict as _dc_asdict
            return _dc_asdict(obj)
        except (TypeError, AttributeError):
            return str(obj)

    def _persist_theme_results(self):
        # v3.7 MagicMock defense: skip JSON serialization of mock objects
        # (they would crash json.dump with "Object of type MagicMock is not
        # JSON serializable"). We coerce everything to JSON-safe primitives
        # and silently drop entries we cannot render.
        def _coerce_entry(e):
            try:
                expr = getattr(e, "expression", None)
                if not isinstance(expr, str):
                    return None
                metrics = getattr(e, "metrics", None) or {}
                ric = metrics.get("rank_ic", 0)
                try:
                    ric = float(ric)
                except (TypeError, ValueError):
                    ric = 0.0
                return {"expression": expr, "rank_ic": ric}
            except Exception:
                return None

        themes_data = {}
        for theme_name, entries in self.theme_results.items():
            # theme_name is a string (dict key) — sanitize directly instead
            # of going through _safe_theme_name, which is now strict (rejects
            # raw strings as "not a theme object").
            if not isinstance(theme_name, str) or not theme_name.strip():
                safe_name = "unnamed_theme"
            else:
                safe_name = re.sub(r'[^\w\-]', '_', theme_name)
            rendered = [r for r in (_coerce_entry(e) for e in entries) if r is not None]
            themes_data[safe_name] = rendered
        data = {
            "themes": themes_data,
            "expr_to_theme": {str(k): str(v) for k, v in self._expr_to_theme.items()
                              if isinstance(k, str) and isinstance(v, (str, int, float))},
            "search_themes": [self._safe_asdict(t) for t in self.themes
                              if isinstance(t, SearchTheme)],
            "validated_themes": [self._safe_asdict(v) for v in self.validated_themes
                                 if getattr(v, "theme", None) is not None],
        }
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)

        tmp_path = self.THEME_RESULTS_CKPT + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        os.replace(tmp_path, self.THEME_RESULTS_CKPT)

        phase_data = {"_phase_times": dict(self._phase_times)}
        tmp_pt = self.PHASE_TIMES_CKPT + ".tmp"
        with open(tmp_pt, "w", encoding="utf-8") as f:
            json.dump(phase_data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_pt, self.PHASE_TIMES_CKPT)

        logger.info(f"Persisted {sum(len(v) for v in themes_data.values())} theme results → {self.THEME_RESULTS_CKPT}")

    def _load_theme_results(self):
        if not os.path.exists(self.THEME_RESULTS_CKPT):
            logger.info("No saved theme results found, starting fresh")
            return
        try:
            with open(self.THEME_RESULTS_CKPT, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Failed to load theme results: {e}")
            return

        # Note: _phase_times from checkpoint are NOT restored — only phases
        # that actually execute in this process are tracked, so the summary
        # accurately reflects this session's runtime.

        # Restore search themes and validated themes for resume (v4.0)
        saved_themes = data.get("search_themes")
        if saved_themes and not self.themes:
            try:
                self.themes = [SearchTheme(**t) for t in saved_themes]
                logger.info(f"Restored {len(self.themes)} search themes from checkpoint")
            except (TypeError, KeyError) as e:
                logger.warning(f"Failed to restore search themes: {e}")

        saved_validated = data.get("validated_themes")
        if saved_validated and not self.validated_themes:
            theme_by_name = {t.name: t for t in self.themes}
            try:
                for v_dict in saved_validated:
                    vt = ValidatedTheme(**{k: v for k, v in v_dict.items() if k != "theme"})
                    theme_info = v_dict.get("theme")
                    theme_name = theme_info.get("name", "") if isinstance(theme_info, dict) else ""
                    vt.theme = theme_by_name.get(theme_name)
                    if vt.theme is None:
                        logger.debug("ValidatedTheme '%s': theme not found in restored themes", theme_name)
                    self.validated_themes.append(vt)
                logger.info(f"Restored {len(self.validated_themes)} validated themes from checkpoint")
            except (TypeError, KeyError) as e:
                logger.warning(f"Failed to restore validated themes: {e}")

        # Backwards compat: old format was flat dict[theme_name] -> entries
        if isinstance(data, dict) and "themes" in data and "expr_to_theme" in data:
            themes_data = data["themes"]
            saved_map = data.get("expr_to_theme") or {}
            if isinstance(saved_map, dict):
                self._expr_to_theme.update(saved_map)
        else:
            themes_data = data
        zoo_index = {e.expression: e for e in self.ctx.zoo}
        for theme_name, entries_data in themes_data.items():
            loaded = []
            for d in entries_data:
                expr = d["expression"]
                entry = zoo_index.get(expr)
                if entry is not None:
                    loaded.append(entry)
                    if expr not in self._expr_to_theme:
                        self._expr_to_theme[expr] = theme_name
                else:
                    logger.warning(f"Expression from checkpoint not in Zoo: {(expr or '')[:60]}")
            if loaded:
                self.theme_results[theme_name] = loaded
                logger.info(f"Restored {len(loaded)} entries for theme '{theme_name}'")
        logger.info(f"Loaded theme results from {self.THEME_RESULTS_CKPT}")

    def _print_summary(self):
        total_time = sum(self._phase_times.values())
        total_factors = sum(len(v) for v in self.theme_results.values())

        logger.info("=" * 68)
        logger.info("  Smart Pipeline Complete  (total: %.1f min)", total_time / 60)
        logger.info("  ────────────────────────")
        for phase, t in sorted(self._phase_times.items()):
            pct = t / total_time * 100 if total_time > 0 else 0
            logger.info("  %s: %6.1f min (%5.1f%%)", phase, t / 60, pct)
        logger.info("  ────────────────────────")
        # Show breakdown of generated vs validated candidates
        _generated_total = sum(len(v) for v in self.theme_results.values())
        _theme_breakdown = ', '.join(
            f"{k}:{len(v)}" for k, v in sorted(self.theme_results.items())
        )
        logger.info("  Candidates generated: %d  (%s)", _generated_total, _theme_breakdown)
        if self._gate_v7_total > 0:
            logger.info("  Validation Gate: %d/%d passed (%.0f%%)",
                         self._gate_v7_passed, self._gate_v7_total,
                         100.0 * self._gate_v7_passed / self._gate_v7_total if self._gate_v7_total else 0)
        logger.info("  Zoo: %d factors", len(self.ctx.zoo))
        logger.info("  Themes: %d generated, %d validated, %d with results",
                     len(self.themes),
                     sum(1 for v in self.validated_themes if v.passed),
                     len(self.theme_results))
        if self._error_counts:
            logger.info("  Errors: %s", dict(self._error_counts))
        # P4: EvalCache hit/miss stats
        try:
            _ec = self.ctx.eval_cache.stats()
            _ec_size = _ec.get("size", 0)
            _ec_hits = _ec.get("hits", 0)
            _ec_misses = _ec.get("misses", 0)
            _ec_rate = _ec.get("hit_rate", 0.0) * 100
            if _ec_hits + _ec_misses > 0:
                logger.info("  EvalCache: %d entries, %d hits, %d misses (hit_rate=%.1f%%)",
                             _ec_size, _ec_hits, _ec_misses, _ec_rate)
        except Exception:
            pass
        logger.info("=" * 68)

        # 打印全系统细粒度耗时明细
        try:
            from qsearch.engine._time_tracker import report
            report()
        except Exception:
            logger.warning("TimeTracker report failed", exc_info=True)


class _ThemeMCTSSession:
    """Single theme MCTS session with adaptive budget management and pool rotation."""

    def __init__(self, theme, ctx, pools=None,
                 probe_iters=100, deep_iters=500, round_depth=3,
                 budget_per_search=10, parallel=False, workers=4):
        self.theme = theme
        self.ctx = ctx
        self.pools = pools or ["hs300"]
        # round_size = batched iter count per MCTS round.  Floored at 5 to
        # keep probe/deep rounds meaningful when probe_iters / deep_iters
        # are tiny (e.g. test fixtures pass 2/2 — without the floor we'd
        # get round_size=1, which MCTS workers treat as a degenerate
        # single-iter round).  Capped at 200 to balance memory vs round count.
        self.round_size = min(200, max(5, probe_iters // 2, deep_iters // 2))
        self.probe_iters = probe_iters
        self.deep_iters = deep_iters
        self.round_depth = round_depth
        self.budget_per_search = budget_per_search
        self.parallel = parallel
        self.workers = workers
        self.status = "active"
        self.results = []
        self._round_no = 0
        self._deep_round_no = 0
        self._zoo_before = 0  # captured at run() start (E42)
        self._evaluator = None
        self._llm = None
        self._evaluator_factory = None
        self._llm_factory = None
        self.eval_cache = getattr(ctx, "eval_cache", None)  # P4: EvalCache for cross-phase reuse

    def _ensure_evaluator(self, pool):
        from qsearch.engine._batch_run import create_evaluator, create_llm
        # H8: pool evaluators by pool name. Most calls hit the cache and
        _use_mock = self.ctx.cfg.llm_type == "mock"
        # skip the expensive create_evaluator() (data load + parser init).
        if not hasattr(self, "_evaluator_pool"):
            self._evaluator_pool: dict[str, object] = {}
        if self.parallel:
            # In parallel mode we can't share one Evaluator across workers
            # (it has no thread-safety guarantees), so we still build
            # factories. But the factory itself is cached.
            if not hasattr(self, "_evaluator_factory_pool"):
                self._evaluator_factory_pool: dict[str, callable] = {}
            if pool not in self._evaluator_factory_pool:
                if self._llm_factory is None:
                    self._llm_factory = lambda: create_llm(self.ctx.cfg.llm_type)
                self._evaluator_factory_pool[pool] = lambda: create_evaluator(
                    universe=pool,
                    start_date=self.ctx.cfg.effective_start_date(),
                    end_date=self.ctx.cfg.effective_end_date(),
                    holding_period=self.ctx.cfg.horizon,
                    use_mock=_use_mock,
                )[0]
            self._evaluator_factory = self._evaluator_factory_pool[pool]
            # Also keep self._evaluator pointing at the cached instance
            # for the first pool (used by seed filtering at run() start).
            if pool not in self._evaluator_pool:
                _ev, _ = create_evaluator(
                    universe=pool,
                    start_date=self.ctx.cfg.effective_start_date(),
                    end_date=self.ctx.cfg.effective_end_date(),
                    holding_period=self.ctx.cfg.horizon,
                    use_mock=_use_mock,
                )
                self._evaluator_pool[pool] = _ev
            self._evaluator = self._evaluator_pool[pool]
        else:
            if pool not in self._evaluator_pool:
                ev, _ = create_evaluator(
                    universe=pool,
                    start_date=self.ctx.cfg.effective_start_date(),
                    end_date=self.ctx.cfg.effective_end_date(),
                    holding_period=self.ctx.cfg.horizon,
                    use_mock=_use_mock,
                )
                self._evaluator_pool[pool] = ev
            self._evaluator = self._evaluator_pool[pool]
            if self._llm is None:
                self._llm = create_llm(self.ctx.cfg.llm_type)

        # Propagate config-level L0 thresholds to the evaluator instance
        # so --minimal / --mock overrides take effect in evaluator.evaluate() L0 gate.
        _ic = getattr(self.ctx.cfg, "level_0_ic_threshold", None)
        _ir = getattr(self.ctx.cfg, "level_0_ir_threshold", None)
        if _ic is not None:
            self._evaluator._ic_threshold = _ic
        if _ir is not None:
            self._evaluator._ir_threshold = _ir

    def _pool_for_round(self, round_no):
        if not self.pools:
            return "hs300"
        # v3.2 BUG-FIX: 跳过太小的池 (n_stocks < 30), 例如 small_scale 只有 5 只股票,
        # 跑 MCTS 100 轮空转毫无意义。Round-robin 时检查池子是否可用。
        idx = (round_no - 1) % len(self.pools)
        for _ in range(len(self.pools)):
            pool = self.pools[idx]
            if self._is_pool_actionable(pool):
                return pool
            idx = (idx + 1) % len(self.pools)
        # 所有池都太小, 返回第一个 (退路)
        return self.pools[0]

    def _is_pool_actionable(self, pool: str) -> bool:
        """判断池子是否可用。委托给 seed_utils.is_pool_actionable。"""
        from qsearch.pipeline.seed_utils import is_pool_actionable as _is_pa, MCTS_MIN_STOCKS
        return _is_pa(self.ctx, pool, min_stocks=MCTS_MIN_STOCKS, log_level=logging.DEBUG)

    def run(self):
        self._zoo_before = len(self.ctx.zoo)
        self._deep_round_no = 0  # reset deep round counter
        logger.info(f"── Theme MCTS: {self.theme.name} on {self.pools} ──")

        # v3.0: 根据数据池可用字段过滤 theme.seed_hints（移除 pe/pb/roe/industry 等不可用字段）
        from qsearch.pipeline.seed_utils import get_available_fields, filter_seeds_for_fields
        first_pool = self.pools[0] if self.pools else "small_scale"
        self._ensure_evaluator(first_pool)
        # Resolve evaluator for field extraction — in parallel mode, call the factory
        eval_for_fields = self._evaluator
        if eval_for_fields is None and self.parallel and self._evaluator_factory is not None:
            try:
                eval_for_fields = self._evaluator_factory()
            except Exception as e:
                logger.warning("Failed to create evaluator for seed filtering: %s", e)
        avail = get_available_fields(eval_for_fields) if eval_for_fields else set()
        if avail and self.theme.seed_hints:
            original_count = len(self.theme.seed_hints)
            # Work on a copy to avoid mutating the shared theme object
            filtered = filter_seeds_for_fields(list(self.theme.seed_hints), avail, silent=False)
            self.theme.seed_hints = filtered
            if len(self.theme.seed_hints) < original_count:
                logger.info(
                    f"  [SeedFilter] theme '{self.theme.name}': {original_count} → {len(self.theme.seed_hints)} 种子 (字段适配)")
            if not self.theme.seed_hints:
                # 全部被过滤，从 target_operators 重新生成默认种子
                base_ops = [op for op in self.theme.target_operators
                            if op in ("rank", "zscore", "scale", "normalize")]
                content_ops = [op for op in self.theme.target_operators
                               if op not in ("rank", "zscore", "scale", "normalize", "indneutralize", "industry")]
                combined = (content_ops + base_ops)[:3]
                for op in combined:
                    if op in ("rank", "zscore", "scale", "normalize"):
                        self.theme.seed_hints.append(f"{op}(close)")
                    else:
                        self.theme.seed_hints.append(f"rank({op}(close, 20))")
                logger.info(f"  [SeedFilter] 兜底: 重新生成 {len(self.theme.seed_hints)} 种子")

        # v3.3: MCTS Hot Start — 池感知热启动 (pool-specific + IC_IR 排序 + 无阈值过滤)
        _hs_pool = self.pools[0] if self.pools else "hs300"
        try:
            top_seeds = self.ctx.zoo.get_top_expressions(
                k=min(10, max(5, len(self.ctx.zoo))),
                min_rank_ic=0.0,
                sort_by="ic_ir",
                stock_pool=_hs_pool,
            )
            if top_seeds:
                existing = set(self.theme.seed_hints or [])
                added = 0
                for s in top_seeds:
                    if s not in existing and len(self.theme.seed_hints) < 15:
                        self.theme.seed_hints.append(s)
                        existing.add(s)
                        added += 1
                if added:
                    logger.info(
                        f"  [HotStart] 从 {_hs_pool} pool TopK 注入 {added} 个种子 (IC_IR排序)"
                    )
        except Exception as e:
            logger.warning(f"[HotStart] Injection failed: {e}")

        if self.round_depth < 1:
            logger.info(f"Skipped (round_depth={self.round_depth})")
            return self.results

        t_session = time.time()
        n_probe_rounds = max(1, self.probe_iters // self.round_size)
        logger.info(f"  Probe: {n_probe_rounds} rounds × ~{self.round_size} iters = ~{self.probe_iters} iters")
        self._is_probe = True
        for _ in range(n_probe_rounds):
            self._run_one_round()
            if self.status != "active":
                break

        l0_rate, n_results = self._calc_l0_rate(probe=True)
        logger.info(f"Probe done ({n_probe_rounds} rounds): L0 pass rate = {l0_rate * 100:.1f}%, {len(self.results)} total entries, Zoo: {len(self.ctx.zoo)}")
        # Fix 1: distinguish "low quality" (n_results>0 and rate<5%) from "empty"
        # (n_results==0). Empty != exhausted — the probe threshold (0.005) just
        # happened to clear nothing. Continue to deep phase with the lenient
        # probe threshold (reuse _is_probe=True) and a capped iteration budget
        # so we don't burn the full deep budget on a likely-dry well.
        probe_was_empty = (n_results == 0)

        # v3.2 优化: 跨池知识迁移。如果本主题在前面池产生了 best 因子,
        # 把它们作为后续池的补充种子, 避免每个池都从零开始。
        if self.results:
            cross_pool_seeds = [
                r.expression for r in self.results[:3]
                if getattr(r, "expression", None)
            ]
            if cross_pool_seeds and self.theme.seed_hints:
                existing = set(self.theme.seed_hints)
                added = [s for s in cross_pool_seeds if s not in existing]
                if added:
                    self.theme.seed_hints.extend(added)
                    logger.info(
                        f"  [CrossPool] 注入 {len(added)} 个跨池种子: {added[0][:50]}..."
                    )

        if not probe_was_empty and l0_rate < getattr(getattr(self, "cfg", None), "smart_mcts_l0_exhausted_rate", 0.03):
            self.status = "exhausted"
            logger.info("Status: exhausted (L0 < 5%) — skipping deep rounds")
            _tt().record("phase3:theme_session", time.time() - t_session)
            return self.results

        if self.round_depth < 2:
            logger.info(f"Status: probe only (round_depth={self.round_depth})")
            _tt().record("phase3:theme_session", time.time() - t_session)
            return self.results

        if probe_was_empty:
            # Fix 1 (v3.3): probe 0 产出时不再进 deep phase。本次跑 5 主题全 0 entries,
            # 47.6 min 浪费在 deep 阶段。直接 exhausted,不再进 deep。
            # 如果 cfg.smart_probe_empty_skip_deep=False 才会走老逻辑(默认 True)。
            if getattr(self.ctx.cfg, 'smart_probe_empty_skip_deep', True):
                self.status = "exhausted"
                logger.info(
                    f"  Probe yielded 0 entries — exhausted (skipping deep phase). "
                    f"Set cfg.smart_probe_empty_skip_deep=False to keep legacy behavior."
                )
                _tt().record("phase3:theme_session", time.time() - t_session)
                return self.results
            # Legacy: 仍进 deep,cap 预算到 2× probe
            self._is_probe = True
            effective_deep_iters = min(self.deep_iters, 2 * self.probe_iters)
            logger.info(
                f"  Probe yielded 0 entries — proceeding to deep phase with relaxed "
                f"threshold (capped at {effective_deep_iters} iters)"
            )
        else:
            self._is_probe = False
            effective_deep_iters = self.deep_iters
        # Phase switch log: surfaces the threshold change so we can correlate
        # "search direction shift" with downstream factor quality changes.
        try:
            _probe_thr = getattr(self.ctx.cfg, 'probe_effectiveness_threshold', None)
            _deep_thr = getattr(self, '_deep_thr_cached', None)
            logger.info(
                f"  [PhaseSwitch] probe → deep | is_probe={self._is_probe} "
                f"deep_iters={effective_deep_iters} (probe was empty: {probe_was_empty})"
            )
        except Exception:
            logger.warning(
                "[PhaseSwitch] Phase-switch diagnostic log failed",
                exc_info=True,
            )
        self._deep_round_no = 0  # reset at start of deep phase
        n_deep_rounds = max(1, effective_deep_iters // self.round_size)
        logger.info(f"  Deep: {n_deep_rounds} rounds × ~{self.round_size} iters = ~{effective_deep_iters} iters")
        for r in range(n_deep_rounds):
            self._deep_round_no += 1
            self._run_one_round()
            if self._check_convergence():
                self.status = "converging"
                logger.info("Status: converging — stopping early (marginal IC improvement < 10%%)")
                break
            if self.status != "active":
                break

        if self.round_depth >= 3 and self.status == "active":
            self._deep_round_no += 1
            logger.info("  Extra: additional deep rounds for convergence")
            for _ in range(effective_deep_iters // self.round_size):
                self._deep_round_no += 1
                self._run_one_round()
                if self._check_convergence():
                    logger.info("Status: converging — stopping early")
                    break

        session_elapsed = time.time() - t_session
        _tt().record("phase3:theme_session", session_elapsed)
        logger.info(f"Theme done: {len(self.results)} entries, "
              f"Zoo: +{len(self.ctx.zoo) - self._zoo_before} ({session_elapsed:.1f}s per theme)")
        return self.results

    def _run_one_round(self):
        self._round_no += 1
        pool = self._pool_for_round(self._round_no)
        t_round = time.time()
        logger.info(f"  Round {self._round_no} on pool: {pool} (start)")
        self._ensure_evaluator(pool)

        ckpt_dir = os.path.join(CHECKPOINT_DIR, "mcts_trees", _safe_theme_name(self.theme))
        os.makedirs(ckpt_dir, exist_ok=True)

        if self.parallel:
            from qsearch.engine._parallel_search import ParallelContinuousSearch
            cs = ParallelContinuousSearch(
                zoo=self.ctx.zoo,
                evaluator_factory=self._evaluator_factory,
                llm_factory=self._llm_factory,
                db_path=self.ctx.cfg.db_path,
                target_iterations=self.round_size,
                budget_per_search=self.budget_per_search,
                max_iter_per_search=self.round_size,
                enable_diff_optimize=self.ctx.cfg.mcts_enable_diff_optimize,
                checkpoint_dir=ckpt_dir,
                theme=self.theme,
                is_probe_phase=getattr(self, '_is_probe', False),
                available_cross_pools=list(self.ctx.cfg.stock_pools),
                holding_period_cycle=[self.ctx.cfg.horizon],
            )
            zoo_hashes_before = {e.normalized_expr for e in self.ctx.zoo if hasattr(e, 'normalized_expr')}
            cs.run(max_workers=self.workers)
        else:
            from qsearch.engine._continuous_search import ContinuousSearch
            cs = ContinuousSearch(
                zoo=self.ctx.zoo,
                evaluator=self._evaluator,
                llm=self._llm,
                db_path=self.ctx.cfg.db_path,
                target_iterations=self.round_size,
                budget_per_search=self.budget_per_search,
                max_iter_per_search=self.round_size,
                enable_diff_optimize=self.ctx.cfg.mcts_enable_diff_optimize,
                checkpoint_dir=ckpt_dir,
                theme=self.theme,
                available_cross_pools=list(self.ctx.cfg.stock_pools),  # v3.0: 用 cfg.stock_pools 替代硬编码 POOL_CYCLE
                is_probe_phase=getattr(self, '_is_probe', False),
                max_workers=self.workers,
                holding_period_cycle=[self.ctx.cfg.horizon],
            )
            zoo_hashes_before = {e.normalized_expr for e in self.ctx.zoo if hasattr(e, 'normalized_expr')}
            cs.run()

        new_entries = [e for e in self.ctx.zoo if getattr(e, 'normalized_expr', '') not in zoo_hashes_before]
        for entry in new_entries:
            if entry not in self.results:
                self.results.append(entry)

        round_elapsed = time.time() - t_round
        l0_rate, _ = self._calc_l0_rate()
        _tt().record("phase3:mcts_round", round_elapsed)
        # Fix 3 diagnostic: log n_stocks/n_dates so we can spot any l0_only
        # entries still slipping through with n_stocks=0 in overnight run.
        n_stocks_observed = 0
        n_dates_observed = 0
        for e in new_entries:
            ms = getattr(e, "metrics", {}) or {}
            ns = ms.get("n_stocks_evaluated", 0) or 0
            nd = ms.get("n_dates_evaluated", 0) or 0
            n_stocks_observed = max(n_stocks_observed, ns)
            n_dates_observed = max(n_dates_observed, nd)
        logger.info(f"Round {self._round_no} ({pool}): +{len(new_entries)} entries, "
              f"L0 rate={l0_rate:.1%}, Zoo: {len(self.ctx.zoo)} ({round_elapsed:.1f}s) "
              f"[n_stocks={n_stocks_observed}, n_dates={n_dates_observed}]")

    def _calc_l0_rate(self, probe: bool = False):
        """Return (rate, n_results).

        probe=True 时用更宽松的 probe_effectiveness_threshold (默认 0.005)，
        避免 probe 阶段因硬阈值 L0_IC_MIN=0.02 误判为 exhausted。
        """
        cfg = self.ctx.cfg
        thresh = (cfg.probe_effectiveness_threshold if probe else L0_IC_MIN)
        # 兼容旧 _calc_l0_rate() 无参数调用
        thresh = getattr(self, '_l0_threshold', thresh)
        if not self.results:
            return 0.0, 0
        l0 = sum(1 for e in self.results
                 if abs((e.metrics or {}).get("rank_ic", 0)) >= thresh)
        return l0 / len(self.results), len(self.results)

    def _check_convergence(self):
        if len(self.results) < 6:
            return False
        recent = self.results[-3:]
        earlier = self.results[-6:-3]
        recent_ic = [abs((e.metrics or {}).get("rank_ic", 0)) for e in recent]
        earlier_ic = [abs((e.metrics or {}).get("rank_ic", 0)) for e in earlier]
        if not earlier_ic or not recent_ic:
            return False
        marginal = (sum(recent_ic) / len(recent_ic)) / (sum(earlier_ic) / len(earlier_ic) + 1e-8)
        return marginal < 1.1



# Backward compatibility alias — _SmartCheckpointer was merged into engine._search_state.CheckpointManager
_SmartCheckpointer = CheckpointManager
