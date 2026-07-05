"""
ParallelContinuousSearch — 并行种子执行 MCTS 搜索

在 ContinuousSearch 基础上将种子级 MCTS 搜索从串行改为并行，
每个 worker 线程独立运行一个 MCTS 树，共享 AlphaZoo 和 CrossSeedPrior。

关键设计:
  - 种子队列 (thread-safe Queue) 分发任务
  - 每个 worker 有独立的 Evaluator (避免数据缓存竞争)
  - 共享 Zoo (SQLite WAL + threading.RLock)
  - 跨种子先验定期刷新 (主线程负责)
  - 检查点由主线程定时写入

使用方法:
  python -m qsearch.engine._parallel_search --llm deepseek \\
      --target-iters 3000 --max-hours 48 --workers 4 --db data/alpha_zoo.db
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import resource
import signal
import sys
import threading
import time
from datetime import date

import numpy as np

from qsearch.engine._continuous_search import (
    HOLDING_PERIOD_CYCLE,
    POOL_CYCLE,
    PREDEFINED_SEEDS,
    create_evaluator,
    create_llm,
)
from qsearch.engine._cross_seed_prior import CrossSeedPrior
from qsearch.engine._exploration_frontier import ExplorationFrontier
from qsearch.engine._expression_tools import ExpressionTools
from qsearch.engine._family_balancer import FamilyBalancer
from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
from qsearch.engine._global_experience import get_ger, ExperienceContextProvider
from qsearch.engine._search_state import CheckpointManager, SearchState
from qsearch.engine.zoo import AlphaZoo
from qsearch.pipeline.seed_utils import get_available_fields, is_seed_compatible
 
logger = logging.getLogger(__name__)


class WorkerResult:
    """单个 worker 完成一个种子搜索后的结果。"""

    def __init__(self):
        self.seed: str = ""
        self.pool: str = ""
        self.holding_period: int = 5
        self.iterations: int = 0
        self.best_score: float = -float("inf")
        self.best_formula: str = ""
        self.error: Exception | None = None
        self.elapsed: float = 0.0


class ParallelState:
    """线程安全的并行搜索共享状态。"""

    def __init__(self):
        self.lock = threading.RLock()
        self.total_iterations: int = 0
        self.searches_completed: int = 0
        self.best_score: float = -float("inf")
        self.best_formula: str = ""
        self.worker_errors: list[dict] = []
        self._completed_seed_set: set = set()

    def update(self, result: WorkerResult):
        with self.lock:
            self.total_iterations += result.iterations
            self.searches_completed += 1
            if result.best_score > self.best_score:
                self.best_score = result.best_score
                self.best_formula = result.best_formula
            if result.error:
                self.worker_errors.append({
                    "seed": result.seed[:80],
                    "pool": result.pool,
                    "holding_period": result.holding_period,
                    "error": str(result.error),
                })
            self._completed_seed_set.add(result.seed)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "total_iterations": self.total_iterations,
                "searches_completed": self.searches_completed,
                "best_score": self.best_score,
                "best_formula": self.best_formula[:80],
                "errors": len(self.worker_errors),
            }


class ParallelContinuousSearch:
    """并行种子搜索编排器。

    与 ContinuousSearch 的区别:
      - 多个 worker 线程同时运行 MCTS
      - 共享 Zoo + CrossSeedPrior
      - 每个 worker 有独立 Evaluator 和 MCTS 实例

    Usage:
        pcs = ParallelContinuousSearch(
            zoo=zoo, evaluator_factory=evaluator_factory,
            llm_factory=lambda: create_llm("deepseek"),
        )
        pcs.run(max_workers=4)
    """

    def __init__(
        self,
        zoo: AlphaZoo,
        evaluator_factory,
        llm_factory,
        db_path: str = "alpha_zoo.db",
        checkpoint_dir: str = "checkpoints",
        target_iterations: int = 3000,
        max_hours: float = 48,
        budget_per_search: int = 5,
        max_iter_per_search: int = 50,
        family_max: int = 30,
        tree_keep_versions: int = 3,
        tree_save_iter_interval: int = 10,
        enable_diff_optimize: bool = False,
        diff_search_iters: int = 2000,
        diff_harden_iters: int = 1500,
        theme=None,
        is_probe_phase: bool = False,
        available_cross_pools: list[str] | None = None,
        holding_period_cycle: list[int] | None = None,  # 覆盖模块级 HOLDING_PERIOD_CYCLE
    ):
        self.zoo = zoo
        self.evaluator_factory = evaluator_factory
        self.llm_factory = llm_factory
        self.db_path = db_path
        self.checkpoint_dir = checkpoint_dir
        self.target_iterations = target_iterations
        self.max_hours = max_hours
        self.budget_per_search = budget_per_search
        self.max_iter_per_search = max_iter_per_search
        self.tree_save_iter_interval = tree_save_iter_interval
        self.tree_keep_versions = tree_keep_versions
        self.enable_diff_optimize = enable_diff_optimize
        self.diff_search_iters = diff_search_iters
        self.diff_harden_iters = diff_harden_iters
        self.theme = theme
        self.is_probe_phase = is_probe_phase
        self._cross_pools_override = available_cross_pools
        self._holding_period_cycle = list(HOLDING_PERIOD_CYCLE) if holding_period_cycle is None else holding_period_cycle

        self._ger = get_ger(db_path or "ger.db")

        self.family_balancer = FamilyBalancer(max_per_family=family_max)

        self.checkpoint = CheckpointManager(
            base_dir=checkpoint_dir,
            zoo=zoo,
        )

        # 并行共享状态
        self.parallel_state = ParallelState()
        self.stop_event = threading.Event()
        self._save_requested = threading.Event()

        # CrossSeedPrior (主线程定期刷新)
        self._cross_seed_prior: CrossSeedPrior | None = None
        self._prior_lock = threading.Lock()
        self._prior_refresh_counter = 0
        self._prior_refresh_interval = 5

        # 种子队列
        self._seed_queue: queue.Queue = queue.Queue()

        # 已用种子
        self._used_seeds: dict[str, bool] = {}
        self._used_seeds_lock = threading.Lock()

        # 探索前端
        self._exploration_frontier = ExplorationFrontier(zoo)
        self._explore_seeds: list[tuple[str, str]] = []

        # 时间
        self._start_time = 0.0

        # 检查点序列状态
        self._search_state = SearchState()

        # 种子队列计数器 (Bug-7 fix: 从 _refill_seed_queue 移至 __init__)
        self._seed_queue_counter = 0
        # 停滞检测 (early stop when zoo stops growing)
        self._last_zoo_size = 0
        self._stagnation_counter = 0
        self._STAGNATION_LIMIT = 15

        # Worker MCTS 实例跟踪 (Bug-2/3 fix: 用于信号处理器保存 worker 树)
        self._worker_mcts_list: list = []
        self._worker_mcts_lock = threading.Lock()

    def run(self, max_workers: int = 4):
        """启动并行搜索。"""
        self._start_time = time.time()

        # 尝试恢复检查点

        # Bug-5 fix: 按 worker 数量缩放先验刷新间隔
        # 对于 N 个 worker, 总刷新量是串行的 N 倍, 需增大间隔以避免频繁刷新
        self._prior_refresh_interval = max(5, self._prior_refresh_interval * max_workers)
        self._try_resume()

        # P1.4: 启动期打印内存预算 (stdlib, 无新增依赖)
        # csi1000 单份 DataFrame ≈ 300 MB, 1-entry cache + 1 worker local copy = ~600 MB 稳态
        self._log_memory_budget(max_workers)

        # 预热评估器: 在主线程预先加载第一个 pool 的数据 (其余 pool 懒加载, 见 _preload_data)
        self._preload_data()

        # 生成初始种子队列
        self._refill_seed_queue()

        logger.info(f"{'='*60}")
        logger.info("ParallelContinuousSearch 启动")
        logger.info(f"  Workers:  {max_workers}")
        logger.info(f"  目标迭代: {self.target_iterations}")
        logger.info(f"  最大时长: {self.max_hours}h")
        logger.info(f"  每轮预算: {self.budget_per_search}")
        logger.info(f"  每轮最大迭代: {self.max_iter_per_search}")
        logger.info(f"  Zoo:     {self.db_path} ({len(self.zoo)} 因子)")
        logger.info(f"  Prior:   {'已注入' if self._cross_seed_prior else '待生成'}")
        logger.info(f"{'='*60}")

        # 信号处理
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        # 启动 worker 线程
        workers = []
        for wid in range(max_workers):
            t = threading.Thread(
                target=self._worker_loop,
                args=(wid,),
                name=f"mcts-worker-{wid}",
                daemon=True,
            )
            t.start()
            workers.append(t)

        # 主线程: 监控进度 + 定期刷新 prior + 定期保存 checkpoint
        try:
            while any(t.is_alive() for t in workers):
                self._main_loop_tick()
                time.sleep(2)
        finally:
            self.stop_event.set()
            if self._save_requested.is_set():
                self._maybe_save_checkpoint()
                self.zoo._db_commit()
            for t in workers:
                t.join(timeout=30)

        self._final_report()

    def _worker_loop(self, worker_id: int):
        """Worker 线程主循环: 从队列取种子 → 运行 MCTS → 报告结果。"""
        llm = self.llm_factory()
        evaluator = self.evaluator_factory()

        while not self.stop_event.is_set():
            try:
                seed, pool, holding_period = self._seed_queue.get(timeout=1)
            except queue.Empty:
                continue

            # Bug-11 fix: 获取种子后立即检查停止标志，避免在
            # queue.get() 和 mcts.search() 窗口期内 stop_event 被设置后
            # 仍运行不必要的 MCTS 搜索
            if self.stop_event.is_set():
                self._seed_queue.task_done()
                break

            result = WorkerResult()
            result.seed = seed
            result.pool = pool
            result.holding_period = holding_period
            t_start = time.time()

            try:
                # 检查是否已达目标迭代数
                snapshot = self.parallel_state.snapshot()
                if snapshot["total_iterations"] >= self.target_iterations:
                    logger.info(f"[Worker-{worker_id}] 已达目标迭代数, 退出")
                    self.stop_event.set()
                    self._seed_queue.task_done()
                    break

                # 检查运行时长
                elapsed = (time.time() - self._start_time) / 3600
                if elapsed >= self.max_hours:
                    logger.info(f"[Worker-{worker_id}] 已达最大运行时长, 退出")
                    self.stop_event.set()
                    self._seed_queue.task_done()
                    break

                logger.info(f"[Worker-{worker_id}] 种子: {seed[:60]} @ {pool}/{holding_period}d")

                # 验证种子合法性，防止无效种子浪费搜索预算
                valid, msg = ExpressionTools.validate_expression(seed)
                if not valid:
                    logger.warning(f"[Worker-{worker_id}] 种子验证失败 ({msg}), 跳过: {seed[:80]}")
                    self._seed_queue.task_done()
                    continue

                # 获取最新先验
                prior = self._get_prior_snapshot()

                # ── 注入 intra-search 周期性树保存回调 ──
                _intra_save_callback = self._make_intra_save_callback()

                # 构建 GER 上下文（注入 MCTS 避免内部重复查询）
                ger_context = {}
                try:
                    provider = ExperienceContextProvider(
                        self._ger, zoo=self.zoo,
                        cross_seed_prior=prior,
                    )
                    region_key = ""
                    # BUG-AUDIT (2026-06-05): bare ``except Exception: pass``
                    # silently dropped region_key computation errors, making
                    # MCTS quality issues invisible. Log at debug so the
                    # operator can opt in via ``--log-level DEBUG`` without
                    # spamming info-level logs in normal runs.
                    try:
                        from qsearch.engine._global_experience import compute_region_key
                        temp_entry = evaluator.evaluate(
                            seed, zoo=None, stock_pool=pool, horizon=holding_period, fast_mode=True
                        )
                        if temp_entry:
                            region_key = compute_region_key(temp_entry)
                    except Exception as _rke:
                        logger.debug(
                            f"[Worker-{worker_id}] region_key computation "
                            f"failed for {seed[:40]}: {_rke}"
                        )
                    ger_context = provider.build_context(seed, region_key, pool)
                    if ger_context:
                        logger.info(
                            f"[Worker-{worker_id}] [GER] 上下文已构建: "
                            f"rules={bool(ger_context.get('experience_rules'))}, "
                            f"exemplars={bool(ger_context.get('replay_exemplars'))}"
                        )
                except Exception as e:
                    logger.warning(f"[Worker-{worker_id}] [GER] context build failed: {e}")

                mcts = FormulaMCTS(
                    zoo=self.zoo,
                    evaluator=evaluator,
                    llm=llm,
                    config=MCTSConfig(
                        max_children=self.budget_per_search,
                        max_depth=6,
                        max_total_iterations=self.max_iter_per_search,
                        c_param=1.0,
                        t_dimension=1.0,
                        enable_wide_parameter_sweep=True,
                        param_sweep_max_combos=20,
                        stagnation_patience=self.budget_per_search + 2,
                        family_balancer=self.family_balancer,
                        enable_diff_optimize=self.enable_diff_optimize,
                        diff_search_iters=self.diff_search_iters,
                        diff_harden_iters=self.diff_harden_iters,
                       theme=self.theme,
                       is_probe_phase=self.is_probe_phase,
                       on_iteration_callback=_intra_save_callback,
                        # OOM protection: each worker runs its own MCTS,
                        # so per-worker _parameter_sweep must not spawn
                        # additional threads beyond itself.
                        max_workers=1,
                    ),
                   ger_context=ger_context,
                )
                with self._worker_mcts_lock:
                    self._worker_mcts_list.append(mcts)

               # 注入跨种子先验
                if prior:
                    mcts.inject_prior(prior)

                mcts.search(seed, stock_pool=pool, holding_period=holding_period)

                # Bug-9 fix: 搜索完成后保存 MCTS 树到 checkpoint
                # (除 _intra_save_callback 的迭代间隙保存外, 确保最终状态也被持久化)
                try:
                    save_ver = self.checkpoint.save_tree(mcts)
                    logger.info(f"[Worker-{worker_id}] 树已保存 v{save_ver:06d}")
                except Exception as _save_e:
                    logger.warning(f"[Worker-{worker_id}] 树保存失败: {_save_e}")


                result.iterations = mcts.iterations
                result.best_score = mcts.best_score
                if mcts.best_entry:
                    result.best_formula = mcts.best_entry.expression
                result.elapsed = time.time() - t_start

                # Bug-2/3 fix: 取消注册 MCTS 实例
                with self._worker_mcts_lock:
                    if mcts in self._worker_mcts_list:
                        self._worker_mcts_list.remove(mcts)

            except Exception as e:
                result.error = e
                logger.error(f"[Worker-{worker_id}] 搜索失败: {e}", exc_info=True)

            # 更新共享状态
            self.parallel_state.update(result)

            # 标记种子已用
            with self._used_seeds_lock:
                self._used_seeds[seed] = True

            self._seed_queue.task_done()
            self._increment_prior_counter()

            logger.info(f"[Worker-{worker_id}] 完成: score={result.best_score:.4f}, "
                         f"{result.iterations} iter, {result.elapsed:.0f}s")

        logger.info(f"[Worker-{worker_id}] 退出")

    def _main_loop_tick(self):
        """主线程定期操作。"""
        self._maybe_refresh_prior()
        self._maybe_save_checkpoint()
        if self._save_requested.is_set():
            self._maybe_save_checkpoint()
            self.zoo._db_commit()
            self._save_requested.clear()
        self._log_progress()
        if self.stop_event.is_set():
            return
        # 停滞检测: F_zoo 连续 N 次无增长则提前停止
        current_zoo_size = len(self.zoo)
        if current_zoo_size == self._last_zoo_size:
            self._stagnation_counter += 1
            if self._stagnation_counter >= self._STAGNATION_LIMIT and current_zoo_size > 5:
                logger.warning(
                    "[Stagnation] F_zoo stayed at %d for %d ticks, early stop",
                    current_zoo_size, self._stagnation_counter,
                )
                self.stop_event.set()
        else:
            if self._stagnation_counter > 0:
                logger.info(
                    "[Stagnation] F_zoo grew from %d->%d, resetting",
                    self._last_zoo_size, current_zoo_size,
                )
            self._stagnation_counter = 0
            self._last_zoo_size = current_zoo_size
        if self._seed_queue.qsize() < 5:
            self._refill_seed_queue()

    def _get_prior_snapshot(self) -> CrossSeedPrior | None:
        """获取当前先验的快照 (线程安全)。"""
        with self._prior_lock:
            return self._cross_seed_prior

    def _increment_prior_counter(self):
        with self._prior_lock:
            self._prior_refresh_counter += 1

    def _maybe_refresh_prior(self):
        """如果累积了足够多的新完成种子，刷新先验。"""
        should_refresh = False
        with self._prior_lock:
            if self._prior_refresh_counter >= self._prior_refresh_interval:
                self._prior_refresh_counter = 0
                should_refresh = True

        if should_refresh:
            new_prior = CrossSeedPrior.from_zoo(
                self.zoo, family_balancer=self.family_balancer)
            if new_prior:
                with self._prior_lock:
                    self._cross_seed_prior = new_prior
                meta = new_prior.dump_meta()
                logger.info(f"[Prior] 刷新: {meta['num_families']} 家族, "
                             f"{meta['num_templates']} 模板, "
                             f"{meta['num_dead_ends']} 死角 "
                             f"(基于 {meta['num_entries_analyzed']} 因子)")

        # 如果还没有先验，立即生成一个
        with self._prior_lock:
            if self._cross_seed_prior is None:
                self._cross_seed_prior = CrossSeedPrior.from_zoo(
                    self.zoo, family_balancer=self.family_balancer)
                if self._cross_seed_prior:
                    logger.info("[Prior] 初始生成完成")

    def _refill_seed_queue(self):
        """填充种子队列 (需要填满时调用)。"""
        seeds_generated = 0
        max_seeds = 50
        # ── BUG-B4 FIX: 本地计数器，确保同一批种子有不同的 pool/period ──
        # 之前所有种子使用相同的 searches_completed 计数器，导致
        # _pick_pool()/_pick_holding_period() 返回相同值
        self._seed_queue_counter += 1

        while seeds_generated < max_seeds:
            seed_info = self._pick_next_seed()
            if seed_info is None:
                break
            seed, pool, holding_period = seed_info
            self._seed_queue.put((seed, pool, holding_period))
            seeds_generated += 1
            self._seed_queue_counter += 1

        if seeds_generated > 0:
            logger.info(f"[SeedQueue] 填充 {seeds_generated} 个种子")
        else:
            logger.warning("[SeedQueue] 无可用种子")

    def _pick_next_seed(self) -> tuple[str, str, int] | None:
        """选择下一个种子 (复用 ContinuousSearch 逻辑)。"""
        pool = self._pick_pool()
        holding_period = self._pick_holding_period()

        # Bug-10 fix: 种子字段兼容性过滤 (与 _continuous_search._pick_seed 模式一致)
        # 防止选择与当前股票池可用数据字段不兼容的种子
        _avail_cache: set | None = None
        def _get_avail():
            nonlocal _avail_cache
            if _avail_cache is None:
                try:
                    # 使用 factory 创建临时 evaluator 获取可用字段
                    _tmp_ev = self.evaluator_factory()
                    _avail_cache = get_available_fields(_tmp_ev)
                except Exception:
                    _avail_cache = set()
            return _avail_cache

        def _compatible(expr: str) -> bool:
            avail = _get_avail()
            return (not avail) or is_seed_compatible(expr, avail)


        # Phase 0 (Smart): theme seed_hints
        if self.theme and hasattr(self.theme, 'seed_hints'):
            with self._used_seeds_lock:
                for hint in self.theme.seed_hints:
                    if hint not in self._used_seeds and _compatible(hint):
                        self._used_seeds[hint] = True
                        return hint, pool, holding_period

        # Phase 1: 预定义种子
        for expr, _label in PREDEFINED_SEEDS:
            with self._used_seeds_lock:
                if expr not in self._used_seeds and _compatible(expr):
                    self._used_seeds[expr] = True
                    return expr, pool, holding_period

        # Phase 2: 探索前端
        with self._used_seeds_lock:
            if len(self._explore_seeds) < 3:
                self._explore_seeds = self._exploration_frontier.generate_seeds(n=20)
            while self._explore_seeds:
                seed, label = self._explore_seeds.pop(0)
                if seed not in self._used_seeds and _compatible(seed):
                    self._used_seeds[seed] = True
                    return seed, pool, holding_period

        # Phase 3: F_zoo top 因子
        for fam in self.family_balancer.FAMILIES:
            family_entries = self.zoo.get_by_operator_family(fam)
            if family_entries:
                family_entries.sort(
                    key=lambda e: e.metrics.get("rank_ic", 0) or 0, reverse=True)
                with self._used_seeds_lock:
                    for e in family_entries[:5]:
                        if e.expression not in self._used_seeds:
                            self._used_seeds[e.expression] = True
                            return e.expression, pool, holding_period

        # Phase 4: 全局 top
        top = self.zoo.get_top_by_dimension("effectiveness", k=30)
        with self._used_seeds_lock:
            for e in top:
                if e.expression not in self._used_seeds and _compatible(e.expression):
                    self._used_seeds[e.expression] = True
                    return e.expression, pool, holding_period

        # Phase 5: 随机采样
        all_entries = list(self.zoo)
        if all_entries:
            np.random.shuffle(all_entries)
            with self._used_seeds_lock:
                e = all_entries[0]
                self._used_seeds[e.expression] = True  # Phase 5: random, skip _compatible
                return e.expression, pool, holding_period

        return None

    def _pick_pool(self) -> str:
        effective_pools = self._cross_pools_override or POOL_CYCLE
        # ── BUG-B4 FIX: 使用 searches_completed + 本地计数器 ──
        # 确保同一批 _refill_seed_queue 生成的种子也有 pool 多样性
        snapshot = self.parallel_state.snapshot()
        offset = self._seed_queue_counter
        idx = (snapshot["searches_completed"] + offset) % len(effective_pools)
        return effective_pools[idx]

    def _pick_holding_period(self) -> int:
        snapshot = self.parallel_state.snapshot()
        # ── BUG-B4 FIX: 使用 searches_completed + 本地计数器 ──
        offset = self._seed_queue_counter
        _hpc = self._holding_period_cycle
        idx = (snapshot["searches_completed"] + offset) % len(_hpc)
        return _hpc[idx]

    def _preload_data(self):
        """预热: 只为第一个 pool 预加载数据, 其余 pool 在 worker 首次 evaluate 时懒加载。

        P1.4: 从 5 pool × 5 horizon = 25 次 _ensure_data_loaded 收窄到 1 pool × 5 horizon。
        旧版在 csi1000 上启动就吃 ~1.5 GB 稳态 + 7.5 GB 瞬时分配, 触发 macOS jetsam。
        worker 通过 _pick_pool() 轮转 pool, 第一个 MCTS 跑的就是 effective_pools[0],
        预热它就够。后续 pool 切换时 worker 内部 evaluator._ensure_data_loaded()
        会走 module-level cache 命中, 最多 miss 一次 (1×300MB 临时分配, 立即 GC)。
        """
        effective_pools = self._cross_pools_override or POOL_CYCLE
        target_pool = effective_pools[0]
        rest = list(effective_pools[1:]) if len(effective_pools) > 1 else []
        logger.info(f"[Preload] 预热评估器数据 (target: {target_pool}, lazy rest: {rest})...")
        try:
            eval_for_pool = self.evaluator_factory()
            # 覆盖 universe 然后加载
            eval_for_pool.universe = target_pool
            for h in [5, 10, 20, 40, 60]:
                eval_for_pool._ensure_data_loaded(horizon=h)
            logger.info(f"[Preload]   {target_pool} ✓")
        except Exception as e:
            logger.warning(f"[Preload]   {target_pool} 失败: {e}")

    def _try_resume(self):
        saved = self.checkpoint.load()
        if saved is None:
            return

        # Bug-1 fix: stale checkpoint 检测 (与 _continuous_search.py 模式一致)
        # 当 iterations=0 且 elapsed_hours>0 时, 说明是上次崩溃时立即写入的脏检查点
        if saved.iterations == 0 and saved.searches_completed == 0 and saved.elapsed_hours > 0:
            logger.info(f"检测到 stale checkpoint (iter=0, elapsed={saved.elapsed_hours:.3f}h)，忽略从头开始")
            return


        self._search_state = saved
        # ── v4.2 修复: 检测动物园不匹配
        if saved.zoo_count > 0 and saved.zoo_count != len(self.zoo):
            logger.info(f"[Resume] zoo mismatch: checkpoint={saved.zoo_count}, current={len(self.zoo)}, discarding")
            return
        with self._used_seeds_lock:
            for s in saved.completed_seeds:
                self._used_seeds[s] = True
        with self.parallel_state.lock:
            self.parallel_state.total_iterations = saved.iterations
            self.parallel_state.searches_completed = saved.searches_completed
            self.parallel_state.best_score = saved.best_score
            self.parallel_state.best_formula = saved.best_formula

        if saved.elapsed_hours > 0:
            self._start_time = time.time() - saved.elapsed_hours * 3600

        # 填充队列从上次中断的种子开始
        if saved.current_seed and saved.current_seed not in self._used_seeds:
            self._seed_queue.put(
                (saved.current_seed, saved.current_pool, saved.current_holding_period))
            with self._used_seeds_lock:
                self._used_seeds[saved.current_seed] = True

        logger.info(f"[Resume] 恢复: {saved.iterations} iter, "
                      f"{saved.searches_completed} 轮, "
                      f"best={saved.best_score:.4f}")

    def _maybe_save_checkpoint(self):
        """定期保存 checkpoint。"""
        snapshot = self.parallel_state.snapshot()
        state = SearchState()
        state.iterations = snapshot["total_iterations"]
        state.searches_completed = snapshot["searches_completed"]
        state.best_score = snapshot["best_score"]
        state.best_formula = snapshot["best_formula"]
        state.zoo_count = len(self.zoo)
        state.elapsed_hours = (time.time() - self._start_time) / 3600
        with self._used_seeds_lock:
            state.completed_seeds = list(self._used_seeds.keys())

        self.checkpoint.save(state)

    def _signal_handler(self, signum, frame):
        logger.warning(f"[Signal] 收到信号 {signum}, 正在保存 checkpoint...")
        self.stop_event.set()
        self._save_requested.set()

        # Bug-2/3 fix: 保存所有活跃 worker 的 MCTS 树并请求停止
        # (信号在主线程处理, worker mcts 实例通过共享列表跟踪)
        mcts_snapshots: list = []
        with self._worker_mcts_lock:
            mcts_snapshots = list(self._worker_mcts_list)
        for _mcts in mcts_snapshots:
            try:
                # 请求 MCTS 提前停止 (如果 search() 内部检查此标志)
                _mcts._stop_requested = True
            except AttributeError:
                pass
            try:
                ver = self.checkpoint.save_tree(_mcts)
                logger.info(f"[Signal] Worker MCTS 树已保存 v{ver:06d}")
            except Exception:
                pass

    def _make_intra_save_callback(self):
        """创建 MCTS 树迭代间保存回调 (与串行版 _continuous_search.py 模式一致)。"""
        interval = self.tree_save_iter_interval
        if interval <= 0:
            return None
        cp = self.checkpoint
        def callback(mcts_inst):
            if mcts_inst.iterations > 0 and mcts_inst.iterations % interval == 0:
                try:
                    ver = cp.save_tree(mcts_inst)
                    logger.info(f"[TreeCP:intra] iter={mcts_inst.iterations} 树已保存 v{ver:06d}")
                except Exception:
                    pass
        return callback

    def _log(self, msg: str):
        logger.info(msg)

    def _log_memory_budget(self, max_workers: int):
        """P1.4: 启动期打印内存预算和当前 RSS, 帮用户判断是否会被 jetsam 杀掉。

        使用 stdlib: os.sysconf (总物理内存) + resource.getrusage (当前 RSS, 跨平台)。
        RSS 单位: macOS=bytes, Linux=KB, 这里都除以 1e6 近似成 MB。
        估算峰值: 1-entry cache + 1 worker local copy + 1 IC-decay 中间矩阵
        ≈ 300 MB × (1 + max_workers) + 500 MB 安全裕量, 按 csi1000 单份 DataFrame 算的。
        """
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            total_gb = (page_size * phys_pages) / 1e9
        except (ValueError, OSError):
            total_gb = -1.0

        rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS returns bytes, Linux returns KB. Normalize to MB.
        rss_mb = rss_raw / 1e6 if rss_raw > 10 * 1024 * 1024 else rss_raw / 1024

        # 估算稳态峰值: 1 cache entry + max_workers 个 worker local copy, 按 ~300 MB/pool
        est_steady_mb = 300 * (1 + max_workers)
        # IC decay 中间矩阵的瞬时尖刺
        est_spike_mb = est_steady_mb + 500

        if total_gb > 0:
            est_pct = est_spike_mb / 1000 / total_gb * 100
            avail_str = f"{total_gb:.1f} GB total"
            pct_str = f" (~{est_pct:.0f}% est)"
        else:
            avail_str = "unknown"
            pct_str = ""

        self._log(
            f"[MemBudget] RSS: {rss_mb:.0f} MB | Workers: {max_workers} | "
            f"Available: {avail_str}{pct_str} | "
            f"Est steady: ~{est_steady_mb/1000:.1f} GB | "
            f"Est peak: ~{est_spike_mb/1000:.1f} GB"
        )

    def _log_progress(self):
        snapshot = self.parallel_state.snapshot()
        elapsed = (time.time() - self._start_time) / 3600
        pct = snapshot["total_iterations"] / max(self.target_iterations, 1) * 100

        balancer_stats = self.family_balancer.summary(self.zoo)

        eta = ""
        if snapshot["total_iterations"] > 0 and elapsed > 0.1:
            rate = snapshot["total_iterations"] / elapsed
            remaining = max(0, self.target_iterations - snapshot["total_iterations"])
            eta_hours = remaining / rate if rate > 0 else 0
            eta = f" | ETA: {eta_hours:.1f}h"

        self._log(
            f"\n  ── Progress | {snapshot['total_iterations']}/{self.target_iterations} iter "
            f"({pct:.1f}%) | {elapsed:.1f}h elapsed{eta} | "
            f"seeds={snapshot['searches_completed']}, "
            f"best={snapshot['best_score']:.4f}"
        )
        self._log(f"  ── F_zoo: {len(self.zoo)} factors | "
                   f"Errors: {snapshot['errors']} | "
                   f"Families: {balancer_stats}")

    def _final_report(self):
        elapsed = (time.time() - self._start_time) / 3600
        snapshot = self.parallel_state.snapshot()

        logger.info(f"{'='*68}")
        logger.info("  ParallelContinuousSearch 完成")
        logger.info(f"  运行时间: {elapsed:.1f}h")
        logger.info(f"  总迭代:  {snapshot['total_iterations']}")
        logger.info(f"  总种子:  {snapshot['searches_completed']}")
        logger.info(f"  错误数:  {snapshot['errors']}")
        logger.info(f"  F_zoo:   {len(self.zoo)} 个因子")
        logger.info(f"  最佳得分: {snapshot['best_score']:.4f}")
        logger.info(f"  最佳公式: {snapshot['best_formula']}")

        logger.info("  算子家族分布:")
        for fam in self.family_balancer.FAMILIES:
            c = self.zoo.get_family_active_count(fam)
            bar = "#" * min(c, 40)
            logger.info(f"    {fam:<20} {c:>3} {bar}")

        best = self.zoo.get_top_by_dimension("effectiveness", k=5)
        if best:
            logger.info("  Top 5 因子:")
            for i, e in enumerate(best, 1):
                # BUG-AUDIT (2026-06-04): use `.get(k, 0) or 0` so
                # missing/stored-None metrics do not raise KeyError or
                # TypeError on the format string. See also runner.py:365.
                logger.info(
                    f"  [{i}] RankIC={(e.metrics.get('rank_ic', 0) or 0):.4f} "
                    f"Sharpe={(e.metrics.get('sharpe', 0) or 0):.2f} "
                    f"{e.expression[:60]}")

        logger.info(f"  F_zoo 已持久化: {self.db_path} ({len(self.zoo)} 因子)")
        logger.info(f"{'='*68}")


def make_evaluator_factory(universe, start_date, end_date, use_mock):
    """创建 evaluator 工厂函数 (每个 worker 调用一次)。"""

    def factory():
        return create_evaluator(
            universe=universe,
            start_date=start_date,
            end_date=end_date,
            holding_period=5,
            use_mock=use_mock,
        )[0]

    return factory


def main():
    logger.warning("[DEPRECATED] Use `python -m qsearch.pipeline.runner --mode smart --parallel` instead")
    parser = argparse.ArgumentParser(description="并行持续因子挖掘")
    parser.add_argument("--llm", choices=["mock", "deepseek", "openai", "minmax", "kimi"],
                        default="deepseek", help="LLM 客户端类型")
    parser.add_argument("--target-iters", type=int, default=3000,
                        help="目标总迭代次数")
    parser.add_argument("--max-hours", type=float, default=48,
                        help="运行时长上限 (小时)")
    parser.add_argument("--workers", type=int, default=4,
                        help="并行 worker 数")
    parser.add_argument("--db", type=str, default="data/alpha_zoo.db",
                        help="F_zoo 数据库路径")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints_parallel",
                        help="检查点目录")
    parser.add_argument("--budget", type=int, default=5,
                        help="每轮 MCTS 预算")
    parser.add_argument("--max-iter-per-search", type=int, default=50,
                        help="每轮 MCTS 最大迭代次数")
    parser.add_argument("--family-max", type=int, default=30,
                        help="每个算子家族最大因子数")
    parser.add_argument("--universe", default="small_scale",
                        help="默认股票池")
    parser.add_argument("--start", dest="start_date", default="2024-01-01")
    parser.add_argument("--end", dest="end_date", default=date.today().isoformat())
    parser.add_argument("--mock", action="store_true",
                        help="使用模拟数据")
    parser.add_argument("--enable-diff-optimize", action="store_true",
                        help="MCTS 内嵌 DiffSearch")
    parser.add_argument("--diff-search-iters", type=int, default=2000)
    parser.add_argument("--diff-harden-iters", type=int, default=1500)
    args = parser.parse_args()

    zoo = AlphaZoo(args.db)
    logger.info(f"  Zoo:  {args.db} (已有 {len(zoo)} 个因子)")
    logger.info(f"  LLM:  {args.llm}")
    logger.info(f"  Workers: {args.workers}")

    evaluator_factory = make_evaluator_factory(
        args.universe, args.start_date, args.end_date, args.mock)
    def _llm_factory():
        return create_llm(args.llm)
    llm_factory = _llm_factory

    pcs = ParallelContinuousSearch(
        zoo=zoo,
        evaluator_factory=evaluator_factory,
        llm_factory=llm_factory,
        db_path=args.db,
        checkpoint_dir=args.checkpoint_dir,
        target_iterations=args.target_iters,
        max_hours=args.max_hours,
        budget_per_search=args.budget,
        max_iter_per_search=args.max_iter_per_search,
        family_max=args.family_max,
        enable_diff_optimize=args.enable_diff_optimize,
        diff_search_iters=args.diff_search_iters,
        diff_harden_iters=args.diff_harden_iters,
    )

    pcs.run(max_workers=args.workers)
    zoo.close()


if __name__ == "__main__":
    main()
