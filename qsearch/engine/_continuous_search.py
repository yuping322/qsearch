"""
ContinuousSearch — 持续因子挖掘编排器

在 FormulaMCTS 的多次 restart 之间自动切换种子公式/股票池/预测周期，
利用 F_zoo 的累积效应实现长期 (1-2天, 1000-5000次迭代) 搜索。

使用方法:
    python -m qsearch.engine._continuous_search --llm deepseek \\
        --target-iters 3000 --max-hours 48 --db data/alpha_zoo.db

    崩溃后重新运行相同命令即可自动从检查点恢复。
"""

from __future__ import annotations

import argparse
import logging
import signal
import re
import os
import gc
import sqlite3
import sys
import threading
import time
from datetime import date

import numpy as np

from qsearch.engine._batch_run import SEEDS, create_evaluator, create_llm
from qsearch.engine._coverage_tracker import CoverageTracker
from qsearch.core.defaults import POOL_CYCLE as _POOL_CYCLE, HORIZON_CYCLE as _HOLDING_PERIOD_CYCLE
# L9 SSOT: use L0_IC_MIN instead of hardcoded 0.02 for MCTS candidate filtering
from qsearch.core.thresholds import L0_IC_MIN
# Backward-compat re-export: external code (and tests) may import HORIZON_CYCLE
# directly from this module. Both names now point at the canonical list.
HORIZON_CYCLE = list(_HOLDING_PERIOD_CYCLE)
from qsearch.engine._cross_pool_validator import CrossPoolResult, CrossPoolValidator
from qsearch.engine._cross_seed_prior import CrossSeedPrior
from qsearch.engine._exploration_frontier import ExplorationFrontier
from qsearch.engine._family_balancer import FamilyBalancer
from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
from qsearch.engine._seed_manager import SeedManager
from qsearch.engine._search_state import CheckpointManager, SearchState
from qsearch.engine.evaluator import Evaluator
from qsearch.engine.zoo import AlphaZoo
from qsearch.engine._global_experience import get_ger, ExperienceReflector, ExperienceContextProvider

try:
    from qsearch.engine._global_experience import MarketGroundTruthInjector
except ImportError:
    MarketGroundTruthInjector = None

logger = logging.getLogger(__name__)

# ── 默认种子定义 (同 batch_run.py) ──
PREDEFINED_SEEDS = [(expr, label) for expr, label in SEEDS]

# 股票池轮转顺序
POOL_CYCLE = list(_POOL_CYCLE)

# 预测周期轮转
HOLDING_PERIOD_CYCLE = list(_HOLDING_PERIOD_CYCLE)


class ContinuousSearch:
    """
    持续搜索编排器。

    在多次 MCTS 搜索之间自动:
    - 轮转种子公式 (预定义 → F_zoo bootstrap)
    - 轮转股票池 (hs300 → csi500 → csi1000 → all_a)
    - 轮转预测周期 (5 → 10 → 20 天)
    - 家族平衡 (FamilyBalancer)
    - 检查点保存 (CheckpointManager)
    """

    def __init__(
        self,
        zoo: AlphaZoo,
        evaluator: Evaluator,
        llm,
        db_path: str = "alpha_zoo.db",
        checkpoint_dir: str = "checkpoints",
        target_iterations: int = 3000,
        max_hours: float = 48,
        budget_per_search: int = 5,
        max_iter_per_search: int = 50,
        family_max: int = 30,
        tree_keep_versions: int = 3,
        tree_cleanup_rounds: int = 10,
        tree_save_iter_interval: int = 10,
        verbose: bool = True,
        enable_diff_optimize: bool = False,
        diff_search_iters: int = 2000,
        diff_harden_iters: int = 1500,
        theme=None,  # Smart Pipeline: SearchTheme | None
        available_cross_pools: list[str] | None = None,  # v3.0: 跨池验证池列表（替代硬编码 POOL_CYCLE）
        is_probe_phase: bool = False,  # Phase-aware gating: probe uses lower IC threshold
        max_workers: int = 3,
        holding_period_cycle: list[int] | None = None,  # 覆盖模块级 HOLDING_PERIOD_CYCLE
    ):
        self.zoo = zoo
        self.evaluator = evaluator
        self.llm = llm
        # v3.0: 跨池验证池列表（默认 None 时回退到 POOL_CYCLE）
        self._cross_pools_override = available_cross_pools
        self.db_path = db_path
        self.verbose = verbose
        self._ger = get_ger(db_path or "ger.db")
        self._reflector: ExperienceReflector | None = None
        self._exploration_boost_active = False
        self._seed_distribution_mode = "normal"  # "normal" | "random" 
        self.target_iterations = target_iterations
        self.max_hours = max_hours

        self.budget_per_search = budget_per_search
        self.max_iter_per_search = max_iter_per_search
        self.tree_keep_versions = tree_keep_versions
        self.tree_cleanup_rounds = tree_cleanup_rounds
        self.tree_save_iter_interval = tree_save_iter_interval

        # Smart Pipeline theme
        self.theme = theme

        # Phase-aware gating
        self.is_probe_phase = is_probe_phase
        self.max_workers = max_workers

        # 预测周期轮转序列（None → 回退到模块级 HOLDING_PERIOD_CYCLE）
        self._holding_period_cycle = list(HOLDING_PERIOD_CYCLE) if holding_period_cycle is None else holding_period_cycle

        # 家族均衡器
        self.family_balancer = FamilyBalancer(max_per_family=family_max)

        # 检查点管理
        self.checkpoint = CheckpointManager(
            base_dir=checkpoint_dir,
            zoo=zoo,
        )

        # 搜索状态
        self.state = SearchState()
        self._start_time = time.time()
        self._stop_event = threading.Event()

        # 已用过的种子 (expression → True)
        self._used_seeds: dict[str, bool] = {}
        self._used_seeds_lock = threading.Lock()

        # 探索前端
        self._exploration_frontier = ExplorationFrontier(zoo)
        self._explore_seeds: list[tuple[str, str]] = []

        # 当前搜索轮
        self._round = 0
        self._convergence_streak = 0

        # 待恢复的种子 (中断时记录, resume 时优先)
        self._pending_seed: tuple[str, str, int] | None = None

        # 跨种子先验 (定期从 Zoo 刷新)
        self._cross_seed_prior: CrossSeedPrior | None = None
        self._prior_refresh_counter: int = 0
        self._prior_refresh_interval: int = 3  # 每 3 个种子完成后刷新

        # DiffSearch 参数
        self.enable_diff_optimize = enable_diff_optimize
        self.diff_search_iters = diff_search_iters
        self.diff_harden_iters = diff_harden_iters

        # 信号处理用引用
        self._current_mcts: FormulaMCTS | None = None
        self._current_seeded: bool = False

    # ──────────────────────────────────────────────
    # 主入口
    # ──────────────────────────────────────────────

    def run(self):
        """启动持续搜索主循环"""
        # 注册信号处理 (优雅退出 + 保存树)
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        # 尝试恢复
        self._try_resume()

        # v3.2 BUG-FIX: 如果是从 checkpoint 恢复, target_iterations 是"总目标",
        # 而 state.iterations 是"已完成的迭代数"。恢复时应该把 target 减去已完成,
        # 否则 while 循环因 state.iterations >= target 立即退出,导致每轮空转。
        if self.state.iterations > 0 and self.state.iterations >= self.target_iterations:
            # 已超过原始目标 — 但本轮 (smart pipeline 的 round) 仍需要执行增量工作
            # 把 target 扩展到已完成 + 本轮预算,保证至少能跑 max_iter_per_search 次
            self._log(f"检测到 checkpoint 累计已超目标 ({self.state.iterations}≥{self.target_iterations}),"
                      f" 扩展 target 到 {self.state.iterations + self.max_iter_per_search} 以执行本轮增量")
            self.target_iterations = self.state.iterations + self.max_iter_per_search
        elif self.state.iterations > 0:
            # 恢复场景: 在已完成的进度上再跑 max_iter_per_search 次
            self._log(f"恢复自 {self.state.iterations}/{self.target_iterations} iter,"
                      f" 扩展 target 到 {self.state.iterations + self.max_iter_per_search} 以执行本轮增量")
            self.target_iterations = self.state.iterations + self.max_iter_per_search

        logger.info(f"{'='*68}")
        logger.info("  ContinuousSearch — 持续因子挖掘")
        logger.info(f"  目标迭代: {self.target_iterations} 次")
        logger.info(f"  运行上限: {self.max_hours}h" if self.max_hours > 0 else "  运行上限: 不限")
        logger.info(f"  F_zoo:    {self.db_path} (已有 {len(self.zoo)} 个因子)")
        logger.info(f"  LLM:      {self.llm.__class__.__name__}")
        logger.info(f"  每轮预算: B={self.budget_per_search}, max_iter={self.max_iter_per_search}")
        effective_pools = self._cross_pools_override or POOL_CYCLE
        logger.info(f"  种子/池/周期: {len(PREDEFINED_SEEDS)}种子 × {len(effective_pools)}池 × {len(HOLDING_PERIOD_CYCLE)}周期")
        diff_tag = " + DiffSearch" if self.enable_diff_optimize else ""
        logger.info(f"  优化策略:  MCTS{diff_tag} (DiffSearch={self.enable_diff_optimize}, iters={self.diff_search_iters}+{self.diff_harden_iters})")
        logger.info(f"  家族上限: {self.family_balancer.max_per_family} 个/家族")
        logger.info(f"  树检查点: {self.checkpoint.tree_dir} (每轮保存, intra每{self.tree_save_iter_interval}iter, 保留 {self.tree_keep_versions} 个)")
        logger.info(f"  检查点:   {self.checkpoint.base_dir}")
        logger.info(f"{'='*68}")

        while self.state.iterations < self.target_iterations:
            # 运行时限制
            elapsed = (time.time() - self._start_time) / 3600
            if self.max_hours > 0 and elapsed >= self.max_hours:
                self._log(f"达到运行时限 {self.max_hours}h, 停止")
                break

            # 选择种子/池/周期
            seed, pool, holding_period = self._select_next_config()
            if seed is None:
                self._log("种子用完, 重置轮转")
                with self._used_seeds_lock:
                    self._used_seeds.clear()
                continue

            self._round += 1
            self._log(
                f"\n{'─'*60}"
                f"\n  Round {self._round} | 种子: {seed[:60]}"
                f"\n  股票池: {pool} | 预测周期: {holding_period}d"
            )

            # 记录当前种子 (供信号处理用 + checkpoint)
            self.state.current_seed = seed
            self.state.current_pool = pool
            self.state.current_holding_period = holding_period
            self._current_seeded = True

            # 确定性的代码 bug 不应重试，只会浪费 evaluator/LLM 资源
            _NOT_RETRYABLE = (AttributeError, TypeError, NameError, KeyError,
                              ImportError, SyntaxError, ValueError)

            # 运行一次 MCTS 搜索 (带异常保护 + 指数退避重试，防止单次失败导致整个进程终止)
            mcts = None
            last_error = None
            for retry in range(4):
                try:
                    mcts = self._run_mcts_search(seed, pool, holding_period)
                    last_error = None
                    break
                except Exception as e:
                    last_error = e
                    error_msg = str(e).lower()
                    _is_db_error = any(kw in error_msg for kw in
                                       ("disk i/o", "database", "malformed", "not a database"))

                    if _is_db_error and retry < 3:
                        self._log(f"[DB] 检测到数据库 I/O 错误, 尝试重连 Zoo...")
                        if self.zoo.reconnect():
                            wait = min(2 ** retry * 2, 10)  # v3.0: DB 重连短退避
                            self._log(f"[Retry {retry + 1}/3] 重连成功, {wait}s 后重试...")
                        else:
                            self._log(f"[Retry {retry + 1}/3] 重连失败, 跳过修复")
                            wait = min(2 ** retry * 2, 10)
                        time.sleep(wait)
                    elif retry < 3:
                        # v3.0: 公式语法错误不应浪费 60s — 立即换下一个种子
                        if "种子公式无效" in str(e) or "无效表达式" in str(e):
                            self._log(f"[Skip] 种子公式无效，跳过此种子: {str(e)[:80]}")
                            break
                        # 代码缺陷/配置错误 — 重试只会产生相同错误
                        if isinstance(e, _NOT_RETRYABLE):
                            self._log(f"[Skip] 代码级错误 type={type(e).__name__}, "
                                      f"不重试直接跳过此种子: {str(e)[:120]}")
                            logger.error(f"[MCTS] 非重试异常详情:", exc_info=True)
                            break
                        wait = min(2 ** retry * 2, 10)  # v3.0: 短退避（原来是 15/30/60s）
                        self._log(f"[Retry {retry + 1}/3] MCTS 搜索失败: "
                                  f"type={type(e).__name__} seed={seed} pool={pool} "
                                  f"horizon={holding_period} err={e}")
                        logger.error(f"[MCTS] 详细错误信息:", exc_info=True)
                        time.sleep(wait)
                    else:
                        self._log(f"[Error] MCTS 搜索重试耗尽: type={type(e).__name__} {e}")
            if last_error is not None:
                self._current_seeded = False
                self.state.searches_completed += 1
                with self._used_seeds_lock:
                    self._used_seeds[seed] = True
                self._save_checkpoint()
                continue
            self._current_mcts = mcts
            self._current_seeded = False

            # Cross-pool validation: check top candidates on secondary pools.
            # Skip in mock-fallback mode (random metrics, no signal).
            _cross_pool_should_run = (
                mcts.best_entry
                and mcts.best_entry.expression
                and not getattr(self.evaluator, 'use_mock_fallback', False)
            )
            if _cross_pool_should_run:
                self._validate_cross_pool(mcts, pool, holding_period)

            # 更新状态 (使用 _search_iterations 而非 iterations, 以正确处理 resume)
            self.state.iterations += getattr(mcts, '_search_iterations', mcts.iterations)
            self.state.searches_completed += 1
            self.state.best_score = max(self.state.best_score, mcts.best_score)
            # Periodic generational GC to prevent memory creep in long runs
            if self.state.iterations > 0 and self.state.iterations % 20 == 0:
                gc.collect(2)
            if mcts.best_entry and mcts.best_entry.expression:
                self.state.best_formula = mcts.best_entry.expression

            # OOS stability check for best entry
            if mcts.best_entry:
                oos_stab = mcts.best_entry.metrics.get("ic_stability", 1.0)
                if oos_stab < 0.0:
                    self._log(f"[OOS] ⚠ 最佳因子 OOS 稳定性={oos_stab:.2f}, 标记为不稳定")

            with self._used_seeds_lock:
                self._used_seeds[seed] = True

            # 每轮搜索完成后立即保存树 checkpoint (保证任何时候中断都能恢复)
            tree_ver = self.checkpoint.save_tree(mcts)
            self.state.tree_version = tree_ver
            self._log(f"[TreeCP] 树已保存 v{tree_ver:06d} ({len(self.zoo)} 因子)")

            # 保存元检查点 (completed_seeds, current_seed 等)
            self._save_checkpoint()

            # 家族分布
            self._log_progress()

            # 收敛检测: 每 5 轮检查新增因子数 + best_score 提升
            if self.state.searches_completed >= 10 and self.state.searches_completed % 5 == 0:
                new_factors = len(self.zoo) - getattr(self, '_zoo_size_at_check', 0)
                score_up = self.state.best_score > getattr(self, '_best_score_at_check', 0) + 1e-6
                if new_factors <= 2 and not score_up:
                    self._convergence_streak += 1
                    if self._convergence_streak >= 2:
                        self._log("收敛: 连续10轮新增≤2因子, best_score无提升, 停止")
                        break
                else:
                    self._convergence_streak = 0
                self._zoo_size_at_check = len(self.zoo)
                self._best_score_at_check = self.state.best_score

            # 定期清理旧树版本
            if self._round % self.tree_cleanup_rounds == 0:
                self.checkpoint.purge_old_versions(keep=self.tree_keep_versions)

            # 保存最佳因子快照
            if self.state.searches_completed % 5 == 0:
                best = self.zoo.get_top_by_dimension("effectiveness", k=20)
                self.checkpoint.save_best(best)

            # GER 冷回路: 每 5 轮触发一次反思 (lazy-init reflector)
            if self._round % 5 == 0:
                if self._reflector is None:
                    self._reflector = ExperienceReflector(self._ger, self.llm, reflect_interval=100)
                self._reflector.set_context(pool, holding_period)
                try:
                    self._reflector.maybe_reflect()
                    self._check_ger_signals()
                except Exception as e:
                    logger.warning(f"[Search] GER reflect 失败: {e}")

        # 最终清理
        self._current_mcts = None
        self._current_seeded = False

        # 最终报告
        self._final_report()

    # ──────────────────────────────────────────────
    # 种子/池/周期选择
    # ──────────────────────────────────────────────

    def _select_next_config(self) -> tuple[str | None, str, int]:
        """
        选择下一个种子/股票池/预测周期。

        优先级: 中断的种子 (pending) > 预定义种子 > F_zoo top > 随机
        """
        # Phase 0: 中断恢复的种子 (精准匹配)
        if self._pending_seed is not None:
            seed, pool, holding_period = self._pending_seed
            self._pending_seed = None  # 消费掉
            self._log(f"[Resume] 恢复中断的种子: {seed[:60]}")
            return seed, pool, holding_period

        seed = self._pick_seed()
        if seed is None:
            return None, "", 0

        # 选择股票池，跳过数据不可用的池。
        # 优先使用 _cross_pools_override（调用方通过 available_cross_pools 传入），
        # 回退到模块级 POOL_CYCLE 以保证向后兼容。
        effective_pools = self._cross_pools_override or POOL_CYCLE
        pool = ""
        for offset in range(len(effective_pools)):
            pool_idx = (self.state.searches_completed + offset) % len(effective_pools)
            candidate = effective_pools[pool_idx]
            if self._is_pool_available(candidate):
                pool = candidate
                break
        if not pool:
            logger.warning("所有股票池数据不可用，使用默认池")
            pool = effective_pools[0]

        _hpc = self._holding_period_cycle
        holding_period_idx = self.state.searches_completed % len(_hpc)
        holding_period = _hpc[holding_period_idx]

        return seed, pool, holding_period

    def _is_pool_available(self, pool: str) -> bool:
        """检查股票池数据文件是否存在"""
        try:
            import os

            from qsearch.data.provider import DataProvider
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            cache_dir = os.path.join(root, "data")
            provider = DataProvider(cache_dir=cache_dir)
            codes = provider.resolve_universe(pool)
            return len(codes) > 0
        except Exception:
            return False

    def _pick_seed(self) -> str | None:
        """
        选择下一个种子公式。
        策略: 主题种子 → 预定义种子 → 系统性探索前端 → F_zoo top → 随机采样
        v3.0: 过滤掉缺字段的种子（避免 pe/pb/roe 在 OHLCV-only 池上全失败）
        """
        # v3.0: 获取数据池可用字段
        from qsearch.pipeline.seed_utils import is_seed_compatible, get_available_fields
        ev = getattr(self, 'evaluator', None)
        avail = get_available_fields(ev) if ev else set()

        def _compatible(expr: str) -> bool:
            return not avail or is_seed_compatible(expr, avail)

        # Phase 0 (Smart): 优先使用 theme seed_hints
        if self.theme and hasattr(self.theme, 'seed_hints'):
            for hint in self.theme.seed_hints:
                if hint not in self._used_seeds and _compatible(hint):
                    self._log(f"[ThemeSeed] 主题种子: {hint[:60]}")
                    return hint

        # Phase 0.5: SeedManager persisted seeds (跨 session 持久化种子)
        try:
            sm_seeds = SeedManager().load_seed_expressions(top_n=20)
            for seed_expr in sm_seeds:
                if seed_expr not in self._used_seeds and _compatible(seed_expr):
                    self._log(f"[SeedManager] 持久种子: {seed_expr[:60]}")
                    return seed_expr
        except Exception:
            pass

        # GER 信号: boost_exploration → 跳过 theme/持久/预定义种子，优先探索前端
        if self._exploration_boost_active:
            self._log("[GERSignal] 探索增强中，跳过预定义种子，使用探索前端")
            self._exploration_boost_active = False  # 一次性生效
            # 跳转到 Phase 2
            # GER 信号: switch_strategy → 跳过所有有序种子，直接随机
        if self._seed_distribution_mode == "random":
            self._log("[GERSignal] 随机分布模式，跳转到随机采样")
            all_entries = list(self.zoo)
            if all_entries:
                return np.random.choice(all_entries).expression
            return None

        # Phase 1: 预定义种子 (每个最多用一次，过滤字段不兼容的)
        for expr, label in PREDEFINED_SEEDS:
            if expr not in self._used_seeds and _compatible(expr):
                return expr

        # Phase 2 (新): 系统性探索前端种子 (填充族空白)
        if len(self._explore_seeds) < 3:
            self._explore_seeds = self._exploration_frontier.generate_seeds(n=20)
        while self._explore_seeds:
            seed, label = self._explore_seeds.pop(0)
            if seed not in self._used_seeds:
                self._log(f"[ExploreFrontier] 系统种子: {seed[:60]} ({label})")
                return seed

        # Phase 3: F_zoo top 因子 (按家族轮转)
        for fam in self.family_balancer.FAMILIES:
            family_entries = self.zoo.get_by_operator_family(fam)
            if not family_entries:
                continue
            family_entries.sort(key=lambda e: e.metrics.get("rank_ic", 0) or 0, reverse=True)
            for e in family_entries[:5]:
                if e.expression not in self._used_seeds:
                    return e.expression

        # Phase 4: F_zoo 全局 top 因子
        top = self.zoo.get_top_by_dimension("effectiveness", k=30)
        for e in top:
            if e.expression not in self._used_seeds:
                return e.expression

        # Phase 5: F_zoo 随机采样 (允许重复, 永不枯竭)
        all_entries = list(self.zoo)
        if all_entries:
            np.random.shuffle(all_entries)
            return all_entries[0].expression

        return None

    # ──────────────────────────────────────────────
    # MCTS 搜索
    # ──────────────────────────────────────────────

    def _get_or_refresh_prior(self) -> CrossSeedPrior | None:
        """获取或刷新跨种子先验。每 N 个种子完成后重新从 Zoo 提取。"""
        if self._prior_refresh_counter >= self._prior_refresh_interval or self._cross_seed_prior is None:
            self._cross_seed_prior = CrossSeedPrior.from_zoo(
                self.zoo, family_balancer=self.family_balancer)
            self._prior_refresh_counter = 0
            if self._cross_seed_prior:
                meta = self._cross_seed_prior.dump_meta()
                self._log(f"[Prior] 刷新: {meta['num_families']} 家族, "
                           f"{meta['num_templates']} 模板, "
                           f"{meta['num_dead_ends']} 死角 "
                           f"(基于 {meta['num_entries_analyzed']} 个因子)")
        return self._cross_seed_prior

    def _run_mcts_search(self, seed: str, pool: str, holding_period: int) -> FormulaMCTS:
        """
        运行一次带家族均衡器的 MCTS 搜索。
        如果存在匹配的树 checkpoint，恢复并继续搜索。
        """
        config = MCTSConfig(
            max_children=self.budget_per_search,
            max_depth=6,
            max_total_iterations=self.max_iter_per_search,
            c_param=1.0,
            t_dimension=1.0,
            enable_wide_parameter_sweep=True,
            param_sweep_max_combos=20,
            stagnation_patience=max(7, self.budget_per_search + 2),
            family_balancer=self.family_balancer,
            enable_diff_optimize=self.enable_diff_optimize,
            diff_search_iters=self.diff_search_iters,
            diff_harden_iters=self.diff_harden_iters,
            theme=self.theme,  # Smart Pipeline theme injection
            is_probe_phase=self.is_probe_phase,
            max_workers=self.max_workers,
        )

        # ── 注入 intra-search 周期性树保存回调 ──
        # 在长搜索中每隔 tree_save_iter_interval 次迭代保存树快照，
        # 防止进程崩溃丢失整个种子搜索的 UCT 上下文。
        # 当 interval <= 0 时 callback 为空操作 (noop)。
        _save_interval = self.tree_save_iter_interval
        _cp = self.checkpoint
        def _intra_save_callback(mcts_inst):
            if _save_interval <= 0:
                return
            if mcts_inst.iterations > 0 and mcts_inst.iterations % _save_interval == 0:
                try:
                    ver = _cp.save_tree(mcts_inst)
                    logger.info(f"[TreeCP:intra] iter={mcts_inst.iterations} 树已保存 v{ver:06d}")
                    self.state.tree_version = ver
                    self._save_checkpoint()
                except Exception:
                    pass
        config.on_iteration_callback = _intra_save_callback

        # 构建 GER 上下文（同时服务于 checkpoint resume 和新建 tree）
        ger_context = {}
        try:
            provider = ExperienceContextProvider(
                self._ger, zoo=self.zoo,
                cross_seed_prior=self._get_or_refresh_prior(),
            )
            # 用当前种子/池/周期估算 region_key
            region_key = ""
            try:
                from qsearch.engine._global_experience import compute_region_key
                temp_entry = self.evaluator.evaluate(
                    seed, zoo=None, stock_pool=pool, horizon=holding_period, fast_mode=True
                )
                if temp_entry:
                    region_key = compute_region_key(temp_entry)
            except Exception:
                pass
            ger_context = provider.build_context(seed, region_key, pool)
            if ger_context:
                self._log(f"[GER] 上下文已构建: rules={bool(ger_context.get('experience_rules'))}, "
                           f"exemplars={bool(ger_context.get('replay_exemplars'))}, "
                           f"region={bool(ger_context.get('region_context'))}")
        except Exception as e:
            logger.warning(f"[GER] context build failed: {e}")

        # 尝试从 checkpoint 恢复树
        if self.state.tree_version > 0:
            loaded = self.checkpoint.load_tree_version(
                self.state.tree_version, self.zoo, self.evaluator, self.llm)
            if loaded is not None and loaded.root and loaded.root.formula == seed:
                # 注入 intra-search 保存回调到恢复的树上
                loaded.cfg.on_iteration_callback = _intra_save_callback

                prior_iters = loaded.iterations
                self._log(f"[TreeCP] 从 v{self.state.tree_version:06d} 恢复树, "
                          f"已有 {prior_iters} 迭代, 继续搜索")
                # 注入最新先验 (即使从 checkpoint 恢复，也注入最 current 的先验)
                prior = self._get_or_refresh_prior()
                if prior:
                    loaded.inject_prior(prior)
                # 注入最新 GER 上下文（确保恢复的树使用最新 stable 缓存 + 按节点刷新 region）
                if ger_context:
                    loaded._ger_context = ger_context
                loaded.search(seed, stock_pool=pool, holding_period=holding_period, resume=True)
                loaded._search_iterations = loaded.iterations - prior_iters
                self.state.tree_version = 0  # consumed
                self._prior_refresh_counter += 1
                return loaded
            else:
                # 树不匹配当前种子 → 标记为已消费，避免下次再加载同一个已过时版本
                self.state.tree_version = 0

        # 新建搜索（ger_context 已构建，直接注入）
        mcts = FormulaMCTS(
            zoo=self.zoo,
            evaluator=self.evaluator,
            llm=self.llm,
            config=config,
            force_zoo_add=False,
            ger_context=ger_context,
        )

        # 注入跨种子先验 (新搜索实例)
        prior = self._get_or_refresh_prior()
        if prior:
            mcts.inject_prior(prior)

        max_runtime = self.max_hours or 0
        max_runtime_seconds = max_runtime * 3600 if max_runtime else 0
        _hb_stop = threading.Event()
        _hb_seed, _hb_pool = seed[:50], pool
        def _hb_worker():
            while not _hb_stop.wait(120):
                try:
                    self._log(f"[Hb] MCTS fresh search: {_hb_seed} pool={_hb_pool} ({(time.time()-self._start_time)/60:.1f}min)")
                except Exception:
                    pass
        _hb_thread = threading.Thread(target=_hb_worker, daemon=True)
        try:
            _hb_thread.start()
        except Exception:
            pass  # threading may not be available in some envs
        try:
            mcts.search(seed, stock_pool=pool, holding_period=holding_period,
                        max_runtime_seconds=max_runtime_seconds)
        finally:
            _hb_stop.set()
            if _hb_thread.is_alive():
                _hb_thread.join(timeout=2)
        mcts._search_iterations = mcts.iterations
        self._prior_refresh_counter += 1
        return mcts

    def _validate_cross_pool(self, mcts: "FormulaMCTS", primary_pool: str, holding_period: int):
        """R13 Item 2: 对 MCTS 搜索中发现的 top 因子做**多池**跨池验证。

        使用 :class:`CrossPoolValidator` 一次性在所有配置池（默认
        ``hs300/csi500/csi1000/csi2000/sz50``，可被 ``_cross_pools_override``
        覆盖）上评估每个候选因子，输出 ``cross_pool_score`` /
        ``ic_direction_consistency`` / ``pools_passed`` 写入因子 metrics。

        旧行为 (R12 之前): 只在第一个非主池上算 1 个 cross IC，填进
        ``cross_pool_ic`` / ``cross_pool_ir``。新行为 (R13) 保留这两个
        旧字段（取最佳跨池），并新增 ``cross_pool_score`` (0-100)、
        ``cross_pool_n_passed``、``cross_pool_direction_consistency``。
        """
        try:
            # Get top entries from this search
            candidates = []
            if mcts.best_entry and (mcts.best_entry.metrics.get("rank_ic", 0) or 0) > L0_IC_MIN:
                candidates.append(mcts.best_entry)

            # Also check the last few tree nodes
            if hasattr(mcts, '_tree') and mcts._tree:
                # Get top 5 nodes by IC
                all_nodes = []
                self._collect_nodes(mcts._tree, all_nodes)
                node_entries = []
                for node in all_nodes:
                    if node.entry and (node.entry.metrics.get("rank_ic", 0) or 0) > L0_IC_MIN:
                        node_entries.append(node.entry)
                node_entries.sort(key=lambda e: e.metrics.get("rank_ic", 0) or 0, reverse=True)
                candidates.extend(node_entries[:3])

            if not candidates:
                return

            # Choose cross-pool pool list (R13 Item 2: 排除主池, 用所有 override 池)
            if self._cross_pools_override:
                cross_pools = [p for p in self._cross_pools_override if p != primary_pool]
            else:
                cross_pools = [p for p in _POOL_CYCLE if p != primary_pool]
            if not cross_pools:
                # 用户只指定了 1 个池 → 跨池验证无意义, 跳过
                logger.info(f"[CrossPool] 跳过：用户仅指定 {primary_pool} 单一池")
                return

            # R13 Item 2: 复用 CrossPoolValidator, 一次跑遍所有池
            start_date = self.evaluator.start_date or ""
            end_date = self.evaluator.end_date or ""

            validator = CrossPoolValidator(
                data_provider=self.evaluator.provider,
                expression_parser=self.evaluator.expression_parser,
                pools=cross_pools,
                strict=False,
            )

            self._log(f"[CrossPool] 多池验证 {len(candidates)} 个因子在 {len(cross_pools)} 池上 ({', '.join(cross_pools)})...")

            for entry in candidates:
                try:
                    res: CrossPoolResult = validator.validate(
                        expression=entry.expression,
                        horizon=holding_period,
                        start_date=start_date,
                        end_date=end_date,
                    )

                    # R13 Item 2: 写入新字段
                    entry.metrics["cross_pool_score"] = res.cross_pool_score
                    entry.metrics["cross_pool_n_passed"] = len(res.pools_passed)
                    entry.metrics["cross_pool_direction_consistency"] = round(
                        res.ic_direction_consistency, 4
                    )
                    entry.metrics["cross_pool_worst_ic"] = round(res.worst_pool_ic, 4)
                    entry.metrics["cross_pool_n_pools"] = res.n_pools
                    # JSON 友好序列化 (per_pool_ic)
                    entry.metrics["cross_pool_per_pool_ic"] = res.per_pool_ic

                    # 兼容旧字段: 取最佳跨池的 IC (从 per_pool_ic 选绝对值最大)
                    if res.per_pool_ic:
                        best_pool = max(res.per_pool_ic, key=lambda p: abs(res.per_pool_ic[p]))
                        entry.metrics["cross_pool_ic"] = res.per_pool_ic[best_pool]
                        entry.metrics["cross_pool_best_pool"] = best_pool

                    # 旧字段 cross_pool_stability
                    primary_ic = entry.metrics.get("rank_ic", 0.0) or 0.0
                    if primary_ic != 0 and res.per_pool_ic:
                        cross_ic_mean = float(np.mean(list(res.per_pool_ic.values())))
                        stability = 1.0 - abs(cross_ic_mean - primary_ic) / max(abs(primary_ic), 0.01)
                        entry.metrics["cross_pool_stability"] = round(max(0.0, stability), 4)

                    # 日志 (按 pools_passed 数排序)
                    n_passed = len(res.pools_passed)
                    n_total = res.n_pools
                    score = res.cross_pool_score
                    if n_passed == 0:
                        icon = "❌"
                    elif n_passed >= n_total * 0.8:
                        icon = "✅"
                    else:
                        icon = "⚠️"
                    self._log(
                        f"[CrossPool] {icon} {entry.expression[:50]} — "
                        f"{n_passed}/{n_total} 池通过, score={score:.1f}/100, "
                        f"方向一致性={res.ic_direction_consistency:.0%}"
                    )
                except Exception as e:
                    self._log(f"[CrossPool] ✗ {entry.expression[:50]} — 验证失败: {e}")
        except Exception as e:
            self._log(f"[CrossPool] 跨池验证异常: {e}")

    @staticmethod
    def _collect_nodes(node, all_nodes: list):
        """递归收集 MCTS 树中的所有节点"""
        all_nodes.append(node)
        for child in getattr(node, 'children', []):
            ContinuousSearch._collect_nodes(child, all_nodes)

    # ──────────────────────────────────────────────
    # 检查点与恢复
    # ──────────────────────────────────────────────

    def _try_resume(self):
        """尝试从检查点恢复"""
        saved = self.checkpoint.load()
        if saved is None:
            self._log("无检查点, 从头开始")
            return

        # ── v3.0 修复: 检测 stale checkpoint (iterations=0 + elapsed_hours>0)
        # 这种情况是上次崩溃时立即写的脏检查点，应该当作无检查点处理
        if saved.iterations == 0 and saved.searches_completed == 0 and saved.elapsed_hours > 0:
            self._log(f"检测到 stale checkpoint (iter=0, elapsed={saved.elapsed_hours:.3f}h)，忽略从头开始")
            return


        self.state = saved
        with self._used_seeds_lock:
            self._used_seeds = {s: True for s in saved.completed_seeds}
        self._round = saved.searches_completed

        # 恢复时重置探索种子队列 (从中断点重新生成)
        self._explore_seeds = []

        # 重置时间，从检查点时间开始算
        if saved.elapsed_hours > 0 and saved.iterations > 0:
            self._start_time = time.time() - saved.elapsed_hours * 3600

        # 检查是否有中断的种子需要恢复 (current_seed 不在 completed_seeds 中)
        if saved.current_seed and saved.current_seed not in self._used_seeds:
            self._pending_seed = (saved.current_seed, saved.current_pool, saved.current_holding_period)
            self._log(f"检测到中断的种子: {saved.current_seed[:60]}")
            self._log(f"  (tree_version={saved.tree_version}, pool={saved.current_pool}, horizon={saved.current_holding_period}d)")

        self._log(f"从检查点恢复: {saved.iterations} iter, "
                  f"{saved.searches_completed} 轮, "
                  f"best_score={saved.best_score:.4f}")

    def _save_checkpoint(self):
        """保存检查点 (元数据 + 当前进度)"""
        with self._used_seeds_lock:
            self.state.completed_seeds = list(self._used_seeds)
        self.checkpoint.save(self.state)

    def _check_ger_signals(self):
        """读取 GER fatigue 信号，调整搜索策略。

        在 GER reflect 之后调用，从 ger_config 读取 FatigueDetector 写入的
        action 信号 (boost_exploration / switch_strategy) 并做对应调整。
        """
        try:
            action = self._ger.get_config("fatigue_action", "")
            if action in ("", "continue"):
                return
            reason = self._ger.get_config("fatigue_reason", "")
            self._log(f"[GERSignal] {action}: {reason}")
            if action == "boost_exploration":
                self._exploration_boost_active = True
                self._log("[GERSignal] 激活探索增强模式，优先使用探索前端种子")
            elif action == "switch_strategy":
                self._log("[GERSignal] 切换种子分布模式 → 随机采样")
                self._seed_distribution_mode = "random"
                with self._used_seeds_lock:
                    self._used_seeds.clear()
            # 清除已消费信号
            self._ger.set_config("fatigue_action", "")
            # MarketGroundTruthInjector: 注入外部市场事实规则到 GER DB
            try:
                if MarketGroundTruthInjector is None:
                    return
                provider = getattr(self.evaluator, "provider", None)
                if provider is not None:
                    injector = MarketGroundTruthInjector(self._ger, data_provider=provider)
                    for pool in self.pool_cycle or ["hs300"]:
                        for horizon in self.horizon_cycle or [5]:
                            n = injector.inject_ground_truth(pool, horizon)
                            if n > 0:
                                self._log(f"[GERSignal] 注入 {n} 条市场事实规则 ({pool} h{horizon})")
            except Exception as e:
                logger.warning(f"[GERSignal] MarketGroundTruthInjector failed: {e}")
        except Exception as e:
            logger.warning(f"[GERSignal] _check_ger_signals failed: {e}")

    def _signal_handler(self, signum, frame):
        """信号处理: 保存当前状态后设置停止标志 (优雅退出)"""
        import signal as _sigmod
        sig_name = {v: k for k, v in vars(_sigmod).items() if k.startswith("SIG") and isinstance(v, int)}.get(signum, f"sig{signum}")
        pid = os.getpid()
        logger.warning(f"[Signal] 收到 {sig_name} (pid={pid}), 正在保存状态并停止...")
        if signum == signal.SIGTERM:
            logger.warning(f"[Signal] 来源可能是: macOS 内存压力、系统 watchdog、或父进程终止")
        if self._current_mcts is not None:
            tree_ver = self.checkpoint.save_tree(self._current_mcts)
            self.state.tree_version = tree_ver
            self._log(f"[Signal] 当前树已保存 v{tree_ver:06d}")
        if self._current_seeded:
            with self._used_seeds_lock:
                self.state.completed_seeds = list(self._used_seeds)
        self.checkpoint.save(self.state)
        # 确保所有 DB 事务已提交
        self.zoo._db_commit()
        self._log("[Signal] 检查点已保存, DB flushed, 设置停止标志")
        # Block repeated SIGTERM during finalization (mask it)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

        # Deferred restore: re-enable the handler after 30 seconds so a
        # second SIGTERM can interrupt a hung finalization (e.g. stuck
        # DB flush or stalled subprocess).  Without this, a process that
        # hangs after SIG_IGN becomes unkillable except via SIGKILL.
        import threading as _thr
        _restore = _thr.Timer(30.0, lambda: (
            signal.signal(signal.SIGTERM, self._signal_handler),
        ))
        _restore.daemon = True
        _restore.start()
        # Set stop event instead of sys.exit(0) — allows graceful shutdown
        # without SystemExit being swallowed by thread pools
        self._stop_event.set()
        if self._current_mcts is not None:
            self._current_mcts._stop_requested = True

    # ──────────────────────────────────────────────
    # 日志与报告
    # ──────────────────────────────────────────────

    def _log(self, msg: str):
        logger.info(msg)

    def _log_progress(self):
        """打印进度信息 + 搜索空间覆盖率 + 潜力评估"""
        elapsed = (time.time() - self._start_time) / 3600
        pct = self.state.iterations / max(self.target_iterations, 1) * 100

        # 家族分布
        balancer_stats = self.family_balancer.summary(self.zoo)

        # 搜索空间覆盖率
        try:
            tracker = CoverageTracker(self.zoo)
            report = tracker.compute_potential()
            coverage_str = (f" | 潜力: {report['assessment']} "
                           f"(P={report['potential_score']:.2f}, "
                           f"新颖率={report['novelty_rate']:.2f})")
        except Exception as e:
            coverage_str = f" | 覆盖率报告失败: {e}"

        # LLM 成本
        cost_info = ""
        if hasattr(self.llm, 'cost_report'):
            cr = self.llm.cost_report()
            cost_info = f" | Cost: ${cr['estimated_cost_usd']:.2f} ({cr['total_calls']} calls)"

        # ETA
        eta = ""
        if self.state.iterations > 0 and elapsed > 0.1:
            rate = self.state.iterations / elapsed
            remaining = max(0, self.target_iterations - self.state.iterations)
            eta_hours = remaining / rate if rate > 0 else 0
            eta = f" | ETA: {eta_hours:.1f}h"

        self._log(
            f"\n  ── Progress | {self.state.iterations}/{self.target_iterations} iter "
            f"({pct:.1f}%) | {elapsed:.1f}h elapsed{eta}"
        )
        self._log(f"  ── F_zoo: {len(self.zoo)} factors | "
                  f"Best Score: {self.state.best_score:.4f}"
                  f"{coverage_str}")
        self._log(f"  ── Families: {balancer_stats}{cost_info}")

        # 探索前端队列状态
        if hasattr(self, '_explore_seeds') and self._explore_seeds:
            self._log(f"  ── ExploreFrontier: {len(self._explore_seeds)} 种子待用")

    def _final_report(self):
        """打印最终结果报告"""
        elapsed = (time.time() - self._start_time) / 3600

        logger.info(f"{'='*68}")
        logger.info("  ContinuousSearch 完成")
        logger.info(f"  运行时间: {elapsed:.1f}h")
        logger.info(f"  总迭代:  {self.state.iterations}")
        logger.info(f"  总轮数:  {self.state.searches_completed}")
        logger.info(f"  F_zoo:   {len(self.zoo)} 个因子")
        logger.info(f"  最佳得分: {self.state.best_score:.4f}")
        logger.info(f"  最佳公式: {self.state.best_formula}")

        if hasattr(self.llm, 'cost_report'):
            cr = self.llm.cost_report()
            logger.info(f"  成本:    ${cr['estimated_cost_usd']:.2f} ({cr['total_calls']} 次调用)")

        # 家族分布
        logger.info("  算子家族分布:")
        for fam in self.family_balancer.FAMILIES:
            c = self.zoo.get_family_active_count(fam)
            bar = "█" * min(c, 40)
            logger.info(f"    {fam:<20} {c:>3} {bar}")

        # Top 10 因子
        best = self.zoo.get_top_by_dimension("effectiveness", k=10)
        if best:
            logger.info("  Top 10 因子 (按 RankIC):")
            for i, e in enumerate(best, 1):
                cp_ic = e.metrics.get("cross_pool_ic", "")
                cp_str = f" CP_IC={cp_ic:.4f}" if isinstance(cp_ic, (int, float)) and cp_ic != 0 else ""
                # BUG-AUDIT (2026-06-04): use `.get(k, 0) or 0` so a
                # missing/stored-None metric does not raise KeyError or
                # TypeError. See also runner.py:365 and zoo.py:stats().
                _ric = e.metrics.get('rank_ic', 0) or 0
                _icm = e.metrics.get('ic_mean', 0) or 0
                _iri = e.metrics.get('ic_ir', 0) or 0
                _shr = e.metrics.get('sharpe', 0) or 0
                _tur = e.metrics.get('turnover', 0) or 0
                logger.info(f"  [{i:2}] {_ric:>8.4f} {_icm:>8.4f} "
                      f"{_iri:>6.1f} {_shr:>7.2f} "
                      f"{_tur:>5.0%}{cp_str} "
                      f"{e.operator_family:<16} {e.expression[:50]}")

        logger.info(f"  F_zoo 已持久化到: {self.db_path} ({len(self.zoo)} 个因子)")
        logger.info(f"{'='*68}")

        # ── YAML 候选因子导出 ──
        self._export_candidates_yaml()


    def _export_candidates_yaml(self) -> None:
        """将 top 因子导出为 YAML 文件，供在线系统消费。"""
        import yaml
        from datetime import date
        from pathlib import Path

        today = date.today().isoformat()
        out_dir = Path("output") / "candidates" / today
        out_dir.mkdir(parents=True, exist_ok=True)

        # 获取 top 因子
        best = self.zoo.get_top_by_dimension("effectiveness", k=50)
        if not best:
            logger.info("[YAML Export] No factors to export")
            return

        entries = []
        for e in best:
            metrics = e.metrics or {}
            ric = metrics.get("rank_ic", 0) or 0
            icm = metrics.get("ic_mean", 0) or 0
            iri = metrics.get("ic_ir", 0) or 0
            shr = metrics.get("sharpe", 0) or 0
            tur = metrics.get("turnover", 0) or 0
            entries.append({
                "expression": e.expression,
                "normalized_expr": re.sub(r"\s+", "", e.expression).lower(),
                "family": e.operator_family or "unknown",
                "operators": list(getattr(e, "operators", set()) or set()),
                "fields": list(getattr(e, "fields", set()) or set()),
                "pool": e.stock_pool or "hs300",
                "horizon": getattr(e, "holding_period", 5) or 5,
                "rank_ic": round(float(ric), 6),
                "ic_mean": round(float(icm), 6),
                "ic_ir": round(float(iri), 4),
                "sharpe": round(float(shr), 4),
                "turnover": round(float(tur), 4),
                "source_theme": "continuous_search",
            })

        # 按家族分组写入
        from collections import defaultdict
        family_groups = defaultdict(list)
        for entry in entries:
            family_groups[entry["family"]].append(entry)

        for family, factors in family_groups.items():
            safe_fam = re.sub(r"[^\w\-]", "_", family)
            filepath = out_dir / f"cs_{safe_fam}.yaml"
            with open(filepath, "w", encoding="utf-8") as fh:
                yaml.dump(
                    {"groups": [{"name": f"continuous_search_{family}", "factors": factors}]},
                    fh,
                    default_flow_style=False,
                    allow_unicode=True,
                    sort_keys=False,
                )

        # 总览
        all_path = out_dir / "cs_all_factors.yaml"
        entries.sort(key=lambda x: -abs(x["rank_ic"]))
        with open(all_path, "w", encoding="utf-8") as fh:
            yaml.dump(entries, fh, default_flow_style=False, allow_unicode=True)

        logger.info(
            "[YAML Export] ContinuousSearch: %d factors exported to %s",
            len(entries), out_dir,
        )



def main():
    # v3.0: 配置日志，确保 INFO 级输出可见 (修复 python -m 调用无输出)
    from qsearch.core.logging import setup_logging
    setup_logging()
    logger.warning("[DEPRECATED] Use `python -m qsearch.pipeline.runner --mode ...` instead")
    parser = argparse.ArgumentParser(description="持续因子挖掘 (长时间运行)")
    parser.add_argument("--llm", choices=["mock", "deepseek", "openai", "minmax", "kimi"], default="deepseek",
                        help="LLM 客户端类型")
    parser.add_argument("--target-iters", type=int, default=2000,
                        help="目标总迭代次数")
    parser.add_argument("--max-hours", type=float, default=24,
                        help="运行时长上限 (小时)")
    parser.add_argument("--db", type=str, default="data/alpha_zoo.db",
                        help="F_zoo 数据库路径")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                        help="检查点目录")
    parser.add_argument("--budget", type=int, default=5,
                        help="每轮 MCTS 预算")
    parser.add_argument("--max-iter-per-search", type=int, default=50,
                        help="每轮 MCTS 最大迭代次数")
    parser.add_argument("--family-max", type=int, default=30,
                        help="每个算子家族最大因子数")
    parser.add_argument("--universe", default="small_scale",
                        help="默认股票池 (create_evaluator)")
    parser.add_argument("--start", dest="start_date", default="2024-01-01")
    parser.add_argument("--end", dest="end_date", default=date.today().isoformat())
    parser.add_argument("--mock", action="store_true",
                        help="使用模拟数据")
    parser.add_argument("--enable-diff-optimize", action="store_true",
                        help="MCTS 内嵌 DiffSearch 梯度精调")
    parser.add_argument("--diff-search-iters", type=int, default=2000,
                        help="DiffSearch 高温搜索迭代数 (默认 2000)")
    parser.add_argument("--diff-harden-iters", type=int, default=1500,
                        help="DiffSearch 退火硬化迭代数 (默认 1500)")
    parser.add_argument("--tree-save-iter-interval", type=int, default=10,
                        help="搜索中每隔 N 次迭代保存树快照 (默认 10, 0=禁用 intra-search)")
    parser.add_argument("--tree-keep-versions", type=int, default=3,
                        help="保留最近 N 个树版本 (默认 3)")
    parser.add_argument("--parallel", action="store_true",
                        help="使用并行搜索 (多 worker 同时运行)")
    parser.add_argument("--workers", type=int, default=4,
                        help="并行 worker 数 (仅在 --parallel 下生效)")
    parser.add_argument("--fresh", action="store_true",
                        help="忽略旧检查点，从头开始 (清除 search_state.json)")
    args = parser.parse_args()

    # ── --fresh: 清除旧检查点
    if args.fresh:
        from pathlib import Path
        cp = Path(args.checkpoint_dir) / "search_state.json"
        if cp.exists():
            cp.unlink()
            logger.info(f"[Fresh] 已删除旧检查点: {cp}")

    # ── 创建组件 ──
    evaluator, data_label = create_evaluator(
        universe=args.universe,
        start_date=args.start_date,
        end_date=args.end_date,
        holding_period=5,
        use_mock=args.mock,
    )
    llm = create_llm(args.llm)
    zoo = AlphaZoo(args.db)

    logger.info(f"  数据: {data_label}")
    logger.info(f"  LLM:  {llm.__class__.__name__}")
    logger.info(f"  Zoo:  {args.db} (已有 {len(zoo)} 个因子)")

    # ── 持续搜索 ──
    if args.parallel:
        from qsearch.engine._parallel_search import (
            ParallelContinuousSearch,
            make_evaluator_factory,
        )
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
    else:
        cs = ContinuousSearch(
            zoo=zoo,
            evaluator=evaluator,
            llm=llm,
            db_path=args.db,
            checkpoint_dir=args.checkpoint_dir,
            target_iterations=args.target_iters,
            max_hours=args.max_hours,
            budget_per_search=args.budget,
            max_iter_per_search=args.max_iter_per_search,
            family_max=args.family_max,
            tree_keep_versions=args.tree_keep_versions,
            tree_save_iter_interval=args.tree_save_iter_interval,
            enable_diff_optimize=args.enable_diff_optimize,
            diff_search_iters=args.diff_search_iters,
            diff_harden_iters=args.diff_harden_iters,
        )
        cs.run()

    # 清理
    zoo.close()


if __name__ == "__main__":
    main()

# ──────────────────────────────────────────────
# 后台探针心跳 (检测长时间无日志输出时的卡住位置)
# ──────────────────────────────────────────────
import threading as _heartbeat_threading

_HEARTBEAT_INTERVAL = 30  # seconds

class _HeartbeatProbe:
    """Periodic heartbeat to detect stalls in any part of the search loop.

    Logs every _HEARTBEAT_INTERVAL seconds with current iteration count,
    so even if a single evaluate_node() call takes 55 minutes, we see it.
    Starts automatically when _start() is called; stop with _stop().
    """

    def __init__(self, state_ref, logger):
        self._state_ref = state_ref
        self._logger = logger
        self._timer = None
        self._running = False

    def _start(self, label="ContinuousSearch"):
        self._label = label
        self._running = True
        self._tick()

    def _tick(self):
        if not self._running:
            return
        try:
            state = self._state_ref()
            if state is not None:
                self._logger.info(
                    f"[Probe] {self._label} alive — "
                    f"iterations={state.iterations} searches={state.searches_completed} "
                    f"round={getattr(state, '_round', '?')} "
                    f"elapsed={getattr(state, 'elapsed_hours', 0):.1f}h"
                )
            else:
                self._logger.info(f"[Probe] {self._label} alive (state=None)")
        except Exception as e:
            self._logger.warning(f"[Probe] heartbeat error: {e}")
        self._timer = _heartbeat_threading.Timer(_HEARTBEAT_INTERVAL, self._tick)
        self._timer.daemon = True
        self._timer.start()

    def _stop(self):
        self._running = False
        if self._timer:
            self._timer.cancel()
            self._timer = None
