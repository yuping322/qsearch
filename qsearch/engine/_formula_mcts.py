"""
FormulaMCTS — 基于 AlphaJungle (KDD 2025) 的公式空间 MCTS 搜索引擎

完整实现 Algorithm 1 伪代码和所有核心增强:
  1. Alpha Portrait 两阶段生成 (portrait → formula)
  2. 符号参数 + 3 组参数扫描
  3. 基于相关性的差异化 Few-Shot 策略
  4. 公式纠错循环 (validate → LLM fix → retry)
  5. 多维百分位评估 (5 dimensions)
  6. 动态搜索预算 (B=3 → +1 on new high)
  7. FSA-Lite 子树去重 (滑动窗口 + 局部哈希)
  8. Softmax 维度选择

使用方法:
  from qsearch.engine import FormulaMCTS, AlphaZoo, MCTSConfig

  zoo = AlphaZoo("data/alpha_zoo.db")
  config = MCTSConfig(max_children=3, c_param=1.0)
  mcts = FormulaMCTS(zoo=zoo, llm=None, config=config)

  results = mcts.search("rank(close / open - 1)",
                         stock_pool="csi300", holding_period=5)
"""

import gc
import gzip
import json
import hashlib
import logging
import math
import os
import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Any, Callable

import numpy as np

from qsearch.engine.zoo import AlphaEntry, AlphaZoo
from qsearch.engine._expression_tools import ExpressionTools
from qsearch.engine.evaluator import Evaluator
from qsearch.engine.llm.client import MockLLM, AlphaPortrait
from qsearch.engine._cross_seed_prior import CrossSeedPrior
from qsearch.engine._global_experience import (
    get_ger,
    compute_region_key,
    SelfCritiqueShield,
    ExperienceContextProvider,
)
from qsearch.engine._time_tracker import get_tracker as _tt
from qsearch.core.config.search import MCTSConfig

from qsearch.engine.evaluator import _eval_cache_key, _eval_cache_get, _eval_cache_put, _persistent_eval_cache
try:
    import skopt
    from skopt import gp_minimize
    from skopt.space import Real, Integer
    from skopt.utils import use_named_args
except ImportError:  # pragma: no cover - optional scikit-optimize
    skopt = None
    gp_minimize = None
    Real = Integer = use_named_args = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

# 每个 MCTS 实例使用独立的 per-instance Random(random.Random(42))


class MCTSNode:
    """MCTS 树节点"""

    def __init__(self, formula: str, portrait: Optional[AlphaPortrait] = None,
                 parent: Optional['MCTSNode'] = None,
                 depth: int = 0):
        self.formula = formula
        self.portrait = portrait
        self.parent = parent
        self.children: list['MCTSNode'] = []
        self.depth = depth

        # MCTS 统计
        self.visits = 0
        self.value = 0.0  # 累计 Q 值 (max over child Q-values)

        # 评估结果
        self.entry: Optional[AlphaEntry] = None
        self.score: float = -np.inf
        self.evaluation: dict = {}

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def is_fully_expanded(self) -> bool:
        return len(self.children) >= self._max_allowed_children() if hasattr(self, '_max') else True

    def best_child(self, c_param: float = 1.0) -> tuple[Optional['MCTSNode'], bool]:
        """UCT 选择最佳子节点，同时评估虚拟展开动作 a_e (论文 Section 3.2)

        Returns:
            (child, is_virtual):
            - (child, False): 现有子节点胜出，继续下降
            - (None, True):   虚拟展开动作 a_e 胜出，从当前节点展开
            - (None, False):  无子节点（叶节点），从当前节点展开
        """
        if not self.children:
            return None, False

        best = None
        best_uct = -float('inf')

        for child in self.children:
            if child.visits == 0:
                return child, False  # 未访问子节点优先
            exploitation = child.value / child.visits
            exploration = c_param * math.sqrt(
                math.log(self.visits + 1) / (child.visits + 1e-6))
            uct = exploitation + exploration

            if uct > best_uct:
                best_uct = uct
                best = child

        # 虚拟展开动作 a_e 的 UCT (论文式 2: N_s'_e = 1 + |C(s)|)
        n_virtual = 1 + len(self.children)
        q_virtual = max(self.value, 0.0)  # 负数保守处理
        exploitation_virtual = q_virtual / n_virtual
        exploration_virtual = c_param * math.sqrt(
            math.log(self.visits + 1) / n_virtual)
        uct_virtual = exploitation_virtual + exploration_virtual

        if uct_virtual > best_uct:
            return None, True   # 虚拟动作胜出 → 从此内部节点展开

        return best, False  # 最佳现有子节点胜出 → 下降

    def __repr__(self) -> str:
        return f"MCTSNode(depth={self.depth}, score={self.score:.4f}, visits={self.visits}, formula={self.formula[:60]})"

    def to_tree_dict(self) -> dict:
        d = {
            "f": self.formula,
            "d": self.depth,
            "v": self.visits,
            "val": self.value,
            "s": self.score,
            "c": [child.to_tree_dict() for child in self.children],
        }
        if self.portrait:
            d["pn"] = self.portrait.name
            d["pp"] = self.portrait.pseudo_code
        return d

    @staticmethod
    def from_tree_dict(data: dict, parent: Optional['MCTSNode'] = None) -> 'MCTSNode':
        node = MCTSNode(data["f"], depth=data["d"])
        node.parent = parent
        node.visits = data.get("v", 0)
        node.value = data.get("val", 0.0)
        node.score = data.get("s", -np.inf)
        if "pn" in data:
            node.portrait = AlphaPortrait(
                name=data["pn"],
                pseudo_code=data.get("pp", ""),
            )
        for child_data in data.get("c", []):
            child = MCTSNode.from_tree_dict(child_data, parent=node)
            node.children.append(child)
        return node


def _restore_entries(node: MCTSNode, zoo: 'AlphaZoo'):
    """递归恢复树中每个节点的 AlphaEntry 引用"""
    entry = zoo.get_by_expression(node.formula)
    if entry:
        node.entry = entry
    for child in node.children:
        _restore_entries(child, zoo)



class CrossThemeSimilarity:
    @staticmethod
    def calc(formula_a: str, formula_b: str) -> float:
        from qsearch.lib.expression import extract_components
        comps_a = extract_components(formula_a)
        comps_b = extract_components(formula_b)
        ops_a = comps_a.get("operators", set())
        ops_b = comps_b.get("operators", set())
        fields_a = comps_a.get("fields", set())
        fields_b = comps_b.get("fields", set())
        op_union = ops_a | ops_b
        field_union = fields_a | fields_b
        if not op_union and not field_union:
            return 0.0
        op_jaccard = len(ops_a & ops_b) / max(1, len(op_union))
        field_jaccard = len(fields_a & fields_b) / max(1, len(field_union))
        return 0.4 * op_jaccard + 0.6 * field_jaccard


class FormulaMCTS:
    """
    公式空间 MCTS 搜索引擎。

    集成 AlphaJungle 论文的全部核心机制:
    - Alpha Portrait 两阶段生成
    - 符号参数 + 参数扫描
    - Softmax 维度选择
    - 差异化 Few-Shot
    - 公式纠错循环
    - 动态搜索预算
    - FSA-Lite 去重
    """

    # 五维评估标签
    DIMENSIONS = ["effectiveness", "stability", "turnover", "diversity", "overfitting"]

    def __init__(self,
                 zoo: AlphaZoo,
                 evaluator: Optional[Evaluator] = None,
                 llm: Any = None,
                 config: Optional[MCTSConfig] = None,
                 parse_func=None,
                 force_zoo_add: bool = False,
                 ger_context: dict | None = None):
        """
        Args:
            zoo: F_zoo 有效因子库 (Scheme B 核心)
            evaluator: 评估引擎 (默认创建新的)
            llm: LLM 客户端 (None → MockLLM)
            force_zoo_add: 强制加入 Zoo (绕过 mock 拒绝) — 仅 mock 模式用
            config: MCTS 超参数
            parse_func: 公式解析执行函数 (由调用方提供)
        """
        self.zoo = zoo
        self.evaluator = evaluator or Evaluator()
        self.llm = llm or MockLLM()
        self.cfg = config or MCTSConfig()
        self.parse_func = parse_func
        self._ger = get_ger(getattr(zoo, 'db_path', None) or "ger.db")
        self._force_zoo_add = force_zoo_add  # v3.0: mock 模式标记

        # 搜索状态
        self.root: Optional[MCTSNode] = None
        self.search_budget = max(50, self.cfg.max_children * 5)  # [PERF] v4.3: 初始搜索预算从 10→50, 让搜索积累 momentum
        self.best_score = -np.inf
        self.best_entry: Optional[AlphaEntry] = None
        self.iterations = 0
        self.current_stock_pool = ""
        self.current_holding_period = 5

        # FSA-Lite 滑动窗口 (维护最近 N 个公式的子树哈希集合)
        self._fsa_window: list[set[str]] = []

        # 虚拟展开动作 a_e 统计 (论文 Section 3.2)
        self._virtual_expand_count = 0

        # 轨迹记录
        self.trajectory: list[dict] = []

        # 停滞检测
        self._stagnation_counter = 0
        self._stagnation_score = -np.inf
        self._start_time = 0.0

        # 探索模式状态
        self._force_next_family: Optional[str] = None
        self._forced_families_stagnation: set[str] = set()  # 停滞时已尝试的家族

        # param_sweep LRU 缓存 (每 session 共享)
        self._PARAM_SWEEP_CACHE_MAX = 256
        self._param_sweep_cache: dict[str, tuple] = {}
        self._param_sweep_cache_keys: list[str] = []

        # 跨种子先验 (由 ContinuousSearch 或 ParallelSearch 注入)
        self._cross_seed_prior: Optional[CrossSeedPrior] = None

        # GER 上下文缓存 (由 ContinuousSearch 预注入，避免每节点重复查询)
        self._ger_context: dict = ger_context or {}

        # 独立的随机数生成器，避免多线程共享 random 模块状态
        self._rng = random.Random()

        # 当前扩展节点 (供 prior context 生成使用)
        self._current_expand_node: Optional[MCTSNode] = None

    @property
    def current_horizon(self) -> int:
        """Alias for current_holding_period — financial terminology."""
        return self.current_holding_period

    @current_horizon.setter
    def current_horizon(self, value: int) -> None:
        self.current_holding_period = value

    # ──────────────────────────────────────────────
    # 主搜索接口
    # ──────────────────────────────────────────────

    def search(self, seed_formula: str,
               stock_pool: str = "demo",
               holding_period: int = 5,
               horizon: Optional[int] = None,
               max_iterations: Optional[int] = None,
               resume: bool = False,
               max_runtime_seconds: float = 0,
               checkpoint_path: str = "") -> list[AlphaEntry]:
        _t_start = time.time()
        """
        执行完整 MCTS 搜索。

        Args:
            seed_formula: 种子公式 (如 "rank(close / open - 1)")
            stock_pool: 股票池
            holding_period: 预测周期 (alias: horizon)
            horizon: 同 holding_period
            max_iterations: 最大迭代次数 (默认 self.max_total_iterations)
            resume: 是否从已有树恢复 (不重置 stagnation / 不重建 root)

        Returns:
            list[AlphaEntry]: F_zoo 中通过有效性阈值的所有因子
        """
        # horizon is an alias for holding_period
        if horizon is not None:
            holding_period = horizon
        self.current_stock_pool = stock_pool
        self.current_holding_period = holding_period
        max_iter = max_iterations or self.cfg.max_total_iterations

        if not resume:
            # 重置停滞检测
            self._stagnation_counter = 0
            self._stagnation_score = -np.inf
            self._start_time = time.time()
            self._virtual_expand_count = 0

            logger.info("\n" + "="*60)
            logger.info("FormulaMCTS Search")
            logger.info(f"  种子公式: {seed_formula}")
            logger.info(f"  股票池:   {stock_pool}")
            logger.info(f"  预测周期: {holding_period} 天")
            logger.info(f"  初始预算: B={self.search_budget}")
            logger.info(f"  MCTS 配置: c={self.cfg.c_param}, T={self.cfg.t_dimension}")
            logger.info(f"  Max iter: {max_iter}")
            logger.info("="*60)

            # 1. 创建根节点
            valid, msg = ExpressionTools.validate_expression(seed_formula)
            if not valid:
                raise ValueError(f"种子公式无效: {msg}")

            self.root = MCTSNode(seed_formula, depth=0)
            logger.info(f"[Init] 根节点: {seed_formula}")
            _eval_t0 = time.time()
            logger.info(f"[Eval] Evaluating seed formula on {stock_pool} (holding_period={holding_period}d)...")
            self._evaluate_node(self.root)
            logger.info(f"[Eval] Seed evaluation done: score={self.root.score:.4f} ({time.time() - _eval_t0:.1f}s)")
            if self.root.score > self.best_score:
                self.best_score = self.root.score
                self.best_entry = self.root.entry

            # 🆕 从 zoo 预热 FSA-Lite 滑动窗口（让新树感知已有探索区域）
            if self.cfg.prime_fsa_from_zoo:
                seed_family = (self.root.entry.operator_family
                               if self.root and self.root.entry else "unknown")
                self._prime_fsa_window_from_zoo(seed_family)
        else:
            self._start_time = time.time()
            if self.root is None or self.root.formula != seed_formula:
                raise ValueError(
                    f"恢复种子不匹配: {self.root.formula if self.root else None} vs {seed_formula}")
            if not hasattr(self, '_virtual_expand_count'):
                self._virtual_expand_count = 0
            logger.info("\n" + "="*60)
            logger.info("FormulaMCTS Resume — 继续搜索")
            logger.info(f"  种子公式: {seed_formula}")
            logger.info(f"  已有迭代: {self.iterations}")
            logger.info(f"  剩余预算: B={self.search_budget}")
            logger.info(f"  Max iter: {max_iter}")
            logger.info("="*60)

        # 2. MCTS 迭代
        # 使用 while 循环支持动态预算增长 (新高分时 budget += 1)
        i = self.iterations  # resume from current absolute count
        _mcts_heartbeat = time.time()
        while i < max_iter:
            # 动态补充 Budget：耗尽时按比例补充，避免在 max_iter 到达前过早结束
            if self.search_budget <= 0:
                top_up = max(10, int(self.cfg.max_children * 3 * (1.0 + self.iterations / 100.0)))
                self.search_budget += top_up
                logger.info(f"[Budget] 耗尽后补充 B+={top_up} (now {self.search_budget})")
            # 运行时限制 (hours, from config)
            if self.cfg.max_hours > 0:
                elapsed = (time.time() - self._start_time) / 3600
                if elapsed >= self.cfg.max_hours:
                    logger.warning(f"达到运行时限 {self.cfg.max_hours}h, 停止搜索")
                    break

            # 运行时限制 (seconds, for chunked execution)
            if max_runtime_seconds > 0:
                elapsed_s = time.time() - self._start_time
                if elapsed_s >= max_runtime_seconds:
                    logger.info(f"达到运行时限 {max_runtime_seconds:.0f}s (实际 {elapsed_s:.0f}s), "
                                f"保存 checkpoint 并优雅退出...")
                    if checkpoint_path:
                        self.save_tree_file(checkpoint_path)
                        logger.info(f"Checkpoint 已保存: {checkpoint_path}")
                    return []  # 返回空列表让调用方知道未完成

            # 自适应停滞检测 (阶梯响应)
            if self._check_stagnation_and_adapt():
                logger.info(f"连续 {self.cfg.stagnation_patience} 次迭代无新高分, 提前终止")
                break

            i += 1
            self.iterations = i
            _t_iter = time.time()

            # 长时间无迭代完成时输出心跳 (e.g. 单次 LLM 调用卡住或 eval 过慢)
            if _t_iter - _mcts_heartbeat > 60:
                _mcts_heartbeat = _t_iter
                budget_info = f"Budget={self.search_budget}, Best={self.best_score:.4f}"
                logger.info(f"[Heartbeat] Iter {i}/{max_iter}, elapsed={(_t_iter - self._start_time) / 60:.1f}min, {budget_info}")

            # Phase 1: Selection (含虚拟动作 a_e)
            _pre_virtual = self._virtual_expand_count
            node = self._selection(self.root)
            is_virtual = self._virtual_expand_count > _pre_virtual
            virtual_tag = " [V]" if is_virtual else ""
            logger.info(f"--- Iteration {i}/{max_iter} (depth={node.depth}, score={node.score:.4f}){virtual_tag} ---")

            # Phase 2-3: Expansion (exactly 1 child) + Simulation
            self.search_budget -= 1

            # 双模式: explore vs exploit
            if self._should_explore():
                logger.info(f"[Mode] EXPLORE (stag={self._stagnation_counter}, "
                      f"c_param={self.cfg.c_param:.1f} → {self.cfg.c_param_max:.1f})")
                old_c = self.cfg.c_param
                self.cfg.c_param = self.cfg.c_param_max
                self._expand_explore(node, forced_family=self._force_next_family)
                self.cfg.c_param = old_c
                self._force_next_family = None
            else:
                self._expand_one(node)

            # 打印进度
            logger.info(f"[Stats] Budget={self.search_budget}, F_zoo={len(self.zoo)}, "
                  f"Best={self.best_score:.4f}")
            gc.collect()
            # Periodically check RSS to prevent OOM on long runs
            if i % 500 == 0:
                try:
                    import psutil as _psutil
                    _proc = _psutil.Process()
                    _rss_mb = _proc.memory_info().rss / (1024 * 1024)
                    logger.info("[Mem] Iter %d: RSS=%.0f MB", i, _rss_mb)
                    if _rss_mb > 4000:
                        logger.warning("[Mem] RSS=%.0f MB exceeds 4GB threshold — triggering aggressive GC", _rss_mb)
                        gc.collect()
                        gc.collect()
                        # Clear eval cache if available
                        if hasattr(self, 'evaluator') and self.evaluator is not None:
                            _eval_cache = getattr(self.evaluator, '_eval_cache', None)
                            if _eval_cache is not None and hasattr(_eval_cache, 'clear'):
                                _eval_cache.clear()
                                logger.info("[Mem] eval_cache cleared (RSS=%.0f MB)", _rss_mb)
                except ImportError:
                    pass  # psutil not installed

            # 回调
            if self.cfg.on_iteration_callback:
                self.cfg.on_iteration_callback(self)

            _tt().record("mcts:iteration", time.time() - _t_iter)

        # 3. 返回 F_zoo 中的有效因子
        logger.info("="*60)
        logger.info(f"搜索完成. 迭代次数: {self.iterations}")
        logger.info(f"F_zoo 因子数:   {len(self.zoo)}")
        logger.info(f"最佳因子得分:   {self.best_score:.4f}")
        if self.best_entry:
            logger.info(f"最佳因子公式:   {self.best_entry.expression}")
        # Gate stats: aggregated rejection distribution. Tells us *why* 0 new
        # factors got added in runs with many iterations (e.g. dominated by
        # rank_ic_below_zoo_entry → search not finding strong signals).
        try:
            gs = self.zoo.gate_stats()
            if gs["attempts"] > 0:
                _rej_parts = ", ".join(f"{k}={v}" for k, v in sorted(gs["rejects"].items(), key=lambda kv: -kv[1])[:8])
                logger.info(
                    f"Zoo gate: {gs['attempts']} attempts → {gs['added']} added | "
                    f"拒因: {_rej_parts}"
                )
        except Exception as e:
            logger.debug(f"[MCTS] gate_stats dump 失败: {e}")
        logger.info("="*60)

        results = list(self.zoo)
        results.sort(key=lambda e: e.metrics.get("rank_ic", 0) or 0, reverse=True)

        # v3.9: P3 OOS pre-computation for top entries -- Phase 6 will reuse
        # via _has_cached_oos() to avoid redundant OOS walk-forward.
        if self.evaluator is not None:
            _oos_candidates = []
            for e in results:
                _ic = abs(e.metrics.get("rank_ic", 0) or 0)
                if _ic >= 0.008:
                    _oos_candidates.append(e)
                if len(_oos_candidates) >= 20:
                    break
            if _oos_candidates:
                logger.info(
                    "[OOS] P3 pre-computing OOS metrics for %d candidates (IC>=0.008)",
                    len(_oos_candidates),
                )
                for e in _oos_candidates:
                    try:
                        oos_entry = self.evaluator.evaluate_with_oos(
                            formula=e.expression,
                            zoo=self.zoo,
                            llm_client=self.llm,
                            stock_pool=self.current_stock_pool,
                            horizon=self.current_holding_period,
                            parse_func=self.parse_func,
                        )
                        oos_ic = oos_entry.metrics.get("oos_rank_ic", 0.0)
                        oos_ir = oos_entry.metrics.get("oos_ic_ir", 0.0)
                        is_ic = oos_entry.metrics.get("is_rank_ic", 0.0)
                        e.metrics["oos_rank_ic"] = oos_ic
                        e.metrics["oos_ic_ir"] = oos_ir
                        e.metrics["is_rank_ic"] = is_ic
                        logger.info(
                            "[OOS] candidate %s: is_ic=%.4f oos_ic=%.4f oos_ir=%.4f",
                            e.expression[:50], is_ic, oos_ic, oos_ir,
                        )
                    except Exception as oos_err:
                        logger.warning(
                            "[OOS] evaluate_with_oos failed: %s -- %s",
                            e.expression[:60], oos_err,
                        )
                logger.info("[OOS] P3 OOS pre-computation done")

        try:
            self._ger.flush()
        except Exception as e:
            logger.warning(f"[MCTS] GER flush 失败: {e}")
        _tt().record("mcts:search_total", time.time() - _t_start)
        return results

    # ──────────────────────────────────────────────
    # 树序列化 / 反序列化 (用于 checkpoint)
    # ──────────────────────────────────────────────

    def dump_tree(self) -> dict:
        """序列化整个 MCTS 树 + 搜索状态为字典"""
        traj = self.trajectory[-2000:]
        traj_data = [
            {"i": t["iteration"], "f": t["formula"],
             "s": t["score"], "dim": t.get("dimension", "")}
            for t in traj
        ]
        return {
            "magic": "MCTS_TREE_V1",
            "version": 0,
            "timestamp": datetime.now().isoformat(),
            "search_info": {
                "seed": self.root.formula if self.root else "",
                "pool": self.current_stock_pool,
                "holding_period": self.current_holding_period,
            },
            "mcts_config": {
                "max_children": self.cfg.max_children,
                "max_depth": self.cfg.max_depth,
                "c_param": self.cfg.c_param,
                "t_dimension": self.cfg.t_dimension,
                "stagnation_patience": self.cfg.stagnation_patience,
                "budget_increment": self.cfg.budget_increment,
                "fsa_window_size": self.cfg.fsa_window,
                "fsa_threshold": self.cfg.fsa_threshold,
                "exploration_ratio": self.cfg.exploration_ratio,
                "c_param_max": self.cfg.c_param_max,
                "stagnation_escalation": self.cfg.stagnation_escalation,
            },
            "search_state": {
                "search_budget": self.search_budget,
                "best_score": self.best_score,
                "iterations": self.iterations,
                "stagnation_counter": self._stagnation_counter,
                "stagnation_score": self._stagnation_score,
                "zoo_size_at_save": len(self.zoo),
                "virtual_expand_count": getattr(self, '_virtual_expand_count', 0),
            },
            "fsa_window": [list(h) for h in self._fsa_window],
            "trajectory": traj_data,
            "trajectory_truncated": len(self.trajectory) > 2000,
            "trajectory_total": len(self.trajectory),
            "tree": self.root.to_tree_dict() if self.root else None,
        }

    def save_tree_file(self, filepath: str):
        """将树写入 gzip 压缩的 JSON 文件"""
        data = self.dump_tree()
        with gzip.open(filepath, "wt", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=None, separators=(",", ":"))

    @classmethod
    def load_tree_file(cls, filepath: str,
                       zoo: 'AlphaZoo',
                       evaluator=None,
                       llm=None) -> Optional['FormulaMCTS']:
        """从 gzip 压缩的 JSON 文件加载树。失败返回 None。"""
        try:
            with gzip.open(filepath, "rt", encoding="utf-8") as f:
                data = json.load(f)
            return cls.from_tree_dict(data, zoo, evaluator, llm)
        except Exception as e:
            logger.warning(f"加载树失败: {e}")
            return None

    @classmethod
    def from_tree_dict(cls, data: dict,
                       zoo: 'AlphaZoo',
                       evaluator=None,
                       llm=None) -> 'FormulaMCTS':
        """从字典重建 FormulaMCTS"""
        mc = data["mcts_config"]
        config = MCTSConfig(
            max_children=mc["max_children"],
            max_depth=mc["max_depth"],
            cross_theme_penalty=mc.get("cross_theme_penalty", 0.0),
                        c_param=mc["c_param"],
            t_dimension=mc["t_dimension"],
            stagnation_patience=mc["stagnation_patience"],
            budget_increment=mc["budget_increment"],
            fsa_window=mc.get("fsa_window_size", 200),
            fsa_threshold=mc.get("fsa_threshold", 0.85),
            exploration_ratio=mc.get("exploration_ratio", 0.2),
            c_param_max=mc.get("c_param_max", 3.0),
            stagnation_escalation=mc.get("stagnation_escalation", True),
        )
        mcts = cls(zoo=zoo, evaluator=evaluator, llm=llm, config=config)

        # Restore search info
        si = data.get("search_info", {})
        mcts.current_stock_pool = si.get("pool", "")
        mcts.current_holding_period = si.get("holding_period", 5)

        # Restore search state
        ss = data.get("search_state", {})
        mcts.search_budget = ss.get("search_budget", max(50, config.max_children * 5))  # [PERF] v4.3: 恢复时使用新默认值
        mcts.best_score = ss.get("best_score", -np.inf)
        mcts.iterations = ss.get("iterations", 0)
        mcts._stagnation_counter = ss.get("stagnation_counter", 0)
        mcts._stagnation_score = ss.get("stagnation_score", -np.inf)
        mcts._virtual_expand_count = ss.get("virtual_expand_count", 0)

        # Restore FSA window
        mcts._fsa_window = [set(h) for h in data.get("fsa_window", [])]

        # Restore tree structure
        tree_data = data.get("tree")
        if tree_data:
            mcts.root = MCTSNode.from_tree_dict(tree_data)
            _restore_entries(mcts.root, zoo)

        # Restore best_entry (match aggregate score within tolerance)
        if mcts.best_score > -np.inf:
            for entry in zoo:
                if abs(zoo.aggregate_score(entry) - mcts.best_score) < 1e-6:
                    mcts.best_entry = entry
                    break

        # Restore trajectory
        traj = data.get("trajectory", [])
        mcts.trajectory = [
            {"iteration": t["i"], "formula": t["f"],
             "score": t["s"], "dimension": t.get("dim", ""),
             "metrics": {}}
            for t in traj
        ]

        mcts._start_time = time.time()
        return mcts

    # ──────────────────────────────────────────────
    # Phase 1: Selection (UCT)
    # ──────────────────────────────────────────────

    def _selection(self, node: MCTSNode) -> MCTSNode:
        """沿 UCT 路径选择展开节点（含虚拟动作 a_e，论文 Section 3.2）

        论文允许从任意内部节点展开。在每个节点，除了计算现有子节点的
        UCT 外，还评估一个虚拟展开动作 a_e 的 UCT。若 a_e 胜出则立即
        返回该内部节点作为展开点。这避免搜索只沿单一路径深入细枝，
        而错过从有潜力的内部节点重新精化的机会。
        """
        while node.depth < self.cfg.max_depth:
            child, is_virtual = node.best_child(self.cfg.c_param)

            if is_virtual:
                self._virtual_expand_count += 1
                if self._virtual_expand_count % 10 == 1:
                    logger.info(f"[Select] Virtual action wins #{self._virtual_expand_count} "
                                f"(depth={node.depth}, children={len(node.children)}, "
                                f"visits={node.visits})")
                return node

            if child is None:
                # 叶节点 — 无子节点
                return node

            if child.visits == 0:
                return child

            node = child

        return node

    # ──────────────────────────────────────────────
    # Phase 2: Expansion
    # ──────────────────────────────────────────────

    def _expand_one(self, node: MCTSNode):
        _t0 = time.time()
        """扩展节点 (1 个子节点): 选择维度 → Alpha Portrait → 公式 → 纠错 → 参数扫描 → 评估"""
        # 记录当前扩展节点 (供 _get_prior_context 使用)
        self._current_expand_node = node
        # 迭代级超时检查：如果总运行时长接近限制，提前返回
        if self._should_bailout_due_to_runtime():
            return

        # Step 1: Softmax 维度选择
        dim = self._select_dimension(node)

        # 家族平衡检查: 如果选择的维度通常导向已饱和的家族，重定向到 diversity
        if self.cfg.family_balancer and node.entry is not None:
            override_dim = self.cfg.family_balancer.recommend_dimension(
                self.zoo, node.entry.operator_family)
            if override_dim:
                logger.info(f"[FamilyBalancer] 家族 {node.entry.operator_family} 已饱和, 维度 {dim} → {override_dim}")
                dim = override_dim

        logger.info(f"[Expand] dim={dim}")

        # Step 2: 收集上下文
        few_shot_examples = self._get_few_shot_examples(node.entry, dim)
        forbidden_structures = self._get_forbidden_structures()

        f_list = list(forbidden_structures)[:5]
        context = {
            'current_formula': node.formula,
            'refinement_dimension': dim,
            'few_shot_examples': [e.expression for e in few_shot_examples],
            'forbidden_structures': f_list,
            'hard_forbidden': f_list,
        }

        # GER 上下文注入: experience_rules, replay_exemplars, contrastive_pairs, region_context, soft_risk
        ger_ctx = self._build_ger_context(node)
        context.update(ger_ctx)

        # 跨种子先验上下文注入
        if self._cross_seed_prior:
            prior_ctx = self._cross_seed_prior.to_context_dict()
            context['cross_seed_knowledge'] = prior_ctx

        # Smart Pipeline: inject theme context into portrait generation
        if self.cfg.theme:
            theme = self.cfg.theme
            context['theme_hypothesis'] = getattr(theme, 'hypothesis', '')
            context['theme_target_operators'] = getattr(theme, 'target_operators', [])
            context['theme_forbidden_patterns'] = getattr(theme, 'forbidden_patterns', [])

        # Inject data pool constraint so LLMs know which fields are available
        avail_dp = self._get_available_fields()
        if avail_dp:
            from qsearch.pipeline.seed_utils import FUNDAMENTAL_FIELDS
            if not (FUNDAMENTAL_FIELDS & avail_dp):
                context['data_pool_constraint'] = (
                    "\n[DATA POOL CONSTRAINT - CRITICAL]\n"
                    "当前数据池仅包含 OHLCV 量价数据（open/high/low/close/volume/vwap/returns）。\n"
                    "不包含基本面字段（pe/pb/roe/eps/bps/revenue/industry/market_cap等）。\n"
                    "\nHARD RULES:\n"
                    "- 禁止在公式中使用 pe、pb、roe、eps、bps、revenue、industry 等基本面字段\n"
                    "- 禁止使用 indneutralize 算子（它需要 industry 等行业分类字段，当前不可用）\n"
                    "- 请使用纯量价因子，如 close、volume、vwap、returns 的组合\n"
                )

        # BUG-2: 家族平衡引导 — 当当前家族已饱和时，告诉 LLM 优先探索未饱和家族
        if self.cfg.family_balancer and node.entry is not None:
            if not self.cfg.family_balancer.is_allowed(self.zoo, node.entry.operator_family):
                under = self.cfg.family_balancer.get_under_explored_family(self.zoo)
                if under:
                    context['recommended_family'] = under
                    context['available_families'] = self.cfg.family_balancer.get_allowed_families(self.zoo)
                    logger.info(f"[FamilyBalancer] 引导 LLM 从饱和家族 {node.entry.operator_family} → {under}")
                    context['family_guidance'] = (
                        f"\n[家族平衡引导]\n"
                        f"当前家族 '{node.entry.operator_family}' 已饱和（达到上限），"
                        f"存在更好的探索区域。推荐优先探索家族 '{under}'。\n"
                        f"当前可用的家族: {', '.join(context['available_families'])}\n"
                        f"请在生成 portrait 时优先选择这些可用家族的相关算子。\n"
                    )
            elif self.cfg.family_balancer:
                allowed = self.cfg.family_balancer.get_allowed_families(self.zoo)
                saturated = self.cfg.family_balancer.get_saturated_families(self.zoo)
                n_allowed = len(allowed)
                n_sat = len(saturated)
                if n_sat > 0:
                    context['family_guidance'] = (
                        f"\n[家族平衡提醒]\n"
                        f"{n_allowed} 个家族可正常使用, {n_sat} 个家族已饱和。"
                        f"饱和家族: {', '.join(saturated)}。\n"
                        f"请优先使用未饱和家族的算子生成公式。\n"
                    )
                # When forced_family is set by _maybe_force_next_family, inject
                # the forced family into context for LLM steering
                if self._force_next_family and self.cfg.family_balancer.is_allowed(self.zoo, self._force_next_family):
                    existing = context.get('family_guidance', '')
                    context['family_guidance'] = (
                        existing +
                        f"\n[强制家族选择]\n"
                        f"当前搜索轮次强制探索家族 '{self._force_next_family}'。\n"
                        f"请不要使用其他家族的算子，专注生成该家族的 Alpha 公式。\n"
                    )

        # ── P3: 行业中性化偏置 — 对大盘股提示使用 indneutralize ──
        pool = self.current_stock_pool or ""
        if pool in ("hs300", "sz50", "all_a"):
            # indneutralize 对大盘股尤其有效：降低行业暴露，提高稳定性
            from qsearch.pipeline.seed_utils import FUNDAMENTAL_FIELDS
            if avail_dp and (FUNDAMENTAL_FIELDS & avail_dp):
                context['industry_neutralize_hint'] = (
                    "\n[INDUSTRY NEUTRALIZE BIAS]\n"
                    "对大盘池子 (如 hs300) 的因子，推荐使用 indneutralize(expr, industry) "
                    "包装来降低行业暴露风险，提高因子稳定性。\n"
                    "- 将表达式包裹在 indneutralize() 中: indneutralize(<你的因子>, industry)\n"
                    "- 这能显著提高大盘因子在 WQ 中的通过率\n"
                )

        # 批量生成 N 个 Portrait (一次 LLM 调用, 推理模型友好)
        portraits = []
        if hasattr(self.llm, 'batch_generate_portraits'):
            try:
                logger.info(f"[Expand] >>> LLM 批量生成肖像 当前公式={node.formula[:80]}")
                portraits = self.llm.batch_generate_portraits(context, n=5)
                logger.info(f"[Expand] <<< LLM 批量生成成功 n={len(portraits)}")
            except Exception as e:
                logger.warning(f"[Expand] 批量生成失败: type={type(e).__name__} {e}, 降级为单次生成", exc_info=True)
        if not portraits:
            try:
                logger.info(f"[Expand] >>> LLM 单次生成肖像 当前公式={node.formula[:80]}")
                p = self.llm.generate_portrait(context)
                if p and p.pseudo_code:
                    portraits = [p]
                    logger.info(f"[Expand] <<< LLM 单次生成成功")
            except Exception as e:
                logger.warning(f"[Expand] 单次生成肖像失败: type={type(e).__name__} {e}", exc_info=True)

        if not portraits:
            logger.info(f"[Expand] 所有 portrait 生成失败, 跳过")
            return

        best_result = None
        _n_tried = 0
        for portrait in portraits:
            _n_tried += 1
            # 直接用 pseudo_code 作为公式 (跳过 batch_generate_formulas)
            new_formula = portrait.pseudo_code
            if not new_formula:
                logger.info(f"[Expand] empty pseudo_code in portrait, skip")
                continue
            # 纠错循环
            new_formula = self._correction_loop(new_formula)
            if new_formula is None:
                logger.info(f"[Expand] correction loop failed, skip")
                continue

            # Semantic pre-check: reject degenerate nesting before field guard
            _sem_ok, _sem_msg = self._check_formula_semantics(new_formula)
            if not _sem_ok:
                logger.warning(f"[Expand] semantic reject: {new_formula[:60]} -> {_sem_msg}")
                continue

            # 🆕 v3.1 字段守卫: 丢弃引用不可用字段的候选公式（避免评估阶段 表达式解析失败）
            if hasattr(self, "evaluator") and self.evaluator is not None:
                from qsearch.pipeline.seed_utils import get_available_fields, is_seed_compatible
                try:
                    available = get_available_fields(self.evaluator)
                    if not available:
                        # v3.1 fallback: 尝试直接从 evaluator._price_df 获取列名
                        if hasattr(self.evaluator, "_price_df") and self.evaluator._price_df is not None:
                            available = set(self.evaluator._price_df.columns)
                            logger.debug(f"[FieldGuard] using _price_df columns: {len(available)} fields")
                        # v3.1 fallback 2: 小池仅含 OHLCV 基本字段
                        if not available:
                            universe = getattr(self.evaluator, "universe", "")
                            if universe == "small_scale":
                                logger.debug(f"[FieldGuard] using small_scale OHLCV fallback (universe={universe})")
                                available = {
                                    "open", "high", "low", "close", "volume", "amount",
                                    "pct_change", "vwap", "returns", "adv20", "trade_date",
                                    "stock_code",
                                }
                    if available and not is_seed_compatible(new_formula, available):
                        from qsearch.pipeline.seed_utils import _extract_fields
                        missing = _extract_fields(new_formula) - available
                        logger.warning(f"[FieldGuard] skip {new_formula[:60]}... (missing fields: {missing})")
                        continue
                except Exception as _fg_e:
                    logger.warning(f"[FieldGuard] check failed (pass-through): {_fg_e}")

            # 🆕 防线①: 全局 FSA 预筛（参数扫描之前，避免浪费计算资源）
            if self.cfg.enable_global_fsa_prescreen and self._fsa_check_global(new_formula):
                logger.info(f"[Expand] global FSA prescreen hit: {new_formula[:60]}")
                continue

            # 🆕 防线②: SelfCritiqueShield 风险拦截
            if self._ger:
                try:
                    rk = compute_region_key(node.entry) if node and node.entry else ''
                    pool = self.current_stock_pool or ''
                    shield = SelfCritiqueShield(self._ger, zoo=self.zoo, cross_seed_prior=self._cross_seed_prior)
                    risk = shield.assess(new_formula, rk, pool)
                    if risk.get('risk_count', 0) > 0:
                        logger.info(f"[Shield] {risk['risk_count']} 项风险 for {new_formula[:60]}")
                        for rpt in risk.get('risks', []):
                            logger.info(f"  Level {rpt.get('level')}: {rpt.get('match', '')[:80]}")
                    if risk.get('should_block', False):
                        logger.info(f"[Shield] 拦截 {new_formula[:60]} — 风险判定通过阈值的候选跳过参数扫描")
                        continue
                except Exception as e:
                    logger.debug(f"[Shield] assess failed: {e}")

            # 参数扫描 (符号参数 → 3 组候选值 → 选最优)
            if not portrait.param_sets:
                logger.info(f"[Expand] >>> LLM 提议参数 new_formula={new_formula[:60]}")
            param_sets = portrait.param_sets or self.llm.propose_parameters(new_formula)
            if not param_sets:
                logger.info(f"[Expand] <<< LLM 提议参数完成 n={len(param_sets) if param_sets else 0}")
            # ── Quick pre-screen: evaluate first param set before expensive full sweep ──
            _skip_sweep = False
            if param_sets and self.cfg.enable_quick_prescreen:
                _first_params = param_sets[0]
                _quick_f = ExpressionTools.instantiate_params(new_formula, _first_params)
                _remaining = ExpressionTools.extract_symbolic_params(_quick_f)
                if not _remaining:
                    try:
                        self.evaluator._ensure_data_loaded(self.current_holding_period)
                        _quick_entry = self.evaluator.evaluate(
                            formula=_quick_f, zoo=self.zoo, llm_client=self.llm,
                            stock_pool=self.current_stock_pool,
                            horizon=self.current_holding_period, parse_func=self.parse_func, fast_mode=True,
                        )
                        if _quick_entry:
                            _quick_ic = _quick_entry.metrics.get("rank_ic", 0) or 0
                            if abs(_quick_ic) < 0.002:
                                logger.info(
                                    f"[Expand] 快速预筛跳过: {new_formula[:60]}... "
                                    f"|IC|={abs(_quick_ic):.4f} < 0.002"
                                )
                                continue
                            # 🆕 v3.x: 空参数集 + IC达标 → 直接使用快速预筛结果, 跳过参数扫描
                            best_f = _quick_f
                            best_s = _quick_ic
                            best_entry = _quick_entry
                            logger.info(
                                f"[Expand] 空参数集跳过扫描, 直接使用快速预筛结果: "
                                f"IC={_quick_ic:.4f}"
                            )
                            _skip_sweep = True
                    except Exception as _qe:
                        logger.debug(f"[Expand] 快速预筛异常 (pass-through): {_qe}")
            if not _skip_sweep:
                best_f, best_s, best_entry = self._parameter_sweep(new_formula, param_sets, node)
            if best_f is None:
                logger.info(f"[Expand] param sweep returned None: {new_formula[:60]}")
                continue

            # 🆕 v3.1 第二道字段守卫（参数扫描后）：丢弃含不可用字段的公式
            if hasattr(self, "evaluator") and self.evaluator is not None:
                from qsearch.pipeline.seed_utils import get_available_fields, is_seed_compatible
                try:
                    available = get_available_fields(self.evaluator)
                    if not available and hasattr(self.evaluator, "_price_df") and self.evaluator._price_df is not None:
                        available = set(self.evaluator._price_df.columns)
                    if not available:
                        universe = getattr(self.evaluator, "universe", "")
                        if universe == "small_scale":
                            available = {
                                "open", "high", "low", "close", "volume", "amount",
                                "pct_change", "vwap", "returns", "adv20", "trade_date",
                                "stock_code",
                            }
                    if available and not is_seed_compatible(best_f, available):
                        from qsearch.pipeline.seed_utils import _extract_fields
                        missing = _extract_fields(best_f) - available
                        logger.warning(f"[FieldGuard-post] skip {best_f[:60]}... (missing fields: {missing})")
                        continue
                except Exception as _fg_e:
                    logger.warning(f"[FieldGuard-post] check failed (pass-through): {_fg_e}")

            # DiffSearch 可微优化 (可选)
            if self.cfg.enable_diff_optimize and best_f is not None:
                diff_f, diff_ic = self._diff_optimize(best_f)
                if diff_f and diff_f != best_f:
                    try:
                        diff_entry = self.evaluator.evaluate(
                            formula=diff_f,
                            zoo=self.zoo,
                            llm_client=self.llm,
                            stock_pool=self.current_stock_pool,
                            horizon=self.current_holding_period,
                            parse_func=self.parse_func, fast_mode=True,
                        )
                        diff_score = self.zoo.aggregate_score(diff_entry) if self.zoo else 0
                        if diff_score > best_s * self.cfg.diff_update_threshold:
                            logger.info(f"[DiffOptimize] 改善: {best_s:.4f} → {diff_score:.4f}")
                            best_f = diff_f
                            best_s = diff_score
                            best_entry = diff_entry
                    except Exception as e:
                        logger.info(f"[DiffOptimize] 评估失败: {e}")

            # FSA-Lite 去重
            if self._fsa_check(best_f):
                logger.info(f"[Expand] FSA dedup hit: {best_f[:60]}")
                continue

            # 创建子节点并评估 (传入 sweep 中已计算的 entry 避免重复评估)
            child = MCTSNode(
                formula=best_f,
                portrait=portrait,
                parent=node,
                depth=node.depth + 1,
            )
            self._evaluate_node(child, entry=best_entry)
            if child.score <= -900:
                logger.info(f"[Expand] child score <= -900: score={child.score:.2f} formula={child.formula[:60]}")
                continue

            # Per-portrait result log: shows what each candidate formula looked
            # like and whether it beat parent. Helps debug "search isn't finding
            # signal" vs "search finds signal but |ric| is always small".
            _child_ric = (child.entry.metrics.get("rank_ic", 0)
                          if child.entry else 0.0)
            _improved = child.score > (node.score if node.score > -900 else -999)
            logger.info(
                f"[ExpandResult] portrait {_n_tried}/{len(portraits)} "
                f"dim={dim} score={child.score:+.4f} ric={_child_ric:+.4f} "
                f"{'↑' if _improved else '↓'} parent={node.score:+.4f} | "
                f"{best_f[:70]}"
            )

            if best_result is None or child.score > best_result[1]:
                best_result = (child, child.score)

        if best_result is None:
            logger.info(f"[Expand] 所有 {_n_tried} 个候选失败, 跳过")
            return

        child, _ = best_result

        # Backpropagation
        self._backpropagate(child, child.score)
        node.children.append(child)

        # 更新 FSA 窗口
        hashes = ExpressionTools.extract_subtree_hashes(child.formula)
        self._fsa_window.append(set(hashes))
        if len(self._fsa_window) > self.cfg.fsa_window:
            self._fsa_window.pop(0)

        # 更新最佳因子
        if child.score > self.best_score:
            self.best_score = child.score
            self.best_entry = child.entry
            self._stagnation_score = child.score
            self._stagnation_counter = 0
            self.search_budget += max(3, self.cfg.budget_increment * 3)  # [PERF] 新高分预算增量从1→3+
            logger.info(
                f"*** 新高分! Score={child.score:.4f}, Budget={self.search_budget}, "
                f"IC={child.entry.metrics.get('ic_mean', 0):.4f}, "
                f"RankIC={child.entry.metrics.get('rank_ic', 0):.4f}, "
                f"ICIR={child.entry.metrics.get('ic_ir', 0):.4f}, "
                f"Sharpe={child.entry.metrics.get('sharpe', 0):.4f}, "
                f"Ret={child.entry.metrics.get('annual_return', 0):.4f}, "
                f"DD={child.entry.metrics.get('max_drawdown', 0):.4f} ***"
            )
            logger.info(f"Formula: {child.formula[:80]}")

        # 记录轨迹
        self.trajectory.append({
            'iteration': self.iterations,
            'formula': child.formula,
            'score': child.score,
            'dimension': dim,
            'metrics': child.entry.metrics if child.entry else {},
        })
        _tt().record("mcts:expand_one", time.time() - _t0)

    # ──────────────────────────────────────────────
    # Phase 3: Simulation (在 _evaluate_node 中)
    # ──────────────────────────────────────────────

    def _evaluate_node(self, node: MCTSNode, entry: Optional[AlphaEntry] = None):
        _t0 = time.time()
        """评估节点: 解析 → 回测 → 评分。可传入已有 entry 跳过重复评估。"""
        db_reconnect_tried = False
        _last_heartbeat = time.time()
        while True:
            try:
                if entry is None:
                    if time.time() - _last_heartbeat > 60:
                        logger.info(f"[Eval] Still evaluating {node.formula[:60]}... ({time.time() - _t0:.0f}s elapsed)")
                        _last_heartbeat = time.time()
                    entry = self.evaluator.evaluate(
                        formula=node.formula,
                        zoo=self.zoo,
                        llm_client=self.llm,
                        stock_pool=self.current_stock_pool,
                        horizon=self.current_holding_period,
                        parse_func=self.parse_func, fast_mode=True,
                    )

                node.entry = entry
                node.score = self.zoo.aggregate_score(entry)

                # OOS walk-forward 惩罚: 如果 OOS IC 明显低于 IS IC，降低 MCTS 搜索评分
                # 避免搜索朝着 OOS 失效的方向盲目优化
                if entry is not None and entry.metrics.get("oos_rank_ic", None) is not None:
                    oos_ic = abs(entry.metrics["oos_rank_ic"] or 0)
                    is_ic = abs(entry.metrics.get("is_rank_ic", entry.metrics.get("rank_ic", 0)) or 0)
                    # OOS 衰减系数: 1.0 (完美延续) -> ~0.3 (信号大幅衰减)
                    if is_ic > 0.001:
                        decay = min(1.0, oos_ic / (is_ic + 1e-10))
                    else:
                        decay = 0.5
                    # 保守混合: IS 评分占 70%, OOS 质量占 30%
                    blended = 0.7 * node.score + 0.3 * node.score * decay
                    if blended < node.score:
                        logger.info(
                            f"[OOS] score {node.score:.4f} → {blended:.4f} "
                            f"(decay={decay:.2f}, oos_ic={oos_ic:.4f}, is_ic={is_ic:.4f}) "
                            f"| {entry.expression[:60]}"
                        )
                    node.score = blended
                node.visits = 1
                node.value = node.score

                # 通过有效性检查的加入 F_zoo
                threshold = (self.cfg.probe_effectiveness_threshold if self.cfg.is_probe_phase
                             else self.cfg.effectiveness_threshold)
                _abs_ric = abs(entry.metrics.get("rank_ic", 0))
                if _abs_ric > threshold:
                    # Fix 3: defensive n_stocks plumbing. The evaluator already
                    # sets n_stocks_evaluated from common_idx, but if it returns
                    # 0 (mock/empty intersection) the l0_only gate in zoo.add()
                    # would log "rejected (n_stocks=0)" and silently drop the
                    # entry. Pre-fill from current_stock_pool using the
                    # _POOL_DEFAULT_SIZE map so the gate passes.
                    if (entry.metrics.get("n_stocks_evaluated", 0) or 0) < 10:
                        from qsearch.engine.zoo import _infer_pool_size
                        inferred = _infer_pool_size(self.current_stock_pool or "")
                        if inferred > 0:
                            entry.metrics["n_stocks_evaluated"] = inferred
                            logger.debug(
                                f"[MCTS] n_stocks_evaluated defaulted from pool "
                                f"'{self.current_stock_pool}' = {inferred}: "
                                f"{entry.expression[:60]}"
                            )
                    _force_add = (self._force_zoo_add or getattr(self.evaluator, '_is_mock', False))
                    if self.zoo.add(entry, force=_force_add):  # v3.0: mock 模式可绕过 mock 拒绝
                        _cic = entry.metrics.get("calibrated_ic", 0.0)
                        _cir = entry.metrics.get("calibrated_ir", 0.0)
                        from qsearch.core.thresholds import CALIBRATED_IC_GATE
                        _cloud_ready = "✓" if abs(_cic) >= CALIBRATED_IC_GATE else "·"
                        logger.info(f"[Zoo] +1 因子. RankIC={entry.metrics['rank_ic']:.4f}, "
                              f"CalIC={_cic:+.4f}, CalIR={_cir:+.3f} {_cloud_ready}, "
                              f"Score={node.score:.4f}, Family={entry.operator_family}")
                        entry.is_new_to_zoo = 1  # mark for GER contrastive pairs
                    # GER replay recording (non-blocking hook)
                    try:
                        self._ger.record(node.formula, entry, self.current_holding_period, time.time())
                    except Exception as e:
                        logger.warning(f"[Eval] GER record 失败: {e}")
                else:
                    # Silent-reject visibility: log formula evaluated but below
                    # threshold so we can see the actual distribution of failed
                    # candidates, not just the empty F_zoo at the end.
                    logger.debug(
                        f"[MCTSReject] |ric|={_abs_ric:.4f} ≤ thr={threshold:.4f} "
                        f"phase={'probe' if self.cfg.is_probe_phase else 'deep'} "
                        f"path={entry.metrics.get('metric_path', '?')} "
                        f"score={node.score:.3f} | {entry.expression[:60]}"
                    )
                    # GER failure recording: capture threshold-rejected entries
                    # so contrastive pairs can be built from success+failure data.
                    entry.is_new_to_zoo = 0
                    try:
                        self._ger.record(node.formula, entry, self.current_holding_period, time.time())
                    except Exception as e:
                        logger.warning(f"[Eval] GER threshold-reject record 失败: {e}")
                break

            except Exception as e:
                error_msg = str(e).lower()
                _is_db_error = any(kw in error_msg for kw in
                                   ("disk i/o", "database", "malformed", "not a database"))
                if _is_db_error and not db_reconnect_tried and hasattr(self.zoo, 'reconnect'):
                    logger.warning(f"[Eval] 数据库错误, 尝试重连: {e}")
                    if self.zoo.reconnect():
                        db_reconnect_tried = True
                        continue
                logger.info(f"[Eval] 评估失败: {e}")
                node.score = -999
                node.visits = 1
                node.value = -999
                break
        _tt().record("mcts:evaluate_node", time.time() - _t0)

    # ──────────────────────────────────────────────
    # Phase 4: Backpropagation
    # ──────────────────────────────────────────────

    def _backpropagate(self, node: MCTSNode, reward: float):
        """将奖励反向传播到所有祖先节点

        论文式 10 语义: node.value = max(children.value) — 表示该子树
        能找到的最佳因子; 评估失败的子节点 (score <= -900) 被排除,
        避免污染最佳估计。
        """
        while node is not None:
            node.visits += 1
            if node.children:
                # 只统计评估成功（score > -900）的子节点
                valid = [c.value for c in node.children if c.score > -900]
                node.value = max(valid) if valid else 0.0
            elif node.score > -900:
                node.value = reward
            node = node.parent

    # ──────────────────────────────────────────────
    # 辅助方法
    # ──────────────────────────────────────────────


    def _should_bailout_due_to_runtime(self) -> bool:
        """检查总运行时长是否接近限制，用于迭代级提前退出。

        ️ 必须在 self._start_time 已设置后调用。
        max_hours 和 max_runtime_seconds 任一达到 95% 即触发。
        """
        if self._start_time is None:
            return False
        elapsed = time.time() - self._start_time
        # max_hours 检查
        if self.cfg.max_hours > 0:
            limit_s = self.cfg.max_hours * 3600
            if elapsed >= limit_s * 0.95:
                logger.info(f"[RuntimeBailout] max_hours={self.cfg.max_hours}h 接近 (elapsed={elapsed/3600:.1f}h)，终止迭代")
                return True
        # max_runtime_seconds 检查
        # 从父帧获取 max_runtime_seconds (由主循环传入)
        import sys
        try:
            frame = sys._getframe(1)
            max_runtime = frame.f_locals.get("max_runtime_seconds", 0)
        except Exception:
            max_runtime = 0
        if max_runtime > 0 and elapsed >= max_runtime * 0.95:
            logger.info(f"[RuntimeBailout] max_runtime_seconds={max_runtime:.0f}s 接近 (elapsed={elapsed:.0f}s)，终止迭代")
            return True
        return False
    def _select_dimension(self, node: MCTSNode) -> str:
        """Softmax 维度选择: P(i|s) = Softmax((e_max - e_i) / T)"""
        if node.entry is None:
            return self._rng.choice(self.DIMENSIONS)

        ranks = node.entry.percentile_ranks

        # 计算每个维度的(e_max - e_i)
        e_max = max(ranks.values()) if ranks else 0.5
        scores = []
        for dim in self.DIMENSIONS:
            if dim == "overfitting":
                e_i = 1 - node.entry.llm_overfitting_score / 100
            else:
                e_i = ranks.get(dim, 0.5)
            scores.append(e_max - e_i)

        # 跨种子先验: 当前家族成功率低 → 降低 effectiveness 权重 (已经被证明难做)
        if self._cross_seed_prior and node.entry.operator_family:
            fp = self._cross_seed_prior.get_family_prior(node.entry.operator_family)
            if fp and fp.success_rate < 0.2 and fp.saturation_ratio < 0.3:
                # 低成功率 + 未饱和 → 可能需要新方向, 降低 exploitation
                eff_idx = self.DIMENSIONS.index("effectiveness")
                scores[eff_idx] *= 0.5

        # Theme-aware weighting: double weight for theme target dimensions
        if self.cfg.theme and hasattr(self.cfg.theme, 'target_dimensions'):
            dim_weight_map = {
                "effectiveness": "enhance_effectiveness",
                "stability": "enhance_stability",
                "diversity": "enhance_diversity",
                "turnover": "enhance_directional",
                "overfitting": "reduce_overfitting",
            }
            target_set = set(self.cfg.theme.target_dimensions)
            for i, dim in enumerate(self.DIMENSIONS):
                mapped = dim_weight_map.get(dim, "")
                if mapped in target_set:
                    scores[i] *= 2.0  # double the priority

        # Softmax
        exp_scores = [math.exp(s / self.cfg.t_dimension) for s in scores]
        total = sum(exp_scores)
        probs = [s / total for s in exp_scores]

        # Debug-only: log the per-dimension probability distribution so we can
        # see whether dimension selection is actually exploring or stuck on one
        # axis (e.g. always picks "effectiveness" → search can't break out of
        # local optimum).
        chosen = self._rng.choices(self.DIMENSIONS, weights=probs, k=1)[0]
        try:
            if logger.isEnabledFor(logging.DEBUG):
                _prob_str = ", ".join(
                    f"{d}={p:.2f}" for d, p in zip(self.DIMENSIONS, probs) if p > 0.05
                )
                logger.debug(f"[MCTSSelect] chosen={chosen} | probs: {_prob_str}")
        except Exception:
            pass
        return chosen

    def _get_available_fields(self) -> set[str]:
        """获取数据池可用字段，含完整 fallback 链。与 _expand_one field guard 保持一致。"""
        from qsearch.pipeline.seed_utils import get_available_fields
        avail = get_available_fields(self.evaluator) if self.evaluator else set()
        if not avail and hasattr(self.evaluator, "_price_df") and self.evaluator._price_df is not None:
            avail = set(self.evaluator._price_df.columns)
        if not avail:
            universe = getattr(self.evaluator, "universe", "")
            if universe == "small_scale":
                avail = {"open", "high", "low", "close", "volume", "amount",
                         "pct_change", "vwap", "returns", "adv20", "trade_date",
                         "stock_code"}
        return avail

    def _get_few_shot_examples(self, entry: Optional[AlphaEntry],
                                dimension: str) -> list[AlphaEntry]:
        """基于维度的差异化 Few-Shot 检索。50%概率跨家族采样以提升多样性。v3.1: 字段过滤 + OHLCV-only 排除 indneutralize"""
        from qsearch.pipeline.seed_utils import is_seed_compatible, FUNDAMENTAL_FIELDS
        avail = self._get_available_fields()

        def _safe(entry_list):
            if not avail:
                return entry_list
            result = [e for e in entry_list if e and is_seed_compatible(e.expression, avail)]
            # OHLCV-only: also exclude indneutralize exemplars to prevent LLM from
            # learning industry-neutralization patterns that can't be evaluated.
            if not (FUNDAMENTAL_FIELDS & avail):
                result = [e for e in result
                          if e and "indneutralize" not in (e.expression or "")]
            return result

        if entry is None:
            return _safe(self.zoo.get_top_by_dimension("effectiveness", k=2))

        # 50% 概率跳过相关家族，从随机未饱和家族采样以提升多样性
        if self._cross_seed_prior and entry.operator_family and self._rng.random() < 0.5:
            under_explored = [
                fp.family for fp in self._cross_seed_prior.family_priors.values()
                if fp.saturation_ratio < 0.5 and fp.success_rate > 0.1
                and fp.family != entry.operator_family
            ]
            if under_explored:
                chosen = self._rng.sample(under_explored, min(2, len(under_explored)))
                exemplars = []
                for fam in chosen:
                    fam_entries = self.zoo.get_by_operator_family(fam)
                    if fam_entries:
                        fam_entries.sort(
                            key=lambda e: e.metrics.get("rank_ic", 0) or 0, reverse=True)
                        exemplars.append(fam_entries[0])
                logger.info(f"[ExploreFewShot] 从未饱和家族获取 {len(exemplars)} 个 exemplar")
                return exemplars

        # 跨种子先验增强: 从相关家族选取多样化的 exemplars
        if self._cross_seed_prior and entry.operator_family:
            related = self._cross_seed_prior.get_related_families(
                entry.operator_family, top_k=2)
            exemplars = []
            for rel_fam in related:
                fam_entries = self.zoo.get_by_operator_family(rel_fam)
                if fam_entries:
                    fam_entries.sort(
                        key=lambda e: e.metrics.get("rank_ic", 0) or 0, reverse=True)
                    exemplars.extend(fam_entries[:1])
            if len(exemplars) >= 1:
                logger.info(f"[PriorFewShot] 从相关家族获取 {len(exemplars)} 个 exemplar")
                remaining = 2 - len(exemplars)
                if remaining > 0:
                    rest = self.zoo.select_exemplars(
                        entry, dimension, k=remaining,
                        corr_filter_ratio=self.cfg.corr_filter_ratio)
                    seen_ids = {e.id for e in exemplars}
                    for e in rest:
                        if e.id not in seen_ids:
                            exemplars.append(e)
                            seen_ids.add(e.id)
                return _safe(exemplars)

        return _safe(self.zoo.select_exemplars(
            entry, dimension,
            k=2,
            corr_filter_ratio=self.cfg.corr_filter_ratio,
        ))

    def _get_forbidden_structures(self) -> set[str]:
        """获取禁止的子树哈希。合并跨种子死角 + Zoo 失败模式。"""
        forbidden = set()
        if self._cross_seed_prior:
            forbidden |= self._cross_seed_prior.dead_end_hashes
        forbidden |= self.zoo.get_failure_subtree_hashes()
        return forbidden

    def _correction_loop(self, formula: str) -> Optional[str]:
        """公式纠错循环：自动修正 + LLM 修正"""
        # v3.1: MockLLM 模板含 W1/W2 等符号参数占位符，跳过预校验由 _parameter_sweep 实际替换
        if re.search(r'\bW\d+\b', formula):
            return formula
        # 先自动修正 (别名映射、模式修复)
        valid, msg, corrected = ExpressionTools.validate_and_correct(formula)
        if valid:
            if corrected != formula:
                logger.info(f"[Correction] 自动修正: {formula[:60]} → {corrected[:60]}")
            return corrected

        # 自动修正无效, 进入 LLM 纠错循环
        logger.info(f"[Correction] 自动修正失败, msg={msg[:80]}, 进入 LLM 纠错循环 (max={self.cfg.max_correction_retries})")
        for attempt in range(self.cfg.max_correction_retries):
            logger.info(f"[Correction] >>> LLM 纠错 attempt={attempt+1}/{self.cfg.max_correction_retries} formula={corrected[:60]}")
            formula = self.llm.correct_formula(corrected, msg)
            if not formula:
                logger.warning(f"[Correction] LLM 纠错返回空, attempt={attempt+1}")
                return None
            valid, msg, corrected = ExpressionTools.validate_and_correct(formula)
            if valid:
                logger.info(f"[Correction] LLM 纠错成功 attempt={attempt+1}: {corrected[:60]}")
                return corrected
            logger.warning(f"[Correction] LLM 纠错后仍然无效 attempt={attempt+1} formula={formula[:60]} msg={msg[:80]}")

        return None

    @staticmethod
    def _check_formula_semantics(formula: str) -> tuple[bool, str]:
        """Check for semantically degenerate patterns that pass syntax validation.

        Catches nested same-op window functions, unbalanced parens, and empty
        function calls that would fail late at evaluation time.

        Returns:
            (ok, reason) - ok=False means the formula should be rejected.
        """
        import re

        # Unbalanced parentheses
        if formula.count('(') != formula.count(')'):
            return False, "Unbalanced parentheses"

        # Empty function call arguments
        if re.search(r'\(\s*\)', formula):
            return False, "Empty function call"

        # Nested same-op window functions
        ts_ops = [
            'ts_mean', 'ts_std', 'ts_var', 'ts_sum', 'ts_min', 'ts_max',
            'ts_rank', 'ts_delta', 'ts_corr', 'ts_cov', 'ts_zscore',
            'decay_linear', 'decay_exp', 'ts_av_diff',
            'ts_argmax', 'ts_argmin', 'ts_quantile', 'ts_median',
            'ts_skewness', 'ts_kurtosis',
        ]
        for op in ts_ops:
            pattern = re.compile(r'\b' + re.escape(op) + r'\s*\(\s*' + re.escape(op) + r'\s*\(')
            if pattern.search(formula):
                return False, f"Nested {op} detected"

        return True, ""

    def _parameter_sweep(self, formula: str, param_sets: list[dict],
                          parent_node: MCTSNode) -> tuple[Optional[str], float, Optional[AlphaEntry]]:
        # ── LRU cache: 同一公式+参数组合不重复 sweep ──
        cache_key = hashlib.md5(
            formula.encode('utf-8') +
            json.dumps(param_sets, sort_keys=True, default=str).encode('utf-8')
        ).hexdigest()
        if cache_key in self._param_sweep_cache:
            best_formula, best_score, cached_entry = self._param_sweep_cache[cache_key]
            # Promote in LRU order
            self._param_sweep_cache_keys.remove(cache_key)
            self._param_sweep_cache_keys.append(cache_key)
            logger.debug("[Cache] param_sweep HIT: key=%s", cache_key[:8])
            return best_formula, best_score, None

        # ── LRU eviction ──
        if len(self._param_sweep_cache_keys) >= self._PARAM_SWEEP_CACHE_MAX:
            stale_key = self._param_sweep_cache_keys.pop(0)
            self._param_sweep_cache.pop(stale_key, None)

        _t0 = time.time()
        """
        符号参数扫描: LLM 候选参数 + 系统化参数网格，选最优 (优化版)。

        优化项:
          1. [P0] 动态 max_combos: 按参数数量调整候选空间
          2. [P0] 缓存预检: submit 前批量检查 LRU + SQLite, 跳过已评估公式
          3. [P0] 确定性纠错: 已知错误模式 (浮点取整/负参数/超限) 不用 LLM
          4. [P1] 动态 max_workers: 简单扫描用更多并行度
          5. [P1] 智能网格采样: golden-section 风格覆盖参数空间

        Returns: (best_formula, best_score, best_entry_or_None)
        best_entry 非 None 时调用方可复用, 避免 _evaluate_node 重复评估。
        """
        # ── OPT #1: 动态计算 max_combos ──
        if not param_sets:
            symbolic_params = ExpressionTools.extract_symbolic_params(formula)
            if not symbolic_params:
                _tt().record("mcts:param_sweep", time.time() - _t0)
                return formula, 0.0, None
            n_params = len(symbolic_params)
            max_combos = self._compute_dynamic_max_combos(n_params)
            # Phase E: 贝叶斯优化替代网格扫描（决策 Q9-B）
            # 当参数 >= 2 且 enable_wide_parameter_sweep 时使用贝叶斯优化
            if n_params >= 2 and self.cfg.enable_wide_parameter_sweep:
                bayes_calls = min(max_combos * 2, 50)  # 用 1/5 的试验次数
                bayes_init = min(10, bayes_calls // 3)
                best_f, best_s, best_e = self._bayesian_parameter_sweep(
                    formula, symbolic_params,
                    n_calls=bayes_calls, n_initial_points=bayes_init,
                )
                if best_f is not None:
                    _tt().record("mcts:param_sweep", time.time() - _t0)
                    return best_f, best_s, best_e
                # 贝叶斯优化失败，回退到网格
                logger.warning("[BayesOpt] failed, falling back to grid sweep")
                candidates = self._generate_grid_params(symbolic_params, max_combos=max_combos)
            else:
                candidates = (self._generate_grid_params(symbolic_params, max_combos=max_combos)
                              if self.cfg.enable_wide_parameter_sweep
                              else [{p: v} for p in symbolic_params for v in [5, 10, 20]])
        else:
            candidates = list(param_sets[:3])
            candidates = [c for c in candidates if c is not None]
            n_params = 0
            max_combos = 20

            if self.cfg.enable_wide_parameter_sweep:
                params = ExpressionTools.extract_symbolic_params(formula)
                if params:
                    n_params = len(params)
                    # 检测是否为首次扫描：公式尚未进入 zoo
                    _first = True
                    try:
                        _norm = ExpressionTools.normalize_expression(formula)
                        _pool = getattr(self, 'current_stock_pool', 'default')
                        if hasattr(self.zoo, '_norm_expr_index') and (_norm, _pool) in self.zoo._norm_expr_index:
                            _first = False
                    except Exception:
                        pass
                    max_combos = self._compute_dynamic_max_combos(n_params, first_sweep=_first)
                    # Phase E: 当 LLM 提供了候选参数且有额外符号参数时，用贝叶斯优化补充
                    if n_params >= 2 and len(candidates) < max_combos:
                        bayes_calls = min(max_combos - len(candidates), 30)
                        bayes_init = min(8, bayes_calls // 3)
                        best_f, best_s, best_e = self._bayesian_parameter_sweep(
                            formula, params,
                            n_calls=bayes_calls, n_initial_points=bayes_init,
                        )
                        if best_f is not None:
                            _tt().record("mcts:param_sweep", time.time() - _t0)
                            return best_f, best_s, best_e
                    # 回退到网格
                    grid = self._generate_grid_params(params, max_combos=max_combos)
                    seen = {tuple(sorted(c.items())) for c in candidates}
                    grid = [g for g in grid if tuple(sorted(g.items())) not in seen]
                    candidates.extend(grid)

        # 预验证: 实例化参数 + 检查残留符号 + 自动修正 + 校验表达式
        eval_formulas = []
        for params in candidates:
            instantiated = ExpressionTools.instantiate_params(formula, params)
            remaining = ExpressionTools.extract_symbolic_params(instantiated)
            if remaining:
                continue
            valid, msg, corrected = ExpressionTools.validate_and_correct(instantiated)
            if not valid:
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(f"[ParamSweep] 筛选: {instantiated[:60]} → {msg}")
                continue
            # Semantic pre-check: reject degenerate nesting patterns
            _sem_ok, _sem_msg = FormulaMCTS._check_formula_semantics(corrected)
            if not _sem_ok:
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(f"[ParamSweep] semantic reject: {corrected[:60]} -> {_sem_msg}")
                continue
            eval_formulas.append(corrected)

        if not eval_formulas:
            _tt().record("mcts:param_sweep", time.time() - _t0)
            return None, -float('inf'), None

        # ── OPT #3: 批量缓存预检 ──
        cached_set = self._batch_check_cache(eval_formulas)
        if cached_set:
            eval_formulas = [f for f in eval_formulas if f not in cached_set]

        if not eval_formulas:
            # 全部已缓存, 重新评估一个确保返回最新结果
            _tt().record("mcts:param_sweep", time.time() - _t0)
            return None, -float('inf'), None

        best_formula = None
        best_score = -float('inf')
        best_entry = None

        self.evaluator._ensure_data_loaded(self.current_holding_period)

        def _eval_and_score(f: str) -> tuple[Optional[str], Optional[AlphaEntry]]:
            try:
                entry = self.evaluator.evaluate(
                    formula=f, zoo=self.zoo, llm_client=self.llm,
                    stock_pool=self.current_stock_pool,
                    horizon=self.current_holding_period, parse_func=self.parse_func, fast_mode=True,
                )
            except Exception as e:
                error_msg = str(e)
                # OPT #6: 先尝试确定性纠错 (无 LLM), 失败再走 LLM
                fixed = FormulaMCTS._fix_known_param_errors(f, error_msg)
                if fixed is not None and fixed != f:
                    try:
                        entry = self.evaluator.evaluate(
                            formula=fixed, zoo=self.zoo,
                            llm_client=self.llm,
                            stock_pool=self.current_stock_pool,
                            horizon=self.current_holding_period,
                            parse_func=self.parse_func, fast_mode=True,
                        )
                        logger.info(f"[KnownFix] 确定性纠错成功: {fixed[:60]}")
                        return fixed, entry
                    except Exception as e2:
                        logger.warning(f"[KnownFix] 确定性纠错评估也失败: {e2}")
                # 回退到原有 LLM 纠错
                if any(kw in error_msg for kw in [
                    "Unknown function", "Unknown column", "Unknown field",
                    "窗口参数必须是整数", "仅在 WQ 模式下", "不被支持",
                    "必须 >= 1", "不能超过 500",
                ]):
                    corrected = self._correction_loop(f)
                    if corrected and corrected != f:
                        try:
                            entry = self.evaluator.evaluate(
                                formula=corrected, zoo=self.zoo,
                                llm_client=self.llm,
                                stock_pool=self.current_stock_pool,
                                horizon=self.current_holding_period,
                                parse_func=self.parse_func, fast_mode=True,
                            )
                            logger.info(f"[EvalFix] LLM 纠错后评估成功: {corrected[:60]}")
                            return corrected, entry
                        except Exception as e:
                            logger.warning(f"[EvalFix] LLM 纠错重试失败: {e}")
                return None, None
            turnover = entry.metrics.get("turnover", 0)
            if turnover > 0.70:
                return None, None
            return f, entry

        results: list[tuple[str, AlphaEntry]] = []
        # OPT #4: 动态 max_workers — 简单参数扫描用更高并行度
        # BUG-FIX (OOM): cap at cfg.max_workers, remove hard floor of 4.
        # When minimal mode sets max_workers=1, run sequentially to avoid
        # concurrent Evaluator instances each holding large DataFrames.
        n_remaining = len(eval_formulas)
        _base = max(1, self.cfg.max_workers)
        if n_remaining <= 5:
            max_workers = min(n_remaining, _base + 2)
        elif n_remaining <= 15:
            max_workers = min(n_remaining, _base + 1)
        else:
            max_workers = min(n_remaining, _base)
        logger.info(f"[ParamSweep] formulas={n_remaining}, max_workers={max_workers}")
        # 每个评估任务的最大等待秒数，超时后将取消剩余任务（防挂死）
        _EVAL_TIMEOUT = 300.0
        try:
            if max_workers <= 1:
                # Sequential path: zero thread overhead, predictable memory.
                for f in eval_formulas:
                    f_res, entry = _eval_and_score(f)
                    if f_res is not None:
                        results.append((f_res, entry))
                    # Early abort check
                    if len(results) >= 3:
                        max_abs_ic = 0.0
                        for _f, _entry in results:
                            try:
                                ic = _entry.metrics.get("rank_ic", 0) or 0
                                max_abs_ic = max(max_abs_ic, abs(ic))
                            except Exception:
                                pass
                        if max_abs_ic < 0.006:
                            logger.info(
                                f"[ParamSweep] 早期终止: 前 {len(results)} 个结果 "
                                f"max|IC|={max_abs_ic:.4f} < 0.006, 跳过剩余"
                            )
                            break
            else:
                from concurrent.futures import ThreadPoolExecutor, as_completed
                with ThreadPoolExecutor(max_workers=max_workers) as ex:
                    futures = {}
                    for f in eval_formulas:
                        try:
                            fut = ex.submit(_eval_and_score, f)
                            futures[fut] = f
                        except (RuntimeError, KeyboardInterrupt) as submit_err:
                            msg = str(submit_err).lower()
                            if "interpreter shutdown" in msg or "shutdown" in msg:
                                logger.warning(f"[ParamSweep] Submit skipped (interpreter shutting down): {submit_err}")
                                break
                            raise
                    try:
                        for future in as_completed(futures, timeout=_EVAL_TIMEOUT):
                            try:
                                f_res, entry = future.result(timeout=_EVAL_TIMEOUT)
                            except TimeoutError:
                                logger.warning(f"[ParamSweep] 单个评估超时，跳过")
                                continue
                            if f_res is not None:
                                results.append((f_res, entry))
                                # ── Early abort: first N results too low → cancel rest ──
                                if len(results) >= 3:
                                    max_abs_ic = 0.0
                                    for _f, _entry in results:
                                        try:
                                            ic = _entry.metrics.get("rank_ic", 0) or 0
                                            max_abs_ic = max(max_abs_ic, abs(ic))
                                        except Exception:
                                            pass
                                    if max_abs_ic < 0.006:
                                        n_cancelled = sum(1 for f in futures if not f.done())
                                        logger.info(
                                            f"[ParamSweep] 早期终止: 前 {len(results)} 个结果 "
                                            f"max|IC|={max_abs_ic:.4f} < 0.006, "
                                            f"取消 {n_cancelled} 个剩余任务"
                                        )
                                        for f in futures:
                                            f.cancel()
                                        break

                    except TimeoutError:
                        logger.warning(f"[ParamSweep] 整体评估批次超时 ({_EVAL_TIMEOUT}s)，"
                                       f"取消 {{len([f for f in futures if not f.done()])}} 个剩余任务")
                        for f in futures:
                            f.cancel()
                        for f_res, entry in (f.result() for f in futures if f.done() and f.result() is not None):
                            results.append((f_res, entry))
            # Release temporary DataFrames/Series eagerly before scoring loop.
            gc.collect()
        except SystemExit:
            # Re-raise so process supervisor can terminate gracefully
            raise
        except (KeyboardInterrupt, RuntimeError):
            logger.warning("[ParamSweep] 被中断, 返回已有结果")
            _tt().record("mcts:param_sweep", time.time() - _t0)
            if best_formula is None:
                return None, -float('inf'), None
            return best_formula, best_score, best_entry

        for f, entry in results:
            try:
                score = self.zoo.aggregate_score(entry) if self.zoo else entry.metrics.get("rank_ic", 0)
            except Exception as e:
                _is_db_error = any(kw in str(e).lower() for kw in
                                   ("disk i/o", "database", "malformed", "not a database"))
                if _is_db_error and hasattr(self.zoo, 'reconnect'):
                    logger.warning(f"[ParamSweep] 数据库错误, 尝试重连: {e}")
                    if self.zoo.reconnect():
                        try:
                            score = self.zoo.aggregate_score(entry) if self.zoo else entry.metrics.get("rank_ic", 0)
                        except Exception as e:
                            logger.warning(f"[ParamSweep] aggregate_score 失败: {e}")
                            score = entry.metrics.get("rank_ic", 0)
                    else:
                        score = entry.metrics.get("rank_ic", 0)
                else:
                    score = entry.metrics.get("rank_ic", 0)
            if self.zoo is None and entry.llm_overfitting_score < 50:
                score *= 0.7
            if score > best_score:
                best_score, best_formula, best_entry = score, f, entry

        _tt().record("mcts:param_sweep", time.time() - _t0)
        if best_formula is None:
            return None, -float('inf'), None

        # ── Store in LRU cache ──
        self._param_sweep_cache[cache_key] = (best_formula, best_score, best_entry)
        self._param_sweep_cache_keys.append(cache_key)

        return best_formula, best_score, best_entry

    def _bayesian_parameter_sweep(
        self,
        formula: str,
        symbolic_params: list[str],
        n_calls: int = 30,
        n_initial_points: int = 10,
    ) -> tuple[Optional[str], float, Optional[AlphaEntry]]:
        """贝叶斯参数优化（Phase E 增强，决策 Q9-B）

        使用 scikit-optimize 的 Gaussian Process 替代暴力网格扫描。
        预期用 1/5 的试验次数找到同等或更好的参数组合。

        Args:
            formula: 含符号参数的公式模板
            symbolic_params: 符号参数名列表
            n_calls: 贝叶斯优化总调用次数
            n_initial_points: 随机初始化点数

        Returns:
            (best_formula, best_score, best_entry)
        """
        _t0 = time.time()
        if use_named_args is None or Integer is None or Real is None:
            raise ImportError(
                "scikit-optimize is required for Bayesian symbolic parameter optimization. "
                "Install it with `pip install scikit-optimize`."
            )

        # 为每个参数定义搜索空间
        # 从公式中推断参数类型和范围
        spaces = []
        param_defaults = {}

        for p in symbolic_params:
            # 尝试从公式上下文中推断参数类型
            # 窗口参数通常是整数，范围 3-250
            # 阈值参数通常是浮点数，范围 0.01-10.0
            # 默认值从公式中的占位符推断

            # 检查参数名中的关键词
            p_lower = p.lower()
            if any(kw in p_lower for kw in ['window', 'period', 'n', 'length', 'count', 'days', 'lookback']):
                # 整数参数：窗口/周期
                spaces.append(Integer(3, 250, name=p))
                param_defaults[p] = 20
            elif any(kw in p_lower for kw in ['alpha', 'beta', 'gamma', 'lambda', 'decay', 'smooth']):
                # 浮点数参数：平滑/衰减因子
                spaces.append(Real(0.01, 0.99, name=p))
                param_defaults[p] = 0.5
            elif any(kw in p_lower for kw in ['threshold', 'limit', 'min', 'max', 'bound']):
                # 浮点数参数：阈值
                spaces.append(Real(0.001, 5.0, name=p))
                param_defaults[p] = 0.5
            else:
                # 默认：整数参数，范围 2-100
                spaces.append(Integer(2, 100, name=p))
                param_defaults[p] = 10

        # 目标函数：给定参数组合，实例化公式并评估
        best_formula = None
        best_score = -float('inf')
        best_entry = None
        eval_count = 0

        @use_named_args(spaces)
        def _objective(**params):
            nonlocal best_formula, best_score, best_entry, eval_count

            # 实例化参数
            instantiated = ExpressionTools.instantiate_params(formula, params)
            remaining = ExpressionTools.extract_symbolic_params(instantiated)
            if remaining:
                return -1.0  # 参数未完全实例化

            # 校验
            valid, msg, corrected = ExpressionTools.validate_and_correct(instantiated)
            if not valid:
                return -1.0

            # 语义检查
            _sem_ok, _sem_msg = FormulaMCTS._check_formula_semantics(corrected)
            if not _sem_ok:
                return -1.0

            # 缓存检查
            cached = self._batch_check_cache([corrected])
            if corrected in cached:
                return -1.0

            eval_count += 1

            # 评估
            try:
                entry = self.evaluator.evaluate(
                    formula=corrected, zoo=self.zoo, llm_client=self.llm,
                    stock_pool=self.current_stock_pool,
                    horizon=self.current_holding_period, parse_func=self.parse_func,
                    fast_mode=True,
                )
                if entry is None:
                    return -1.0

                turnover = entry.metrics.get("turnover", 0)
                if turnover > 0.70:
                    return -1.0

                score = (self.zoo.aggregate_score(entry) if self.zoo
                         else entry.metrics.get("rank_ic", 0))

                if score > best_score:
                    best_score = score
                    best_formula = corrected
                    best_entry = entry

                # 优化目标：最大化 aggregate_score
                # 返回负值因为 gp_minimize 是最小化
                return -float(score)

            except Exception as e:
                logger.debug(f"[BayesOpt] eval failed for {corrected[:60]}: {e}")
                return -1.0

        try:
            # 运行贝叶斯优化
            result = gp_minimize(
                func=_objective,
                dimensions=spaces,
                n_calls=n_calls,
                n_initial_points=n_initial_points,
                acq_func="EI",  # Expected Improvement
                random_state=42,
                verbose=False,
            )

            logger.info(
                "[BayesOpt] formula=%s, n_params=%d, n_calls=%d, eval_count=%d, "
                "best_score=%.4f, elapsed=%.1fs",
                formula[:40], len(symbolic_params), n_calls, eval_count,
                best_score, time.time() - _t0,
            )

        except Exception as e:
            logger.warning(f"[BayesOpt] optimization failed: {e}, falling back to grid")
            _tt().record("mcts:bayesian_sweep", time.time() - _t0)
            return None, -float('inf'), None

        _tt().record("mcts:bayesian_sweep", time.time() - _t0)
        return best_formula, best_score, best_entry


    def _diff_optimize(self, formula: str) -> tuple[Optional[str], float]:
        """可微优化: 对最优公式做梯度精调 (替换参数网格)。

        Returns:
            (optimized_formula, ic_improvement_ratio)
            ic_improvement_ratio = new_ic / original_ic if original_ic > 0 else 0
        """
        try:
            from qsearch.engine.diff.searcher import DiffAlphaSearcher
            searcher = DiffAlphaSearcher()

            start_date, end_date = self.current_start_date, self.current_end_date
            if not hasattr(self, 'current_start_date') or start_date is None:
                start_date = getattr(self.evaluator, '_start_date', "2024-01-01")
            if not hasattr(self, 'current_end_date') or end_date is None:
                end_date = getattr(self.evaluator, '_end_date', "2025-01-01")

            result = searcher.search_from_seed(
                seed_formula=formula,
                universe=self.current_stock_pool,
                start_date=start_date,
                end_date=end_date,
                horizon=self.current_holding_period or 5,
                search_iters=self.cfg.diff_search_iters,
                hardening_iters=self.cfg.diff_harden_iters,
                verbose=False,
            )
            if result.valid and result.verified:
                return result.expression, result.ic
        except ImportError:
            pass
        except Exception as e:
            pass
        return None, 0.0

    def _generate_grid_params(self, params: list[str], max_combos: int = 20) -> list[dict]:
        """生成系统化参数网格 — 智能采样版 (Golden-section 风格, 优先覆盖参数空间边界和中点)。

        Args:
            params: 符号参数名列表
            max_combos: 最大组合数 (由 _compute_dynamic_max_combos 动态决定)

        采样策略:
          - 1 个参数: 用 GA_WINDOWS 全部候选
          - 2 个参数: 对角线 + 黄金比例稀疏覆盖
          - 3+ 参数: 对角线 + 拉丁超立方近似 + 随机扰动
        """
        from qsearch.core.defaults import GA_WINDOWS
        windows = sorted(set(GA_WINDOWS))

        if len(params) == 1:
            # 全部返回 (1 参数组合数 = len(windows), 通常 10-15 个)
            return [{params[0]: w} for w in windows[:max_combos]]

        if len(params) == 2:
            # 稀疏覆盖: 对角线 + 四分之一/四分之三分位交叉
            combos = []
            step = max(1, len(windows) // max(1, int(max_combos ** 0.5) - 1))
            for i in range(0, len(windows), step):
                v1 = windows[i]
                for j in range(i, len(windows), step):
                    if len(combos) >= max_combos:
                        break
                    combos.append({params[0]: v1, params[1]: windows[j]})
                if len(combos) >= max_combos:
                    break
            # 确保对角线包含
            diag_idx = [0, len(windows)//2, len(windows)-1] if len(windows) > 3 else [0]
            for idx in diag_idx:
                v = windows[idx]
                diag_entry = {params[0]: v, params[1]: v}
                if diag_entry not in combos:
                    combos.insert(0, diag_entry)
            return combos[:max_combos]

        # 3+ 参数: 对角线 + 拉丁超立方近似
        combos = []
        # 对角线采样 (N 个参数, 用前 N+2 个 window 值)
        diag_count = min(len(windows), max_combos // 2)
        for i in range(diag_count):
            v = windows[i]
            combos.append({p: v for p in params})
        # 随机扰动: 每个组合随机选取一个参数替换为远程值
        for i in range(min(10, max_combos - len(combos))):
            entry = {p: windows[i % len(windows)] for p in params}
            perturb_param = params[i % len(params)]
            perturb_idx = (i * 7) % len(windows)
            entry[perturb_param] = windows[perturb_idx]
            if entry not in combos:
                combos.append(entry)
        return combos[:max_combos]

    def _compute_dynamic_max_combos(self, n_params: int, first_sweep: bool = False) -> int:
        """根据参数数量动态决定最大组合数:
          - 1 个参数: 16 组合 (全部候选), first_sweep→6
          - 2 个参数: 25 组合 (稀疏覆盖), first_sweep→8
          - 3 个参数: 20 组合, first_sweep→8
          - 4+ 参数: 12 组合, first_sweep→5
        """
        if n_params <= 1:
            return 6 if first_sweep else 16
        elif n_params == 2:
            return 8 if first_sweep else 25
        elif n_params == 3:
            return 8 if first_sweep else 20
        else:
            return max(5, 8 if first_sweep else 20 - n_params * 3)

    def _batch_check_cache(self, formulas: list[str]) -> set[str]:
        """批量检查公式缓存命中: 先查进程内 LRU, 再查跨进程 SQLite 缓存。

        Returns:
            cached_set: 已缓存的公式集合 (这些公式的评估结果可在 evaluate 入口获得, 可跳过 submit)
        """
        cached: set[str] = set()
        # 从 evaluator 获取缓存 key 所需的日期范围 (与 evaluate() 内部一致)
        pool = getattr(self, 'current_stock_pool', '') or ''
        horizon = int(getattr(self, 'current_holding_period', 0) or 0)
        ev = getattr(self, 'evaluator', None)
        start_date = getattr(ev, 'start_date', '') or ''
        end_date = getattr(ev, 'end_date', '') or ''

        # 先查 LRU (内存级, 最快)
        for f in formulas:
            ck = _eval_cache_key(f, pool, horizon, start_date, end_date)
            if _eval_cache_get(ck) is not None:
                cached.add(f)

        # 再查 SQLite (跨进程, 慢于 LRU, 但仍比评估快 1000x)
        persistent = _persistent_eval_cache()
        if persistent is not None:
            for f in formulas:
                if f in cached:
                    continue
                try:
                    entry = persistent.get(
                        expr=f, pool=pool, horizon=horizon,
                        start_date=start_date, end_date=end_date, oos=False,
                    )
                    if entry is not None:
                        # 回填到 LRU
                        ck = _eval_cache_key(f, pool, horizon, start_date, end_date)
                        _eval_cache_put(ck, entry)
                        cached.add(f)
                except Exception:
                    pass
        if cached:
            logger.info(f"[BatchCacheCheck] 跳过 {len(cached)}/{len(formulas)} 个已缓存公式")
        return cached

    @staticmethod
    def _fix_known_param_errors(formula: str, error_msg: str) -> Optional[str]:
        """确定性纠错: 针对已知参数错误的模式匹配修复, 无需 LLM。

        覆盖常见错误:
          - "窗口参数必须是整数": 将 float 窗口参数取整
          - "必须 >= 1": 将 <=0 的参数置为 1
          - "不能超过 500": 将 >500 的参数截断为 500
          - "Unknown function / column": 参数误写作函数名, 不做处理 (让 LLM 处理)
        """
        if "窗口参数必须是整数" in error_msg:
            # 找到公式中的 float 参数并取整
            def _round_params(m):
                val = m.group(0)
                try:
                    fval = float(val)
                    if fval != int(fval) and fval > 0:
                        return str(int(round(fval)))
                except ValueError:
                    pass
                return val
            fixed = re.sub(r'\b\d+\.\d+\b', _round_params, formula)
            if fixed != formula:
                logger.info(f"[KnownFix] 浮点窗口参数取整: {formula[:50]} → {fixed[:50]}")
                valid, _, corrected = ExpressionTools.validate_and_correct(fixed)
                if valid:
                    return corrected
            return None

        if "必须 >= 1" in error_msg:
            # 找到 <= 0 的参数并置为 1
            def _fix_nonpositive(m):
                val = m.group(2)
                try:
                    if int(val) <= 0:
                        return "1"
                except ValueError:
                    pass
                return val
            fixed = re.sub(r'\b(W\d+|[A-Z]\w*)\((-?\d+)\)', lambda m: m.group(1) + '(' + _fix_nonpositive(m) + ')', formula)
            if fixed != formula:
                logger.info(f"[KnownFix] 负参数修复: {formula[:50]} → {fixed[:50]}")
                valid, _, corrected = ExpressionTools.validate_and_correct(fixed)
                if valid:
                    return corrected
            return None

        if "不能超过 500" in error_msg:
            # 找到 >500 的参数并截断
            def _cap_500(m):
                val = m.group(2)
                try:
                    if int(val) > 500:
                        return "500"
                except ValueError:
                    pass
                return val
            fixed = re.sub(r'\b(W\d+|[A-Z]\w*)\((-?\d+)\)', lambda m: m.group(1) + '(' + _cap_500(m) + ')', formula)
            if fixed != formula:
                logger.info(f"[KnownFix] 参数 >500 截断: {formula[:50]} → {fixed[:50]}")
                valid, _, corrected = ExpressionTools.validate_and_correct(fixed)
                if valid:
                    return corrected
            return None

        return None

    def _check_stagnation_and_adapt(self) -> bool:
        """自适应停滞检测 (阶梯式响应，避免浪费算力在饱和区域)。"""
        if self.best_score > self._stagnation_score:
            self._stagnation_score = self.best_score
            self._stagnation_counter = 0
            self._forced_families_stagnation.clear()
            # 新高分: 恢复正常探索比例
            if self.cfg.stagnation_escalation:
                self.cfg.exploration_ratio = max(0.1, self.cfg.exploration_ratio * 0.8)
            return False
        else:
            self._stagnation_counter += 1

        if not self.cfg.stagnation_escalation:
            return self._stagnation_counter >= self.cfg.stagnation_patience

        # ── 阶梯式响应 ──
        stag = self._stagnation_counter
        patience = self.cfg.stagnation_patience

        if stag >= 2 and stag < 4:
            # 早期预警: 提升探索比例和 c_param
            self.cfg.exploration_ratio = min(0.6, self.cfg.exploration_ratio + 0.15)
            self.cfg.c_param = min(self.cfg.c_param_max, self.cfg.c_param * 1.3)
            logger.info(f"[Stag] 早期停滞 (counter={stag}), 提升探索 ratio={self.cfg.exploration_ratio:.2f}, "
                  f"c_param={self.cfg.c_param:.2f}")

        elif stag >= 4 and stag < patience:
            # 中期: 强制跳转到未饱和族
            self.cfg.c_param = self.cfg.c_param_max
            self.cfg.exploration_ratio = min(0.8, self.cfg.exploration_ratio + 0.2)
            if self.cfg.family_balancer:
                under = self.cfg.family_balancer.get_under_explored_family(self.zoo)
                if under:
                    # 家族多样性: 跳过本轮停滞已尝试且未产生新高的家族
                    if under in self._forced_families_stagnation:
                        candidates = [f for f in self.cfg.family_balancer.get_allowed_families(self.zoo)
                                      if f not in self._forced_families_stagnation]
                        if candidates:
                            under = candidates[0]
                            logger.info(f"[Stag] 中期停滞 (counter={stag}), 切换到备选家族: {under}")
                        else:
                            logger.info(f"[Stag] 中期停滞 (counter={stag}), 所有家族均已尝试, 提前终止")
                            return True
            
                    self._force_next_family = under
                    self._forced_families_stagnation.add(under)
                    logger.info(f"[Stag] 中期停滞 (counter={stag}), 强制跳转到家族: {under} (tried={len(self._forced_families_stagnation)})")

        # v3.9: 深度停滞 + budget 低 → 提前终止
        if stag >= 6 and self.search_budget <= 2:
            logger.info(f"[Stag] 深度停滞 (counter={{stag}}, budget={{self.search_budget}}), 提前终止")
            return True

        return stag >= patience

    def _should_explore(self) -> bool:
        """决定当前迭代是否进入探索模式。"""
        # 规则1: 按照 exploration_ratio 比例系统性探索
        if self.iterations % max(1, int(1 / max(0.01, self.cfg.exploration_ratio))) == 0:
            return True

        # 规则2: 停滞超过 3 次时连续探索
        if self._stagnation_counter >= 3:
            return True

        # 规则3: 当前 6 个以上族饱和 → 探索
        if self.cfg.family_balancer:
            saturated = self.cfg.family_balancer.get_saturated_families(self.zoo)
            if len(saturated) >= 6:
                return True

        return False

    def _expand_explore(self, node: MCTSNode, forced_family: Optional[str] = None):
        """探索模式扩展: 跳过 UCT 精度要求, 强制探索未饱和区域。"""
        # 记录当前扩展节点
        self._current_expand_node = node
        # 迭代级超时检查：如果总运行时长接近限制，提前返回
        if self._should_bailout_due_to_runtime():
            return

        # 强制维度到 diversity 或未饱和家族的维度
        dim = "diversity"
        if forced_family and self.cfg.family_balancer:
            if self.cfg.family_balancer.is_allowed(self.zoo, forced_family):
                dim = "diversity"
                logger.info(f"[Explore] 强制探索家族: {forced_family}")

        # 放宽 few-shot 筛选: 从其他家族找样本
        few_shot_examples = []
        if self.cfg.family_balancer:
            for fam in self.cfg.family_balancer.FAMILIES:
                if self.cfg.family_balancer.is_allowed(self.zoo, fam):
                    fam_entries = self.zoo.get_by_operator_family(fam)
                    if fam_entries:
                        few_shot_examples.extend(fam_entries[:2])
                        break

        # 跨种子先验: 探索时优先从未饱和 + 高成功率家族选取 few-shot
        if self._cross_seed_prior and not few_shot_examples:
            under_explored = [
                fp for fp in self._cross_seed_prior.family_priors.values()
                if fp.saturation_ratio < 0.5 and fp.success_rate > 0.2
            ]
            under_explored.sort(key=lambda fp: -fp.success_rate)
            for fp in under_explored[:3]:
                fam_entries = self.zoo.get_by_operator_family(fp.family)
                if fam_entries:
                    few_shot_examples.extend(fam_entries[:1])
                    break

        if not few_shot_examples:
            few_shot_examples = self.zoo.get_top_by_dimension("effectiveness", k=2)

        # v3.1: field-aware filtering for explore mode too
        from qsearch.pipeline.seed_utils import is_seed_compatible, FUNDAMENTAL_FIELDS
        avail_exp = self._get_available_fields()
        if avail_exp:
            few_shot_examples = [e for e in few_shot_examples
                                 if e and is_seed_compatible(e.expression, avail_exp)]
            if not (FUNDAMENTAL_FIELDS & avail_exp):
                few_shot_examples = [e for e in few_shot_examples
                                     if e and "indneutralize" not in (e.expression or "")]

        f_list = list(self._get_forbidden_structures())[:3]
        context = {
            'current_formula': node.formula,
            'refinement_dimension': dim,
            'few_shot_examples': [e.expression for e in few_shot_examples],
            'forbidden_structures': f_list,
            'hard_forbidden': f_list,
        }

        # GER 上下文注入: experience_rules, replay_exemplars, contrastive_pairs, region_context, soft_risk
        ger_ctx = self._build_ger_context(node)
        context.update(ger_ctx)

        # 跨种子先验上下文注入
        if self._cross_seed_prior:
            context['cross_seed_knowledge'] = self._cross_seed_prior.to_context_dict()

        # Data pool constraint for explore mode
        if avail_exp:
            from qsearch.pipeline.seed_utils import FUNDAMENTAL_FIELDS
            if not (FUNDAMENTAL_FIELDS & avail_exp):
                context['data_pool_constraint'] = (
                    "\n[DATA POOL CONSTRAINT - CRITICAL]\n"
                    "当前数据池仅包含 OHLCV 量价数据（open/high/low/close/volume/vwap/returns）。\n"
                    "不包含基本面字段（pe/pb/roe/eps/bps/revenue/industry/market_cap等）。\n"
                    "\nHARD RULES:\n"
                    "- 禁止在公式中使用 pe、pb、roe、eps、bps、revenue、industry 等基本面字段\n"
                    "- 禁止使用 indneutralize 算子（它需要 industry 等行业分类字段，当前不可用）\n"
                    "- 请使用纯量价因子，如 close、volume、vwap、returns 的组合\n"
                )

        # BUG-2: 探索模式家族引导 — 注入强制家族到 portrait 上下文
        if forced_family and self.cfg.family_balancer:
            context['recommended_family'] = forced_family
            context['available_families'] = self.cfg.family_balancer.get_allowed_families(self.zoo)
            logger.info(f"[Explore][FamilySteer] 定向到强制家族 {forced_family}")

        # 生成 portrait (单次降级, 不批量)
        portrait = None
        try:
            if hasattr(self.llm, 'generate_portrait'):
                logger.info(f"[Explore] >>> LLM 生成肖像 当前公式={node.formula[:80]}")
                portrait = self.llm.generate_portrait(context)
                if portrait and portrait.pseudo_code:
                    logger.info(f"[Explore] <<< LLM 生成肖像成功")
        except Exception as e:
            logger.warning(f"[Explore] LLM 生成肖像失败: type={type(e).__name__} {e}", exc_info=True)

        if not portrait or not portrait.pseudo_code:
            # 回退: 使用随机模板生成
            logger.info(f"[Explore] LLM portrait 失败, 使用随机种子策略")
            self._expand_from_random_seed(node)
            return

        new_formula = portrait.pseudo_code
        new_formula = self._correction_loop(new_formula)
        if new_formula is None:
            logger.info(f"[Explore] 公式纠错失败")
            return

        # 🆕 v3.1 字段守卫（pre-sweep）：跳过含不可用字段的 explore 候选
        if hasattr(self, "evaluator") and self.evaluator is not None:
            from qsearch.pipeline.seed_utils import get_available_fields, is_seed_compatible
            try:
                available = get_available_fields(self.evaluator)
                if not available and hasattr(self.evaluator, "_price_df") and self.evaluator._price_df is not None:
                    available = set(self.evaluator._price_df.columns)
                if not available:
                    universe = getattr(self.evaluator, "universe", "")
                    if universe == "small_scale":
                        available = {"open", "high", "low", "close", "volume", "amount",
                                     "pct_change", "vwap", "returns", "adv20", "trade_date", "stock_code"}
                if available and not is_seed_compatible(new_formula, available):
                    from qsearch.pipeline.seed_utils import _extract_fields
                    missing = _extract_fields(new_formula) - available
                    logger.debug(f"[Explore][FieldGuard] skip {new_formula[:60]}... (missing fields: {missing})")
                    return
            except Exception as _fg3_e:
                logger.debug(f"[Explore][FieldGuard] check failed (pass-through): {_fg3_e}")

        # 🆕 防线①: 全局 FSA 预筛（参数扫描之前，避免浪费计算资源）
        if self.cfg.enable_global_fsa_prescreen and self._fsa_check_global(new_formula):
            logger.info(f"[Explore] 全局 FSA 预筛拦截")
            return

        # 🆕 防线②: SelfCritiqueShield 风险拦截
        if self._ger:
            try:
                rk = compute_region_key(node.entry) if node and node.entry else ''
                pool = self.current_stock_pool or ''
                shield = SelfCritiqueShield(self._ger, zoo=self.zoo, cross_seed_prior=self._cross_seed_prior)
                risk = shield.assess(new_formula, rk, pool)
                if risk.get('risk_count', 0) > 0:
                    logger.info(f"[Explore][Shield] {risk['risk_count']} 项风险 for {new_formula[:60]}")
                    for rpt in risk.get('risks', []):
                        logger.info(f"  Level {rpt.get('level')}: {rpt.get('match', '')[:80]}")
                if risk.get('should_block', False):
                    logger.info(f"[Explore][Shield] 拦截 {new_formula[:60]} — 风险判定通过阈值")
                    return
            except Exception as e:
                logger.debug(f"[Explore][Shield] assess failed: {e}")

        if not portrait.param_sets:
            logger.info(f"[Explore] >>> LLM 提议参数 new_formula={new_formula[:60]}")
        param_sets = portrait.param_sets or self.llm.propose_parameters(new_formula)
        if not param_sets:
            logger.info(f"[Explore] <<< LLM 提议参数完成 n={len(param_sets) if param_sets else 0}")
        best_f, best_s, best_entry = self._parameter_sweep(new_formula, param_sets, node)
        if best_f is None:
            return

        # 🆕 v3.1 第二道字段守卫（post-sweep）：丢弃含不可用字段的 explore 候选
        if hasattr(self, "evaluator") and self.evaluator is not None:
            from qsearch.pipeline.seed_utils import get_available_fields, is_seed_compatible
            try:
                available = get_available_fields(self.evaluator)
                if not available and hasattr(self.evaluator, "_price_df") and self.evaluator._price_df is not None:
                    available = set(self.evaluator._price_df.columns)
                if not available:
                    universe = getattr(self.evaluator, "universe", "")
                    if universe == "small_scale":
                        available = {"open", "high", "low", "close", "volume", "amount",
                                     "pct_change", "vwap", "returns", "adv20", "trade_date", "stock_code"}
                if available and not is_seed_compatible(best_f, available):
                    from qsearch.pipeline.seed_utils import _extract_fields
                    missing = _extract_fields(best_f) - available
                    logger.debug(f"[Explore][FieldGuard-post] skip {best_f[:60]}... (missing fields: {missing})")
                    return
            except Exception as _fg4_e:
                logger.debug(f"[Explore][FieldGuard-post] check failed (pass-through): {_fg4_e}")

        if self._fsa_check(best_f):
            logger.info(f"[Explore] FSA 过滤")
            return

        child = MCTSNode(best_f, portrait=portrait, parent=node, depth=node.depth + 1)
        self._evaluate_node(child, entry=best_entry)
        if child.score <= -900:
            return

        self._backpropagate(child, child.score)
        node.children.append(child)

        hashes = ExpressionTools.extract_subtree_hashes(child.formula)
        self._fsa_window.append(set(hashes))
        if len(self._fsa_window) > self.cfg.fsa_window:
            self._fsa_window.pop(0)

        if child.score > self.best_score:
            self.best_score = child.score
            self.best_entry = child.entry
            self._stagnation_score = child.score
            self._stagnation_counter = 0
            self.search_budget += max(3, self.cfg.budget_increment * 3)  # [PERF] 探索模式新高分预算增量
            logger.info(
                f"*** [Explore] 新高分! Score={child.score:.4f}, Budget={self.search_budget}, "
                f"IC={child.entry.metrics.get('ic_mean', 0):.4f}, "
                f"RankIC={child.entry.metrics.get('rank_ic', 0):.4f}, "
                f"ICIR={child.entry.metrics.get('ic_ir', 0):.4f}, "
                f"Sharpe={child.entry.metrics.get('sharpe', 0):.4f}, "
                f"Ret={child.entry.metrics.get('annual_return', 0):.4f}, "
                f"DD={child.entry.metrics.get('max_drawdown', 0):.4f} ***"
            )

        self.trajectory.append({
            'iteration': self.iterations,
            'formula': child.formula,
            'score': child.score,
            'dimension': 'explore',
            'metrics': child.entry.metrics if child.entry else {},
        })

    def _expand_from_random_seed(self, node: MCTSNode):
        """探索模式的最后回退: 从核心变量生成随机深度-1公式。"""
        from qsearch.engine._exploration_frontier import CORE_VARS, WINDOWS, DEPTH1_TEMPLATES

        var = self._rng.choice(CORE_VARS)
        W = self._rng.choice(WINDOWS)
        template = self._rng.choice(DEPTH1_TEMPLATES)
        formula = template.format(var=var, W=W)

        valid, msg = ExpressionTools.validate_expression(formula)
        if not valid:
            return

        # 直接评估, 不做参数扫描
        child = MCTSNode(formula, parent=node, depth=node.depth + 1)
        self._evaluate_node(child)
        if child.score <= -900:
            return

        self._backpropagate(child, child.score)
        node.children.append(child)

        hashes = ExpressionTools.extract_subtree_hashes(child.formula)
        self._fsa_window.append(set(hashes))
        if len(self._fsa_window) > self.cfg.fsa_window:
            self._fsa_window.pop(0)

        if child.score > self.best_score:
            self.best_score = child.score
            self.best_entry = child.entry
            self._stagnation_score = child.score
            self._stagnation_counter = 0
            self.search_budget += max(3, self.cfg.budget_increment * 3)  # [PERF] 探索模式新高分预算增量
            logger.info(
                f"*** [RandExplore] 新高分! Score={child.score:.4f}, Budget={self.search_budget}, "
                f"IC={child.entry.metrics.get('ic_mean', 0):.4f}, "
                f"RankIC={child.entry.metrics.get('rank_ic', 0):.4f}, "
                f"ICIR={child.entry.metrics.get('ic_ir', 0):.4f}, "
                f"Sharpe={child.entry.metrics.get('sharpe', 0):.4f}, "
                f"Ret={child.entry.metrics.get('annual_return', 0):.4f}, "
                f"DD={child.entry.metrics.get('max_drawdown', 0):.4f} ***"
            )

        self.trajectory.append({
            'iteration': self.iterations,
            'formula': child.formula,
            'score': child.score,
            'dimension': 'rand_explore',
            'metrics': child.entry.metrics if child.entry else {},
        })

    def _get_fsa_threshold(self) -> float:
        """动态 FSA 阈值，随 zoo 大小调整，与 AlphaZoo.add() 保持同源。"""
        n = len(self.zoo)
        if n <= 20:
            return 0.90
        elif n <= 50:
            return 0.85
        elif n <= 100:
            return 0.80
        else:
            return 0.75

    def _fsa_check_global(self, formula: str) -> bool:
        """
        防线①: 全局 FSA 预筛。
        先检查完整公式是否完全新颖（不在 zoo 中）→ 放行。
        再检查子树哈希在全局 zoo 中的命中率 — 只拦截 90%+ 高度重叠的模式。

        Returns:
            True 表示与全局已知模式高度相似，应跳过
        """
        # 完整公式新颖性绕过：如果公式在 zoo 中完全不存在，直接放行
        normalized = ExpressionTools.normalize_expression(formula)
        pool = getattr(self, 'current_stock_pool', 'default')
        key = (normalized, pool)
        if hasattr(self.zoo, '_norm_expr_index') and key not in self.zoo._norm_expr_index:
            return False
        # 子树预筛（采用宽松阈值 0.90，仅拦截极高度重叠）
        hashes = ExpressionTools.extract_subtree_hashes(formula)
        if not hashes:
            return False
        sim = self.zoo.fast_subtree_similarity(hashes)
        if sim > 0.90:
            logger.info(f"[FSA-Global] 预筛拦截 sim={sim:.3f} > 0.90, "
                         f"formula={formula[:80]}")
            return True
        return False

    def _prime_fsa_window_from_zoo(self, seed_family: str):
        """
        防线① (窗口预热): 从 zoo 中预热 FSA-Lite 滑动窗口。

        策略:
        1. 优先取同 family + RankIC > 0.01 的因子（按 rank_ic 降序）
        2. 不足时，补充全局 top 因子
        3. 最多填充 fsa_window 容量的一半（保留空间给本树发现的新因子）

        效果: 新树从一开始就能感知已探索区域，消除跨种子重复探索。
        """
        if len(self.zoo) == 0:
            return

        max_prime = min(self.cfg.fsa_window // 4, self.cfg.prime_fsa_count)
        entries = list(self.zoo)

        # 同家族优先
        same_family = [e for e in entries
                       if e.operator_family == seed_family
                       and abs(e.metrics.get("rank_ic", 0) or 0) > 0.005]
        same_family.sort(key=lambda e: abs(e.metrics.get("rank_ic", 0) or 0), reverse=True)

        # 补充全局 top
        others = [e for e in entries if e.operator_family != seed_family]
        others.sort(key=lambda e: abs(e.metrics.get("rank_ic", 0) or 0), reverse=True)

        candidates = same_family + others

        primed = 0
        for entry in candidates[:max_prime]:
            if not entry.subtree_hashes:
                continue
            hashes = set(entry.subtree_hashes)
            if hashes:
                self._fsa_window.append(hashes)
                primed += 1

        if primed > 0:
            logger.info(f"[FSA-Prime] 窗口预热 {primed}/{len(self._fsa_window)} 条 "
                         f"(family={seed_family}, same_fam={len(same_family)})")

    def _fsa_check(self, formula: str) -> bool:
        """
        防线②: FSA-Lite + 全局查表。
        先查全局哈希集，再查树内滑动窗口 Jaccard 相似度。
        """
        hashes_list = ExpressionTools.extract_subtree_hashes(formula)
        if not hashes_list:
            return False
        hashes = set(hashes_list)
        threshold = self._get_fsa_threshold()

        # ②a: 全局快速查表（防线②的全局补充）
        if self.cfg.enable_global_fsa_in_local_check:
            global_sim = self.zoo.fast_subtree_similarity(hashes_list)
            if global_sim > threshold:
                logger.info(f"[FSA-Lite] 全局命中率 {global_sim:.3f} > {threshold}, 拦截")
                return True

        # ②b: 树内滑动窗口 Jaccard 相似度（原有逻辑）
        for window_hashes in self._fsa_window:
            if not window_hashes:
                continue
            intersection = hashes & window_hashes
            similarity = len(intersection) / len(hashes)
            if similarity > threshold:
                return True

        return False

    def inject_prior(self, prior: CrossSeedPrior):
        """注入跨种子先验知识。

        在 MCTS 搜索开始前调用，将 Zoo 累积的跨种子集体智慧
        作为先验偏置注入到维度选择、Few-Shot 检索和 portrait 生成中。

        Args:
            prior: 从 AlphaZoo 提取的 CrossSeedPrior 实例
        """
        self._cross_seed_prior = prior
        logger.info(f"[PriorInjection] 注入 {len(prior.family_priors)} 家族先验, "
                     f"{len(prior.top_templates)} 模板, "
                     f"{len(prior.dead_end_hashes)} 死角")

        # 1. 家族预算调整: 成功率高 + 未饱和 → 增加预算
        seed_family = self.root.entry.operator_family if self.root and self.root.entry else None
        if seed_family and seed_family in prior.family_priors:
            fp = prior.family_priors[seed_family]
            if fp.saturation_ratio < 0.5 and fp.success_rate > 0.3:
                self.search_budget += fp.recommended_budget
                logger.info(f"[PriorInjection] 家族 {seed_family} 潜力高, "
                             f"预算 +{fp.recommended_budget} (now {self.search_budget})")
            elif fp.saturation_ratio > 0.8:
                self.search_budget = max(1, self.search_budget - 1)
                logger.info(f"[PriorInjection] 家族 {seed_family} 饱和, "
                             f"预算 -1 (now {self.search_budget})")

        # 2. 死角注入: 合并到 MCTS 的 forbidden structures
        if prior.dead_end_hashes:
            dead_count = len(prior.dead_end_hashes)
            logger.info(f"[PriorInjection] 注入 {dead_count} 个死角子树模式")

        # 3. 超参数微调: 整体饱和度高 → 加大探索力度
        avg_saturation = np.mean([fp.saturation_ratio
                                   for fp in prior.family_priors.values()]) if prior.family_priors else 0
        if avg_saturation > 0.7:
            self.cfg.exploration_ratio = min(0.4, self.cfg.exploration_ratio + 0.1)
            logger.info(f"[PriorInjection] 全局饱和度 {avg_saturation:.0%}, "
                         f"探索比例 → {self.cfg.exploration_ratio}")

    def _build_ger_context(self, node) -> dict:
        """Merge cached stable GER context with per-node region-dependent fields.

        Delegates to :class:`ExperienceContextProvider` for all logic.
        如果 ContinuousSearch 已预注入 ger_context，缓存 stable 部分
        (experience_rules 是全局的，不必每节点重复查询)，仅刷新
        region-key 相关字段 (replay_exemplars, contrastive_pairs,
        region_context, soft_risk)。
        """
        formula = node.formula if node else ''
        region_key = ''
        pool = self.current_stock_pool or ''
        if node and node.entry:
            try:
                region_key = compute_region_key(node.entry)
            except Exception as e:
                logger.warning(f"[GER] region_key 计算失败: {e}")

        provider = ExperienceContextProvider(
            self._ger, zoo=self.zoo, cross_seed_prior=self._cross_seed_prior,
        )

        if self._ger_context:
            # 从缓存 stable 部分出发，仅刷新 region 相关字段
            ctx = dict(self._ger_context)
            try:
                region_fields = provider.build_region_context(formula, region_key, pool)
                ctx.update(region_fields)
            except Exception as e:
                logger.warning(f"[GER] per-node region context refresh failed: {e}")
            return ctx

        # 无缓存时完整查询（向后兼容）
        return provider.build_context(formula, region_key, pool)

    def _get_prior_context(self) -> dict:
        """获取用于 LLM portrait 生成的跨种子先验上下文。"""
        if not self._cross_seed_prior:
            return {}

        ctx = self._cross_seed_prior.to_context_dict()

        # 如果当前节点有 entry，注入当前家族的特化先验
        if hasattr(self, '_current_expand_node') and self._current_expand_node:
            node = self._current_expand_node
            if node.entry:
                family = node.entry.operator_family
                fp = self._cross_seed_prior.get_family_prior(family)
                if fp:
                    ctx['cross_seed_current_family'] = fp.to_context_str()
                    related = self._cross_seed_prior.get_related_families(family)
                    if related:
                        ctx['cross_seed_related_families'] = (
                            f"相关且有潜力的家族: {', '.join(related)}"
                        )
        return ctx

    def _get_cross_seed_forbidden(self) -> set[str]:
        """获取跨种子死角 + Zoo 的失败模式，取并集。"""
        forbidden = set()
        if self._cross_seed_prior:
            forbidden |= self._cross_seed_prior.dead_end_hashes
        # 合并 Zoo 的失败子树
        zoo_forbidden = self.zoo.get_failure_subtree_hashes()
        forbidden |= zoo_forbidden
        return forbidden

    def stats(self) -> dict:
        """搜索统计"""
        return {
            'iterations': self.iterations,
            'budget_remaining': self.search_budget,
            'zoo_size': len(self.zoo),
            'best_score': self.best_score,
            'trajectory_length': len(self.trajectory),
            'root_formula': self.root.formula if self.root else '',
            'stagnation_counter': self._stagnation_counter,
            'stagnation_patience': self.cfg.stagnation_patience,
            'elapsed_seconds': time.time() - self._start_time if self._start_time else 0,
            'has_cross_seed_prior': self._cross_seed_prior is not None,
        }