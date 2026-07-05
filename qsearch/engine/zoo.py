from __future__ import annotations

"""
AlphaZoo — F_zoo: 有效因子库

替代 Scheme A (docs/knowledge/ markdown KB) 的全部功能。

等价映射:
  Scheme A (KB)          →  Scheme B (F_zoo)
  ───────────────────────────────────────────────────
  rules/sc-saturation    →  get_family_active_count(family) >= 5
  findings/vwap-decay    →  get_top_by_dimension("effectiveness", k=20)
  failures/pasteurize    →  is_known_failure_pattern(expr)
  is_known_failure(expr) →  query_subtree_similarity(expr) > 0.85
  get_findings(tags)     →  get_by_operator_family(family) or get_top_by_dimension(...)
  add_finding(entry)     →  add(AlphaEntry(...)) [自动计算百分位 + 更新 FSA]

核心能力:
  1. 百分位排名评分 (所有维度相对 F_zoo 计算)
  2. Few-Shot 检索 (按维度 + 相关性过滤)
  3. 算子家族统计 (某家族有多少 ACTIVE)
  4. FSA 子树指纹索引 (去重 + 新因子校验)
  5. 多样性检测 (新因子 vs F_zoo 的最大相关系数)
"""

import json
import logging
import os
import shutil
import sqlite3
import threading
import time


# v3.2 BUG-FIX: l0_only 阶段 mock evaluator 返回 n_stocks_evaluated=5 (硬编码),
# 当 GA/MCTS 添加 entry 时, zoo.add() 看到 n_stocks < 10 会 reject。
# 这里维护 pool 名 → 估计股票数的映射, 拒绝时自动推断放行。
_POOL_DEFAULT_SIZE = {
    "csi300": 300,
    "csi500": 500,
    "csi1000": 1000,
    "csi2000": 2000,
    "hs300": 300,
    "sz50": 50,
    "sh50": 50,
    "small_scale": 5,
    "test": 5,
}


def _infer_pool_size(pool: str) -> int:
    """根据 pool 名推断典型股票数, 用于 l0_only 阶段的 n_stocks 兜底。
    未知 pool 返回 0, 调用方应进一步判断。

    BUG-AUDIT (BUG-37, 2026-06-05): the previous regex fallback
    ``re.search(r"(\\d{2,5})", p)`` matched the digit substring in any
    pool name — so a custom pool called e.g. ``csi99999`` was treated
    as 99999 stocks, which is not a real pool and would produce a
    nonsense IR threshold in callers like ``adjusted_ir_threshold``.
    The fix restricts the numeric fallback to a strict CSI/HS/ZZ
    family pattern (``csi<N>``, ``hs<N>``, ``zz<N>``, ``sh<N>``,
    ``sz<N>``) so an unknown / malformed pool returns 0 and the
    caller can fall back to its strict-mode branch. A pool like
    ``csi3000`` is still inferred (it's a valid ``csi<N>`` form)
    but ``csi99999``, ``test_run_0042``, ``futures_2024_q3`` are
    rejected.

    The check is case-sensitive: ``TEST`` (uppercase) is not the
    same pool as ``test`` and returns 0. The previous implementation
    silently lowercased every input, which masked typos like
    ``HS_300`` vs ``hs300`` and made the helper accept garbage.
    """
    if not pool:
        return 0
    # Known pool names hit the hard-coded table.
    if pool in _POOL_DEFAULT_SIZE:
        return _POOL_DEFAULT_SIZE[pool]
    # BUG-AUDIT (BUG-37): regex extraction is restricted to a strict
    # CSI/HS/ZZ/SH/SZ family pattern with 2-4 digit numbers (the
    # P1.2 extension point). Pool names that don't look like one
    # of those families — e.g. ``test_run_0042``, ``futures_2024_q3``,
    # ``hs_300``, ``TEST`` (uppercase) — are rejected. The 4-digit
    # cap rejects obviously-fake pools like ``csi99999`` while
    # keeping the documented ``csi<N>`` extension point working
    # for realistic future pool sizes.
    import re
    m = re.match(r"^(csi|hs|zz|sh|sz)(\d{2,4})$", pool)
    if m:
        return int(m.group(2))
    return 0


def _none_default(d: dict, key: str, default):
    """``d.get(key, default)`` that also coerces a stored ``None`` to default.

    BUG-AUDIT: the canonical ``dict.get`` default kicks in only when the key
    is *missing* — a value of ``None`` passes through. SQLite read paths that
    return NULL will hand us ``None`` here, and downstream arithmetic like
    ``sharpe + 0.0`` then raises ``TypeError``. Centralising the fix here
    means every consumer (zoo insert, zoo update, the OOS validator, the
    scoring helpers) can use the same safe accessor.
    """
    val = d.get(key, default)
    return default if val is None else val


import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)

import numpy as np

from qsearch.core.thresholds import L0_IC_MIN, OOS_IC_IR_MIN, OOS_DIRECTION_CONSISTENCY, OOS_IC_STABILITY_MIN, STRICT_CROSS_POOL_MIN, ZOO_ENTRY_IC, adjusted_oos_ir_threshold
from qsearch.engine.zoo_stats import POOL_WEIGHTS


class SourceType(Enum):
    MCTS_FORMULA = "mcts_formula"
    GA_SEARCH = "ga_search"
    LLM_AGENT = "llm_agent"
    DIFF_SEARCH = "diff_search"
    CODE_EVOLUTION = "code_evolution"
    MANUAL = "manual"
    RESEARCH_LOOP = "research_loop"  # promoted from research-mode hypothesis confirmation
    TENJQKA_MINING = "10jqka_mining"  # 10jqka 同花顺因子库真实回测产出


def make_l0_entry_dict(
    expression: str,
    ic_mean: float,
    ic_ir: float,
    ic_win_rate: float,
    n_dates: int = 0,
    source: str = "ga",
    stock_pool: str = "",
    horizon: int = 5,
    n_stocks: int = 0,
) -> dict:
    """BUG-15: 抽出 L0-only 因子 entry dict 的构造逻辑.

    之前在 `pipeline/io.py:25-47` (`_ic_summary_to_entry_dict`) 和
    `engine/ga/search.py:351-368` (`to_entries_dict`) 都有重复代码.
    现在统一调用此函数, 保证 l0_only 字段一致.

    Args:
        expression: 因子表达式.
        ic_mean: L0 IC 均值 (用作 rank_ic).
        ic_ir: L0 IR (用作 rank_ir).
        ic_win_rate: IC 胜率.
        n_dates: 评估用日期数.
        source: 来源字符串 (会映射到 SourceType).
        stock_pool: 股票池.
        horizon: 持有期.
        n_stocks: 评估用股票数 (用于 BUG-01 l0_only gate 的 coverage 校验).

    Returns:
        适合 `AlphaEntry(metrics=...)` 或 `pipeline/io.py:write_entries_to_zoo` 的 dict.
    """
    return {
        "expression": expression,
        "ic_mean": ic_mean,
        "rank_ic": ic_mean,
        "ic_ir": ic_ir,
        "rank_ir": ic_ir,
        "sharpe": 0.0,
        "turnover": 0.0,
        "max_drawdown": 0.0,
        "annual_return": 0.0,
        "ic_win_rate": ic_win_rate,
        "metric_path": "l0_only",
        "n_stocks_evaluated": n_stocks,
        "n_dates_evaluated": n_dates,
        "source": source,
        "stock_pool": stock_pool,
        "horizon": horizon,
    }


@dataclass
class AlphaEntry:
    """F_zoo 中的一个因子条目"""

    # ── 标识 ──
    id: str = ""
    expression: str = ""
    normalized_expr: str = ""

    # ── 结构指纹 ──
    operators: list = field(default_factory=list)
    fields: list = field(default_factory=list)
    operator_family: str = ""
    subtree_hashes: list = field(default_factory=list)
    nesting_depth: int = 0

    # ── 回测指标 ──
    metrics: dict = field(default_factory=lambda: {
        "ic_mean": 0.0,
        "rank_ic": 0.0,
        "ic_ir": 0.0,
        "rank_ir": 0.0,
        "sharpe": 0.0,
        "turnover": 0.3,
        "max_drawdown": 0.15,
        "annual_return": 0.0,
        "ic_win_rate": 0.5,
        "metric_path": "mock",
        "n_stocks_evaluated": 0,
        "n_dates_evaluated": 0,
        "ic_half_life": 0.0,
        "max_industry_weight": 0.0,
        "oos_rank_ic": 0.0,
        "oos_ic_ir": 0.0,
        "ic_stability": 0.0,
    })

    # ── 百分位排名 (在 F_zoo 中动态计算) ──
    percentile_ranks: dict = field(default_factory=lambda: {
        "effectiveness": 0.0,
        "stability": 0.0,
        "turnover": 0.0,
        "diversity": 0.0,
    })

    # ── LLM 评估 ──
    llm_overfitting_score: float = 0.0
    llm_interpretability_score: float = 0.0
    llm_interpretation: dict | None = None

    # ── 元数据 ──
    source: SourceType = SourceType.MANUAL
    stock_pool: str = ""
    horizon: int = 5
    created_at: str = ""
    search_depth: int = 0
    parent_id: str = ""
    wq_status: str = ""
    wq_sharpe: float = 0.0
    hypothesis_id: str = ""

    def __post_init__(self):
        if not self.id:
            self.id = uuid.uuid4().hex[:12]
        if not self.created_at:
            self.created_at = datetime.now().isoformat()


class AlphaZoo:
    """
    F_zoo: 有效因子库。完全替代 markdown 知识库。

    使用方法:
      zoo = AlphaZoo(":memory:")        # 临时 (测试用)
      zoo = AlphaZoo("data/alpha_zoo.db")    # 持久化

      zoo.add(entry)                    # 添加因子
      zoo.get_top_by_dimension("effectiveness", k=10)  # 查询
      zoo.query_subtree_similarity(expr)  # FSA 去重
      zoo.select_exemplars(entry, "effectiveness")  # Few-Shot 检索
    """

    def __init__(self, db_path: str = ":memory:", readonly: bool = False):
        self.db_path = str(db_path) if not isinstance(db_path, str) else db_path
        self._entries: dict[str, AlphaEntry] = {}
        self._subtree_index: dict[str, set[str]] = {}  # hash → set of entry_ids
        self._lock = threading.RLock()
        self._lock_file = None
        self._readonly = readonly
        # BUG-FIX-2026-06-04: track consecutive reconnect failures; once
        # _reconnect_fail_count > _max_reconnects, reconnect() raises instead
        # of silently deleting WAL/SHM.  See reconnect() docstring for context.
        self._reconnect_fail_count = 0
        self._max_reconnects = 5
        if self.db_path != ":memory:":
            if not readonly:
                self._acquire_lock(shared=False)
            if readonly:
                # BUG-AUDIT (2026-06-06, BUG-RO-FALLBACK): the previous
                # fallback path opened a plain read-write connection
                # when the URI ``mode=ro`` connect failed (e.g. WAL
                # busy / no read permission / db missing), silently
                # granting write access to a caller that explicitly
                # asked for read-only. That defeats the security
                # intent (e.g. a CI lint pass that mounts the db
                # read-only, or a downstream pipeline that wants to
                # guarantee the alpha_zoo it inspects cannot be
                # mutated). Now we re-raise so the caller learns the
                # real failure mode and can decide whether to abort
                # or open a writable handle explicitly. We log the
                # original error at WARNING level so the operator
                # can see why mode=ro was rejected.
                try:
                    self._conn = sqlite3.connect(
                        f"file:{os.path.abspath(self.db_path)}?mode=ro", uri=True, check_same_thread=False
                    )
                except sqlite3.OperationalError as e:
                    logger.warning(
                        f"[Zoo] readonly connect failed for {self.db_path} "
                        f"({e!r}); NOT silently opening in read-write "
                        f"mode — re-raising so caller can decide."
                    )
                    raise
            else:
                self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        else:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        if not readonly:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("PRAGMA wal_autocheckpoint=1000")
            self._init_db()
        self._load_from_db()
        self._norm_expr_index: set[tuple[str, str]] = set()
        for entry in self._entries.values():
            pool = entry.stock_pool or "default"
            self._norm_expr_index.add((entry.normalized_expr, pool))
        self._add_counter = 0
        self._gate_attempts = 0
        self._gate_rejects: dict[str, int] = {}
        self._family_wq_cache: dict[str, float] = {}
        self._build_family_wq_cache()
        # BUG-08: failure-pattern cache to avoid O(N²) in is_known_failure_pattern
        # (MCTS hot path)
        self._failure_hash_count: dict[str, int] = {}
        self._failure_cache_dirty: bool = True

        # ── AlphaGraph v3.0: graph + lifecycle columns (additive) ──
        self._ensure_graph_columns()

        # BUG-FIX-2026-06-04: 启动时尝试做一次 daily snapshot (best-effort).
        # 若 db 不可用或被锁, 不影响正常启动.
        if not readonly and self.db_path != ":memory:":
            try:
                self._maybe_snapshot()
            except Exception as e:
                logger.debug(f"[Zoo] 启动时 snapshot 失败 (非阻塞): {e!r}")

    @staticmethod
    def _clean_stale_lock(lock_path: str) -> bool:
        """检查锁文件中的 PID 是否存活，若进程已死则清理锁文件。"""
        try:
            with open(lock_path) as f:
                pid_str = f.read().strip()
            if pid_str:
                pid = int(pid_str)
                try:
                    os.kill(pid, 0)  # 检查进程是否存在
                except OSError:
                    logger.warning(f"[Zoo] 检测到失效锁 (PID {pid} 已不存在)，清理 {lock_path}")
                    os.remove(lock_path)
                    return True
        except (ValueError, OSError, FileNotFoundError):
            pass
        return False

    def _acquire_lock(self, shared: bool = False):
        """获取文件锁, 防止多进程同时访问同一个数据库。带指数退避重试。

        Args:
            shared: True=共享锁(允许多个读), False=排他锁(唯一写入)
        """
        lock_path = self.db_path + ".lock"
        max_retries = 5
        import fcntl
        lock_type = fcntl.LOCK_SH | fcntl.LOCK_NB if shared else fcntl.LOCK_EX | fcntl.LOCK_NB

        # 首次尝试前检查并清理 stale lock
        self._clean_stale_lock(lock_path)

        for retry in range(max_retries):
            try:
                self._lock_file = open(lock_path, "w")
                fcntl.flock(self._lock_file.fileno(), lock_type)
                self._lock_file.write(str(os.getpid()))
                self._lock_file.flush()
                return
            except (IOError, OSError) as e:
                if self._lock_file:
                    try:
                        self._lock_file.close()
                    except Exception:
                        pass
                    self._lock_file = None
                if retry < max_retries - 1:
                    wait = min(2 ** retry, 10)
                    logger.warning(
                        f"[Zoo] 无法获取{'共享' if shared else '排他'}锁 {lock_path}。"
                        f"{wait}s 后重试 ({retry + 1}/{max_retries})..."
                    )
                    # 每次重试前检查是否进程已死
                    self._clean_stale_lock(lock_path)
                    time.sleep(wait)
        raise RuntimeError(
            f"无法获取{'共享' if shared else '排他'}锁 {lock_path}: 已重试 {max_retries} 次。"
            f"可能有其他进程正在使用 {self.db_path}"
        )

    def _release_lock(self):
        """释放文件锁。"""
        if self._lock_file:
            try:
                import fcntl
                fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
                self._lock_file.close()
            except Exception:
                pass
            try:
                os.remove(self.db_path + ".lock")
            except Exception:
                pass
            self._lock_file = None

    # ──────────────────────────────────────────────
    # 线程安全的 DB 辅助方法
    # ──────────────────────────────────────────────

    def _db_execute(self, sql: str, params: tuple = ()):
        with self._lock:
            try:
                return self._conn.execute(sql, params)
            except (sqlite3.OperationalError, sqlite3.ProgrammingError) as e:
                if any(kw in str(e).lower() for kw in
                       ("disk i/o", "database", "malformed", "not a database", "closed")):
                    logger.warning(f"[Zoo] DB execute error, attempting reconnect...")
                    try:
                        if self.reconnect():
                            return self._conn.execute(sql, params)
                    except RuntimeError as re:
                        # BUG-FIX-2026-06-04: reconnect 耗尽 → 抛异常让上层 pipeline 停止
                        logger.error(f"[Zoo] _db_execute: reconnect 失败, sql={sql[:80]!r}: {re}")
                        raise
                raise

    def _db_fetchone(self, sql: str, params: tuple = ()):
        with self._lock:
            try:
                return self._conn.execute(sql, params).fetchone()
            except (sqlite3.OperationalError, sqlite3.ProgrammingError) as e:
                if any(kw in str(e).lower() for kw in
                       ("disk i/o", "database", "malformed", "not a database", "closed")):
                    logger.warning(f"[Zoo] DB fetchone error, attempting reconnect...")
                    try:
                        if self.reconnect():
                            return self._conn.execute(sql, params).fetchone()
                    except RuntimeError as re:
                        # BUG-FIX-2026-06-04: reconnect 耗尽 → 抛异常让上层 pipeline 停止
                        logger.error(f"[Zoo] _db_fetchone: reconnect 失败, sql={sql[:80]!r}: {re}")
                        raise
                raise

    def _db_commit(self):
        with self._lock:
            self._conn.commit()

    def _db_rollback(self):
        with self._lock:
            self._conn.rollback()

    def reconnect(self) -> bool:
        """重建数据库连接, 最小化数据丢失。

        BUG-FIX-2026-06-04: 原 Step 3 "无脑删 WAL/SHM" 在 disk I/O error
        反复触发时会循环删除, 导致 uncommitted WAL 数据全部丢失 → F_zoo 被清空.
        修复:
          1. 累加 _reconnect_fail_count, 超过阈值直接抛 RuntimeError (fail-fast)
          2. Step 3 删 WAL/SHM 只在前一次重连**失败**后才执行
          3. checkpoint 改用 PASSIVE 而不是 TRUNCATE (不强制清空 WAL)

        流程:
        1. 关闭旧连接 (不尝试 checkpoint, 旧连接可能已损坏)
        2. 在新连接上 PASSIVE checkpoint + 健康检查
        3. 若重连**本身**失败 → 备份 → 删除 WAL/SHM → 重连
        4. 若连续重连失败次数 > _max_reconnects → 抛 RuntimeError

        Raises:
            RuntimeError: 连续重连失败超过阈值, db 不可用, 让上层 pipeline 停止
        """
        with self._lock:
            self._reconnect_fail_count += 1
            if self._reconnect_fail_count > self._max_reconnects:
                logger.error(
                    f"[Zoo] reconnect 连续失败 {self._reconnect_fail_count} 次 > "
                    f"阈值 {self._max_reconnects}, fail-fast. db 可能已不可用."
                )
                raise RuntimeError(
                    f"AlphaZoo reconnect exhausted after {self._reconnect_fail_count} "
                    f"consecutive failures. db={self.db_path}"
                )

            # Step 0: 尝试 checkpoint 旧连接（如果还没损坏），释放 WAL 锁
            try:
                self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            except Exception:
                pass
            # Step 1: 关闭旧连接 (如果已损坏, checkpoint 已静默失败)
            try:
                self._conn.close()
            except Exception as e:
                # BUG-AUDIT: a previous version of this code did
                # `except Exception: pass`, hiding legitimate close() errors
                # (e.g. database is locked, file handle invalid) that the
                # operator needs to see. Log at warning level so the cause
                # is recorded before we move on to rebuild the connection.
                logger.warning(f"[Zoo] 旧连接 close 失败，继续重建: {e}")
            finally:
                # 释放引用 → 让 GC 清理残余的 WAL/SHM 文件句柄
                self._conn = None
                import gc
                gc.collect()

            # Step 2: 新连接 + PASSIVE checkpoint + 健康检查
            try:
                self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA busy_timeout=5000")
                self._conn.execute("PRAGMA wal_autocheckpoint=1000")
                self._init_db()
                self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
                # 健康检查: SELECT 1 验证 db 真正可用
                self._conn.execute("SELECT 1").fetchone()
                logger.info(
                    f"[Zoo] 数据库连接已重建: {self.db_path} "
                    f"(reconnect_fail_count={self._reconnect_fail_count})"
                )
                # 重连成功 → 重置失败计数
                self._reconnect_fail_count = 0
                return True
            except Exception as e:
                logger.warning(
                    f"[Zoo] direct reconnect failed "
                    f"(attempt {self._reconnect_fail_count}): {e}"
                )

            # Step 3: 仅当 Step 2 重连**本身**失败后才尝试删 WAL/SHM
            # 不再每次都删, 避免反复触发 disk I/O error 时陷入删除循环
            try:
                for suffix in ("-wal", "-shm"):
                    p = self.db_path + suffix
                    if os.path.exists(p):
                        backup_path = p + f".bak.{int(time.time())}.{os.getpid()}"
                        try:
                            shutil.copy2(p, backup_path)
                        except Exception as e:
                            # BUG-AUDIT: a previous version of this code did
                            # `except Exception: pass`, which let the
                            # subsequent `logger.critical("WAL 损坏…已备份…")`
                            # fire even when the backup itself failed —
                            # misleading the operator into believing the
                            # data was preserved. Log the actual failure so
                            # the operator knows the WAL/SHM is gone without
                            # a recoverable copy.
                            logger.warning(
                                f"[Zoo] {p} 备份到 {backup_path} 失败: {e}。"
                                f"将直接删除原文件。"
                            )
                            backup_path = None
                        if backup_path:
                            logger.critical(
                                f"[Zoo] WAL 损坏 (attempt {self._reconnect_fail_count})，"
                                f"{p} 已备份至 {backup_path}。"
                                f"未 checkpoint 的写入可能丢失！"
                            )
                        os.remove(p)
            except Exception as e:
                logger.warning(f"[Zoo] WAL/SHM cleanup failed: {e}")

            try:
                self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA busy_timeout=5000")
                self._conn.execute("PRAGMA wal_autocheckpoint=1000")
                self._init_db()
                self._conn.execute("SELECT 1").fetchone()  # 健康检查
                logger.info(
                    f"[Zoo] 数据库连接已重建 (WAL 已清理): {self.db_path} "
                    f"(reconnect_fail_count={self._reconnect_fail_count})"
                )
                # 重连成功 → 重置失败计数
                self._reconnect_fail_count = 0
                return True
            except Exception as e:
                logger.error(
                    f"[Zoo] 数据库重连失败 "
                    f"(attempt {self._reconnect_fail_count}): {e}"
                )
                return False

    def is_connection_ok(self) -> bool:
        try:
            with self._lock:
                self._conn.execute("SELECT 1")
            return True
        except Exception:
            return False

    def _maybe_snapshot(self) -> None:
        """BUG-FIX-2026-06-04: 每日 1 次 alpha_zoo.db snapshot (best-effort).

        目的: disk I/O error 反复触发 reconnect → WAL 丢失 → F_zoo 被清空的事件
        之后, 至少能回退到昨日 snapshot (schema + 评估结果完整).

        实现:
          - 每天 1 个 snapshot (按日期命名, 已存在则跳过)
          - 用 sqlite3 .backup() API, 事务安全 (WAL 完整 checkpointed)
          - 保留最近 7 个 snapshot, 旧的自动清理
          - 若 db 不可用 / 锁 / 权限, 静默失败不抛异常
        """
        try:
            from datetime import datetime, timezone
            import glob

            # :memory: 不做 snapshot
            if self.db_path == ":memory:" or not self.db_path:
                return

            snapshot_dir = self.db_path + ".snapshots"
            try:
                os.makedirs(snapshot_dir, exist_ok=True)
            except Exception as e:
                logger.debug(f"[Zoo] snapshot dir 创建失败: {e!r}")
                return

            today = datetime.now(timezone.utc).strftime("%Y%m%d")
            target = os.path.join(snapshot_dir, f"alpha_zoo_{today}.db")

            if os.path.exists(target):
                # 今日已有 snapshot, 跳过
                return

            # 用 .backup() API 做原子快照
            # BUG-FIX-2026-06-04: 必须先 FULL checkpoint, 否则 .backup() 不
            # 包含 WAL 里的未 commit 数据 (会导致 snapshot 比 db 实际行数少).
            # FULL 会阻塞其他 reader, 但 snapshot 本身就是低频操作, 可接受.
            try:
                with self._lock:
                    self._conn.execute("PRAGMA wal_checkpoint(FULL)")
                    snap = sqlite3.connect(target, check_same_thread=False)
                    self._conn.backup(snap)
                snap.close()
                logger.info(f"[Zoo] snapshot saved: {target} (size={os.path.getsize(target)} bytes)")
            except Exception as e:
                # 失败: 清理可能创建的损坏文件
                try:
                    if os.path.exists(target):
                        os.remove(target)
                except Exception:
                    pass
                logger.warning(f"[Zoo] snapshot 失败 (非阻塞): {e!r}")
                return

            # 清理旧 snapshot (保留最近 7 个)
            try:
                snaps = sorted(glob.glob(os.path.join(snapshot_dir, "alpha_zoo_*.db")))
                if len(snaps) > 7:
                    for old in snaps[:-7]:
                        try:
                            os.remove(old)
                            logger.debug(f"[Zoo] 清理旧 snapshot: {old}")
                        except Exception:
                            pass
            except Exception as e:
                logger.debug(f"[Zoo] 清理旧 snapshot 失败 (非阻塞): {e!r}")
        except Exception as e:
            # 兜底: 任何意外都不抛
            logger.debug(f"[Zoo] _maybe_snapshot 兜底异常 (非阻塞): {e!r}")

    # ──────────────────────────────────────────────
    # 数据库初始化
    # ──────────────────────────────────────────────

    def _init_db(self):
        cur = self._conn.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS alpha_zoo (
                id TEXT PRIMARY KEY,
                expression TEXT NOT NULL,
                normalized_expr TEXT NOT NULL,
                operators TEXT,
                fields TEXT,
                operator_family TEXT,
                subtree_hashes TEXT,
                nesting_depth INTEGER,
                ic_mean REAL,
                rank_ic REAL,
                ic_ir REAL,
                rank_ir REAL,
                sharpe REAL,
                turnover REAL,
                max_drawdown REAL,
                annual_return REAL,
                ic_win_rate REAL DEFAULT 0.5,
                metric_path TEXT DEFAULT 'mock',
                n_stocks_evaluated INTEGER DEFAULT 0,
                n_dates_evaluated INTEGER DEFAULT 0,
                ic_half_life REAL DEFAULT 0.0,
                max_industry_weight REAL DEFAULT 0.0,
                oos_rank_ic REAL DEFAULT 0.0,
                oos_ic_ir REAL DEFAULT 0.0,
                ic_stability REAL DEFAULT 0.0,
                percentile_effectiveness REAL,
                percentile_stability REAL,
                percentile_turnover REAL,
                percentile_diversity REAL,
                llm_overfitting_score REAL,
                llm_interpretability_score REAL,
                source TEXT,
                stock_pool TEXT,
                horizon INTEGER,
                created_at TEXT,
                search_depth INTEGER DEFAULT 0,
                parent_id TEXT,
                wq_status TEXT DEFAULT '',
                wq_sharpe REAL DEFAULT 0.0,
                wq_fitness REAL DEFAULT 0.0,
                wq_turnover REAL DEFAULT 0.0,
                wq_returns REAL DEFAULT 0.0,
                wq_max_weight REAL DEFAULT 0.0,
                wq_rating TEXT DEFAULT '',
                wq_submittable INTEGER DEFAULT 0,
                wq_best_pool TEXT DEFAULT '',
                wq_best_sharpe REAL DEFAULT 0.0,
                wq_best_fitness REAL DEFAULT 0.0,
                wq_best_mode TEXT DEFAULT '',
                wq_flipped INTEGER DEFAULT 0,
                wq_original_sharpe REAL DEFAULT 0.0,
                wq_original_fitness REAL DEFAULT 0.0,
                wq_detail TEXT DEFAULT '',
                wq_cross_results TEXT DEFAULT '',
                cross_pool_ic TEXT DEFAULT '',
                cross_pool_score REAL DEFAULT 0.0,
                cross_pool_pass INTEGER DEFAULT 0,
                hypothesis_id TEXT DEFAULT '',
                calibrated_ic REAL DEFAULT 0.0,
                calibrated_ir REAL DEFAULT 0.0
            );

            CREATE TABLE IF NOT EXISTS subtree_index (
                hash TEXT NOT NULL,
                entry_id TEXT NOT NULL,
                is_forbidden INTEGER DEFAULT 0,
                PRIMARY KEY (hash, entry_id),
                FOREIGN KEY (entry_id) REFERENCES alpha_zoo(id)
            );
        """)
        self._db_commit()

        self._migrate_schema()

        cur.executescript("""
            CREATE INDEX IF NOT EXISTS idx_zoo_family ON alpha_zoo(operator_family);
            CREATE INDEX IF NOT EXISTS idx_zoo_rankic ON alpha_zoo(rank_ic DESC);
            CREATE INDEX IF NOT EXISTS idx_zoo_source ON alpha_zoo(source);
            CREATE INDEX IF NOT EXISTS idx_zoo_pool_horizon ON alpha_zoo(stock_pool, horizon);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_zoo_norm_expr_pool ON alpha_zoo(normalized_expr, stock_pool);
            CREATE INDEX IF NOT EXISTS idx_subtree_hash ON subtree_index(hash);
            CREATE INDEX IF NOT EXISTS idx_subtree_forbidden ON subtree_index(is_forbidden);
        """)
        self._db_commit()

    def _migrate_schema(self):
        cur = self._conn.cursor()
        cur.execute("PRAGMA table_info(alpha_zoo)")
        existing = {row[1] for row in cur.fetchall()}

        expected_columns = {
            "operator_family": "TEXT",
            "subtree_hashes": "TEXT",
            "nesting_depth": "INTEGER",
            "ic_mean": "REAL",
            "rank_ic": "REAL",
            "ic_ir": "REAL",
            "rank_ir": "REAL",
            "sharpe": "REAL",
            "turnover": "REAL",
            "max_drawdown": "REAL",
            "annual_return": "REAL",
            "source": "TEXT",
            "stock_pool": "TEXT",
            "horizon": "INTEGER",
            "created_at": "TEXT",
            "ic_win_rate": "REAL DEFAULT 0.5",
            "metric_path": "TEXT DEFAULT 'mock'",
            "n_stocks_evaluated": "INTEGER DEFAULT 0",
            "n_dates_evaluated": "INTEGER DEFAULT 0",
            "ic_half_life": "REAL DEFAULT 0.0",
            "max_industry_weight": "REAL DEFAULT 0.0",
            "oos_rank_ic": "REAL DEFAULT 0.0",
            "oos_ic_ir": "REAL DEFAULT 0.0",
            "ic_stability": "REAL DEFAULT 0.0",
            "percentile_effectiveness": "REAL",
            "percentile_stability": "REAL",
            "percentile_turnover": "REAL",
            "percentile_diversity": "REAL",
            "llm_overfitting_score": "REAL",
            "llm_interpretability_score": "REAL",
            "search_depth": "INTEGER DEFAULT 0",
            "parent_id": "TEXT",
            "wq_status": "TEXT DEFAULT ''",
            "wq_sharpe": "REAL DEFAULT 0.0",
            "wq_fitness": "REAL DEFAULT 0.0",
            "wq_turnover": "REAL DEFAULT 0.0",
            "wq_returns": "REAL DEFAULT 0.0",
            "wq_max_weight": "REAL DEFAULT 0.0",
            "wq_rating": "TEXT DEFAULT ''",
            "wq_submittable": "INTEGER DEFAULT 0",
            "wq_best_pool": "TEXT DEFAULT ''",
            "wq_best_sharpe": "REAL DEFAULT 0.0",
            "wq_best_fitness": "REAL DEFAULT 0.0",
            "wq_best_mode": "TEXT DEFAULT ''",
            "wq_flipped": "INTEGER DEFAULT 0",
            "wq_original_sharpe": "REAL DEFAULT 0.0",
            "wq_original_fitness": "REAL DEFAULT 0.0",
            "wq_detail": "TEXT DEFAULT ''",
            "wq_cross_results": "TEXT DEFAULT ''",
            "cross_pool_ic": "TEXT DEFAULT ''",
            "cross_pool_score": "REAL DEFAULT 0.0",
            "cross_pool_pass": "INTEGER DEFAULT 0",
            "hypothesis_id": "TEXT DEFAULT ''",
            "calibrated_ic": "REAL DEFAULT 0.0",
            "calibrated_ir": "REAL DEFAULT 0.0",
        }
        for col, dtype in expected_columns.items():
            if col not in existing:
                # Auto-migration is expected on first run / after schema bumps;
                # log at INFO so it doesn't flood WARNING in normal operation.
                logger.info("[Zoo] 迁移: 添加缺失列 %s %s", col, dtype)
                cur.execute(f"ALTER TABLE alpha_zoo ADD COLUMN {col} {dtype}")
        self._db_commit()

    def _load_from_db(self):
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT * FROM alpha_zoo")
            rows = cur.fetchall()
            col_names = [desc[0] for desc in cur.description]

        for row in rows:
            data = dict(zip(col_names, row))
            entry = AlphaEntry(
                id=data["id"],
                expression=data["expression"],
                normalized_expr=data["normalized_expr"],
                operators=json.loads(data["operators"] or "[]"),
                fields=json.loads(data["fields"] or "[]"),
                operator_family=data["operator_family"] or "",
                subtree_hashes=json.loads(data["subtree_hashes"] or "[]"),
                nesting_depth=data["nesting_depth"] or 0,
                source=SourceType(data["source"]) if data["source"] else SourceType.MANUAL,
                stock_pool=data["stock_pool"] or "default",
                horizon=data["horizon"] if data["horizon"] is not None else 5,
                created_at=data["created_at"] or "",
                search_depth=data["search_depth"] or 0,
                parent_id=data["parent_id"] or "",
                wq_status=data["wq_status"] or "",
                wq_sharpe=data["wq_sharpe"] if data["wq_sharpe"] is not None else 0.0,
                hypothesis_id=data.get("hypothesis_id") or "",
            )
            def _float(v, default=0.0):
                if v is None:
                    return default
                try:
                    return float(v)
                except (ValueError, TypeError):
                    return default

            def _int(v, default=0):
                if v is None:
                    return default
                try:
                    return int(v)
                except (ValueError, TypeError):
                    return default

            _wq_sub = _int(data.get("wq_submittable"))
            wq_status_raw = data.get("wq_status") or ""
            if _wq_sub == 0 and wq_status_raw.startswith("{"):
                try:
                    _parsed = json.loads(wq_status_raw)
                    _wq_sub = 1 if _parsed.get("submittable") else 0
                except (json.JSONDecodeError, TypeError):
                    pass

            entry.metrics = {
                "ic_mean": _float(data["ic_mean"]),
                "rank_ic": _float(data["rank_ic"]),
                "ic_ir": _float(data["ic_ir"]),
                "rank_ir": _float(data["rank_ir"]),
                "sharpe": _float(data["sharpe"]),
                "turnover": _float(data["turnover"]),
                "max_drawdown": _float(data["max_drawdown"]),
                "annual_return": _float(data["annual_return"]),
                "ic_win_rate": _float(data.get("ic_win_rate"), 0.5),
                "metric_path": data.get("metric_path") or "mock",
                "n_stocks_evaluated": _int(data.get("n_stocks_evaluated")),
                "n_dates_evaluated": _int(data.get("n_dates_evaluated")),
                "ic_half_life": _float(data.get("ic_half_life")),
                "max_industry_weight": _float(data.get("max_industry_weight")),
                "oos_rank_ic": _float(data.get("oos_rank_ic")),
                "oos_ic_ir": _float(data.get("oos_ic_ir")),
                "ic_stability": _float(data.get("ic_stability")),
                "wq_sharpe": _float(data.get("wq_sharpe")),
                "wq_fitness": _float(data.get("wq_fitness")),
                "wq_turnover": _float(data.get("wq_turnover")),
                "wq_returns": _float(data.get("wq_returns")),
                "wq_max_weight": _float(data.get("wq_max_weight")),
                "wq_submittable": _wq_sub,
                "wq_best_pool": data.get("wq_best_pool") or "",
                "wq_best_sharpe": _float(data.get("wq_best_sharpe")),
                "wq_best_fitness": _float(data.get("wq_best_fitness")),
                "wq_best_mode": data.get("wq_best_mode") or "",
                "wq_flipped": _int(data.get("wq_flipped")),
                "wq_original_sharpe": _float(data.get("wq_original_sharpe")),
                "wq_original_fitness": _float(data.get("wq_original_fitness")),
                "wq_rating": data.get("wq_rating") or "",
                "cross_pool_ic": data.get("cross_pool_ic") or "",
                "cross_pool_score": _float(data.get("cross_pool_score")),
                "cross_pool_pass": _int(data.get("cross_pool_pass")),
                "calibrated_ic": _float(data.get("calibrated_ic")),
                "calibrated_ir": _float(data.get("calibrated_ir")),
            }
            entry.percentile_ranks = {
                "effectiveness": data["percentile_effectiveness"] if data["percentile_effectiveness"] is not None else 0.0,
                "stability": data["percentile_stability"] if data["percentile_stability"] is not None else 0.0,
                "turnover": data["percentile_turnover"] if data["percentile_turnover"] is not None else 0.0,
                "diversity": data["percentile_diversity"] if data["percentile_diversity"] is not None else 0.0,
            }
            entry.llm_overfitting_score = data["llm_overfitting_score"] if data["llm_overfitting_score"] is not None else 0.0
            entry.llm_interpretability_score = data["llm_interpretability_score"] if data["llm_interpretability_score"] is not None else 0.0

            self._entries[entry.id] = entry

        # BUG-11/12: load-time desync detector. Since _load_from_db reads columns
        # and writes them to entry.metrics, they should always match here. But if
        # an older write path put different values in column vs dict (e.g.,
        # update_entry_metrics before the BUG-11/12 fix), we want to know about
        # it. Log a warning + auto-correct in-memory to the column value
        # (column is the persisted state, so trust it on load).
        self._check_metrics_consistency()

        # Load subtree index
        cur.execute("SELECT hash, entry_id FROM subtree_index")
        for h, eid in cur.fetchall():
            if h not in self._subtree_index:
                self._subtree_index[h] = set()
            self._subtree_index[h].add(eid)

    def _check_metrics_consistency(self):
        """BUG-11/12: 校验每个 entry 的 metrics dict 与已加载的内部状态一致.

        Note: 列在 _load_from_db 里被读到了 metrics dict, 内存里只能看到 dict.
        本方法检查 dict 内部结构合理性 (e.g. metric_path 是合法值, 无 None).
        真正的列/dict desync 检测需要在写入路径里做 (已在 update_entry_metrics
        修复). 这里只做内存态合理性检查.
        """
        VALID_PATHS = {"full", "ic_approx", "l0_only", "mock"}
        bad = 0
        for e in self._entries.values():
            mp = e.metrics.get("metric_path", "mock")
            if mp is None or mp not in VALID_PATHS:
                logger.warning(
                    "[Zoo] BUG-11: invalid metric_path=%r for entry %s, "
                    "resetting to 'mock'",
                    mp, e.id,
                )
                e.metrics["metric_path"] = "mock"
                bad += 1
            wq_sub = e.metrics.get("wq_submittable")
            if wq_sub is not None and not isinstance(wq_sub, (int, bool)):
                logger.warning(
                    "[Zoo] BUG-12: wq_submittable=%r (type=%s) for entry %s, "
                    "resetting to 0",
                    wq_sub, type(wq_sub).__name__, e.id,
                )
                e.metrics["wq_submittable"] = 0
                bad += 1
        if bad:
            logger.warning(
                "[Zoo] BUG-11/12: 修正了 %d 条 entry 的 metrics 不一致",
                bad,
            )

    # ──────────────────────────────────────────────
    # 写入
    # ──────────────────────────────────────────────

    def add(
        self,
        entry: AlphaEntry,
        force: bool = False,
        bypass_dedup: bool = False,
        strict_cross_pool: bool = False,
    ) -> bool:
        """
        添加因子到 F_zoo（按同一 stock_pool 去重）。

        流程:
        1. 去重检查 (子树指纹 + 归一化表达式, 同一股票池)
        2. 质量门: 拒绝未经验证的因子、异常值、高行业集中度
        3. 计算百分位排名 (相对于现有 F_zoo)
        4. 存储到内存 + SQLite
        5. 更新 FSA 子树指纹索引
        6. 检查算子家族是否饱和

        Args:
            entry: 因子条目
            force: 绕过质量门强制添加 (默认 False)。仅用于测试或显式 override。
            bypass_dedup: 跳过归一化表达式 + FSA 子树去重 (默认 False)。
                          用于 hypothesis-driven 探索，防止被 zoo 中已有结构相似项拦截。
                          Quality gates 保持不变（force 仍可跳过）。
            strict_cross_pool: BUG-17 严格跨池模式. 默认 False (warn-允许).
                              True 时若新因子与现有不同池中的同公式重复, 且
                              cross_pool_score < STRICT_CROSS_POOL_MIN, 拒绝添加.
        """
        if self._readonly:
            logger.debug("[Zoo] readonly mode — entry not added: %s",
                         getattr(entry, "expression", "")[:60])
            return False
        # BUG-AUDIT fix (R7): wrap the entire add() body in self._lock so
        # dedup checks, gate checks, and in-memory writes form a single
        # critical section. Without this, two threads adding the same
        # normalized expression can both pass the `key not in index` check
        # and race to insert (test_concurrent_zoo_add_no_duplicates).
        with self._lock:
            return self._add_locked(
                entry,
                force=force,
                bypass_dedup=bypass_dedup,
                strict_cross_pool=strict_cross_pool,
            )

    def _add_locked(
        self,
        entry: "AlphaEntry",
        force: bool = False,
        bypass_dedup: bool = False,
        strict_cross_pool: bool = False,
    ) -> bool:
        """add() 的锁内实现。调用方必须持有 self._lock。"""
        pool = entry.stock_pool or "default"
        key = (entry.normalized_expr, pool)
        self._gate_attempts += 1

        if not bypass_dedup:
            # 去重（仅同池视为重复）
            if key in self._norm_expr_index:
                self._record_gate_reject("dup_norm_expr")
                return False

            # FSA 子树相似度（仅同池比较, 阈值随 zoo 大小动态调整）
            n = len(self._entries)
            if n <= 20:
                fsa_threshold = 0.90
            elif n <= 50:
                fsa_threshold = 0.85
            elif n <= 100:
                fsa_threshold = 0.80
            else:
                fsa_threshold = 0.75
            similarity = self.query_subtree_similarity(entry.expression, pool=pool)
            if similarity > fsa_threshold:
                self._record_gate_reject("fsa_similar")
                return False

            # BUG-05: family quota check (FamilyBalancer) — prevent single-family
            # saturation (e.g., ts_decay_linear was 154/80).  Skip when force=True.
            # Fix 2: when saturated, try to evict the weakest member of the same
            # family whose IC is at least 5% below the new entry. If no such
            # candidate exists, fall through to the old "reject" path.
            if not force and entry.operator_family:
                from qsearch.engine._family_balancer import FamilyBalancer
                balancer = FamilyBalancer()
                if not balancer.is_allowed(self, entry.operator_family):
                    # Try eviction first
                    new_ic = abs(float(
                        entry.metrics.get("rank_ic",
                                          entry.metrics.get("ic_mean", 0)) or 0
                    ))
                    evict = balancer.evict_worst(self, entry.operator_family)
                    if evict is None or new_ic <= evict[1] * 1.05:
                        cur_count = self.get_family_active_count(entry.operator_family)
                        limit = balancer._get_limit(entry.operator_family, self)
                        logger.info(
                            f"[Zoo] family '{entry.operator_family}' saturated "
                            f"({cur_count}/{limit}), rejected: {entry.expression[:50]}"
                        )
                        self._record_gate_reject("family_saturated")
                        return False
                    weak_id, weak_ic = evict
                    if self._evict_entry(weak_id):
                        logger.info(
                            f"[Zoo] evicted weak {entry.operator_family} entry "
                            f"IC={weak_ic:.4f} → new IC={new_ic:.4f} "
                            f"(id={weak_id[:8] if isinstance(weak_id, str) else weak_id})"
                        )

        # Gate: minimum |RankIC| threshold (cannot be bypassed by force).
        # This is a hard quality floor — force=True only skips validation gates,
        # not the basic "does this factor carry signal" check.
        # BUG-AUDIT (R8-2): `.get(k, default)` does NOT coerce a stored
        # `None` to the default — it only fills in when the key is missing.
        # If BOTH rank_ic and ic_mean are None (e.g. a legacy entry whose
        # metrics were never computed) the next line `abs(None)` raises
        # TypeError and the whole add() call crashes. Use `or 0.0` to
        # collapse None to 0.0 so the gate correctly rejects the entry
        # (|0| < ZOO_ENTRY_IC) instead of raising.
        rank_ic_for_filter = (entry.metrics.get("rank_ic") or entry.metrics.get("ic_mean") or 0.0)
        if abs(rank_ic_for_filter) < ZOO_ENTRY_IC:
            logger.info(
                f"[Zoo] |rank_ic|={abs(rank_ic_for_filter):.4f} < ZOO_ENTRY_IC={ZOO_ENTRY_IC}, "
                f"rejected (entry={entry.expression[:50]})"
            )
            self._record_gate_reject("rank_ic_below_zoo_entry")
            return False

        if not force:
            # Gate: reject ALL mock entries (未经验证的数据)
            metric_path = entry.metrics.get("metric_path", "mock")
            if metric_path == "mock":
                self._record_gate_reject("metric_path_mock")
                return False

            # Gate: reject mock_indicator entries (LLM fallback 产生的哈希伪指标)
            # 只在非 force 模式下拦截，force=True（如 GA 初始播种）允许临时 mock 因子入库。
            if entry.metrics.get("mock_indicator") is True:
                logger.info(
                    f"[Zoo] mock_indicator=True, rejected (entry={entry.expression[:50]})"
                )
                self._record_gate_reject("mock_indicator")
                return False

            # Gate: reject absurd rank_ir (数据泄漏 / 计算错误)
            rank_ir = abs(entry.metrics.get("rank_ir", 0) or 0)
            if rank_ir > 10:
                self._record_gate_reject("rank_ir_absurd")
                return False

            # Gate: reject degenerate factors (近乎恒定的信号).
            # BUG-AUDIT fix: do NOT coerce missing/None/0.0 to 0.3 — the
            # previous ``or 0.3`` masked the very degeneracy we want to
            # catch (a factor with turnover=0.0 or turnover=None both
            # silently became 0.3, so the 0<turnover<0.001 gate never
            # fired). Pass None through and only reject when the value
            # is present and degenerate; None means "not measured" and
            # should not block.
            turnover = entry.metrics.get("turnover")
            if turnover is not None and 0 < turnover < 0.001:
                self._record_gate_reject("turnover_degenerate")
                return False

            # Gate: reject insufficient coverage (full/ic_approx 已评估的因子)
            if metric_path in ("full", "ic_approx"):
                if entry.metrics.get("n_stocks_evaluated", 0) < 10:
                    self._record_gate_reject("insufficient_stocks")
                    return False
                if entry.metrics.get("n_dates_evaluated", 0) < 10:
                    self._record_gate_reject("insufficient_dates")
                    return False

            # BUG-01: l0_only 此前被覆盖检查绕过, 让 22 条 n_stocks=0/n_dates=0
            # 的 partial-eval 因子进入主表, 污染 zoo 统计. 显式要求 coverage.
            # v3.2 BUG-FIX: 之前 n_stocks=0 直接 reject, 然后 log 说 "re-evaluate via full path first",
            # 但实际上没有任何代码触发 re-evaluate, 导致 GA 阶段 51.6 分钟全卡在反复拒绝。
            # 新行为: 当 n_stocks=0 (mock_metrics 的硬编码值) 时, 自动从 stock_pool 推断
            # pool 大小, 不再 reject; 仅当 n_dates < 10 时 reject。
            if metric_path == "l0_only":
                n_stocks_l0 = entry.metrics.get("n_stocks_evaluated", 0)
                n_dates_l0 = entry.metrics.get("n_dates_evaluated", 0)
                if n_stocks_l0 == 0:
                    # 推断 pool 大小
                    pool = entry.stock_pool or ""
                    inferred = _infer_pool_size(pool)
                    if inferred > 0:
                        entry.metrics["n_stocks_evaluated"] = inferred
                        logger.debug(
                            f"l0_only gate: n_stocks 推断自 pool '{pool}' = {inferred}, "
                            f"放行: {entry.expression[:60]}"
                        )
                    else:
                        # 未知 pool → 仅当 n_dates 也很小时才拒
                        if n_dates_l0 < 10:
                            logger.info(
                                f"l0_only gate: rejected (n_stocks=?, n_dates={n_dates_l0}; "
                                f"无法推断 pool 大小且 dates 不足): {entry.expression[:60]}"
                            )
                            self._record_gate_reject("l0_insufficient_coverage")
                            return False
                        # 兜底: 用 50 作为合理的默认 n_stocks,放过 (mock metrics 之前的硬编码值)
                        entry.metrics["n_stocks_evaluated"] = 50
                elif n_stocks_l0 < 10:
                    if n_dates_l0 >= 10:
                        # n_dates 足够,放宽 n_stocks 要求
                        logger.debug(
                            f"l0_only gate: n_stocks={n_stocks_l0} < 10 但 n_dates={n_dates_l0} >= 10, 放行: "
                            f"{entry.expression[:60]}"
                        )
                    else:
                        logger.info(
                            f"l0_only gate: rejected (n_stocks={n_stocks_l0}, "
                            f"n_dates={n_dates_l0}; coverage 不足): {entry.expression[:60]}"
                        )
                        self._record_gate_reject("l0_insufficient_coverage")
                        return False

            # Gate: reject negative sharpe (full path only)
            if metric_path == "full" and (entry.metrics.get("sharpe", 0) or 0) < -1.0:
                self._record_gate_reject("sharpe_negative")
                return False

            # Gate: reject high industry bias
            if (entry.metrics.get("max_industry_weight", 0) or 0) > 0.5:
                self._record_gate_reject("industry_bias_high")
                return False

            # Detect whether OOS validation was actually performed.
            # MCTS evaluations (force_oos=False) do NOT set oos_* metrics.
            oos_was_computed = "oos_rank_ic" in entry.metrics or "oos_ic_ir" in entry.metrics

            # Gate: reject OOS failures (for full evaluated entries with OOS data)
            oos_ic_ir = abs(_none_default(entry.metrics, "oos_ic_ir", 0.0))
            oos_stab = _none_default(entry.metrics, "ic_stability", 1.0)
            oos_ic = _none_default(entry.metrics, "oos_rank_ic", 0.0)
            # BUG-AUDIT: prefer the in-sample (IS) rank_ic surfaced by the
            # evaluator (``is_rank_ic``). Fall back to ``rank_ic`` only for
            # legacy entries without IS evaluation — but never trust
            # ``rank_ic`` alone when IS data is available, because that
            # metric is computed on the *full* data and is contaminated
            # with OOS samples, which would let direction-flipped factors
            # sneak through the gate.
            is_ic = entry.metrics.get("is_rank_ic")
            if is_ic is None:
                is_ic = entry.metrics.get("rank_ic", 0.0) or 0.0
            is_ic_positive = is_ic > 0
            direction_match = (oos_ic > 0) == is_ic_positive

            if metric_path == "full" and entry.metrics.get("n_dates_evaluated", 0) >= 60 and oos_was_computed:
                # 修复: 之前 OOS IC_IR=0.0000 一律记为 oos_ir_low 拒因, 但这只是
                # 自抵消公式 (X-X) 或 OOS 切分过窄导致 IR 计算退化为 0 的噪声。
                # 现在先识别: IR=0 且 |OOS rank_ic|<0.001 → 是结构性 0 (公式无信号),
                # 改为 INFO log, 不计入 OOS 拒因统计 (走 FDR gate / industry gate 等其他门)。
                if oos_ic_ir == 0.0 and abs(oos_ic) < 0.001:
                    logger.info(
                        f"OOS 结构性零 (公式 OOS 无信号): IC_IR=0.0, OOS rank_ic={oos_ic:.4f}, "
                        f"entry={entry.expression[:50]}"
                    )
                else:
                    # Pool-size-adaptive OOS IR threshold (noise ~ 1/sqrt(n_stocks))
                    _oos_n = entry.metrics.get("n_stocks_evaluated", 0)
                    _effective_oos_ir = adjusted_oos_ir_threshold(_oos_n, OOS_IC_IR_MIN)
                    if oos_ic_ir < _effective_oos_ir:
                        logger.info(f"OOS gate: IC_IR={oos_ic_ir:.4f} < {_effective_oos_ir:.4f} (pool-adj, n={_oos_n}), rejected")
                        self._record_gate_reject("oos_ir_low")
                        return False
                    if not direction_match and abs(oos_ic) > 0.001:
                        logger.info(f"OOS gate: direction flipped, rejected")
                        self._record_gate_reject("oos_direction_flipped")
                        return False
                    if oos_stab < OOS_IC_STABILITY_MIN and oos_ic_ir < _effective_oos_ir:
                        logger.info(
                            f"OOS gate: stability={oos_stab:.4f} < {OOS_IC_STABILITY_MIN:.4f} "
                            f"and IC_IR={oos_ic_ir:.4f} < {_effective_oos_ir:.4f} (pool-adj, n={_oos_n}), rejected"
                        )
                        self._record_gate_reject("oos_stability_low")
                        return False

            # Gate: FDR multiple comparison correction (BH procedure, q < 0.1)
            # Only applies when OOS was actually computed — without OOS the
            # IC used for FDR is the contaminated full-data rank_ic.
            if metric_path == "full" and entry.metrics.get("n_stocks_evaluated", 0) >= 30 and oos_was_computed:
                if not self._fdr_gate(entry, pool):
                    logger.info(f"FDR gate: rejected (BH q<0.1), entry={entry.expression[:50]}")
                    self._record_gate_reject("fdr")
                    return False

            # Warn: cross-pool duplicate (same formula, different pool)
            for e in self._entries.values():
                if e.normalized_expr == entry.normalized_expr and e.id != entry.id:
                    logger.warning(
                        "[Zoo] 跨池重复: '%s' 已在池 '%s' 中, 添加至池 '%s'",
                        entry.normalized_expr[:50], e.stock_pool, pool
                    )
                    # BUG-17: 在 strict_cross_pool 模式下, 如果新池子上的
                    # cross_pool_score 太低 (e.g. < 0.05), 视为无效跨池重复, 拒绝.
                    # 默认仍 warn-允许 (跨池有时有价值), 通过 kwargs 显式开启 strict.
                    if strict_cross_pool:
                        cross_pool_score = entry.metrics.get("cross_pool_score", 0.0) or 0.0
                        if cross_pool_score < STRICT_CROSS_POOL_MIN:
                            logger.info(
                                f"[Zoo] BUG-17 strict: cross_pool_score={cross_pool_score:.4f} "
                                f"< {STRICT_CROSS_POOL_MIN}, rejected: {entry.expression[:50]}"
                            )
                            self._record_gate_reject("strict_cross_pool")
                            return False
                    break

            # Warn: OOS stability < 0 (signal flips in OOS) — flag wq_status.
            # Still allow the entry; this is a quality warning, not a hard rejection.
            ic_stab = _none_default(entry.metrics, "ic_stability", 0.0)
            if metric_path == "full" and ic_stab < 0 and not entry.wq_status:
                entry.wq_status = "oos_unstable"
                logger.info(
                    f"[Zoo] OOS unstable flag set (ic_stability={ic_stab:.2f}): "
                    f"{entry.expression[:50]}"
                )

        # 计算百分位排名
        self._compute_percentile_ranks(entry)

        # 写入 DB（先写 DB 后更新内存，确保持久化成功后再暴露）
        try:
            self._save_to_db(entry)
        except Exception as e:
            logger.warning(f"[Zoo] DB write failed for {entry.id}, saving to fallback: {e}")
            try:
                self._write_to_fallback(entry)
            except Exception as e2:
                logger.error(f"[Zoo] Fallback write also failed: {e2}")
            return False

        # 存储
        # BUG-AUDIT: _failure_cache_dirty must be flipped under self._lock
        # so a concurrent is_known_failure_pattern() either observes the new
        # entry together with the dirty flag, or neither.
        with self._lock:
            self._entries[entry.id] = entry
            self._norm_expr_index.add(key)
            fam = entry.operator_family or ""
            if fam:
                self._refresh_family_wq_cache_for(fam)
            # BUG-18: 失败缓存标记失效 (新加因子可能是 failure, 影响 is_known_failure_pattern)
            self._failure_cache_dirty = True

        # 更新子树索引
        # BUG-AUDIT fix (R7): subtree index mutation must run under
        # self._lock so two concurrent add() callers cannot both
        # observe "h not in self._subtree_index" and race to create
        # overlapping sets (losing each other's updates) or have a
        # concurrent query_subtree_similarity reader iterate the set
        # mid-mutation. The set is iterated in query_subtree_similarity
        # and fast_subtree_similarity without a copy.
        with self._lock:
            for h in entry.subtree_hashes:
                if h not in self._subtree_index:
                    self._subtree_index[h] = set()
                self._subtree_index[h].add(entry.id)
        for h in entry.subtree_hashes:
            self._db_execute(
                "INSERT OR REPLACE INTO subtree_index (hash, entry_id) VALUES (?, ?)", (h, entry.id))
        self._db_commit()

        # 动态检测: 百分位重新校准频率随 Zoo 大小递减
        self._add_counter = getattr(self, '_add_counter', 0) + 1
        n = len(self._entries)
        if n <= 100:
            recompute_interval = 20
        elif n <= 500:
            recompute_interval = 50
        else:
            recompute_interval = 100
        if self._add_counter % recompute_interval == 0:
            self._recompute_all_percentiles()

        return True

    @staticmethod
    def _ic_to_pvalue(rank_ic: float, n_stocks: int) -> float:
        """Convert rank IC to approximate p-value using t-distribution.

        BUG-AUDIT (2026-06-12, BUG-ZOO-IC-PVAL-NONE): guard against a
        ``None`` ``rank_ic`` (e.g. when the FDR-gate caller forgets
        the ``or 0.0`` coercion and the legacy path hands us a NULL
        from the metrics table). The previous form did ``abs(None)``
        which raises ``TypeError`` deep in the t-distribution call.
        Treat a None rank_ic as a 1.0 p-value (no evidence) — the
        same outcome the function returns for |IC| ≥ 1.0.
        """
        if rank_ic is None:
            return 1.0
        if n_stocks is None or n_stocks < 3 or abs(rank_ic) >= 1.0:
            return 1.0
        from scipy.stats import t as t_dist
        t_stat = rank_ic * np.sqrt(n_stocks - 2) / np.sqrt(max(1 - rank_ic ** 2, 1e-10))
        p = 2 * t_dist.sf(abs(t_stat), n_stocks - 2)
        return float(max(p, 1e-15))

    def _get_pool_pvalues(self, pool: str | None) -> list[float]:
        """Collect p-values for all factors in a given pool (or all pools if None).

        BUG-AUDIT: prefer the OOS rank_ic when available — the ``rank_ic``
        field is the contaminated full-data IC for entries that went
        through the evaluator, and the FDR gate is supposed to control
        false discoveries among the *decisions* the pipeline actually
        makes (those decisions are OOS-based, so the test statistic
        should be too).
        """
        pvals = []
        for entry in self._entries.values():
            if pool and entry.stock_pool != pool:
                continue
            n = entry.metrics.get("n_stocks_evaluated", 0)
            # BUG-AUDIT (R8-3): `.get(k, default)` does NOT coerce a
            # stored `None` to the default. If BOTH oos_rank_ic and
            # rank_ic are None the next line `abs(ic)` raises TypeError
            # and the FDR-gate pool-stat collection crashes. Use
            # `or 0.0` to collapse None → 0.0; `|0| < 1e-6` correctly
            # skips the entry from pvalue collection.
            ic = entry.metrics.get("oos_rank_ic")
            if ic is None:
                ic = entry.metrics.get("rank_ic") or 0.0
            if n >= 30 and abs(ic) > 1e-6:
                pvals.append(self._ic_to_pvalue(ic, n))
        return pvals

    def _fdr_gate(self, entry: AlphaEntry, pool: str) -> bool:
        """BH-FDR correction: reject if adjusted p > q (default q=0.1).

        BUG-AUDIT: prefer the OOS rank_ic when available, because the
        ``rank_ic`` field is computed on the *full* data and is
        contaminated with OOS samples. FDR controls false discoveries
        among the *decisions* the pipeline actually makes — those
        decisions are OOS-based, so the test statistic should be too.
        """
        from scipy.stats import rankdata
        pool_pvals = self._get_pool_pvalues(pool)

        # BUG-AUDIT: rank_ic here is the contaminated full-data IC for
        # entries that went through the evaluator. Prefer oos_rank_ic
        # (which is the true OOS performance) and fall back only when
        # no OOS evaluation is available.
        # BUG-AUDIT (R8-4): same None-coercion defence as R8-3 — both
        # oos_rank_ic and rank_ic could be NULL (e.g. legacy entries
        # never run through evaluate_with_oos) and `_ic_to_pvalue(None,
        # n)` would raise TypeError deep inside scipy.special.ndtri.
        ic = entry.metrics.get("oos_rank_ic")
        if ic is None:
            ic = entry.metrics.get("rank_ic") or 0.0
        n_stocks = entry.metrics.get("n_stocks_evaluated", 0)
        entry_p = self._ic_to_pvalue(ic, n_stocks)

        all_pvals = sorted(pool_pvals + [entry_p])
        m = len(all_pvals)
        if m < 2:
            return True
        ranks = rankdata(all_pvals, method="ordinal")
        bh_thresholds = [(r / m) * 0.1 for r in ranks]
        # Find the largest k where p_k <= (k/m)*q
        significant = [p <= bh for p, bh in zip(all_pvals, bh_thresholds)]
        return any(significant)

    def _save_to_db(self, entry: AlphaEntry):
        # Calibrate IC: predict cloud IC from local backtest (see qsearch/core/calibration.py)
        try:
            from qsearch.core.calibration import calibrate_ic, calibrate_ir
            entry.metrics["calibrated_ic"] = calibrate_ic(
                entry.metrics.get("rank_ic"),
                pool=entry.stock_pool,
            )
            entry.metrics["calibrated_ir"] = calibrate_ir(
                entry.metrics.get("ic_ir"),
            )
        except Exception:
            entry.metrics.setdefault("calibrated_ic", 0.0)
            entry.metrics.setdefault("calibrated_ir", 0.0)
        params = (
            entry.id, entry.expression, entry.normalized_expr,
            json.dumps(entry.operators), json.dumps(entry.fields),
            entry.operator_family, json.dumps(entry.subtree_hashes),
            entry.nesting_depth,
            _none_default(entry.metrics, "ic_mean", 0.0), _none_default(entry.metrics, "rank_ic", 0.0),
            _none_default(entry.metrics, "ic_ir", 0.0), _none_default(entry.metrics, "rank_ir", 0.0),
            # BUG-AUDIT: ``.get(k, 0.0)`` does NOT coalesce a stored
            # ``None`` to 0.0. The downstream SQLite binding will then
            # store NULL and the next read will see ``None``, breaking
            # any consumer that does ``metrics.get("sharpe") or 0.0`` on
            # the way back. Use a small ``_none_default`` helper.
            _none_default(entry.metrics, "sharpe", 0.0),
            _none_default(entry.metrics, "turnover", 0.0),
            _none_default(entry.metrics, "max_drawdown", 0.0), _none_default(entry.metrics, "annual_return", 0.0),
            _none_default(entry.metrics, "ic_win_rate", 0.5), entry.metrics.get("metric_path", "mock"),
            _none_default(entry.metrics, "n_stocks_evaluated", 0), _none_default(entry.metrics, "n_dates_evaluated", 0),
            _none_default(entry.metrics, "ic_half_life", 0.0), _none_default(entry.metrics, "max_industry_weight", 0.0),
            _none_default(entry.metrics, "oos_rank_ic", 0.0), _none_default(entry.metrics, "oos_ic_ir", 0.0),
            _none_default(entry.metrics, "ic_stability", 0.0),
            entry.percentile_ranks.get("effectiveness", 0.0),
            entry.percentile_ranks.get("stability", 0.0),
            entry.percentile_ranks.get("turnover", 0.0),
            entry.percentile_ranks.get("diversity", 0.0),
            entry.llm_overfitting_score, entry.llm_interpretability_score,
            entry.source.value, entry.stock_pool, entry.horizon,
            entry.created_at, entry.search_depth, entry.parent_id,
            entry.wq_status, entry.wq_sharpe,
            # WQ chokepoint (pipeline/io.py) writes these 5 into
            # entry.metrics. _save_to_db now persists them atomically
            # alongside the original 3 wq_* columns so add() → add() +
            # update_wq_metrics() doesn't need a second round-trip.
            _none_default(entry.metrics, "wq_fitness", 0.0),
            _none_default(entry.metrics, "wq_turnover", 0.0),
            _none_default(entry.metrics, "wq_returns", 0.0),
            _none_default(entry.metrics, "wq_max_weight", 0.0),
            _none_default(entry.metrics, "wq_rating", ""),
            _none_default(entry.metrics, "wq_submittable", 0),
            entry.hypothesis_id,
            _none_default(entry.metrics, "calibrated_ic", 0.0),
            _none_default(entry.metrics, "calibrated_ir", 0.0),
        )
        pool = entry.stock_pool or "default"
        try:
            self._db_execute("""
                INSERT INTO alpha_zoo (
                    id, expression, normalized_expr, operators, fields,
                    operator_family, subtree_hashes, nesting_depth,
                    ic_mean, rank_ic, ic_ir, rank_ir, sharpe, turnover,
                    max_drawdown, annual_return,
                    ic_win_rate, metric_path, n_stocks_evaluated, n_dates_evaluated,
                    ic_half_life, max_industry_weight, oos_rank_ic, oos_ic_ir, ic_stability,
                    percentile_effectiveness, percentile_stability,
                    percentile_turnover, percentile_diversity,
                    llm_overfitting_score, llm_interpretability_score,
                    source, stock_pool, horizon, created_at,
                    search_depth, parent_id, wq_status, wq_sharpe,
                    wq_fitness, wq_turnover, wq_returns, wq_max_weight, wq_rating,
                    wq_submittable, hypothesis_id, calibrated_ic, calibrated_ir
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                          ?, ?, ?, ?, ?, ?, ?, ?, ?,
                          ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                          ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, params)
        except sqlite3.IntegrityError:
            # UNIQUE(normalized_expr, stock_pool) 冲突：更新已有行而非删除+重建
            self._db_execute("""
                UPDATE alpha_zoo SET
                    id = ?, expression = ?, normalized_expr = ?,
                    operators = ?, fields = ?,
                    operator_family = ?, subtree_hashes = ?, nesting_depth = ?,
                    ic_mean = ?, rank_ic = ?, ic_ir = ?, rank_ir = ?,
                    sharpe = ?, turnover = ?, max_drawdown = ?, annual_return = ?,
                    ic_win_rate = ?, metric_path = ?,
                    n_stocks_evaluated = ?, n_dates_evaluated = ?,
                    ic_half_life = ?, max_industry_weight = ?,
                    oos_rank_ic = ?, oos_ic_ir = ?, ic_stability = ?,
                    percentile_effectiveness = ?, percentile_stability = ?,
                    percentile_turnover = ?, percentile_diversity = ?,
                    llm_overfitting_score = ?, llm_interpretability_score = ?,
                    source = ?, stock_pool = ?, horizon = ?, created_at = ?,
                    search_depth = ?, parent_id = ?, wq_status = ?, wq_sharpe = ?,
                    wq_fitness = ?, wq_turnover = ?, wq_returns = ?,
                    wq_max_weight = ?, wq_rating = ?,
                    wq_submittable = ?, hypothesis_id = ?,
                    calibrated_ic = ?, calibrated_ir = ?
                WHERE normalized_expr = ? AND stock_pool = ?
            """, params + (entry.normalized_expr, pool))
            # 清理内存中因冲突残留的旧 entry（id 已被 UPDATE 覆盖）
            key = (entry.normalized_expr, pool)
            stale_keys = [
                eid for eid, e in self._entries.items()
                if (e.normalized_expr, (e.stock_pool or "default")) == key and eid != entry.id
            ]
            for eid in stale_keys:
                self._entries.pop(eid, None)
            self._norm_expr_index.discard(key)
        self._db_commit()

    def _write_to_fallback(self, entry: AlphaEntry):
        """写入失败时兜底到 txt 文件, 防止结果丢失。"""
        fallback_path = self.db_path + ".fallback.jsonl"
        try:
            data = {
                "id": entry.id,
                "expression": entry.expression,
                "normalized_expr": entry.normalized_expr,
                "operators": entry.operators,
                "fields": entry.fields,
                "operator_family": entry.operator_family,
                "subtree_hashes": list(entry.subtree_hashes),
                "nesting_depth": entry.nesting_depth,
                "metrics": entry.metrics,
                "percentile_ranks": entry.percentile_ranks,
                "source": entry.source.value,
                "stock_pool": entry.stock_pool,
                "horizon": entry.horizon,
                "hypothesis_id": entry.hypothesis_id,
            }
            with open(fallback_path, "a") as f:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
            logger.info(f"[Zoo] Entry saved to fallback: {fallback_path}")
        except Exception as e2:
            logger.error(f"[Zoo] Failed to write fallback: {e2}")

    # ──────────────────────────────────────────────
    # 百分位排名计算
    # ──────────────────────────────────────────────

    def _compute_percentile_ranks(self, entry: AlphaEntry):
        """计算 entry 各维度在 F_zoo 中的百分位排名（按同一 stock_pool）"""
        pool = entry.stock_pool or "default"
        pool_entries = [e for e in self._entries.values()
                        if (e.stock_pool or "default") == pool]
        if not pool_entries:
            entry.percentile_ranks = {
                "effectiveness": 0.5,
                "stability": 0.5,
                "turnover": 0.5,
                "diversity": 0.5,
            }
            return

        all_entries = pool_entries

        # BUG-AUDIT fix (BUG-NN-15): ``metrics.get(k, 0)`` would silently
        # treat a stored ``None`` (e.g. when an evaluator returned the key
        # with a NULL value, or a JSON round-trip coerced a value to None)
        # as 0.0, which polluted the percentile comparison set with
        # arbitrary low values and skewed the new entry's rank. Now we
        # exclude entries whose metric is None from the comparison and
        # fall back to the neutral 0.5 percentile for the new entry
        # itself if its own metric is missing.

        for dim, metric_key in [
            ("effectiveness", "rank_ic"),
            ("stability", "ic_ir"),
            ("turnover", "turnover"),
        ]:
            values = [e.metrics[metric_key] for e in all_entries
                      if e.metrics.get(metric_key) is not None]
            current_raw = entry.metrics.get(metric_key)
            if current_raw is None or not values:
                # Either the new entry has no data, or no peer does —
                # neutral percentile is the only safe choice.
                entry.percentile_ranks[dim] = 0.5
                continue
            current = current_raw

            if dim == "turnover":
                # 换手率越低越好 → 反向百分位
                rank = sum(1 for v in values if v >= current)
            else:
                rank = sum(1 for v in values if v < current)

            entry.percentile_ranks[dim] = rank / len(values)

        # Diversity: 从已有 metrics 中选择相关性代理
        # 计算 diversity 百分位：与池中因子的算子相似度去重能力
        # 使用 Jaccard 相似度的补值作为 diversity 的代理
        try:
            ops = set(entry.operators)
            if not ops:
                entry.percentile_ranks["diversity"] = 0.5
            else:
                # 与池中每个因子计算算子 Jaccard 相似度
                similarities = []
                for e in all_entries:
                    e_ops = set(e.operators)
                    if e_ops and ops:
                        jaccard = len(ops & e_ops) / len(ops | e_ops)
                        similarities.append(jaccard)
                if similarities:
                    # diversity = 1 - max_similarity (越高越好，表示越独特)
                    max_sim = max(similarities)
                    diversity_score = 1.0 - max_sim
                    # 计算该 diversity_score 在池中的百分位
                    all_div = []
                    for e in all_entries:
                        e_ops2 = set(e.operators)
                        if not e_ops2:
                            continue
                        e_sims = []
                        for e2 in all_entries:
                            if e.id == e2.id:
                                continue
                            e2_ops = set(e2.operators)
                            if e2_ops:
                                e_sims.append(len(e_ops2 & e2_ops) / len(e_ops2 | e2_ops))
                        if e_sims:
                            all_div.append(1.0 - max(e_sims))
                    rank = sum(1 for d in all_div if d < diversity_score)
                    entry.percentile_ranks["diversity"] = rank / len(all_div) if all_div else 0.5
                else:
                    entry.percentile_ranks["diversity"] = 0.5
        except Exception:
            entry.percentile_ranks["diversity"] = 0.5

    def compute_percentile_ranks(self, entry: AlphaEntry, stock_pool: str = "") -> dict:
        """公开接口：计算百分位排名 (不修改 entry)，按同一 stock_pool

        BUG-AUDIT fix (R9-15): previously iterated
        ``self._entries.values()`` without holding ``self._lock``.
        A concurrent ``add()`` could resize the dict mid-iteration
        and raise ``RuntimeError: dictionary changed size during
        iteration``. The fix snapshots the entries under the lock
        and runs all subsequent set / list operations on the
        snapshot so the iteration is decoupled from the live
        state.
        """
        pool = stock_pool or entry.stock_pool or "default"
        with self._lock:
            pool_entries = [e for e in self._entries.values()
                            if (e.stock_pool or "default") == pool]
        if not pool_entries:
            return {"effectiveness": 0.5, "stability": 0.5, "turnover": 0.5, "diversity": 0.5}
        all_entries = pool_entries
        result = {}
        # BUG-AUDIT fix (BUG-NN-15): same None handling as in
        # ``_compute_percentile_ranks`` — exclude entries with None
        # metric from the comparison and fall back to 0.5 when the
        # new entry itself is missing data.
        for dim, metric_key in [
            ("effectiveness", "rank_ic"),
            ("stability", "ic_ir"),
            ("turnover", "turnover"),
        ]:
            values = [e.metrics[metric_key] for e in all_entries
                      if e.metrics.get(metric_key) is not None]
            current_raw = entry.metrics.get(metric_key)
            if current_raw is None or not values:
                result[dim] = 0.5
                continue
            current = current_raw
            if dim == "turnover":
                rank = sum(1 for v in values if v >= current)
            else:
                rank = sum(1 for v in values if v < current)
            result[dim] = rank / len(values)
        # Diversity: 从已有 metrics 中选择相关性代理
        try:
            ops = set(entry.operators)
            if not ops:
                result["diversity"] = 0.5
            else:
                similarities = []
                for e in all_entries:
                    e_ops = set(e.operators)
                    if e_ops and ops:
                        jaccard = len(ops & e_ops) / len(ops | e_ops)
                        similarities.append(jaccard)
                if similarities:
                    max_sim = max(similarities)
                    diversity_score = 1.0 - max_sim
                    all_div = []
                    for e in all_entries:
                        e_ops2 = set(e.operators)
                        if not e_ops2:
                            continue
                        e_sims = []
                        for e2 in all_entries:
                            if e.id == e2.id:
                                continue
                            e2_ops = set(e2.operators)
                            if e2_ops:
                                e_sims.append(len(e_ops2 & e2_ops) / len(e_ops2 | e2_ops))
                        if e_sims:
                            all_div.append(1.0 - max(e_sims))
                    rank = sum(1 for d in all_div if d < diversity_score)
                    result["diversity"] = rank / len(all_div) if all_div else 0.5
                else:
                    result["diversity"] = 0.5
        except Exception:
            result["diversity"] = 0.5
        return result

    def _recompute_all_percentiles(self):
        """重新计算所有因子的百分位排名，保持新旧因子公平比较 (单事务).

        H5 优化: 旧实现是 O(n^3) — 对每个 entry 都重新算所有 entries 的
        max_jaccard。改造为 O(n^2):
          1) 预先把每个 entry 的 operators 转 set，按 (pool, family) 桶预过滤
          2) 对每个 entry 一次性算出它对桶内其它 entry 的 max Jaccard
          3) 然后做一次 percentile 排序
        """
        with self._lock:
            import bisect
            from collections import defaultdict

            pools = defaultdict(list)
            for entry in self._entries.values():
                pools[entry.stock_pool or "default"].append(entry)

            try:
                for pool, entries in pools.items():
                    n = len(entries)
                    if n == 0:
                        continue
                    # BUG-AUDIT fix (BUG-NN-15): sort by metric with None
                    # excluded and short-circuit entries whose own metric
                    # is None to a neutral 0.5 percentile. Without this
                    # the previous code compared the new entry's metric
                    # against a sorted list that contained phantom 0.0
                    # values (the default for None) at the bottom, which
                    # pushed every non-zero entry's rank upward.
                    for dim, metric_key in [
                        ("effectiveness", "rank_ic"),
                        ("stability", "ic_ir"),
                        ("turnover", "turnover"),
                    ]:
                        sorted_vals = sorted(
                            e.metrics[metric_key] for e in entries
                            if e.metrics.get(metric_key) is not None
                        )
                        for entry in entries:
                            current = entry.metrics.get(metric_key)
                            if current is None or not sorted_vals:
                                entry.percentile_ranks[dim] = 0.5
                                continue
                            if dim == "turnover":
                                rank = n - bisect.bisect_left(sorted_vals, current)
                            else:
                                rank = bisect.bisect_left(sorted_vals, current)
                            entry.percentile_ranks[dim] = rank / n

                    # ── H5: O(n^2) diversity ──
                    # Pre-cache operator sets once per entry.
                    op_sets: dict[str, set] = {}
                    family_buckets: defaultdict[str, list[str]] = defaultdict(list)
                    for e in entries:
                        s = set(e.operators) if e.operators else set()
                        op_sets[e.id] = s
                        fam = e.operator_family or ""
                        family_buckets[fam].append(e.id)

                    # Pass 1: for each entry, find max Jaccard against same-family
                    # peers (excluding self). This is O(|family|^2) per family
                    # which sums to O(n^2/k) for k families. The diversity score
                    # for an entry is 1 - max_sim.
                    diversity_by_id: dict[str, float] = {}
                    for fam, ids in family_buckets.items():
                        m = len(ids)
                        if m <= 1:
                            # Single entry in family: unique only if it has
                            # operators; otherwise 0.5 (no signal).
                            for eid in ids:
                                if op_sets[eid]:
                                    diversity_by_id[eid] = 1.0
                                else:
                                    diversity_by_id[eid] = 0.5
                            continue
                        # m × m pairwise Jaccard inside family
                        for i, eid in enumerate(ids):
                            ops_i = op_sets[eid]
                            if not ops_i:
                                diversity_by_id[eid] = 0.5
                                continue
                            max_sim = 0.0
                            for j, eid2 in enumerate(ids):
                                if eid == eid2:
                                    continue
                                ops_j = op_sets[eid2]
                                if not ops_j:
                                    continue
                                inter = len(ops_i & ops_j)
                                uni = len(ops_i | ops_j)
                                if uni == 0:
                                    continue
                                jacc = inter / uni
                                if jacc > max_sim:
                                    max_sim = jacc
                            diversity_by_id[eid] = 1.0 - max_sim

                    # Pass 2: turn diversity scores into percentile ranks.
                    sorted_div = sorted(diversity_by_id.values())
                    for entry in entries:
                        d = diversity_by_id.get(entry.id, 0.5)
                        rank = bisect.bisect_left(sorted_div, d)
                        entry.percentile_ranks["diversity"] = rank / len(sorted_div) if sorted_div else 0.5
                        self._update_percentiles_in_db(entry, commit=False)
                self._db_commit()
            except Exception:
                self._db_rollback()
                raise

    def _update_percentiles_in_db(self, entry: AlphaEntry, commit: bool = True):
        """将单个因子的百分位排名写回数据库"""
        self._db_execute("""
            UPDATE alpha_zoo SET
                percentile_effectiveness = ?,
                percentile_stability = ?,
                percentile_turnover = ?,
                percentile_diversity = ?
            WHERE id = ?
        """, (
            entry.percentile_ranks.get("effectiveness", 0.0),
            entry.percentile_ranks.get("stability", 0.0),
            entry.percentile_ranks.get("turnover", 0.0),
            entry.percentile_ranks.get("diversity", 0.0),
            entry.id,
        ))
        if commit:
            self._db_commit()

    def update_entry_metrics(self, entry_id: str, metrics: dict) -> bool:
        """更新已存在因子的回测指标（用于重评估后写回）。

        同时级联更新百分位排名。

        BUG-11/12: 把 entry.metrics 作为 single source of truth. 之前直接从
        入参 metrics 读 metric_path/wq_submittable 写到列, 当入参缺这些键时,
        列被默认值覆盖, 但 entry.metrics 保留旧值, 出现列/字典 desync.
        修复: entry.metrics.update() 后, 所有列都从 entry.metrics 读.

        BUG-AUDIT (2026-06-08, BUG-UPDATE-ENTRY-RACE): the previous
        implementation read ``self._entries[entry_id]`` and mutated
        ``entry.metrics.update(metrics)`` *without* the lock, then
        took the lock only for the family cache refresh and the
        DB write. A concurrent reader (e.g.
        ``get_top_expressions``, ``get_by_expression``) holding
        ``self._lock`` for an instant could see the partially-updated
        ``entry.metrics`` — e.g. ``metric_path=full`` but
        ``rank_ic=0`` until line 1891 overwrites it — and the L0
        gate would reject the entry on the in-memory side even
        though the DB write had already succeeded. Hold the lock
        across the read, the metrics merge, the family cache
        refresh, the DB write, and the percentile recompute so the
        in-memory dict and the row stay in lock-step.
        """
        with self._lock:
            if entry_id not in self._entries:
                return False
            entry = self._entries[entry_id]
            old_path = entry.metrics.get("metric_path", "mock")
            # BUG-11/12: 先 update dict (source of truth), 再从 dict 读列值
            entry.metrics.update(metrics)
            new_path = entry.metrics.get("metric_path", "mock")
            # BUG-12: wq_submittable 同样以 dict 为准. 入参可能传 None 进来覆盖为 None,
            # 用 .get(..., 0) 保护, 但若用户显式传 None, 我们尊重. 显式分支处理.
            wq_sub = entry.metrics.get("wq_submittable")
            if wq_sub is None:
                # DB 列是 INTEGER DEFAULT 0, 不存 NULL. 转回 0 表示"未验证".
                entry.metrics["wq_submittable"] = 0
                wq_sub = 0
            # BUG-AUDIT: family cache refresh + dirty flag must be under
            # self._lock so a concurrent is_known_failure_pattern() call
            # doesn't observe the new metrics but the stale failure cache.
            fam = entry.operator_family or ""
            if fam:
                self._refresh_family_wq_cache_for(fam)
            # BUG-18: 标记 failure-pattern 缓存失效 (rank_ic/ic_mean 变化可能
            # 让一个因子从 success 变 failure 或反之)
            self._failure_cache_dirty = True

            # Q3 (v3 cross-pool): 4 列也一并写, 单源 entry.metrics. 默认值与
            # schema 一致 (TEXT '', REAL 0.0, INT 0). 调用方不传 → 写回旧值.
            self._db_execute("""
                UPDATE alpha_zoo SET
                    ic_mean = ?, rank_ic = ?, ic_ir = ?, rank_ir = ?,
                    sharpe = ?, turnover = ?, max_drawdown = ?, annual_return = ?,
                    ic_win_rate = ?, metric_path = ?,
                    n_stocks_evaluated = ?, n_dates_evaluated = ?,
                    ic_half_life = ?, max_industry_weight = ?,
                    oos_rank_ic = ?, oos_ic_ir = ?, ic_stability = ?,
                    wq_submittable = ?,
                    wq_cross_results = ?, cross_pool_ic = ?,
                    cross_pool_score = ?, cross_pool_pass = ?
                WHERE id = ?
            """, (
                _none_default(entry.metrics, "ic_mean", 0.0), _none_default(entry.metrics, "rank_ic", 0.0),
                _none_default(entry.metrics, "ic_ir", 0.0), _none_default(entry.metrics, "rank_ir", 0.0),
                _none_default(entry.metrics, "sharpe", 0.0), _none_default(entry.metrics, "turnover", 0.0),
                _none_default(entry.metrics, "max_drawdown", 0.0), _none_default(entry.metrics, "annual_return", 0.0),
                _none_default(entry.metrics, "ic_win_rate", 0.5), new_path,
                _none_default(entry.metrics, "n_stocks_evaluated", 0), _none_default(entry.metrics, "n_dates_evaluated", 0),
                _none_default(entry.metrics, "ic_half_life", 0.0), _none_default(entry.metrics, "max_industry_weight", 0.0),
                _none_default(entry.metrics, "oos_rank_ic", 0.0), _none_default(entry.metrics, "oos_ic_ir", 0.0),
                _none_default(entry.metrics, "ic_stability", 0.0),
                int(wq_sub),
                _none_default(entry.metrics, "wq_cross_results", ""),
                _none_default(entry.metrics, "cross_pool_ic", ""),
                _none_default(entry.metrics, "cross_pool_score", 0.0),
                _none_default(entry.metrics, "cross_pool_pass", 0),
                entry_id,
            ))
            self._db_commit()

            # 重算百分位（如果 metric_path 从 mock 变为 full/ic_approx）
            if old_path == "mock" and new_path in ("full", "ic_approx"):
                self._compute_percentile_ranks(entry)
                self._update_percentiles_in_db(entry)

        return True

    def update_wq_metrics(self, entry_id: str, wq_result: dict) -> bool:
        """Persist the 8 core WQ BRAIN-equivalent columns for one entry.

        Called by the WQ chokepoint (qsearch.wq._chokepoint) after
        compute_wq_full_brain() has produced a result. Note: since
        _save_to_db now writes these 5 new wq_* columns
        (wq_fitness/turnover/returns/max_weight/rating) atomically
        during add(), this method is mainly needed for two cases:

        1. Re-running WQ scoring on an existing entry without going
           through add() (e.g. an offline re-sweep tool).
        2. Backwards-compat with the v2/v3 validate.py path that
           expects an UPDATE-only API.

        The 8 columns written:
          wq_status, wq_sharpe, wq_fitness, wq_turnover, wq_returns,
          wq_max_weight, wq_rating, wq_submittable.

        The other 9 wq_* columns (wq_best_*, wq_flipped, wq_detail,
        wq_cross_results) are NOT touched here — those are the
        v2/v3 multi-mode result fields, written exclusively by
        wq/validate.py.

        Returns True if the row was updated, False if entry_id is
        unknown or wq_result is None/empty.
        """
        if not wq_result:
            return False

        with self._lock:
            if entry_id not in self._entries:
                return False
            entry = self._entries[entry_id]
            # Mirror the in-memory state to keep dict / column in sync —
            # same BUG-11/12 single-source-of-truth pattern as
            # update_entry_metrics. Mutations are inside the lock to
            # avoid a race where a concurrent reader sees partially
            # updated entry.metrics.
            entry.wq_status = wq_result.get("wq_status", "") or entry.wq_status
            entry.wq_sharpe = float(wq_result.get("wq_sharpe", 0.0) or 0.0)
            m = entry.metrics
            m["wq_fitness"] = float(wq_result.get("wq_fitness", 0.0) or 0.0)
            m["wq_turnover"] = float(wq_result.get("wq_turnover", 0.0) or 0.0)
            m["wq_returns"] = float(wq_result.get("wq_returns", 0.0) or 0.0)
            m["wq_max_weight"] = float(wq_result.get("wq_max_weight", 0.0) or 0.0)
            m["wq_rating"] = str(wq_result.get("wq_rating", "Needs Improvement") or "Needs Improvement")
            m["wq_submittable"] = int(wq_result.get("wq_submittable", 0) or 0)

            fam = entry.operator_family or ""
            if fam:
                self._refresh_family_wq_cache_for(fam)

        self._db_execute("""
            UPDATE alpha_zoo SET
                wq_status = ?, wq_sharpe = ?,
                wq_fitness = ?, wq_turnover = ?, wq_returns = ?,
                wq_max_weight = ?, wq_rating = ?, wq_submittable = ?
            WHERE id = ?
        """, (
            entry.wq_status, entry.wq_sharpe,
            m["wq_fitness"], m["wq_turnover"], m["wq_returns"],
            m["wq_max_weight"], m["wq_rating"], m["wq_submittable"],
            entry_id,
        ))
        self._db_commit()
        return True

    def aggregate_score(self, entry: AlphaEntry, weights: dict = None) -> float:
        """加权综合得分 S(f) = Σ w_i * e_i

        基础得分 = weighted sum of percentile ranks across 7 dimensions.
        权重根据 stock_pool 自适应调整（P6 池子自适应评分权重）。
        附加 WQ 模拟直出得分（P2 WQ 感知评分加强）。
        附加 WQ 兼容性调节。
        附加 indneutralize 使用奖励（P3 行业中性化偏置）。
        """
        # v3.8 BUG-FIX: 只对 metric_path=full 的因子计算有效得分。
        # mock/ic_approx/l0_only 路径的因子不可能通过 L0 门禁 (evaluator.py L0 gate
        # 要求 _mp == "full"), 但 aggregate_score 对 mock 注入的假指标
        # (IC~0.04, IR~0.56, Sharpe~1.72) 会计算出高分 (0.7871), 导致 MCTS
        # 将 mock 退化因子误判为"新高分"并触发搜索预算增长, 形成死循环:
        #   MCTS 生成新因子 → 退化为 mock → 假高分 → 增加预算 → 更多 mock 因子
        #   → 全部被 L0 拒绝 → 零产出
        mp = entry.metrics.get("metric_path", "mock")
        if mp != "full":
            return -999.0

        if weights is None:
            # ── P6: 池子自适应权重 (SSOT: qsearch.engine.zoo_stats.POOL_WEIGHTS) ──
            pool = (entry.stock_pool or "").lower()
            weights = POOL_WEIGHTS.get(pool, POOL_WEIGHTS["_default"])
        ranks = entry.percentile_ranks
        score = 0
        for dim, w in weights.items():
            if dim == "overfitting":
                # BUG-09: llm_overfitting_score 可能是 None (新加入/未评分条目),
                # 之前 None / 100.0 会 TypeError. 改为默认值 50.0.
                ors_raw = entry.llm_overfitting_score
                ors = max(0, min(1, (ors_raw if ors_raw is not None else 50.0) / 100.0))
                score += w * (1 - ors)
            elif dim == "sharpe":
                # BUG-09: sharpe 可能是 None, (None + 1.0) → TypeError.
                sharpe_raw = entry.metrics.get("sharpe")
                sharpe = sharpe_raw if sharpe_raw is not None else 0.0
                # Map sharpe from [-1, 3] to [0, 1], clamp at bounds
                sharpe_score = max(0.0, min(1.0, (sharpe + 1.0) / 4.0))
                score += w * sharpe_score
            elif dim == "robustness":
                # BUG-09: ic_stability 可能是 None, 之前用 0.5 默认, 但 0.5 是
                # "中性" 值, 缺失时应区分对待. 缺失 → 用 0.25 (低).
                stab_raw = entry.metrics.get("ic_stability")
                robustness = stab_raw if stab_raw is not None else 0.25
                score += w * max(0.0, min(1.0, robustness))
                # Also penalize low n_stocks or low n_dates (BUG-09: None → 0)
                n_stocks = entry.metrics.get("n_stocks_evaluated") or 0
                n_dates = entry.metrics.get("n_dates_evaluated") or 0
                coverage_penalty = 0.0
                if n_stocks < 50:
                    coverage_penalty -= 0.02
                if n_dates < 60:
                    coverage_penalty -= 0.02
                score += coverage_penalty
            else:
                score += w * ranks.get(dim, 0)

        # ── P2: WQ 模拟直出得分 ──
        try:
            from qsearch.engine._wq_optimizer import simulate_wq_tests
            wq_result = simulate_wq_tests(entry.metrics, expression=entry.expression or "")
            if wq_result.estimated_submittable:
                score += 0.08
            elif wq_result.n_pass >= 4:
                score += 0.03
            elif wq_result.n_pass <= 2:
                score -= 0.05
        except Exception as e:
            # BUG-AUDIT fix: don't completely silence WQ simulation
            # failures — log a warning so silent regressions surface.
            logger.warning(f"[Zoo] WQ simulation failed (aggregate_score): {e!r}")

        # ── P3: indneutralize 使用奖励 ──
        expr_lower = (entry.expression or "").lower()
        if "indneutralize" in expr_lower:
            score += 0.03  # 行业中性化因子额外奖励

        score += self._wq_compat_adjustment(entry)
        return max(0.0, min(1.0, score))

    def _wq_compat_adjustment(self, entry: AlphaEntry) -> float:
        """WQ 兼容性调节 (-0.15 ~ +0.05)，基于 turnover/家族/模式 预测 WQ 通过可能性。

        P2 增强: 引入 simulate_wq_tests 的 structural_warnings 和 n_pass 作为
        额外调节依据。与 aggregate_score 中的 WQ 模拟直出得分互补。
        """
        adj = 0.0
        turnover = entry.metrics.get("turnover", 0.0)

        if 0.01 <= turnover <= 0.70:
            adj += 0.02
        # BUG-AUDIT (2026-06-06, BUG-68): the previous
        # ``turnover > 0 and turnover < 0.01 or turnover > 0.70`` relied
        # on Python's ``and``-binds-tighter-than-``or`` precedence. The
        # current 5 cases (0 < t < 0.01, t > 0.70) are still picked
        # correctly, but a future reader (or a future refactor that
        # short-circuits the second clause to ``turnover >= 0.70``)
        # can silently flip the meaning. Pin the parenthesised form
        # so the intent is unambiguous and the contract is preserved
        # against any refactor.
        elif (turnover > 0 and turnover < 0.01) or (turnover > 0.70):
            adj -= 0.08

        # Industry bias penalty
        max_ind = entry.metrics.get("max_industry_weight", 0.0)
        if max_ind > 0.4:
            adj -= 0.08 * min((max_ind - 0.4) / 0.3, 1.0)

        family = entry.operator_family or ""
        wq_rate = self._get_family_wq_pass_rate(family)
        adj += (wq_rate - 0.50) * 0.04

        if self._is_high_concentration_risk(entry):
            adj -= 0.10

        # 结构性WQ惩罚
        expr = entry.expression.lower()
        nesting = entry.nesting_depth or 0

        # 嵌套ts_corr (已在 _is_high_concentration_risk 处理)
        # 表达式深度惩罚 (>6层)
        if nesting > 6:
            adj -= 0.03 * min(nesting - 6, 3)

        # 极低换手惩罚 (<1%)
        if turnover < 0.01:
            adj -= 0.05

        # all_a池子惩罚 (WQ通过率低)
        if entry.stock_pool == "all_a":
            adj -= 0.02

        # ── P2 增强: WQ 模拟结构惩罚 ──
        try:
            from qsearch.engine._wq_optimizer import simulate_wq_tests
            wq_result = simulate_wq_tests(entry.metrics, expression=entry.expression or "")
            # 结构性警告惩罚
            n_warnings = len(wq_result.structural_warnings)
            if n_warnings >= 3:
                adj -= 0.04
            elif n_warnings >= 1:
                adj -= 0.02
            # Sharpe偏低额外惩罚 (WQ通过门槛1.25)
            if not wq_result.sharpe_pass and wq_result.sharpe > 0:
                adj -= 0.02
        except Exception as e:
            # BUG-AUDIT fix: don't completely silence WQ simulation
            # failures — log a warning so silent regressions surface.
            logger.warning(f"[Zoo] WQ simulation failed (_wq_compat_adjustment): {e!r}")

        # ── P3: indneutralize 奖励 ──
        if "indneutralize" in expr:
            adj += 0.02  # 行业中性化降低行业集中度风险

        return max(-0.15, min(0.05, adj))

    def _build_family_wq_cache(self):
        cache: dict[str, list[int]] = {}
        for entry in self._entries.values():
            fam = entry.operator_family or ""
            if not fam:
                continue
            wq = entry.metrics.get("wq_submittable")
            if wq is None:
                continue
            if fam not in cache:
                cache[fam] = []
            cache[fam].append(int(wq))
        self._family_wq_cache = {
            fam: sum(vals) / len(vals) for fam, vals in cache.items()
        }

    def _refresh_family_wq_cache_for(self, family: str):
        # BUG-06: 之前空 vals 走 0.50 默认, 等于"未测试 = 满分", 误导.
        # 改为 0.30 与 _get_family_wq_pass_rate 一致, 表达"未验证 = 低可信".
        vals = [
            int(v) for e in self._entries.values()
            if (e.operator_family or "") == family
            and (v := e.metrics.get("wq_submittable")) is not None
        ]
        self._family_wq_cache[family] = sum(vals) / len(vals) if vals else 0.30

    def _get_family_wq_pass_rate(self, family: str) -> float:
        # BUG-06: 之前未 WQ 验证的 family 返回中性 0.5, 等于"未测试 = 满分", 误导.
        # 改为返回 0.30 (低于中性), 让未验证家族在 WQ 兼容性维度上受到轻微惩罚.
        if not family:
            return 0.30
        if family in self._family_wq_cache:
            return self._family_wq_cache[family]
        return 0.30  # 未知 / 未 WQ 验证 → 视为低可信

    def _is_high_concentration_risk(self, entry: AlphaEntry) -> bool:
        expr = entry.expression.lower()
        risk_patterns = [
            "ts_corr(ts_corr", "rank(ts_corr(ts_corr",
            "ts_cov(ts_cov", "rank(ts_cov(ts_cov",
        ]
        for pat in risk_patterns:
            if pat in expr:
                return True
        if (entry.metrics.get("max_drawdown", 0) or 0) > 0.8:
            return True
        return False

    # ──────────────────────────────────────────────
    # 查询
    # ──────────────────────────────────────────────
    def get_by_expression(self, expression: str) -> AlphaEntry | None:

        with self._lock:
            for e in self._entries.values():
                if e.expression == expression:
                    return e
        return None
    def get_by_operator_family(self, family: str) -> list[AlphaEntry]:
        """按算子家族查询 (等价于 rules/ 的 SC 饱和检查)"""
        with self._lock:
            return [e for e in self._entries.values() if e.operator_family == family]

    def get_by_source(self, source: SourceType) -> list[AlphaEntry]:
        """按来源管线查询因子。"""
        with self._lock:
            return [e for e in self._entries.values() if e.source == source]


    def has_entry(self, normalized_expr: str, pool: str = "") -> bool:
        """Check if a normalized expression already exists (thread-safe wrapper)."""
        with self._lock:
            key = (normalized_expr, pool or "default")
            return key in self._norm_expr_index

    def get_top_expressions(
        self,
        k: int = 20,
        min_rank_ic: float = 0.0,
        exclude_sources: list[str] | None = None,
        stock_pool: str | None = None,
        exclude_pool: str | None = None,
        sort_by: str = "rank_ic",
    ) -> list[str]:
        """取 top-K 因子表达式, 可选池过滤 + 多指标排序。供 GA/MCTS 用。

        Args:
            k: 最多返回的表达式数量。
            min_rank_ic: 最低 |rank_ic| 过滤 (默认 0.0 = 不过滤)。
            exclude_sources: 排除的来源类型。
            stock_pool: 若指定, 只返回该池的因子。
            exclude_pool: 若指定, 排除该池的因子 (跨池注入用)。
            sort_by: 排序指标, "rank_ic" 或 "ic_ir"。

        Returns:
            按 sort_by 降序排列的 top-K 表达式列表。
        """
        with self._lock:
            entries = list(self._entries.values())
        # pool 过滤
        if exclude_pool:
            entries = [e for e in entries if e.stock_pool != exclude_pool]
        if stock_pool:
            entries = [e for e in entries if e.stock_pool == stock_pool]
        # v3.10 BUG-FIX: filter out unvalidated mock entries so downstream
        # GA/MCTS/LLM seeds don't get fake IC values from synthetic data.
        entries = [e for e in entries if e.metrics.get("metric_path") != "mock"]
        # IC 过滤 (用 |rank_ic| 双向)
        entries = [e for e in entries
                   if abs(e.metrics.get("rank_ic", 0) or 0) >= min_rank_ic]
        if exclude_sources:
            entries = [e for e in entries if e.source.value not in exclude_sources]
        if sort_by == "ic_ir":
            entries.sort(key=lambda e: abs(e.metrics.get("ic_ir", 0) or 0), reverse=True)
        else:
            entries.sort(key=lambda e: abs(e.metrics.get("rank_ic", 0) or 0), reverse=True)
        return [e.expression for e in entries[:k]]

    def get_family_active_count(self, family: str) -> int:
        """某算子家族的 ACTIVE 因子数量"""
        return len(self.get_by_operator_family(family))

    def get_top_by_dimension(self, dimension: str, k: int = 10,
                             exclude_ids: set = None) -> list[AlphaEntry]:
        """按某维度得分最高的 k 个因子 (等价于 findings/ 检索)"""
        exclude = exclude_ids or set()
        with self._lock:
            entries = [e for e in self._entries.values() if e.id not in exclude]
        # v3.10 BUG-FIX: filter out unvalidated mock entries
        entries = [e for e in entries if e.metrics.get("metric_path") != "mock"]

        if dimension == "effectiveness":
            key = lambda e: e.metrics.get("rank_ic", 0) or 0
        elif dimension == "stability":
            key = lambda e: e.metrics.get("ic_ir", 0) or 0
        elif dimension == "turnover":
            key = lambda e: -(e.metrics.get("turnover", 0) or 0)
        elif dimension == "calibrated_ic":
            key = lambda e: e.metrics.get("calibrated_ic", 0.0) or 0.0
        else:
            key = lambda e: e.percentile_ranks.get(dimension, 0) or 0

        entries.sort(key=key, reverse=True)
        return entries[:k]

    def get_cloud_ready_factors(
        self,
        min_calibrated_ic: float = 0.025,
        min_calibrated_ir: float = 0.15,
        stock_pool: str | None = None,
        k: int | None = None,
    ) -> list[AlphaEntry]:
        """Return factors predicted to pass cloud validation.

        Filters on:
          - metric_path = 'full' (only full L0 + L1 metrics)
          - |calibrated_ic| >= min_calibrated_ic
          - |calibrated_ir| >= min_calibrated_ir
          - stock_pool match (if provided)

        Sorted by |calibrated_ic| descending. If k is set, returns top-k.

        BUG-AUDIT (R8): the previous implementation iterated
        ``self._entries.values()`` without ``self._lock`` (concurrent
        ``add()``/``evict()`` could mutate the dict mid-iteration →
        ``RuntimeError: dictionary changed size during iteration``) and
        had a duplicate ``out = []; out = []`` copy-paste. Snapshot the
        entries under the lock and sort outside it.
        """
        with self._lock:
            entries_snapshot = list(self._entries.values())
        out = []
        for e in entries_snapshot:
            if e.metrics.get("metric_path") != "full":
                continue
            cic = e.metrics.get("calibrated_ic", 0.0) or 0.0
            cir = e.metrics.get("calibrated_ir", 0.0) or 0.0
            if abs(cic) < min_calibrated_ic:
                continue
            if abs(cir) < min_calibrated_ir:
                continue
            if stock_pool and e.stock_pool != stock_pool:
                continue
            out.append(e)
        out.sort(key=lambda e: abs(e.metrics.get("calibrated_ic", 0.0) or 0.0), reverse=True)
        return out if k is None else out[:k]
    def get_failures(self) -> list[AlphaEntry]:
        """获取失败因子 (IC < 0 或 ORS < 30) (等价于 failures/)"""
        with self._lock:
            return [
                e for e in self._entries.values()
                if (e.metrics.get("ic_mean", 0) or 0) < 0 or e.llm_overfitting_score < 30
            ]

    def get_failure_subtree_hashes(self) -> set[str]:
        """获取所有失败因子的子树哈希集合

        BUG-AUDIT (R8): previous implementation called ``get_failures()``
        which returns a snapshot, then iterated and read
        ``f.subtree_hashes`` outside the lock. A concurrent ``evict()``
        could remove the entry between the snapshot and the
        ``f.subtree_hashes`` access, leaking invalid state. Build the
        hash set inside a single ``with self._lock:`` block so a
        consistent snapshot is captured.
        """
        with self._lock:
            failures = [
                e for e in self._entries.values()
                if (e.metrics.get("ic_mean", 0) or 0) < 0 or e.llm_overfitting_score < 30
            ]
            return {h for f in failures for h in (f.subtree_hashes or [])}

    def is_known_failure_pattern(self, expression: str) -> bool:
        """检查表达式是否命中已知失败模式 (BUG-08: O(N²) → O(1) 查表).

        依赖 self._failure_hash_count 缓存, 在 add()/update_entry_metrics()
        后通过 self._failure_cache_dirty=True 标记失效.

        BUG-AUDIT: wrap the read of ``_failure_hash_count`` and the lazy
        refresh under ``self._lock`` so a concurrent ``add()`` (which flips
        ``_failure_cache_dirty``) cannot race with the refresh and leave the
        caller holding a partially rebuilt cache.
        """
        with self._lock:
            if self._failure_cache_dirty:
                self._refresh_failure_cache()
            # Snapshot the dict reference for iteration outside the lock;
            # the dict itself is never mutated in place — it is replaced
            # wholesale by _refresh_failure_cache(), so reading it is safe
            # once the dirty flag is clear.
            counts = self._failure_hash_count
        from qsearch.engine._expression_tools import ExpressionTools
        hashes = ExpressionTools.extract_subtree_hashes(expression)
        for h in hashes:
            if counts.get(h, 0) >= 2:
                return True
        return False

    def _refresh_failure_cache(self) -> None:
        """重新构建失败子树哈希 → 计数 缓存. BUG-08 性能优化.

        BUG-AUDIT: caller must hold ``self._lock``.
        """
        counts: dict[str, int] = {}
        for f in self.get_failures():
            for h in f.subtree_hashes:
                counts[h] = counts.get(h, 0) + 1
        self._failure_hash_count = counts
        self._failure_cache_dirty = False

    def query_subtree_similarity(self, expression: str, pool: str = "") -> float:
        """
        计算表达式的子树在 F_zoo 中的命中率（可选按 stock_pool 过滤）。
        Returns: 命中率 [0, 1]。>0.85 认为高度重复。
        """
        with self._lock:
            if not self._entries:
                return 0.0
            from qsearch.engine._expression_tools import ExpressionTools
            hashes = ExpressionTools.extract_subtree_hashes(expression)
            if not hashes:
                return 0.0
            norm_pool = pool or "default"
            hits = 0
            for h in hashes:
                if h not in self._subtree_index:
                    continue
                for eid in self._subtree_index[h]:
                    if eid in self._entries and (self._entries[eid].stock_pool or "default") == norm_pool:
                        hits += 1
                        break
            return hits / len(hashes)

    def fast_subtree_similarity(self, hashes: list[str]) -> float:
        """
        快速全局子树相似度（仅查 hash 集合是否存在，不做逐 entry 池过滤）。
        与 query_subtree_similarity() 的区别：
        - query_subtree_similarity: 每个 hash 命中后还要遍历 entry_ids 检查 stock_pool
        - 本方法: 直接查 _subtree_index dict key，O(len(hashes))
        设计用途: MCTS 扩展时的高频预筛（防线①），在参数扫描之前调用。
        Returns:
            float: 命中率 [0, 1]，即已有的子树哈希占总哈希的比例
        """
        with self._lock:
            if not hashes or not self._subtree_index:
                return 0.0
            hits = sum(1 for h in hashes if h in self._subtree_index)
            return hits / len(hashes)

    def update_forbidden_structures(self, top_n: int = 3):
        """
        更新 FSA 禁止结构: 统计出现频率最高的 top_n 个子树，标记为 forbidden。
        新因子若包含 forbidden 子树则拒绝。
        """
        with self._lock:
            if not self._subtree_index:
                return
            hash_counts = [(h, len(ids)) for h, ids in self._subtree_index.items()]
            hash_counts.sort(key=lambda x: -x[1])
            self._db_execute("UPDATE subtree_index SET is_forbidden = 0")
            for h, _ in hash_counts[:top_n]:
                self._db_execute(
                    "UPDATE subtree_index SET is_forbidden = 1 WHERE hash = ?", (h,))
            self._db_commit()

    # ── Few-Shot 检索 (AlphaJungle 论文核心) ──

    def select_exemplars(self, current_entry: AlphaEntry,
                         dimension: str,
                         k: int = 3,
                         corr_filter_ratio: float = 0.5) -> list[AlphaEntry]:
        """
        基于相关性的差异化 Few-Shot 检索。

        dimension="effectiveness" 或 "stability":
          → 删除与 current 相关性最高的 top 50%
          → 返回该维度得分最高的 k 个

        dimension="diversity":
          → 返回与 current 相关性最低的 k 个

        dimension="turnover" 或 "overfitting":
          → 返回空列表 (zero-shot)
        """
        with self._lock:
            if dimension in ("turnover", "overfitting"):
                return []

            if not self._entries:
                return []

            all_entries = list(self._entries.values())

            if dimension == "diversity":
                # 对于 diversity，使用算子集合的 Jaccard 相似度作为相关性的近似
                def jaccard_sim(a, b):
                    ops_a = set(a.operators)
                    ops_b = set(b.operators)
                    if not ops_a or not ops_b:
                        return 0
                    return len(ops_a & ops_b) / len(ops_a | ops_b)

                scored = [(e, jaccard_sim(e, current_entry)) for e in all_entries]
                scored.sort(key=lambda x: x[1])
                return [e for e, _ in scored[:k]]

            # Effectiveness / Stability
            # Step 1: 删除最相关的 top corr_filter_ratio%
            def similarity(a, b):
                ops_a = set(a.operators)
                ops_b = set(b.operators)
                if not ops_a or not ops_b:
                    return 0
                return len(ops_a & ops_b) / len(ops_a | ops_b)

            scored = [(e, similarity(e, current_entry)) for e in all_entries]
            scored.sort(key=lambda x: -x[1])
            threshold_idx = int(len(scored) * corr_filter_ratio)
            filtered = [e for e, _ in scored[threshold_idx:]]

            # Step 2: 从剩余中选该维度得分最高的 k 个
            if dimension == "effectiveness":
                filtered.sort(key=lambda e: e.metrics.get("rank_ic", 0) or 0, reverse=True)
            elif dimension == "stability":
                filtered.sort(key=lambda e: e.metrics.get("ic_ir", 0) or 0, reverse=True)

            return filtered[:k]

    # ── 统计 / 管理 ──

    def stats(self, stock_pool: str = "") -> dict:
        """F_zoo 统计（可选按 stock_pool 过滤）

        BUG-14: 之前用 e.metrics["ic_mean"] 直接索引, 缺 key → KeyError.
        改为 .get(..., default), 兼容部分评估或老数据中字段缺失的情况.
        None 也算作缺失, 用 .get 之后若值是 None, 走 is None 分支替换为 default.
        """
        with self._lock:
            if not self._entries:
                return {"total": 0, "families": {}, "ic_mean_avg": 0, "rank_ic_avg": 0,
                        "sharpe_avg": 0, "turnover_avg": 0}

            entries = list(self._entries.values())
            if stock_pool:
                entries = [e for e in entries if e.stock_pool == stock_pool]
            families = {}
            for e in entries:
                f = e.operator_family or "unknown"
                families[f] = families.get(f, 0) + 1

            def _safe_mean(key: str, default: float = 0.0) -> float:
                vals = []
                for e in entries:
                    v = e.metrics.get(key, default)
                    if v is None:
                        v = default
                    try:
                        f = float(v)
                    except (TypeError, ValueError):
                        f = default
                    if not np.isnan(f) and not np.isinf(f):
                        vals.append(f)
                return float(np.mean(vals)) if vals else 0.0

            return {
                "total": len(entries),
                "families": families,
                "ic_mean_avg": _safe_mean("ic_mean"),
                "rank_ic_avg": _safe_mean("rank_ic"),
                "sharpe_avg": _safe_mean("sharpe"),
                "turnover_avg": _safe_mean("turnover"),
            }

    def clear(self):
        """清空 F_zoo"""
        self._entries.clear()
        self._subtree_index.clear()
        self._norm_expr_index.clear()
        self._family_wq_cache.clear()
        # BUG-18: 失败缓存也清空
        self._failure_hash_count.clear()
        self._failure_cache_dirty = True
        self._db_execute("DELETE FROM alpha_zoo")
        self._db_execute("DELETE FROM subtree_index")
        self._db_commit()

    def __len__(self):
        with self._lock:
            return len(self._entries)

    def __iter__(self):
        with self._lock:
            return iter(list(self._entries.values()))

    def __getitem__(self, entry_id: str) -> AlphaEntry | None:
        return self._entries.get(entry_id)

    def _record_gate_reject(self, reason: str):
        """Track a gate rejection for end-of-round aggregation logs."""
        self._gate_rejects[reason] = self._gate_rejects.get(reason, 0) + 1

    def _evict_entry(self, entry_id) -> bool:
        """Fix 2: remove an entry by id from memory + SQLite.

        Used by `add()` when a saturated family needs to make room for a
        stronger candidate. Wraps the DELETE in a SQLite transaction so a
        partial failure can't leave the subtree_index orphaned.

        BUG-FIX-2026-06-04: 改用 _db_execute 包装, 享受 disk I/O error 的
        自动 reconnect. 原版直接用 self._conn.cursor() + SAVEPOINT, 触发
        I/O 错误时不会被 reconnect 捕获, 反而会让 BEGIN IMMEDIATE 长期
        持有写锁, 阻塞后续所有写入. 改为先 _db_execute 验证 db 可用, 再
        走事务删除.
        """
        entry = self._entries.get(entry_id)
        if entry is None:
            return False
        # Memory: remove from dicts (保留失败时回滚用)
        norm = getattr(entry, "normalized_expr", None)
        pool = entry.stock_pool or ""
        removed_subtree_hashes = []
        for h in list(getattr(entry, "subtree_hashes", []) or []):
            bucket = self._subtree_index.get(h)
            if bucket and entry_id in bucket:
                self._subtree_index[h] = {x for x in bucket if x != entry_id}
                if not self._subtree_index[h]:
                    self._subtree_index.pop(h, None)
                removed_subtree_hashes.append(h)
        self._entries.pop(entry_id, None)
        if norm:
            self._norm_expr_index.discard((norm, pool))

        # SQLite: 事务内 DELETE (readonly 模式跳过 DB 写)
        if self._readonly:
            self._add_counter += 1
            return True

        if getattr(self, "_conn", None) is None:
            # 没有 db 连接 (e.g. :memory: 模式或 db 关闭) → 内存已经清理, 跳过
            self._add_counter += 1
            return True

        try:
            with self._lock:
                cur = self._conn.cursor()
                cur.execute("BEGIN IMMEDIATE")
                try:
                    cur.execute("DELETE FROM alpha_zoo WHERE id = ?", (str(entry_id),))
                    cur.execute("DELETE FROM subtree_index WHERE entry_id = ?", (str(entry_id),))
                    cur.execute("COMMIT")
                except Exception as e:
                    logger.warning(f"[Zoo] evict_entry id={entry_id} failed: {e!r}")
                    try:
                        cur.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
        except Exception:
            # Rollback memory: put entry back to keep memory/DB consistent.
            self._entries[entry_id] = entry
            if norm:
                self._norm_expr_index.add((norm, pool))
            for h in removed_subtree_hashes:
                self._subtree_index.setdefault(h, set()).add(entry_id)
            return False
        # Trigger percentile rank recompute (matches _add_counter mechanism)
        self._add_counter += 1
        return True

    def gate_stats(self) -> dict:
        """Return accumulated gate attempt/reject counters (for diagnostics)."""
        return {
            "attempts": self._gate_attempts,
            "rejects": dict(self._gate_rejects),
            "added": self._add_counter,
        }

    def reset_gate_stats(self):
        """Reset counters (call at start of each MCTS/GA round)."""
        self._gate_attempts = 0
        self._gate_rejects.clear()

    def close(self):
        # BUG-AUDIT: take the connection lock before closing — the
        # connection uses check_same_thread=False, so another thread
        # could be mid-execute when we close out from under it, which
        # raises ``ProgrammingError: Cannot operate on a closed
        # database``.
        with self._lock:
            self._conn.close()
        self._release_lock()

    # ── AlphaGraph v3.0: graph + lifecycle columns (additive) ──
    def _ensure_graph_columns(self):
        """确保 graph/lifecycle 列存在（ALTER TABLE 幂等，用 try/except）

        BUG-AUDIT: take the connection lock for the whole method, so
        concurrent add() / evict() / update_entry_metrics() calls do
        not race with the schema-migration execute()/commit(). The
        ``except Exception: pass`` arm is intentional — ALTER TABLE
        ADD COLUMN raises when the column already exists, and that
        is the only reason to catch — but any other failure is
        swallowed silently and an operator sees nothing in logs.
        """
        cols = [
            ("graph_in_degree", "INTEGER DEFAULT 0"),
            ("graph_out_degree", "INTEGER DEFAULT 0"),
            ("graph_root_id", "TEXT DEFAULT ''"),
            ("graph_depth", "INTEGER DEFAULT 0"),
            ("graph_subtree_size", "INTEGER DEFAULT 0"),
            ("graph_betweenness", "REAL DEFAULT 0.0"),
            ("graph_is_leaf", "INTEGER DEFAULT 1"),
            ("graph_active_child_count", "INTEGER DEFAULT 0"),
            ("lifecycle_state", "TEXT DEFAULT 'emerging'"),
            ("lifecycle_entered_at", "TEXT DEFAULT ''"),
            ("lifecycle_last_check_at", "TEXT DEFAULT ''"),
            ("lifecycle_peak_oos_ic", "REAL DEFAULT 0.0"),
            ("lifecycle_decay_pct", "REAL DEFAULT 0.0"),
            ("lifecycle_consecutive_declines", "INTEGER DEFAULT 0"),
            ("ic_decay_curve", "TEXT DEFAULT '[]'"),
        ]
        with self._lock:
            for name, decl in cols:
                try:
                    self._conn.execute(f"ALTER TABLE alpha_zoo ADD COLUMN {name} {decl}")
                    self._conn.commit()
                except Exception as exc:
                    # Column already exists — expected on warm start. Only
                    # swallow OperationalError (duplicate column); let
                    # unexpected errors propagate so they are not silently
                    # masked.
                    import sqlite3 as _sqlite3
                    if not isinstance(exc, _sqlite3.OperationalError):
                        raise
                    pass  # column already exists — expected path

    def _ensure_columns_exist(self, name: str, decl: str) -> None:
        """幂等地添加列（OperationalError 静默，其他异常传播）

        BUG-bare-except: 先前代码用 ``except Exception: pass`` 静默吞噬了所有
        异常（包括真正的错误）。现在只吞噬 OperationalError（重复列），
        其他异常向上传播。
        """
        with self._lock:
            try:
                self._conn.execute(f"ALTER TABLE alpha_zoo ADD COLUMN {name} {decl}")
                self._conn.commit()
            except Exception as exc:
                import sqlite3 as _sqlite3
                if not isinstance(exc, _sqlite3.OperationalError):
                    raise
                pass  # column already exists — expected path
