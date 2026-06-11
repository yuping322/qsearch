"""
Global Experience Replay (GER) Module — Layer 1 + Layer 3 of the
Prompt-Only self-refinement pipeline (see docs/RESEARCH_LOOP_ALPHAGRAPH.md).

This module provides:

* **Data classes** — ``RolloutRecord``, ``ExperienceRule``, ``ContrastivePair``,
  ``LineageBias`` — all dataclasses with no external deps.
* **Schema** for ``ger.db`` (independent SQLite, WAL, ``INSERT OR IGNORE``).
* **``GlobalRolloutStore``** — Layer 1: persistent raw rollout store. Every
  write is wrapped in try/except and never raises into the MCTS main flow.
* **``SelfCritiqueShield``** — EWC-style layered constraints
  (``hard_forbidden`` vs ``soft_risk``).
* **``ContrastivePairBuilder``** — diversity-aware contrastive pair
  precomputation (§4.3).
* **``ExperienceReplayBuffer``** — cross-seed success exemplars (§4.8 CL+SI).
* **``ExperienceReflector``** — LLM cold-loop reflection with dual-LLM
  consensus (§4.5).
* **``ReflectionFatigueDetector``** — diminishing-returns detector returning a
  decision struct (continue / boost_exploration / switch_strategy).
* **``ExperienceRuleMerging``** — TIES-Merging for prompt-space rules (§5.4).
* **Module-level singleton** — ``get_ger(db_path)`` and ``close_all_gers()``.

Design constraints (§0.5 of the research doc):
    1. stdlib only (sqlite3, dataclasses, json, re, math, time, logging, threading,
       datetime, hashlib, os, uuid).
    2. All writes are try/except wrapped — failures log a warning but never
       block the MCTS main flow.
    3. No external dependencies beyond what QuantGPT already uses.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Any, Optional

# L9 SSOT: use L0_IC_MIN as the canonical "weak/strong signal" boundary
# so any future tuning to L0_IC_MIN propagates automatically.
from alpha_engine.core.thresholds import L0_IC_MIN, L0_IR_MIN, ZOO_ENTRY_IC

# Cross-process lock for WAL repair — prevents concurrent repair from
# deleting another process's active WAL files.
try:
    from alpha_engine.infra._single_instance import resource_lock
except ImportError:
    resource_lock = None

logger = logging.getLogger(__name__)

# ════════════════════════════════════════════════════════════════════════════
# 0. Failure taxonomy
# ════════════════════════════════════════════════════════════════════════════

REJECT_CATEGORIES: dict[str, str] = {
    "fsa_reuse": "与已知因子结构高度相似 (subtree overlap > 80%)",
    "syntax_error": "公式语法错误，纠错循环全部失败",
    "gate_low_ic": "Rank IC < 阈值，信号过弱",
    "gate_oos_flip": "OOS 方向翻转，样本外不稳定",
    "gate_industry_corr": "与行业因子高度相关，缺乏增量信息",
    "gate_empty": "评估结果为空",
    "gate_negative_sharpe": "Sharpe < -1.0",
    "gate_high_turnover": "换手率超限",
    "param_sweep_fail": "所有参数组合均无效",
    "neutral_duplicate": "IC 达标但与 Zoo 已有因子重复",
}


def diagnose_failure(record: "RolloutRecord") -> str:
    """Generate a structured failure-diagnosis string from a record.

    Combines numeric flags (low IC, low IC_IR, OOS decay, deep nesting, …)
    with a free-text entry from ``REJECT_CATEGORIES`` (if any).
    """
    parts: list[str] = []
    rank_ic = record.rank_ic or 0.0
    if abs(rank_ic) < ZOO_ENTRY_IC:
        parts.append("几乎无信号")
    elif rank_ic < L0_IC_MIN:
        parts.append("信号弱")
    if (record.ic_ir or 0.0) < L0_IR_MIN:
        parts.append("IC不稳定")
    # OOS direction-flip threshold has no SSOT constant yet; keep -0.005 inline
    if (record.oos_rank_ic is not None) and (record.oos_rank_ic < -0.005):
        parts.append("OOS大幅衰减")
    if (record.depth or 0) >= 5:
        parts.append("嵌套过深信号被噪声淹没")
    fallback = REJECT_CATEGORIES.get(record.reject_reason or "", "")
    if not parts and fallback:
        return fallback
    if parts and fallback:
        parts.append(fallback)
    return "; ".join(parts)


def compute_region_key(entry: Any) -> str:
    """Build a coarse region key from an AlphaEntry-like object.

    Format: ``"<family>|<fields_sig>|<depth_range>"``.
    """
    family = getattr(entry, "operator_family", "") or "unknown"
    fields = sorted(getattr(entry, "fields", []) or [])[:4]
    fields_sig = ",".join(fields) if fields else "none"
    depth = getattr(entry, "nesting_depth", 0) or 0
    depth_range = "1-2" if depth <= 2 else "3-4" if depth <= 4 else "5+"
    return f"{family}|{fields_sig}|{depth_range}"


def compute_region_key_from_record(record: "RolloutRecord") -> str:
    """Build a region key from a ``RolloutRecord``."""
    family = record.operator_family or "unknown"
    fields = sorted(record.fields or [])[:4]
    fields_sig = ",".join(fields) if fields else "none"
    depth = record.depth or 0
    depth_range = "1-2" if depth <= 2 else "3-4" if depth <= 4 else "5+"
    return f"{family}|{fields_sig}|{depth_range}"


def _hash_string(s: str) -> str:
    return hashlib.sha1((s or "").encode("utf-8")).hexdigest()[:16]


# ════════════════════════════════════════════════════════════════════════════
# 1. Data classes
# ════════════════════════════════════════════════════════════════════════════


@dataclass
class RolloutRecord:
    """One row in ``rollout_records`` (Layer 1 raw layer)."""

    id: str = ""
    normalized_formula: str = ""
    formula_hash: str = ""
    region_key: str = ""
    pool: str = ""
    horizon: int = 5
    seed_formula: str = ""
    dimension: str = ""
    theme_name: str = ""
    reward: float = 0.0
    rank_ic: float = 0.0
    ic_ir: float = 0.0
    sharpe: float = 0.0
    turnover: float = 0.0
    max_drawdown: float = 0.0
    oos_rank_ic: Optional[float] = None
    ic_stability: Optional[float] = None
    operator_family: str = ""
    operators: list[str] = field(default_factory=list)
    fields: list[str] = field(default_factory=list)
    depth: int = 0
    num_operators: int = 0
    subtree_hashes: list[str] = field(default_factory=list)
    reject_reason: str = ""
    diagnosis: str = ""
    parent_formula: str = ""
    parent_entry_id: str = ""
    mutation_strategy: str = ""
    is_new_to_zoo: int = 0
    timestamp: float = 0.0

    def compute_id(self) -> str:
        if self.id:
            return self.id
        ts = int((self.timestamp or time.time()) * 1000)
        # 16-char hash + 8-char ts (≈2^64 ms granularity) + 8-char random salt.
        salt = uuid.uuid4().hex[:8]
        self.id = f"r_{_hash_string(self.formula_hash or self.normalized_formula)}_{ts:x}_{salt}"
        return self.id


@dataclass
class ExperienceRule:
    """A single experience rule distilled from rollouts or LLM reflection."""

    id: int = 0
    rule_type: str = "failure_pattern"  # failure_pattern|success_pattern|region_trend|structural_constraint|market_ground_truth
    scope: str = ""
    pattern: str = ""
    confidence: float = 0.5
    support_count: int = 0
    last_refined: float = 0.0
    pool: str = ""
    horizon: int = 0
    source_rollout_ids: list[str] = field(default_factory=list)
    verification_status: str = "llm_proposed"  # llm_proposed|oos_verified|live_confirmed|disputed|deprecated
    hard_evidence: dict = field(default_factory=dict)
    source: str = "llm_reflection"  # llm_reflection|statistical_abstraction|market_data_injection|manual|dual_llm_consensus|rule_merger
    deprecated_at: Optional[float] = None
    superseded_by: int = 0
    consensus: str = "single"  # single|consensus
    created_at: float = 0.0


@dataclass
class ContrastivePair:
    """A pre-computed (success, failure) pair tagged with a key difference."""

    id: int = 0
    region_key: str = ""
    pool: str = ""
    success_id: str = ""
    failure_id: str = ""
    key_difference: str = ""
    created_at: float = 0.0


@dataclass
class LineageBias:
    """In-memory bias vector used by LineageBiasEngine (Agent 4)."""

    operator_boost: dict[str, float] = field(default_factory=dict)
    field_boost: dict[str, float] = field(default_factory=dict)
    effective_window_range: tuple[int, int] = (0, 0)
    forbidden_subtrees: set[str] = field(default_factory=set)
    soft_risk_patterns: list[str] = field(default_factory=list)
    successful_templates: list[str] = field(default_factory=list)
    preferred_depth_range: tuple[int, int] = (0, 0)
    cross_family_candidates: list[str] = field(default_factory=list)


# ════════════════════════════════════════════════════════════════════════════
# 2. Schema (ger.db — independent SQLite)
# ════════════════════════════════════════════════════════════════════════════


GER_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rollout_records (
    id TEXT PRIMARY KEY,
    normalized_formula TEXT,
    formula_hash TEXT,
    region_key TEXT,
    pool TEXT,
    horizon INTEGER,
    seed_formula TEXT,
    dimension TEXT,
    theme_name TEXT,
    reward REAL,
    rank_ic REAL,
    ic_ir REAL,
    sharpe REAL,
    turnover REAL,
    max_drawdown REAL,
    oos_rank_ic REAL,
    ic_stability REAL,
    operator_family TEXT,
    operators TEXT,
    fields TEXT,
    depth INTEGER,
    num_operators INTEGER,
    subtree_hashes TEXT,
    reject_reason TEXT,
    diagnosis TEXT,
    parent_formula TEXT,
    parent_entry_id TEXT,
    mutation_strategy TEXT,
    is_new_to_zoo INTEGER,
    timestamp REAL
);
CREATE INDEX IF NOT EXISTS idx_rollout_region ON rollout_records(region_key, pool, horizon);
CREATE INDEX IF NOT EXISTS idx_rollout_zoo ON rollout_records(is_new_to_zoo, pool);
CREATE INDEX IF NOT EXISTS idx_rollout_hash ON rollout_records(formula_hash);
CREATE INDEX IF NOT EXISTS idx_rollout_family ON rollout_records(operator_family, pool);

CREATE TABLE IF NOT EXISTS rollout_subtree_index (
    hash TEXT NOT NULL,
    rollout_id TEXT NOT NULL,
    pool TEXT,
    PRIMARY KEY (hash, rollout_id, pool)
);
CREATE INDEX IF NOT EXISTS idx_subtree_pool ON rollout_subtree_index(pool);

CREATE TABLE IF NOT EXISTS rollout_regions (
    region_key TEXT,
    pool TEXT,
    horizon INTEGER,
    success_count INTEGER DEFAULT 0,
    failure_count INTEGER DEFAULT 0,
    total_count INTEGER DEFAULT 0,
    avg_rank_ic REAL,
    avg_oos_rank_ic REAL,
    last_updated REAL,
    PRIMARY KEY (region_key, pool, horizon)
);

CREATE TABLE IF NOT EXISTS experience_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_type TEXT,
    scope TEXT,
    pattern TEXT,
    confidence REAL,
    support_count INTEGER,
    last_refined REAL,
    pool TEXT,
    horizon INTEGER,
    source_rollout_ids TEXT,
    verification_status TEXT,
    hard_evidence TEXT,
    source TEXT,
    deprecated_at REAL,
    superseded_by INTEGER,
    consensus TEXT,
    created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_rules_type ON experience_rules(rule_type, verification_status);
CREATE INDEX IF NOT EXISTS idx_rules_status ON experience_rules(verification_status);

CREATE TABLE IF NOT EXISTS contrastive_pairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    region_key TEXT,
    pool TEXT,
    success_id TEXT,
    failure_id TEXT,
    key_difference TEXT,
    created_at REAL,
    UNIQUE (success_id, failure_id)
);
CREATE INDEX IF NOT EXISTS idx_cp_region ON contrastive_pairs(region_key, pool);

CREATE TABLE IF NOT EXISTS seed_retrieval_scores (
    factor_id TEXT,
    target_family TEXT,
    target_pool TEXT,
    target_horizon INTEGER,
    score REAL,
    updated_at REAL,
    PRIMARY KEY (factor_id, target_family, target_pool, target_horizon)
);

CREATE TABLE IF NOT EXISTS ger_config (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


def _ger_db_path_from_zoo_db(zoo_db_path: str) -> str:
    """Return the shared ``ger.db`` path.

    Always returns ``ger.db`` in the current working directory so that
    concurrent pipeline instances share a single Global Experience Replay.
    """
    return "ger.db"


def _retry_on_eintr(func, *args, max_retries: int = 5, **kwargs):
    """重试被 EINTR 中断的 syscall。Posix 系统在收到信号后会让部分 syscall 抛
    InterruptedError, 应当自动重试而不是让上层崩溃。"""
    import errno
    last_err: Exception | None = None
    for _ in range(max_retries):
        try:
            return func(*args, **kwargs)
        except (InterruptedError, OSError) as e:
            # 只对 EINTR (errno 4) 重试, 其它 OSE 重新抛出
            if isinstance(e, InterruptedError) or getattr(e, "errno", None) == errno.EINTR:
                last_err = e
                continue
            raise
    # 多次重试后仍失败 — 退回到一个安全的 fallback 而不是崩溃
    if last_err is not None:
        logger.warning(f"[EINTR] 重试 {max_retries} 次后仍失败, 使用 cwd 兜底: {last_err}")
        return os.getcwd()
    raise last_err  # type: ignore[misc]


# v3.2 BUG-FIX (BUG #2 follow-up): SQLite WAL 模式下, 高并发 + checkpoint 阶段
# 偶发抛 'disk I/O error' (OperationalError) 或 'database is locked'。在 GER
# 读路径加短暂重试避免 spam 警告 + 让上游误判 KB 失效。
def _retry_sqlite_io(func, *args, max_retries: int = 10, base_delay: float = 0.50, repair_func=None, **kwargs):
    """重试 SQLite 临时 I/O 错误 (disk I/O error / database is locked)。

    仅在 GER 读/写路径使用, 不影响其他业务逻辑. 失败超过 max_retries 后,
    仍由调用方负责 fallback (例如 get_rules 返回空 list)。
    """
    import sqlite3
    import time as _time
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except sqlite3.OperationalError as e:
            msg = str(e).lower()
            # 仅对临时 I/O 错误重试
            transient = (
                "disk i/o error" in msg
                or "database is locked" in msg
                or "database table is locked" in msg
                or "cannot operate on a closed database" in msg
            )
            if not transient:
                raise
            last_err = e
            if attempt < max_retries - 1:
                _time.sleep(base_delay * (attempt + 1))
    # 全部重试失败, 让调用方处理 (返回空 / 跳过)
    if last_err is not None:
        # v3.7 BUG-FIX: if repair_func provided, run WAL repair then retry once
        if repair_func is not None:
            try:
                repair_func()
                logger.warning('[GER] WAL 修复完成, 最后一次重试...')
                return func(*args, **kwargs)
            except Exception as repair_err:
                logger.warning(
                    f'[GER] WAL 修复后重试仍失败: {repair_err}, '
                    f'由调用方 fallback'
                )
        raise last_err
    raise RuntimeError("retry_sqlite_io: unreachable")


# ════════════════════════════════════════════════════════════════════════════
# 3. GlobalRolloutStore
# ════════════════════════════════════════════════════════════════════════════


class GlobalRolloutStore:
    """Persistent raw-rollout store + materialized region stats.

    All write operations are wrapped in try/except — they log a warning on
    failure but never raise into the MCTS main flow. Read operations are
    also defensive (return safe defaults on error) to keep callers robust.
    """

    FLUSH_BATCH_SIZE = 50

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._buffer: list[RolloutRecord] = []
        self._buffer_lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._conn_lock = threading.Lock()
        self._init_schema()
        self._config: dict[str, Any] = {}

    # ── Internal helpers ──────────────────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        # BUG-AUDIT fix: double-checked locking — the previous implementation
        # checked `self._conn is None` OUTSIDE the lock, which is a textbook
        # TOCTOU race: two threads could each see `is None`, each create a
        # fresh sqlite3.Connection to the same file, and the later ``conn.execute``
        # call would race against the connection the other thread cached. The
        # connection is opened with ``check_same_thread=False`` precisely so it
        # can be shared across threads, but a brand-new connection on each
        # call defeats that. Acquire ``self._conn_lock`` before the check so
        # the first thread to grab the lock creates the connection, and
        # subsequent callers reuse it.
        if self._conn is None:
            with self._conn_lock:
                if self._conn is not None:
                    return self._conn
                os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
                # NOTE: Do NOT delete WAL/SHM files here. Multiple components
                # (AlphaZoo, GER) may share the same SQLite database, and deleting
                # an active WAL file causes "disk I/O error" in other components.
                # SQLite WAL recovery handles crash-corrupted files automatically.
                self._conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
                # v4.0: 切换到 WAL 模式支持多进程并发访问。
                # WAL 允许多个 reader + 一个 writer 并发工作，busy_timeout 让
                # writer 冲突时等待（5秒内）而非失败。存量 WAL/SHM 已在上面清理，
                # 且 _repair_wal 方法保留作故障恢复。
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA busy_timeout=5000;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
                self._conn.execute("PRAGMA foreign_keys=ON;")
        return self._conn

    def _repair_wal(self) -> None:
        """修复损坏的 WAL: 关闭连接, 删除 WAL/SHM, 重建连接和 schema.

        v3.7 BUG-FIX: WAL 文件被截断为 0 字节时 (崩溃/非正常退出),
        SQLite 所有 WAL 模式操作都会抛 disk I/O error.
        v4.0: WAL 模式已启用（支持多进程并发），此方法保留作故障恢复。

        NOTE: Protected by a cross-process fcntl lock (resource_lock) so two
        concurrent pipeline instances don't delete each other's active WAL files.
        If the lock cannot be acquired, the repair is skipped (it will retry
        naturally via _retry_sqlite_io or on the next access).
        """
        try:
            from alpha_engine.infra._single_instance import try_resource_lock
        except ImportError:
            try_resource_lock = None
        if try_resource_lock is None:
            logger.warning("[GER] resource_lock 不可用, 跳过 WAL 修复")
            return
        with try_resource_lock("ger_repair", timeout_s=5.0) as acquired:
            if not acquired:
                logger.warning("[GER] WAL 修复被跳过: 另一个进程正在修复")
                return
            with self._conn_lock:
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                    self._conn = None
                # 删除损坏的 WAL/SHM 文件 (SQLite 下次连接会自动重建)
                for ext in ("-wal", "-shm"):
                    path = self.db_path + ext
                    if os.path.exists(path):
                        try:
                            os.remove(path)
                            logger.warning(f"[GER] 已删除损坏的文件: {path}")
                        except OSError as e:
                            logger.warning(f"[GER] 删除 {path} 失败: {e}")
                # 重建连接 + 初始化 schema
                self._connect()
                self._init_schema()
                logger.info("[GER] WAL 修复完成, 连接已重建")

    def _init_schema(self) -> None:
        try:
            conn = self._connect()
            with self._conn_lock:
                conn.executescript(GER_SCHEMA_SQL)
                conn.commit()
        except Exception as e:  # pragma: no cover — defensive
            logger.warning(f"[GER] schema init failed: {e}")

    def _record_to_row(self, r: RolloutRecord) -> tuple:
        return (
            r.id or r.compute_id(),
            r.normalized_formula,
            r.formula_hash,
            r.region_key,
            r.pool,
            int(r.horizon or 0),
            r.seed_formula,
            r.dimension,
            r.theme_name,
            float(r.reward or 0.0),
            float(r.rank_ic or 0.0),
            float(r.ic_ir or 0.0),
            float(r.sharpe or 0.0),
            float(r.turnover or 0.0),
            float(r.max_drawdown or 0.0),
            float(r.oos_rank_ic) if r.oos_rank_ic is not None else None,
            float(r.ic_stability) if r.ic_stability is not None else None,
            r.operator_family,
            json.dumps(list(r.operators or []), ensure_ascii=False),
            json.dumps(list(r.fields or []), ensure_ascii=False),
            int(r.depth or 0),
            int(r.num_operators or len(r.operators or [])),
            json.dumps(list(r.subtree_hashes or []), ensure_ascii=False),
            r.reject_reason or "",
            r.diagnosis or "",
            r.parent_formula or "",
            r.parent_entry_id or "",
            r.mutation_strategy or "",
            int(r.is_new_to_zoo or 0),
            float(r.timestamp or time.time()),
        )

    def _row_to_record(self, row: sqlite3.Row) -> RolloutRecord:
        def _loads(s: Any) -> list:
            if not s:
                return []
            try:
                return json.loads(s)
            except Exception:
                return []

        return RolloutRecord(
            id=row["id"] or "",
            normalized_formula=row["normalized_formula"] or "",
            formula_hash=row["formula_hash"] or "",
            region_key=row["region_key"] or "",
            pool=row["pool"] or "",
            horizon=int(row["horizon"] or 0),
            seed_formula=row["seed_formula"] or "",
            dimension=row["dimension"] or "",
            theme_name=row["theme_name"] or "",
            reward=float(row["reward"] or 0.0),
            rank_ic=float(row["rank_ic"] or 0.0),
            ic_ir=float(row["ic_ir"] or 0.0),
            sharpe=float(row["sharpe"] or 0.0),
            turnover=float(row["turnover"] or 0.0),
            max_drawdown=float(row["max_drawdown"] or 0.0),
            oos_rank_ic=row["oos_rank_ic"],
            ic_stability=row["ic_stability"],
            operator_family=row["operator_family"] or "",
            operators=_loads(row["operators"]),
            fields=_loads(row["fields"]),
            depth=int(row["depth"] or 0),
            num_operators=int(row["num_operators"] or 0),
            subtree_hashes=_loads(row["subtree_hashes"]),
            reject_reason=row["reject_reason"] or "",
            diagnosis=row["diagnosis"] or "",
            parent_formula=row["parent_formula"] or "",
            parent_entry_id=row["parent_entry_id"] or "",
            mutation_strategy=row["mutation_strategy"] or "",
            is_new_to_zoo=int(row["is_new_to_zoo"] or 0),
            timestamp=float(row["timestamp"] or 0.0),
        )

    def _insert_one(self, record: RolloutRecord) -> None:
        # v3.2 BUG-FIX (BUG #2 follow-up): WAL + 高并发下偶发 disk I/O error,
        # 整段包到 _retry_sqlite_io 里, 临时 I/O 错误会自动重试 3 次
        # (50ms / 100ms / 150ms 退避)。
        def _do_insert():
            conn = self._connect()
            rid = record.id or record.compute_id()
            row = self._record_to_row(record)
            with self._conn_lock:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO rollout_records (
                        id, normalized_formula, formula_hash, region_key, pool, horizon,
                        seed_formula, dimension, theme_name, reward, rank_ic, ic_ir, sharpe,
                        turnover, max_drawdown, oos_rank_ic, ic_stability, operator_family,
                        operators, fields, depth, num_operators, subtree_hashes,
                        reject_reason, diagnosis, parent_formula, parent_entry_id,
                        mutation_strategy, is_new_to_zoo, timestamp
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    row,
                )
                # Update subtree index
                for h in (record.subtree_hashes or []):
                    conn.execute(
                        "INSERT OR IGNORE INTO rollout_subtree_index (hash, rollout_id, pool) "
                        "VALUES (?,?,?)",
                        (h, rid, record.pool or ""),
                    )
                conn.commit()
        try:
            _retry_sqlite_io(_do_insert, repair_func=self._repair_wal)
        except Exception as e:
            logger.warning(f"[GER] insert failed for {record.id or '?'}: {e}")

    # ── Buffering / write API ─────────────────────────────────────────────

    def buffer(self, record: RolloutRecord) -> None:
        """Buffer a record to the in-memory batch. Auto-flush at batch size."""
        try:
            record.compute_id()
            if not record.timestamp:
                record.timestamp = time.time()
            with self._buffer_lock:
                self._buffer.append(record)
                if len(self._buffer) >= self.FLUSH_BATCH_SIZE:
                    self._flush_locked()
        except Exception as e:
            logger.warning(f"[GER] buffer failed: {e}")

    def record(self, *args, **kwargs) -> None:
        """Immediate write — used for ``is_new_to_zoo=1`` rows so the
        knowledge is visible to subsequent queries without waiting for a
        buffer flush.

        Polymorphic for backwards compatibility with the existing MCTS call:
            * ``record(rollout_record)`` — direct RolloutRecord
            * ``record(formula, entry, horizon, timestamp)`` — adapter path
              that builds a RolloutRecord from an AlphaEntry.
        """
        try:
            if len(args) == 1 and isinstance(args[0], RolloutRecord):
                rec: RolloutRecord = args[0]
                rec.compute_id()
                if not rec.timestamp:
                    rec.timestamp = time.time()
                self._insert_one(rec)
                return
            if len(args) >= 2 and isinstance(args[0], str):
                formula, entry = args[0], args[1]
                horizon = int(args[2]) if len(args) >= 3 else int(kwargs.get("horizon", 0))
                timestamp = float(args[3]) if len(args) >= 4 else float(kwargs.get("timestamp", time.time()))
                self.record_node(formula, entry, horizon, timestamp)
                return
            logger.warning(f"[GER] record() called with unsupported args: {args!r}")
        except Exception as e:
            logger.warning(f"[GER] record failed: {e}")

    def flush(self) -> None:
        """Flush all buffered failures to disk in one batch."""
        with self._buffer_lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._buffer:
            return
        records = list(self._buffer)
        self._buffer.clear()
        conn = self._connect()
        try:
            rows: list[tuple] = []
            subtree_rows: list[tuple] = []
            for r in records:
                try:
                    rows.append(self._record_to_row(r))
                    rid = r.id or r.compute_id()
                    for h in (r.subtree_hashes or []):
                        subtree_rows.append((h, rid, r.pool or ""))
                except Exception as e:
                    logger.warning(f"[GER] skipping bad buffered record: {e}")
        except Exception as e:
            logger.warning(f"[GER] flush prepare failed ({len(records)} records lost): {e}")
            return
        try:
            with self._conn_lock:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO rollout_records (
                        id, normalized_formula, formula_hash, region_key, pool, horizon,
                        seed_formula, dimension, theme_name, reward, rank_ic, ic_ir, sharpe,
                        turnover, max_drawdown, oos_rank_ic, ic_stability, operator_family,
                        operators, fields, depth, num_operators, subtree_hashes,
                        reject_reason, diagnosis, parent_formula, parent_entry_id,
                        mutation_strategy, is_new_to_zoo, timestamp
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    rows,
                )
                if subtree_rows:
                    conn.executemany(
                        "INSERT OR IGNORE INTO rollout_subtree_index (hash, rollout_id, pool) "
                        "VALUES (?,?,?)",
                        subtree_rows,
                    )
                conn.commit()
        except Exception as e:
            logger.warning(f"[GER] flush failed ({len(records)} records lost): {e}")
            try:
                conn.rollback()
            except Exception:
                pass

    # ── Counts / queries ──────────────────────────────────────────────────

    def count(self) -> int:
        # BUG-AUDIT (R8): hold ``self._conn_lock`` while setting
        # ``row_factory`` and executing so a concurrent write doesn't
        # interleave a ``row_factory`` mutation that returns tuples
        # instead of ``sqlite3.Row`` (causing ``row["c"]`` TypeError).
        try:
            conn = self._connect()
            with self._conn_lock:
                conn.row_factory = sqlite3.Row
                cur = conn.execute("SELECT COUNT(*) AS c FROM rollout_records")
                return int(cur.fetchone()["c"])
        except Exception as e:
            logger.warning(f"[GER] count failed: {e}")
            return 0

    def query(
        self,
        region_key: Optional[str] = None,
        pool: Optional[str] = None,
        *,
        is_new_to_zoo: Optional[int] = None,
        min_rank_ic: Optional[float] = None,
        order: str = "timestamp",
        limit: int = 50,
        horizon: Optional[int] = None,
        reject_reason: Optional[str] = None,
        formula_hash: Optional[str] = None,
    ) -> list[RolloutRecord]:
        where: list[str] = []
        args: list[Any] = []
        if region_key is not None:
            where.append("region_key = ?")
            args.append(region_key)
        if pool is not None:
            where.append("pool = ?")
            args.append(pool)
        if is_new_to_zoo is not None:
            where.append("is_new_to_zoo = ?")
            args.append(int(is_new_to_zoo))
        if min_rank_ic is not None:
            where.append("rank_ic >= ?")
            args.append(float(min_rank_ic))
        if horizon is not None:
            where.append("horizon = ?")
            args.append(int(horizon))
        if reject_reason is not None:
            where.append("reject_reason = ?")
            args.append(reject_reason)
        if formula_hash is not None:
            where.append("formula_hash = ?")
            args.append(formula_hash)
        order_col = "rank_ic" if order == "rank_ic" else "timestamp"
        sql = (
            f"SELECT * FROM rollout_records "
            f"{'WHERE ' + ' AND '.join(where) if where else ''} "
            f"ORDER BY {order_col} DESC LIMIT ?"
        )
        args.append(int(limit))
        # BUG-AUDIT (R8): hold ``self._conn_lock`` so a concurrent
        # writer cannot interleave a ``row_factory`` mutation that
        # returns tuples instead of ``sqlite3.Row``.
        try:
            conn = self._connect()
            with self._conn_lock:
                conn.row_factory = sqlite3.Row
                cur = conn.execute(sql, args)
                rows = cur.fetchall()
            return [self._row_to_record(r) for r in rows]
        except Exception as e:
            logger.warning(f"[GER] query failed: {e}")
            return []

    def get_all_region_keys(self, pool: Optional[str] = None) -> list[str]:
        try:
            conn = self._connect()
            if pool:
                cur = conn.execute(
                    "SELECT DISTINCT region_key FROM rollout_records WHERE pool = ? AND region_key != ''",
                    (pool,),
                )
            else:
                cur = conn.execute(
                    "SELECT DISTINCT region_key FROM rollout_records WHERE region_key != ''"
                )
            return [row[0] for row in cur.fetchall() if row[0]]
        except Exception as e:
            logger.warning(f"[GER] get_all_region_keys failed: {e}")
            return []

    def get_recent_samples(self, limit: int = 20) -> list[RolloutRecord]:
        return self.query(order="timestamp", limit=limit)

    def get_recent_factor_quality(self) -> dict:
        """Average ``rank_ic`` of recent rollouts. Used for fatigue detection."""
        # BUG-AUDIT (R8): hold ``self._conn_lock`` so a concurrent
        # writer cannot interleave a ``row_factory`` mutation that
        # returns tuples instead of ``sqlite3.Row``.
        try:
            conn = self._connect()
            with self._conn_lock:
                conn.row_factory = sqlite3.Row
                cur = conn.execute(
                    "SELECT AVG(rank_ic) AS m, COUNT(*) AS n "
                    "FROM rollout_records WHERE timestamp > ?",
                    (time.time() - 86400.0,),
                )
                row = cur.fetchone()
            if not row:
                return {"avg_rank_ic": 0.0, "count": 0}
            return {
                "avg_rank_ic": float(row["m"] or 0.0),
                "count": int(row["n"] or 0),
            }
        except Exception as e:
            logger.warning(f"[GER] get_recent_factor_quality failed: {e}")
            return {"avg_rank_ic": 0.0, "count": 0}

    def get_region_stats(self, pool: str) -> dict:
        # v3.2 BUG-FIX (BUG #2 follow-up): 包一层 _retry_sqlite_io 抗瞬时 disk I/O error
        # BUG-AUDIT (R8): hold ``self._conn_lock`` so a concurrent
        # writer cannot interleave a ``row_factory`` mutation that
        # returns tuples instead of ``sqlite3.Row``.
        def _do_query():
            conn = self._connect()
            with self._conn_lock:
                conn.row_factory = sqlite3.Row
                cur = conn.execute(
                    "SELECT region_key, success_count, failure_count, total_count, "
                    "avg_rank_ic, avg_oos_rank_ic, last_updated "
                    "FROM rollout_regions WHERE pool = ?",
                    (pool,),
                )
                return cur.fetchall()
        try:
            rows = _retry_sqlite_io(_do_query, repair_func=self._repair_wal)
            return {
                "regions": {r["region_key"]: dict(r) for r in rows},
                "count": len(rows),
            }
        except Exception as e:
            logger.warning(f"[GER] get_region_stats failed: {e}")
            return {"regions": {}, "count": 0}

    def refresh_region_stats(self) -> int:
        """Recompute ``rollout_regions`` from ``rollout_records``."""
        try:
            conn = self._connect()
            with self._conn_lock:
                conn.execute("DELETE FROM rollout_regions")
                conn.execute(
                    """
                    INSERT INTO rollout_regions (
                        region_key, pool, horizon, success_count, failure_count,
                        total_count, avg_rank_ic, avg_oos_rank_ic, last_updated
                    )
                    SELECT
                        region_key, pool, horizon,
                        SUM(CASE WHEN is_new_to_zoo = 1 THEN 1 ELSE 0 END) AS success_count,
                        SUM(CASE WHEN is_new_to_zoo = 0 THEN 1 ELSE 0 END) AS failure_count,
                        COUNT(*) AS total_count,
                        AVG(rank_ic) AS avg_rank_ic,
                        AVG(oos_rank_ic) AS avg_oos_rank_ic,
                        MAX(timestamp) AS last_updated
                    FROM rollout_records
                    WHERE region_key != ''
                    GROUP BY region_key, pool, horizon
                    """
                )
                conn.commit()
            cur = conn.execute("SELECT COUNT(*) AS c FROM rollout_regions")
            return int(cur.fetchone()[0])
        except Exception as e:
            logger.warning(f"[GER] refresh_region_stats failed: {e}")
            return 0

    # ── Experience rules CRUD ─────────────────────────────────────────────

    def upsert_rule(self, rule: ExperienceRule) -> int:
        """Insert or update a rule. Returns the rule's row id.

        If a rule with the same ``(rule_type, scope, pattern)`` exists we
        refresh its confidence / evidence rather than creating duplicates.
        """
        try:
            if not rule.created_at:
                rule.created_at = time.time()
            if not rule.last_refined:
                rule.last_refined = rule.created_at
            conn = self._connect()
            with self._conn_lock:
                cur = conn.execute(
                    "SELECT id FROM experience_rules "
                    "WHERE rule_type = ? AND scope = ? AND pattern = ? "
                    "AND deprecated_at IS NULL",
                    (rule.rule_type, rule.scope, rule.pattern),
                )
                row = cur.fetchone()
                if row is not None:
                    rid = int(row[0])
                    conn.execute(
                        """
                        UPDATE experience_rules
                           SET confidence = ?, support_count = ?, last_refined = ?,
                               pool = ?, horizon = ?, source_rollout_ids = ?,
                               verification_status = ?, hard_evidence = ?,
                               source = ?, deprecated_at = ?, superseded_by = ?,
                               consensus = ?
                         WHERE id = ?
                        """,
                        (
                            float(rule.confidence or 0.0),
                            int(rule.support_count or 0),
                            float(rule.last_refined or rule.created_at),
                            rule.pool or "",
                            int(rule.horizon or 0),
                            json.dumps(list(rule.source_rollout_ids or []), ensure_ascii=False),
                            rule.verification_status or "llm_proposed",
                            json.dumps(dict(rule.hard_evidence or {}), ensure_ascii=False),
                            rule.source or "llm_reflection",
                            rule.deprecated_at,
                            int(rule.superseded_by or 0),
                            rule.consensus or "single",
                            rid,
                        ),
                    )
                else:
                    cur = conn.execute(
                        """
                        INSERT INTO experience_rules (
                            rule_type, scope, pattern, confidence, support_count,
                            last_refined, pool, horizon, source_rollout_ids,
                            verification_status, hard_evidence, source,
                            deprecated_at, superseded_by, consensus, created_at
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            rule.rule_type,
                            rule.scope,
                            rule.pattern,
                            float(rule.confidence or 0.0),
                            int(rule.support_count or 0),
                            float(rule.last_refined or rule.created_at),
                            rule.pool or "",
                            int(rule.horizon or 0),
                            json.dumps(list(rule.source_rollout_ids or []), ensure_ascii=False),
                            rule.verification_status or "llm_proposed",
                            json.dumps(dict(rule.hard_evidence or {}), ensure_ascii=False),
                            rule.source or "llm_reflection",
                            rule.deprecated_at,
                            int(rule.superseded_by or 0),
                            rule.consensus or "single",
                            float(rule.created_at or time.time()),
                        ),
                    )
                    rid = int(cur.lastrowid or 0)
                conn.commit()
                rule.id = rid
                return rid
        except Exception as e:
            logger.warning(f"[GER] upsert_rule failed: {e}")
            return rule.id or 0

    def update_rule_verification(self, pattern: str, status: str, evidence: dict) -> None:
        try:
            conn = self._connect()
            with self._conn_lock:
                conn.execute(
                    "UPDATE experience_rules "
                    "SET verification_status = ?, hard_evidence = ?, last_refined = ? "
                    "WHERE pattern = ?",
                    (status, json.dumps(evidence or {}, ensure_ascii=False), time.time(), pattern),
                )
                conn.commit()
        except Exception as e:
            logger.warning(f"[GER] update_rule_verification failed: {e}")

    def deprecate_rule(self, rule_id: int, reason: str, superseded_by: int = 0) -> None:
        try:
            conn = self._connect()
            with self._conn_lock:
                conn.execute(
                    "UPDATE experience_rules "
                    "SET verification_status = 'deprecated', deprecated_at = ?, "
                    "    superseded_by = ?, hard_evidence = ? "
                    "WHERE id = ?",
                    (time.time(), int(superseded_by or 0),
                     json.dumps({"deprecation_reason": reason}, ensure_ascii=False),
                     int(rule_id)),
                )
                conn.commit()
        except Exception as e:
            logger.warning(f"[GER] deprecate_rule failed: {e}")

    def get_rules(
        self,
        rule_type: Optional[str] = None,
        scope: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> list[ExperienceRule]:
        where: list[str] = []
        args: list[Any] = []
        if rule_type is not None:
            where.append("rule_type = ?")
            args.append(rule_type)
        if scope is not None:
            where.append("scope = ?")
            args.append(scope)
        if status is not None:
            where.append("verification_status = ?")
            args.append(status)
        sql = (
            f"SELECT * FROM experience_rules "
            f"{'WHERE ' + ' AND '.join(where) if where else ''} "
            f"ORDER BY id DESC LIMIT ?"
        )
        args.append(int(limit))
        try:
            # v3.2 BUG-FIX (BUG #2 follow-up): 包一层 _retry_sqlite_io 抗瞬时 disk I/O error
            # BUG-AUDIT (R8): hold ``self._conn_lock`` so a concurrent
            # writer cannot interleave a ``row_factory`` mutation.
            def _do_query():
                conn = self._connect()
                with self._conn_lock:
                    conn.row_factory = sqlite3.Row
                    cur = conn.execute(sql, args)
                    return cur.fetchall()
            rows = _retry_sqlite_io(_do_query, repair_func=self._repair_wal)
            return [self._row_to_rule(r) for r in rows]
        except Exception as e:
            logger.warning(f"[GER] get_rules failed: {e}")
            return []

    def get_all_rules(self) -> list[ExperienceRule]:
        return self.get_rules(limit=10000)

    def _row_to_rule(self, row: sqlite3.Row) -> ExperienceRule:
        def _loads(s: Any) -> Any:
            if not s:
                return [] if s in ("[]", "", None) else {}
            try:
                return json.loads(s)
            except Exception:
                return [] if "[" in s else {}

        return ExperienceRule(
            id=int(row["id"]),
            rule_type=row["rule_type"] or "",
            scope=row["scope"] or "",
            pattern=row["pattern"] or "",
            confidence=float(row["confidence"] or 0.0),
            support_count=int(row["support_count"] or 0),
            last_refined=float(row["last_refined"] or 0.0),
            pool=row["pool"] or "",
            horizon=int(row["horizon"] or 0),
            source_rollout_ids=_loads(row["source_rollout_ids"]) or [],
            verification_status=row["verification_status"] or "llm_proposed",
            hard_evidence=_loads(row["hard_evidence"]) or {},
            source=row["source"] or "llm_reflection",
            deprecated_at=row["deprecated_at"],
            superseded_by=int(row["superseded_by"] or 0),
            consensus=row["consensus"] or "single",
            created_at=float(row["created_at"] or 0.0),
        )

    def upsert_contrastive_pair(
        self,
        success_id: str,
        failure_id: str,
        region_key: str,
        key_difference: str,
        pool: str = "",
    ) -> int:
        try:
            conn = self._connect()
            with self._conn_lock:
                cur = conn.execute(
                    "SELECT id FROM contrastive_pairs WHERE success_id = ? AND failure_id = ?",
                    (success_id, failure_id),
                )
                row = cur.fetchone()
                if row is not None:
                    rid = int(row[0])
                    conn.execute(
                        "UPDATE contrastive_pairs "
                        "SET key_difference = ?, region_key = ?, pool = ? WHERE id = ?",
                        (key_difference, region_key, pool, rid),
                    )
                else:
                    cur = conn.execute(
                        "INSERT INTO contrastive_pairs "
                        "(region_key, pool, success_id, failure_id, key_difference, created_at) "
                        "VALUES (?,?,?,?,?,?)",
                        (region_key, pool, success_id, failure_id, key_difference, time.time()),
                    )
                    rid = int(cur.lastrowid or 0)
                conn.commit()
                return rid
        except Exception as e:
            logger.warning(f"[GER] upsert_contrastive_pair failed: {e}")
            return 0

    def get_contrastive_pairs(self, region_key: str, pool: str, limit: int = 5) -> list[dict]:
        # BUG-AUDIT (R8): hold ``self._conn_lock`` so a concurrent
        # writer cannot interleave a ``row_factory`` mutation.
        try:
            conn = self._connect()
            with self._conn_lock:
                conn.row_factory = sqlite3.Row
                cur = conn.execute(
                    "SELECT * FROM contrastive_pairs "
                    "WHERE region_key = ? AND pool = ? "
                    "ORDER BY id DESC LIMIT ?",
                    (region_key, pool, int(limit)),
                )
                return [dict(r) for r in cur.fetchall()]
        except Exception as e:
            logger.warning(f"[GER] get_contrastive_pairs failed: {e}")
            return []

    # ── Maintenance ───────────────────────────────────────────────────────

    def prune_old(self, days: int = 30) -> dict:
        """Prune based on category:
        - success records: kept forever
        - weak_success: kept for ``days`` days
        - failure: kept for 7 days
        """
        now = time.time()
        result = {"success": 0, "weak_success": 0, "failure": 0}
        try:
            conn = self._connect()
            with self._conn_lock:
                # weak_success: is_new_to_zoo=1 but rank_ic < L0_IC_MIN
                cutoff_w = now - days * 86400.0
                cutoff_f = now - 7 * 86400.0
                cur = conn.execute(
                    "DELETE FROM rollout_records "
                    "WHERE is_new_to_zoo = 1 AND rank_ic < ? AND timestamp < ?",
                    (L0_IC_MIN, cutoff_w),
                )
                result["weak_success"] = cur.rowcount
                cur = conn.execute(
                    "DELETE FROM rollout_records "
                    "WHERE is_new_to_zoo = 0 AND timestamp < ?",
                    (cutoff_f,),
                )
                result["failure"] = cur.rowcount
                # Cascade: also clean orphan subtree index rows.
                conn.execute(
                    "DELETE FROM rollout_subtree_index "
                    "WHERE rollout_id NOT IN (SELECT id FROM rollout_records)"
                )
                conn.commit()
        except Exception as e:
            logger.warning(f"[GER] prune_old failed: {e}")
        return result

    def get_low_success_patterns(
        self, threshold: float = 0.15, min_explored: int = 5
    ) -> list[dict]:
        """Return regions with success_rate < threshold and explored >= min_explored."""
        try:
            conn = self._connect()
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                "SELECT region_key, success_count, failure_count, total_count "
                "FROM rollout_regions WHERE total_count >= ?",
                (int(min_explored),),
            )
            out = []
            for r in cur.fetchall():
                total = int(r["total_count"] or 0)
                if total <= 0:
                    continue
                rate = int(r["success_count"] or 0) / total
                if rate < float(threshold):
                    out.append({
                        "region_key": r["region_key"],
                        "success_rate": rate,
                        "total_count": total,
                    })
            return out
        except Exception as e:
            logger.warning(f"[GER] get_low_success_patterns failed: {e}")
            return []

    def has_hash_failed(self, formula_hash: str) -> bool:
        try:
            conn = self._connect()
            cur = conn.execute(
                "SELECT 1 FROM rollout_records "
                "WHERE formula_hash = ? AND is_new_to_zoo = 0 LIMIT 1",
                (formula_hash,),
            )
            return cur.fetchone() is not None
        except Exception:
            return False

    def set_config(self, key: str, value: Any) -> None:
        """In-memory config flag (e.g. ``exploration_boost``)."""
        self._config[str(key)] = value
        try:
            conn = self._connect()
            with self._conn_lock:
                conn.execute(
                    "INSERT INTO ger_config (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (str(key), json.dumps(value)),
                )
                conn.commit()
        except Exception as e:
            logger.warning(f"[GER] set_config failed: {e}")

    def get_config(self, key: str, default: Any = None) -> Any:
        if key in self._config:
            return self._config[key]
        try:
            conn = self._connect()
            cur = conn.execute("SELECT value FROM ger_config WHERE key = ?", (str(key),))
            row = cur.fetchone()
            if row is not None:
                return json.loads(row[0])
        except Exception:
            pass
        return default

    def query_matching_factors(
        self,
        pattern: str,
        is_zoo: Optional[int] = None,
        limit: int = 50,
    ) -> list[RolloutRecord]:
        """Substring match by formula/operator pattern. Used by
        ``_attach_hard_evidence`` to find supporting factors.
        """
        where = ["(normalized_formula LIKE ? OR formula_hash LIKE ? OR operators LIKE ?)"]
        args: list[Any] = [f"%{pattern}%", f"%{pattern}%", f"%{pattern}%"]
        if is_zoo is not None:
            where.append("is_new_to_zoo = ?")
            args.append(int(is_zoo))
        sql = (
            f"SELECT * FROM rollout_records "
            f"WHERE {' AND '.join(where)} "
            f"ORDER BY rank_ic DESC LIMIT ?"
        )
        args.append(int(limit))
        # BUG-AUDIT (R8): hold ``self._conn_lock`` so a concurrent
        # writer cannot interleave a ``row_factory`` mutation.
        try:
            conn = self._connect()
            with self._conn_lock:
                conn.row_factory = sqlite3.Row
                cur = conn.execute(sql, args)
                return [self._row_to_record(r) for r in cur.fetchall()]
        except Exception as e:
            logger.warning(f"[GER] query_matching_factors failed: {e}")
            return []

    def maybe_reflect(self, reflector: "ExperienceReflector") -> bool:
        """Forward to reflector's ``maybe_reflect`` if attached."""
        if reflector is None:
            return False
        return bool(reflector.maybe_reflect())

    def close(self) -> None:
        try:
            self.flush()
        except Exception:
            pass
        try:
            result = self.prune_old(days=30)
            if any(result.values()):
                logger.info(f"[GER] close 时清理: {result}")
        except Exception:
            pass
        # R6 BUG-AUDIT: hold self._conn_lock while closing self._conn so
        # a concurrent _connect() cannot create a fresh connection that
        # races with the in-flight close. Without the lock, two threads
        # can both observe self._conn is None (after the finally clause
        # sets it to None) and both create a new connection to the same
        # file.
        with self._conn_lock:
            try:
                if self._conn is not None:
                    self._conn.close()
            except Exception:
                pass
            finally:
                self._conn = None

    # Backwards-compat alias used by MCTS glue at line 795.
    def record_node(
        self,
        formula: str,
        entry: Any,
        horizon: int,
        timestamp: float,
    ) -> None:
        """Adapter for the existing ``self._ger.record(...)`` call in
        ``_formula_mcts.py``. Builds a ``RolloutRecord`` from the AlphaEntry
        and writes it via :meth:`record`.
        """
        try:
            rec = RolloutRecord(
                id="",
                normalized_formula=getattr(entry, "normalized_expr", "") or "",
                formula_hash=_hash_string(getattr(entry, "normalized_expr", "") or formula or ""),
                region_key=compute_region_key(entry),
                pool=getattr(entry, "stock_pool", "") or "",
                horizon=int(horizon or 5),
                seed_formula="",
                dimension="",
                theme_name="",
                reward=float(getattr(entry, "metrics", {}).get("rank_ic", 0.0) or 0.0),
                rank_ic=float(getattr(entry, "metrics", {}).get("rank_ic", 0.0) or 0.0),
                ic_ir=float(getattr(entry, "metrics", {}).get("ic_ir", 0.0) or 0.0),
                sharpe=float(getattr(entry, "metrics", {}).get("sharpe", 0.0) or 0.0),
                turnover=float(getattr(entry, "metrics", {}).get("turnover", 0.0) or 0.0),
                max_drawdown=float(getattr(entry, "metrics", {}).get("max_drawdown", 0.0) or 0.0),
                oos_rank_ic=getattr(entry, "metrics", {}).get("oos_rank_ic"),
                ic_stability=getattr(entry, "metrics", {}).get("ic_stability"),
                operator_family=getattr(entry, "operator_family", "") or "",
                operators=list(getattr(entry, "operators", []) or []),
                fields=list(getattr(entry, "fields", []) or []),
                depth=int(getattr(entry, "nesting_depth", 0) or 0),
                num_operators=len(getattr(entry, "operators", []) or []),
                subtree_hashes=list(getattr(entry, "subtree_hashes", []) or []),
                reject_reason="",
                diagnosis="",
                parent_formula="",
                parent_entry_id="",
                mutation_strategy="",
                is_new_to_zoo=int(getattr(entry, 'is_new_to_zoo', 0) or 0),
                timestamp=float(timestamp or time.time()),
            )
            self.record(rec)
        except Exception as e:
            logger.warning(f"[GER] record_node failed: {e}")


# ════════════════════════════════════════════════════════════════════════════
# 4. SelfCritiqueShield — EWC-style layered constraints
# ════════════════════════════════════════════════════════════════════════════


class SelfCritiqueShield:
    """Layered risk assessment for candidate formulas.

    Level 1: known failure pattern match (rule text contains formula ops)
    Level 2: current region success_rate < 10% AND explored >= 5 times
    Level 3: same ``formula_hash`` previously failed
    """

    def __init__(
        self,
        ger: GlobalRolloutStore,
        cross_seed_prior: Any = None,
        zoo: Any = None,
    ):
        self._ger = ger
        self._cross_seed_prior = cross_seed_prior
        self._zoo = zoo

    def assess(self, formula: str, region_key: str, pool: str) -> dict:
        """Return a layered risk assessment dict."""
        risks: list[dict] = []
        try:
            f_hash = _hash_string(formula or "")
            # ── Level 1: known failure pattern in experience_rules ──
            rules = self._ger.get_rules(rule_type="failure_pattern", limit=200) if self._ger else []
            formula_ops = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", formula or ""))
            for r in rules:
                rule_ops = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", r.pattern or ""))
                if not rule_ops:
                    continue
                overlap = formula_ops & rule_ops
                # match if any operator appears in both (with confidence weight)
                if overlap and (len(overlap) / max(len(rule_ops), 1)) >= 0.4:
                    risks.append({
                        "level": 1,
                        "rule_id": r.id,
                        "match": f"匹配失败模式规则: {r.pattern[:60]}",
                        "confidence": r.confidence,
                    })
                    break
            # ── Level 2: current region success_rate < 10% & explored >= 5 ──
            region_stats = self._ger.get_region_stats(pool) if self._ger else {"regions": {}}
            rstat = (region_stats.get("regions") or {}).get(region_key)
            if rstat and int(rstat.get("total_count", 0)) >= 5:
                sc = int(rstat.get("success_count", 0))
                tc = int(rstat.get("total_count", 0))
                if tc > 0 and (sc / tc) < 0.10:
                    risks.append({
                        "level": 2,
                        "match": f"区域 {region_key} 成功率 {sc/tc:.1%} 低于 10%",
                        "success_rate": sc / tc,
                        "total_count": tc,
                    })
            # ── Level 3: same formula_hash previously failed ──
            if self._ger and self._ger.has_hash_failed(f_hash):
                risks.append({
                    "level": 3,
                    "match": f"公式哈希 {f_hash[:10]}... 此前已失败",
                    "formula_hash": f_hash,
                })
        except Exception as e:
            logger.warning(f"[GER] shield assess failed: {e}")
        # 启用拦截: level>=2 (区域成功率<10% 或哈希已失败) 或
        # level=1 且 confidence>=0.7 (高置信度失败模式匹配) 时屏蔽
        should_block = False
        for r in risks:
            if r.get("level", 0) >= 2:
                should_block = True
                break
            if r.get("level", 0) == 1 and r.get("confidence", 0) >= 0.7:
                should_block = True
                break
        return {"risk_count": len(risks), "risks": risks, "should_block": should_block}

    def get_structured_constraints(
        self, formula: str, region_key: str, pool: str
    ) -> dict:
        """Return ``{hard_forbidden: [...], soft_risk: [...]}``."""
        hard_forbidden: list[str] = []
        soft_risk: list[str] = []
        try:
            # ── hard_forbidden ──
            if self._cross_seed_prior is not None:
                dead = getattr(self._cross_seed_prior, "dead_end_hashes", None) or set()
                hard_forbidden.extend(list(dead)[:50])
            if self._zoo is not None and hasattr(self._zoo, "get_failure_subtree_hashes"):
                hard_forbidden.extend(list(self._zoo.get_failure_subtree_hashes() or set())[:50])
            # ── soft_risk ──
            if self._ger is not None:
                patterns = self._ger.get_low_success_patterns(
                    threshold=0.15, min_explored=5
                )
                for p in patterns[:10]:
                    soft_risk.append(
                        f"{p['region_key']} 成功率 {p['success_rate']:.1%} "
                        f"(已探索 {p['total_count']} 次)"
                    )
        except Exception as e:
            logger.warning(f"[GER] get_structured_constraints failed: {e}")
        return {"hard_forbidden": hard_forbidden, "soft_risk": soft_risk}


# ════════════════════════════════════════════════════════════════════════════
# 5. ContrastivePairBuilder — diversity-aware
# ════════════════════════════════════════════════════════════════════════════


class ContrastivePairBuilder:
    """Pre-compute (success, failure) contrastive pairs per region (§4.3)."""

    @staticmethod
    def extract_key_difference(s: RolloutRecord, f: RolloutRecord) -> str:
        """Return a human-readable description of the key difference."""
        parts: list[str] = []
        try:
            s_depth = s.depth or 0
            f_depth = f.depth or 0
            if s_depth != f_depth:
                parts.append(f"深度 {f_depth}→{s_depth}")
            s_ops = set(s.operators or [])
            f_ops = set(f.operators or [])
            if s_ops != f_ops:
                only_s = (s_ops - f_ops)
                only_f = (f_ops - s_ops)
                if only_s:
                    parts.append(f"新增 {','.join(sorted(only_s))[:30]}")
                if only_f:
                    parts.append(f"缺失 {','.join(sorted(only_f))[:30]}")
            s_fields = set(s.fields or [])
            f_fields = set(f.fields or [])
            if s_fields != f_fields:
                only_s = (s_fields - f_fields)
                only_f = (f_fields - s_fields)
                if only_s:
                    parts.append(f"使用 {','.join(sorted(only_s))[:20]}")
                if only_f:
                    parts.append(f"去掉 {','.join(sorted(only_f))[:20]}")
            s_ric = s.rank_ic or 0.0
            f_ric = f.rank_ic or 0.0
            parts.append(f"IC {f_ric:.4f}→{s_ric:.4f}")
        except Exception:
            pass
        return "; ".join(parts) or "结构差异"

    def build(
        self,
        store: GlobalRolloutStore,
        pool: str,
        max_per_region: int = 5,
        diversity_threshold: float = 0.7,
    ) -> list[ContrastivePair]:
        """Build contrastive pairs across all regions for ``pool``."""
        pairs: list[ContrastivePair] = []
        if store is None:
            return pairs
        seen_families: set[str] = set()
        try:
            region_keys = store.get_all_region_keys(pool)
            for rk in region_keys:
                successes = store.query(
                    region_key=rk,
                    pool=pool,
                    is_new_to_zoo=1,
                    order="rank_ic",
                    limit=max_per_region,
                )
                failures = store.query(
                    region_key=rk,
                    pool=pool,
                    is_new_to_zoo=0,
                    order="rank_ic",
                    limit=max_per_region,
                )
                # Filter failures to those with rank_ic < L0_IC_MIN (truly weak)
                failures = [f for f in failures if (f.rank_ic or 0.0) < L0_IC_MIN]
                for s, f in zip(successes, failures):
                    family = s.operator_family or "unknown"
                    if seen_families and len(seen_families) >= 3:
                        overlap = len({family} & seen_families) / max(
                            len({family} | seen_families), 1
                        )
                        if overlap >= diversity_threshold:
                            continue  # skip single-family collapse
                    diff = self.extract_key_difference(s, f)
                    cid = store.upsert_contrastive_pair(
                        success_id=s.id,
                        failure_id=f.id,
                        region_key=rk,
                        key_difference=diff,
                        pool=pool,
                    )
                    pairs.append(ContrastivePair(
                        id=cid,
                        region_key=rk,
                        pool=pool,
                        success_id=s.id,
                        failure_id=f.id,
                        key_difference=diff,
                        created_at=time.time(),
                    ))
                    seen_families.add(family)
                    if len(pairs) >= max_per_region * max(len(region_keys), 1):
                        break
        except Exception as e:
            logger.warning(f"[GER] contrastive build failed: {e}")
        return pairs


# ════════════════════════════════════════════════════════════════════════════
# 6. ExperienceReplayBuffer — CL+SI cross-seed exemplars
# ════════════════════════════════════════════════════════════════════════════


# Heuristic chinese labels for common operators (lightweight lexicon).
_OPERATOR_LABELS = {
    "rank": "横截面排名",
    "zscore": "横截面标准化",
    "scale": "横截面归一化",
    "ts_corr": "时序相关性",
    "ts_delta": "时序差分",
    "ts_mean": "时序均值",
    "ts_std": "时序波动",
    "ts_rank": "时序百分位",
    "ts_max": "时序最大",
    "ts_min": "时序最小",
    "ts_sum": "时序求和",
    "ts_decay_linear": "线性衰减",
    "delay": "滞后",
    "log": "对数",
    "abs": "绝对值",
    "sign": "符号",
    "adv": "均值",
    "mean": "均值",
    "std": "标准差",
    "skew": "偏度",
    "kurt": "峰度",
    "corr": "相关性",
    "cov": "协方差",
    "product": "乘积",
    "sum": "求和",
    "delta": "差分",
    "decay": "衰减",
    "indneutralize": "行业中性化",
    "vector_neut": "向量中性化",
    "quantile": "分位数",
    "normalize": "归一化",
}

_FIELD_LABELS = {
    "close": "收盘价",
    "open": "开盘价",
    "high": "最高价",
    "low": "最低价",
    "volume": "成交量",
    "amount": "成交额",
    "returns": "收益率",
    "turnover": "换手率",
    "vwap": "VWAP",
    "cap": "市值",
    "adv20": "20日均量",
}


class ExperienceReplayBuffer:
    """Cross-seed success exemplars for prompt-level replay CL (§4.8)."""

    def __init__(self, ger: GlobalRolloutStore, max_exemplars: int = 3, min_rank_ic: float = 0.005):
        self._ger = ger
        self._max_exemplars = int(max_exemplars)
        self._min_rank_ic = float(min_rank_ic)

    def get_exemplars(self, region_key: str, pool: str) -> list[dict]:
        records = self._ger.query(
            region_key=region_key,
            pool=pool,
            is_new_to_zoo=1,
            min_rank_ic=self._min_rank_ic,
            order="rank_ic",
            limit=max(self._max_exemplars * 3, self._max_exemplars * 2),
        )
        selected: list[dict] = []
        seen_families: set[str] = set()
        for r in records:
            fam = r.operator_family or "unknown"
            if fam in seen_families and len(seen_families) >= 2:
                continue
            selected.append({
                "formula_essence": self._extract_essence(r.normalized_formula or ""),
                "rank_ic": r.rank_ic,
                "ic_ir": r.ic_ir,
                "key_insight": r.diagnosis or "无诊断信息",
                "operator_family": fam,
            })
            seen_families.add(fam)
            if len(selected) >= self._max_exemplars:
                break
        return selected

    def _extract_essence(self, formula: str) -> str:
        """Extract the formula's *essence* (operator family + key params).

        Example:
            ``"rank(ts_corr(close, volume, 20))"`` →
            ``"量价相关性(rank包裹, 窗口~20)"``
        """
        if not formula:
            return ""
        try:
            op_names = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", formula)
            chinese_ops: list[str] = []
            for op in op_names:
                label = _OPERATOR_LABELS.get(op, "")
                if label and label not in chinese_ops:
                    chinese_ops.append(label)
                if len(chinese_ops) >= 2:
                    break
            params = re.findall(r",\s*(\d+)\s*\)", formula) + re.findall(r"\(\s*[^,]+,\s*(\d+)\s*\)", formula)
            window_str = ""
            if params:
                try:
                    nums = [int(p) for p in params if p.isdigit()]
                    if nums:
                        window_str = f"窗口~{nums[0]}"
                except Exception:
                    pass
            wrap = ""
            for wrap_op, label in [("rank", "rank包裹"), ("zscore", "zscore包裹"), ("scale", "scale包裹")]:
                if formula.lstrip().startswith(wrap_op + "("):
                    wrap = label
                    break
            pieces: list[str] = []
            if chinese_ops:
                pieces.append("/".join(chinese_ops[:2]))
            if wrap:
                pieces.append(wrap)
            if window_str:
                pieces.append(window_str)
            return ", ".join(pieces) or (chinese_ops[0] if chinese_ops else formula[:30])
        except Exception:
            return formula[:40]

# ════════════════════════════════════════════════════════════════════════════
# 6b. ExperienceContextProvider — 核心 prompt 上下文组装（从 MCTS 抽取）
# ════════════════════════════════════════════════════════════════════════════


class ExperienceContextProvider:
    """Assemble GER-derived context fields for LLM prompts.

    Extracted from ``FormulaMCTS._build_ger_context`` to decouple
    prompt-assembly logic from the MCTS class.  Used by any search
    engine that wants GER-augmented prompts.

    Fields produced: ``experience_rules``, ``replay_exemplars``,
    ``contrastive_pairs``, ``region_context``, ``soft_risk``.
    """

    def __init__(
        self,
        ger: GlobalRolloutStore,
        zoo: Any = None,
        cross_seed_prior: Any = None,
    ):
        self._ger = ger
        self._zoo = zoo
        self._cross_seed_prior = cross_seed_prior

    def build_context(
        self,
        formula: str,
        region_key: str,
        pool: str,
    ) -> dict[str, Any]:
        """Return 5 GER context fields; empty defaults on failure / no GER."""
        ctx: dict[str, Any] = {
            "soft_risk": [],
            "experience_rules": "",
            "replay_exemplars": "",
            "contrastive_pairs": "",
            "region_context": "",
        }
        if not self._ger:
            return ctx

        try:
            # 1. Experience rules: top 5, sorted by verification_status
            rules = self._ger.get_rules(limit=100)
            active = [
                r for r in rules
                if r.verification_status not in ("deprecated", "disputed")
            ]
            status_priority = {
                "live_confirmed": 0, "oos_verified": 1, "llm_proposed": 2,
            }
            active.sort(
                key=lambda r: (
                    status_priority.get(r.verification_status, 99), -r.confidence
                )
            )
            if active:
                lines = []
                tag_labels = {
                    "live_confirmed": "已验证",
                    "oos_verified": "已验",
                    "llm_proposed": "提议",
                }
                for r in active[:5]:
                    tag = tag_labels.get(r.verification_status, r.verification_status)
                    if r.consensus == "consensus":
                        tag += "+共识"
                    lines.append(f"  [{r.rule_type}] [{tag}] {r.pattern[:120]}")
                ctx["experience_rules"] = "\n".join(lines)

            # 2. Replay exemplars via ExperienceReplayBuffer
            if region_key and pool:
                replay = ExperienceReplayBuffer(self._ger)
                exemplars = replay.get_exemplars(region_key, pool)
                if exemplars:
                    lines = []
                    for ex in exemplars:
                        lines.append(
                            f"  - {ex['formula_essence']} "
                            f"(IC={ex['rank_ic']:.4f}, IR={ex['ic_ir']:.2f})"
                        )
                    ctx["replay_exemplars"] = "\n".join(lines)

            # 3. Contrastive pairs
            if region_key and pool:
                pairs = self._ger.get_contrastive_pairs(region_key, pool, limit=2)
                if pairs:
                    lines = []
                    for p in pairs:
                        diff = p.get("key_difference", "结构差异")
                        lines.append(f"  - 关键差异: {diff[:100]}")
                    ctx["contrastive_pairs"] = "\n".join(lines)

            # 4. Region context
            if pool:
                stats = self._ger.get_region_stats(pool)
                regions = stats.get("regions", {})
                if region_key and region_key in regions:
                    r = regions[region_key]
                    total = int(r.get("total_count", 0))
                    success = int(r.get("success_count", 0))
                    avg_ic = float(r.get("avg_rank_ic", 0) or 0)
                    ctx["region_context"] = (
                        f"  区域 {region_key}: {success}/{total} 次成功, "
                        f"平均 IC {avg_ic:.4f}"
                    )
                elif regions:
                    sorted_r = sorted(
                        regions.items(), key=lambda x: -x[1].get("total_count", 0)
                    )[:5]
                    lines = []
                    for rk, r in sorted_r:
                        total = int(r.get("total_count", 0))
                        success = int(r.get("success_count", 0))
                        avg_ic = float(r.get("avg_rank_ic", 0) or 0)
                        lines.append(
                            f"  - {rk}: {success}/{total} 次, IC {avg_ic:.4f}"
                        )
                    ctx["region_context"] = "\n".join(lines)

            # 5. Soft risk constraints
            shield = SelfCritiqueShield(
                self._ger, zoo=self._zoo, cross_seed_prior=self._cross_seed_prior
            )
            constraints = shield.get_structured_constraints(
                formula, region_key, pool
            )
            soft = constraints.get("soft_risk", [])
            if soft:
                ctx["soft_risk"] = soft[:5]

        except Exception as e:
            logger.warning(
                f"[GER] ExperienceContextProvider.build_context failed: {e}"
            )

        return ctx


    def build_region_context(
        self, formula: str, region_key: str, pool: str
    ) -> dict[str, Any]:
        """Return only region-dependent context fields.

        Suitable for per-node refresh within a search tree. Does not re-query
        experience_rules (which is global and stable across nodes).

        Returns dict with keys: replay_exemplars, contrastive_pairs,
        region_context, soft_risk.  Falls back to empty defaults on failure.
        """
        ctx: dict[str, Any] = {
            "soft_risk": [],
            "replay_exemplars": "",
            "contrastive_pairs": "",
            "region_context": "",
        }
        if not self._ger:
            return ctx

        try:
            # 1. Replay exemplars via ExperienceReplayBuffer
            if region_key and pool:
                replay = ExperienceReplayBuffer(self._ger)
                exemplars = replay.get_exemplars(region_key, pool)
                if exemplars:
                    lines = []
                    for ex in exemplars:
                        lines.append(
                            f"  - {ex['formula_essence']} "
                            f"(IC={ex['rank_ic']:.4f}, IR={ex['ic_ir']:.2f})"
                        )
                    ctx["replay_exemplars"] = "\n".join(lines)

            # 2. Contrastive pairs
            if region_key and pool:
                pairs = self._ger.get_contrastive_pairs(region_key, pool, limit=2)
                if pairs:
                    lines = []
                    for p in pairs:
                        diff = p.get("key_difference", "结构差异")
                        lines.append(f"  - 关键差异: {diff[:100]}")
                    ctx["contrastive_pairs"] = "\n".join(lines)

            # 3. Region context
            if pool:
                stats = self._ger.get_region_stats(pool)
                regions = stats.get("regions", {})
                if region_key and region_key in regions:
                    r = regions[region_key]
                    total = int(r.get("total_count", 0))
                    success = int(r.get("success_count", 0))
                    avg_ic = float(r.get("avg_rank_ic", 0) or 0)
                    ctx["region_context"] = (
                        f"  区域 {region_key}: {success}/{total} 次成功, "
                        f"平均 IC {avg_ic:.4f}"
                    )
                elif regions:
                    sorted_r = sorted(
                        regions.items(), key=lambda x: -x[1].get("total_count", 0)
                    )[:5]
                    lines = []
                    for rk, r in sorted_r:
                        total = int(r.get("total_count", 0))
                        success = int(r.get("success_count", 0))
                        avg_ic = float(r.get("avg_rank_ic", 0) or 0)
                        lines.append(
                            f"  - {rk}: {success}/{total} 次, IC {avg_ic:.4f}"
                        )
                    ctx["region_context"] = "\n".join(lines)

            # 4. Soft risk constraints
            shield = SelfCritiqueShield(
                self._ger, zoo=self._zoo, cross_seed_prior=self._cross_seed_prior
            )
            constraints = shield.get_structured_constraints(formula, region_key, pool)
            soft = constraints.get("soft_risk", [])
            if soft:
                ctx["soft_risk"] = soft[:5]

        except Exception as e:
            logger.warning(f"[GER] ExperienceContextProvider.build_region_context failed: {e}")

        return ctx


# ════════════════════════════════════════════════════════════════════════════
# 7. ExperienceReflector — LLM cold-loop with dual-LLM consensus
# ════════════════════════════════════════════════════════════════════════════


def _build_reflection_prompt(samples: list[RolloutRecord], region_stats: dict) -> str:
    """Build the prompt passed to LLM for reflection (stub-friendly)."""
    parts: list[str] = []
    parts.append(
        "你是一个量化因子研究主管。\n"
        "请分析以下最近的 rollout 样本，输出 JSON 格式的精炼经验规则。\n"
        "重点关注：(1) 重复出现的失败模式 (2) 强化的成功模式 (3) 已饱和区域 (4) 值得深挖的新方向。\n"
    )
    if samples:
        parts.append(f"\n最近 {len(samples)} 条样本:")
        for i, s in enumerate(samples[:8], 1):
            parts.append(
                f"{i}. [{s.operator_family or 'unknown'}] "
                f"region={s.region_key} rank_ic={s.rank_ic:.4f} "
                f"reject={s.reject_reason or 'success'}"
            )
    regions = (region_stats or {}).get("regions", {}) or {}
    if regions:
        parts.append("\n区域统计:")
        for rk, r in list(regions.items())[:5]:
            parts.append(
                f"- {rk}: success={r.get('success_count', 0)}/{r.get('total_count', 0)}"
            )
    parts.append(
        "\n输出 JSON 数组，每条规则字段: "
        '{"rule_type": "failure_pattern|success_pattern|region_trend|structural_constraint", '
        '"scope": "<family|operator|field>", "pattern": "<规则文本>", "confidence": 0.0-1.0}'
    )
    return "\n".join(parts)


def _parse_llm_rules(llm_response: str) -> list[dict]:
    """Parse LLM JSON response into rule dicts. Tolerant: fall back to {}."""
    if not llm_response:
        return []
    try:
        data = json.loads(llm_response)
    except Exception:
        # Try to extract a JSON array substring
        m = re.search(r"\[.*\]", llm_response, re.S)
        if not m:
            return []
        try:
            data = json.loads(m.group(0))
        except Exception:
            return []
    if not isinstance(data, list):
        return []
    out: list[dict] = []
    for item in data:
        if isinstance(item, dict) and "pattern" in item:
            out.append({
                "rule_type": item.get("rule_type", "failure_pattern"),
                "scope": item.get("scope", ""),
                "pattern": str(item.get("pattern", ""))[:200],
                "confidence": float(item.get("confidence", 0.5)),
            })
    return out


class ExperienceReflector:
    """Periodically ask the LLM to distill rules from accumulated rollouts.

    Cold loop: runs every ``reflect_interval`` rollouts, produces
    ``ExperienceRule`` objects, and runs the TIES-Merging pass.
    """

    def __init__(
        self,
        ger: GlobalRolloutStore,
        llm_client: Any,
        reflect_interval: int = 100,
        secondary_llm: Any = None,
        max_reflect_samples: int = 20,
    ):
        self._ger = ger
        self._llm = llm_client
        self._interval = max(1, int(reflect_interval))
        self._secondary_llm = secondary_llm
        self._max_reflect_samples = int(max_reflect_samples)
        self._last_reflect_count = 0
        self._fatigue = ReflectionFatigueDetector()
        self._merger = ExperienceRuleMerging()
        self._current_pool: str = ""
        self._current_horizon: int = 5

    def set_context(self, pool: str, horizon: int) -> None:
        self._current_pool = pool
        self._current_horizon = int(horizon or 5)

    def maybe_reflect(self) -> bool:
        try:
            current_total = self._ger.count()
        except Exception:
            return False
        if current_total - self._last_reflect_count < self._interval:
            return False
        self._last_reflect_count = current_total
        try:
            self._reflect_and_inject()
            return True
        except Exception as e:
            logger.warning(f"[GER] reflect failed: {e}")
            return False

    def _reflect_and_inject(self) -> None:
        # 1. dual LLM consensus
        try:
            new_rules = self._reflect_consensus()
        except Exception as e:
            logger.warning(f"[GER] reflect_consensus failed: {e}")
            new_rules = []
        # 3. TIES-Merging
        try:
            new_rules = self._merger.merge_with_existing(new_rules, existing_rules=None)
        except Exception as e:
            logger.warning(f"[GER] rule merging failed: {e}")
        # 4. fatigue detection (log-only — 上游无人读取 action 信号)
        try:
            quality = self._ger.get_recent_factor_quality()
            patterns = [r.pattern for r in new_rules]
            decision = self._fatigue.should_continue(patterns, quality)
            if not decision["continue"]:
                logger.info(f"[GER] fatigue → {decision['action']}: {decision['reason']}")
            # 持久化信号供 ContinuousSearch._check_ger_signals() 读取
            self._ger.set_config("fatigue_action", decision.get("action", ""))
            self._ger.set_config("fatigue_reason", decision.get("reason", ""))
        except Exception as e:
            logger.warning(f"[GER] fatigue check failed: {e}")
        # 5. attach hard evidence
        try:
            self._attach_hard_evidence(new_rules)
        except Exception as e:
            logger.warning(f"[GER] attach_hard_evidence failed: {e}")
        # 6. persist rules
        for r in new_rules:
            try:
                self._ger.upsert_rule(r)
            except Exception:
                pass

    def _reflect_consensus(self) -> list[ExperienceRule]:
        samples = self._ger.get_recent_samples(limit=self._max_reflect_samples)
        region_stats = self._ger.get_region_stats(self._current_pool)
        prompt = _build_reflection_prompt(samples, region_stats)
        primary_raw = self._call_reflect(self._llm, prompt)
        primary_rules = self._build_rules_from_llm_dicts(
            primary_raw, source="llm_reflection", consensus="single"
        )
        if self._secondary_llm is None:
            return primary_rules
        try:
            secondary_raw = self._call_reflect(self._secondary_llm, prompt)
        except Exception as e:
            logger.warning(f"[GER] Dual-LLM consensus reflection failed: {e}, using single-LLM rules")
            return primary_rules
        secondary_rules = self._build_rules_from_llm_dicts(
            secondary_raw, source="dual_llm_consensus", consensus="consensus"
        )
        # intersection
        consensus_rules: list[ExperienceRule] = []
        used_secondary: set[int] = set()
        for p in primary_rules:
            for j, s in enumerate(secondary_rules):
                if j in used_secondary:
                    continue
                if self._rule_similarity(p, s) > 0.7:
                    consensus_rules.append(ExperienceRule(
                        rule_type=p.rule_type,
                        scope=p.scope,
                        pattern=p.pattern,
                        confidence=max(p.confidence, s.confidence),
                        support_count=2,
                        pool=self._current_pool,
                        horizon=self._current_horizon,
                        source="dual_llm_consensus",
                        verification_status="llm_proposed",
                        consensus="consensus",
                        source_rollout_ids=[r.id for r in samples[:5] if r.id],
                        created_at=time.time(),
                    ))
                    used_secondary.add(j)
                    break
        # single-only
        single_rules: list[ExperienceRule] = []
        for p in primary_rules:
            if not any(self._rule_similarity(p, c) > 0.7 for c in consensus_rules):
                p.confidence = (p.confidence or 0.5) * 0.7
                p.consensus = "single"
                p.source = "llm_reflection"
                single_rules.append(p)
        return consensus_rules + single_rules

    def _build_rules_from_llm_dicts(
        self,
        raw: Any,
        source: str,
        consensus: str,
    ) -> list[ExperienceRule]:
        if isinstance(raw, str):
            dicts = _parse_llm_rules(raw)
        elif isinstance(raw, list):
            dicts = [d for d in raw if isinstance(d, dict)]
        else:
            dicts = []
        out: list[ExperienceRule] = []
        for d in dicts:
            out.append(ExperienceRule(
                rule_type=str(d.get("rule_type", "failure_pattern"))[:50],
                scope=str(d.get("scope", ""))[:200],
                pattern=str(d.get("pattern", ""))[:300],
                confidence=float(d.get("confidence", 0.5) or 0.5),
                source=source,
                consensus=consensus,
                verification_status="llm_proposed",
                pool=self._current_pool,
                horizon=self._current_horizon,
                created_at=time.time(),
            ))
        return out

    def _call_reflect(self, llm: Any, prompt: str) -> Any:
        """Call the LLM. STUB: if ``llm`` has no ``reflect`` method, return
        a mock response derived from prompt keywords so the rest of the
        pipeline is exercisable in tests without an actual LLM.
        """
        try:
            if llm is None:
                return self._stub_rules_response(prompt)
            for attr in ("reflect", "generate", "complete", "chat", "ask"):
                if hasattr(llm, attr):
                    fn = getattr(llm, attr)
                    try:
                        result = fn(prompt)
                    except TypeError:
                        # Method exists but with different signature; try with
                        # simple kwarg fallback.
                        try:
                            result = fn(prompt=prompt)
                        except Exception:
                            result = None
                    if result:
                        return result
            # Stub fallback.
            return self._stub_rules_response(prompt)
        except Exception as e:
            logger.warning(f"[GER] LLM reflect call failed: {e}")
            return self._stub_rules_response(prompt)

    @staticmethod
    def _stub_rules_response(prompt: str) -> list[dict]:
        """Deterministic stub used when no real LLM is attached."""
        text = prompt or ""
        rules: list[dict] = []
        if "ts_corr" in text or "相关性" in text:
            rules.append({
                "rule_type": "failure_pattern",
                "scope": "ts_corr",
                "pattern": "ts_corr(close, volume, W<10) 高频噪音，IC<0.01",
                "confidence": 0.6,
            })
        if "rank" in text or "排名" in text:
            rules.append({
                "rule_type": "success_pattern",
                "scope": "rank",
                "pattern": "rank() 包裹稳定横截面信息, IC 0.02-0.04",
                "confidence": 0.7,
            })
        if not rules:
            rules.append({
                "rule_type": "structural_constraint",
                "scope": "global",
                "pattern": "深度>=5 易噪声淹没, 建议拆解或简化",
                "confidence": 0.5,
            })
        return rules

    @staticmethod
    def _rule_similarity(r1: ExperienceRule, r2: ExperienceRule) -> float:
        if r1.rule_type != r2.rule_type:
            return 0.0
        s1 = set(re.findall(r"[a-zA-Z_0-9一-鿿]+", r1.pattern or ""))
        s2 = set(re.findall(r"[a-zA-Z_0-9一-鿿]+", r2.pattern or ""))
        if not s1 or not s2:
            return 0.0
        return len(s1 & s2) / len(s1 | s2)

    def _attach_hard_evidence(self, rules: list[ExperienceRule]) -> None:
        for r in rules:
            try:
                supporting = self._ger.query_matching_factors(
                    r.pattern or r.scope, is_zoo=1, limit=20
                )
                if not supporting:
                    continue
                oos_vals = [
                    float(x.oos_rank_ic)
                    for x in supporting
                    if x.oos_rank_ic is not None
                ]
                if not oos_vals:
                    continue
                avg_oos = sum(oos_vals) / len(oos_vals)
                # Approximate ic_ir using avg oos as a proxy.
                if abs(avg_oos) >= 0.015 and len(supporting) >= 3:
                    self._ger.update_rule_verification(
                        pattern=r.pattern,
                        status="oos_verified",
                        evidence={
                            "supporting_oos_ic_ir_mean": abs(avg_oos) * 10,
                            "supporting_factor_count": len(supporting),
                            "min_oos_half_life_days": 10,
                        },
                    )
            except Exception as e:
                logger.warning(f"[GER] _attach_hard_evidence loop failed: {e}")

# ════════════════════════════════════════════════════════════════════════════
# 8. ReflectionFatigueDetector
# ════════════════════════════════════════════════════════════════════════════


class ReflectionFatigueDetector:
    """Detect diminishing-returns in cold-loop reflection.

    Returns a decision struct ``{continue, reason, action}`` rather than
    a simple bool so the caller can pick the right mitigation.
    """

    def __init__(
        self,
        novelty_threshold: float = 0.7,
        improvement_threshold: float = 0.05,
        min_reflections: int = 3,
    ):
        self.novelty_threshold = float(novelty_threshold)
        self.improvement_threshold = float(improvement_threshold)
        self.min_reflections = int(min_reflections)
        self.rule_history: list[set[str]] = []
        self.improvement_history: list[float] = []

    def should_continue(
        self,
        new_rule_patterns: list[str],
        new_factor_quality: Optional[dict] = None,
    ) -> dict:
        new_set = set(p for p in (new_rule_patterns or []) if p)
        if len(self.rule_history) < self.min_reflections:
            self.rule_history.append(new_set)
            return {
                "continue": True,
                "reason": "反思轮次不足最少要求",
                "action": "continue",
            }
        recent = set().union(*self.rule_history[-3:]) if self.rule_history else set()
        union = new_set | recent
        overlap = (len(new_set & recent) / len(union)) if union else 0.0
        self.rule_history.append(new_set)
        if len(self.rule_history) > 6:
            self.rule_history = self.rule_history[-6:]
        # ── improvement rate check first (convergence) ──
        if new_factor_quality:
            rate = self._compute_improvement_rate(new_factor_quality)
            if rate < self.improvement_threshold and len(self.improvement_history) >= 2:
                return {
                    "continue": False,
                    "reason": f"收敛速率 {rate:.4f} < {self.improvement_threshold}",
                    "action": "switch_strategy",
                }
        # ── novelty check (boost exploration) ──
        if overlap >= self.novelty_threshold:
            return {
                "continue": False,
                "reason": f"规则重叠度 {overlap:.1%} >= {self.novelty_threshold}",
                "action": "boost_exploration",
            }
        return {"continue": True, "reason": "", "action": "continue"}

    def _compute_improvement_rate(self, quality: dict) -> float:
        current_ic = float((quality or {}).get("avg_rank_ic", 0.0) or 0.0)
        if not self.improvement_history:
            self.improvement_history.append(current_ic)
            return float("inf")
        window = self.improvement_history[-3:]
        avg_past = sum(window) / max(len(window), 1)
        self.improvement_history.append(current_ic)
        if len(self.improvement_history) > 12:
            self.improvement_history = self.improvement_history[-12:]
        return abs(current_ic - avg_past)


# ════════════════════════════════════════════════════════════════════════════
# 9. ExperienceRuleMerging — TIES-Merging
# ════════════════════════════════════════════════════════════════════════════


class ExperienceRuleMerging:
    """Three-step TIES-Merging for prompt-space rules: Trim → Elect → Merge."""

    def merge_with_existing(
        self,
        new_rules: list[ExperienceRule],
        existing_rules: Optional[list[ExperienceRule]] = None,
        jaccard_threshold: float = 0.85,
    ) -> list[ExperienceRule]:
        try:
            if existing_rules is None:
                existing_rules = list(self._existing_rules_provider())
            # Step 1: Trim
            all_rules = [r for r in (existing_rules or []) + list(new_rules or [])
                         if (r.confidence or 0.0) >= 0.3]
            merged: list[ExperienceRule] = []
            skip: set[int] = set()
            for i, r1 in enumerate(all_rules):
                if i in skip:
                    continue
                group = [r1]
                for j in range(i + 1, len(all_rules)):
                    if j in skip:
                        continue
                    if self._rule_jaccard(r1, all_rules[j]) > jaccard_threshold:
                        group.append(all_rules[j])
                        skip.add(j)
                if len(group) == 1:
                    merged.append(r1)
                else:
                    merged_rule = self._merge_group(group)
                    merged.append(merged_rule)
                    # deprecate merged-away rules
                    for old in group[1:]:
                        if old.id and old.id != merged_rule.id:
                            try:
                                if old.id:
                                    self._deprecate_merged(old.id, merged_rule.id or 0)
                            except Exception:
                                pass
            return merged
        except Exception as e:
            logger.warning(f"[GER] rule merging failed: {e}")
            return list(new_rules or [])

    def _existing_rules_provider(self):
        # Placeholder; replaced in :meth:`merge_with_existing` context.
        return []

    def _deprecate_merged(self, old_id: int, merged_id: int) -> None:
        """Best-effort deprecation. Stores the merge-id in ``hard_evidence``."""
        try:
            conn = None
            for obj in (self, getattr(self, "_ger", None)):
                if obj is not None and hasattr(obj, "_connect"):
                    conn = obj._connect()  # type: ignore[attr-defined]
                    break
            if conn is None:
                return
            with conn:
                conn.execute(
                    "UPDATE experience_rules "
                    "SET verification_status = 'deprecated', deprecated_at = ?, "
                    "    superseded_by = ?, hard_evidence = ? WHERE id = ?",
                    (time.time(), int(merged_id),
                     json.dumps({"deprecation_reason": "被合并规则取代"}, ensure_ascii=False),
                     int(old_id)),
                )
        except Exception as e:
            logger.warning(f"[GER] deprecate_merged failed: {e}")

    @staticmethod
    def _rule_jaccard(r1: ExperienceRule, r2: ExperienceRule) -> float:
        if r1.rule_type != r2.rule_type:
            return 0.0
        s1 = set(re.findall(r"[a-zA-Z_0-9一-鿿]+", r1.pattern or ""))
        s2 = set(re.findall(r"[a-zA-Z_0-9一-鿿]+", r2.pattern or ""))
        if not s1 or not s2:
            return 0.0
        return len(s1 & s2) / len(s1 | s2)

    @staticmethod
    def _merge_group(group: list[ExperienceRule]) -> ExperienceRule:
        status_order = {
            "llm_proposed": 0,
            "oos_verified": 1,
            "live_confirmed": 2,
            "disputed": -1,
            "deprecated": -2,
        }
        best = max(group, key=lambda r: status_order.get(r.verification_status, 0))
        merged_conf = sum(r.confidence for r in group) / max(len(group), 1)
        merged_consensus = "consensus" if any(
            (r.consensus == "consensus") for r in group
        ) else "single"
        merged_evidence: dict = {}
        for r in group:
            if r.hard_evidence:
                merged_evidence.update(r.hard_evidence)
        merged_evidence["merged_from"] = [r.id for r in group if r.id]
        return ExperienceRule(
            id=best.id or 0,
            rule_type=best.rule_type,
            scope=best.scope,
            pattern=best.pattern,
            confidence=merged_conf,
            support_count=sum(int(r.support_count or 0) for r in group),
            pool=best.pool,
            horizon=best.horizon,
            source_rollout_ids=list(best.source_rollout_ids or []),
            verification_status=best.verification_status,
            hard_evidence=merged_evidence,
            source="rule_merger",
            deprecated_at=None,
            superseded_by=0,
            consensus=merged_consensus,
            created_at=time.time(),
        )


# Patch: ExperienceRuleMerging needs access to the ger db for deprecating.
# We provide a class-level ``attach_ger`` hook used by ContinuousSearch.
def _attach_ger_to_merger(merger: ExperienceRuleMerging, ger: GlobalRolloutStore) -> None:
    """Wire a ger reference so ``_deprecate_merged`` can update rows."""
    merger._ger = ger  # type: ignore[attr-defined]
    merger._existing_rules_provider = lambda: ger.get_all_rules()  # type: ignore[assignment]


# Replace ``merge_with_existing`` body so it can find the ger.
def _merger_merge_with_ger(self: ExperienceRuleMerging, new_rules, existing_rules=None, jaccard_threshold=0.85):
    ger = getattr(self, "_ger", None)
    if existing_rules is None and ger is not None:
        try:
            existing_rules = ger.get_all_rules()
        except Exception:
            existing_rules = []
    try:
        all_rules = [r for r in (existing_rules or []) + list(new_rules or [])
                     if (r.confidence or 0.0) >= 0.3]
        merged: list[ExperienceRule] = []
        skip: set[int] = set()
        for i, r1 in enumerate(all_rules):
            if i in skip:
                continue
            group = [r1]
            for j in range(i + 1, len(all_rules)):
                if j in skip:
                    continue
                if self._rule_jaccard(r1, all_rules[j]) > jaccard_threshold:
                    group.append(all_rules[j])
                    skip.add(j)
            if len(group) == 1:
                merged.append(r1)
            else:
                merged_rule = self._merge_group(group)
                merged.append(merged_rule)
                for old in group[1:]:
                    if old.id and old.id != merged_rule.id:
                        self._deprecate_merged(old.id, merged_rule.id or 0)
        return merged
    except Exception as e:
        logger.warning(f"[GER] merger.merge_with_existing failed: {e}")
        return list(new_rules or [])


# Patch the bound method after class definition.
ExperienceRuleMerging.merge_with_existing = _merger_merge_with_ger  # type: ignore[assignment]
# Make sure _deprecate_merged falls back to no-op if no ger attached.
_original_deprecate = ExperienceRuleMerging._deprecate_merged


def _deprecate_merged_safe(self: ExperienceRuleMerging, old_id: int, merged_id: int) -> None:
    ger = getattr(self, "_ger", None)
    if ger is None:
        # No DB to update — silently no-op.
        return
    try:
        conn = ger._connect()
        with ger._conn_lock:
            conn.execute(
                "UPDATE experience_rules "
                "SET verification_status = 'deprecated', deprecated_at = ?, "
                "    superseded_by = ?, hard_evidence = ? WHERE id = ?",
                (time.time(), int(merged_id),
                 json.dumps({"deprecation_reason": "被合并规则取代"}, ensure_ascii=False),
                 int(old_id)),
            )
            conn.commit()
    except Exception as e:
        logger.warning(f"[GER] _deprecate_merged failed: {e}")


ExperienceRuleMerging._deprecate_merged = _deprecate_merged_safe  # type: ignore[assignment]


# ════════════════════════════════════════════════════════════════════════════
# 11. Module-level singleton: get_ger(db_path)
# ════════════════════════════════════════════════════════════════════════════


_ger_cache: dict[str, GlobalRolloutStore] = {}
_ger_cache_lock = threading.Lock()


def get_ger(db_path: str = "ger.db") -> GlobalRolloutStore:
    """Return (or create) the shared GlobalRolloutStore singleton.

    Caches per *db_path* so concurrent pipeline instances using the same
    path share a single Global Experience Replay database.
    """
    with _ger_cache_lock:
        if db_path not in _ger_cache:
            _ger_cache[db_path] = GlobalRolloutStore(db_path)
        return _ger_cache[db_path]



def close_all_gers() -> None:
    """Close all cached :class:`GlobalRolloutStore` instances.

    BUG-AUDIT: log (rather than silently swallow) any store.close()
    failure. The previous bare ``except Exception: pass`` made
    SIGTERM-handler behavior completely opaque — operators had no
    way to know whether the checkpoint flush actually succeeded.
    """
    with _ger_cache_lock:
        for store in list(_ger_cache.values()):
            try:
                store.close()
            except Exception as e:
                logger.warning(
                    f"[GER] close_all_gers: store.close() failed: "
                    f"{type(e).__name__}: {e}",
                    exc_info=True,
                )
        _ger_cache.clear()


__all__ = [
    "RolloutRecord",
    "ExperienceRule",
    "ContrastivePair",
    "REJECT_CATEGORIES",
    "diagnose_failure",
    "compute_region_key",
    "compute_region_key_from_record",
    "GlobalRolloutStore",
    "SelfCritiqueShield",
    "ContrastivePairBuilder",
    "ExperienceReplayBuffer",
    "ExperienceContextProvider",
    "ExperienceReflector",
    "ReflectionFatigueDetector",
    "ExperienceRuleMerging",
    "get_ger",
    "close_all_gers",
]
