#!/usr/bin/env python3
"""MCP Factor Miner — long-running, knowledge-base-driven factor mining.

Usage:
    python -m qsearch.services.miner
    python -m qsearch.services.miner --max-rounds 100
    python -m qsearch.services.miner --kb-path data/my_kb.db
"""

import argparse
import asyncio
import json
import logging
import random
import re
import sqlite3
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from qsearch.core.config.miner import MinerConfig

logger = logging.getLogger(__name__)

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
LOG = sys.stderr

# ── operators & analysis helpers ─────────────────────────────────────

_OP_RE = re.compile(
    r'\b(rank|zscore|scale|group_rank|group_zscore|'
    r'ts_mean|ts_std|ts_max|ts_min|ts_sum|ts_shift|ts_delta|'
    r'ts_rank|ts_argmax|ts_argmin|decay_linear|product|ts_av_diff|'
    r'ts_corr|ts_cov|ts_zscore|'
    r'tanh|sigmoid|ts_sign|sign|abs|log|sqrt|exp|power|sign_power|'
    r'clip|where|trade_when|indneutralize|'
    r'ema|sma|wma|rsi|macd|obv|atr|'
    r'boll_upper|boll_lower|boll_mid|max|min)\b'
)
_VAR_RE = re.compile(r'\b(close|open|high|low|volume|vwap|adv\d*|returns|cap)\b', re.IGNORECASE)

# BUG-AUDIT (2026-06-09, BUG-MULTISIG-NARROW-VARS): the original
# ``_VAR_RE`` only matched the 9 legacy price/return columns above, so
# any factor that used fundamental / money-flow fields exclusively
# (e.g. ``rank(roe) * ts_mean(pe, 20)``) was rejected as single-signal
# because ``vars_set`` was empty. R17 expanded ``is_multi_signal`` to
# also accept factors whose distinct column references come from the
# canonical ``qsearch.core.field_registry`` set (FUNDAMENTAL_FIELDS,
# MONEY_FLOW_FIELDS, etc.). Built lazily so an import cycle with
# ``core.operators`` doesn't block miner import.
_EXTRA_VAR_RE: re.Pattern | None = None


def _extra_var_re() -> re.Pattern:
    """Return a regex matching all canonical field names (fundamentals,
    money-flow, etc.) NOT already covered by ``_VAR_RE``.

    Used by :func:`is_multi_signal` so factors that reference
    fundamental fields are correctly classified as multi-signal.
    """
    global _EXTRA_VAR_RE
    if _EXTRA_VAR_RE is not None:
        return _EXTRA_VAR_RE
    try:
        from qsearch.core.field_registry import ALL_FIELDS
        # Sort longest-first so e.g. ``eps_growth`` is matched before ``eps``.
        extras = sorted(
            f for f in ALL_FIELDS
            if f not in _PRICE_LIKE_FIELDS and f.isidentifier()
        )
    except Exception:
        extras = []
    if not extras:
        _EXTRA_VAR_RE = re.compile(r"(?!)")  # never matches
        return _EXTRA_VAR_RE
    pattern = r"\b(" + "|".join(re.escape(f) for f in extras) + r")\b"
    _EXTRA_VAR_RE = re.compile(pattern, re.IGNORECASE)
    return _EXTRA_VAR_RE


# Names that the legacy ``_VAR_RE`` already covers — used to avoid
# building duplicate alternation in the combined regex.
_PRICE_LIKE_FIELDS: frozenset[str] = frozenset({
    "close", "open", "high", "low", "volume", "vwap", "returns", "cap",
    # adv20 / adv60 / etc. are handled by the ``adv\d*`` token in _VAR_RE.
})

# Operators the LLM often invents but don't actually exist.
# These are hallucinated ts_ prefix versions of existing operators.
# Map: hallucinated → real operator
_HALLUCINATION_MAP = {
    'ts_abs': 'abs', 'ts_log': 'log', 'ts_exp': 'exp', 'ts_sqrt': 'sqrt',
    'ts_tanh': 'tanh', 'ts_sigmoid': 'sigmoid', 'ts_sign': 'sign',
    'ts_quantile': 'rank', 'ts_normalize': 'zscore', 'ts_winsorize': 'clip',
    'ts_trim': 'clip', 'ts_scale': 'scale', 'ts_skew': 'ts_std',
    'ts_kurtosis': 'ts_std', 'ts_momentum': 'ts_delta',
    'ts_velocity': 'ts_delta', 'ts_acceleration': 'ts_delta',
}
_INVALID_OPS_RE = re.compile(
    r'\b(' + '|'.join(_HALLUCINATION_MAP.keys()) + r'|'
    r'av_wirate|av_wviation|ts_neut|ts_group)\b',
    re.IGNORECASE
)

# Multi-signal structure gate: at least 2 operators and 2 distinct variable types
_SIMPLE_EXPR_RE = re.compile(
    r'^\s*(-1\s*\*\s*)?\(?\s*\w+\s*\([^,)]+\s*,?\s*\d*\s*\)\s*\)?\s*$'
)

ALL_OPERATORS = [
    'rank', 'zscore', 'scale', 'group_rank', 'group_zscore',
    'ts_mean', 'ts_std', 'ts_max', 'ts_min', 'ts_sum', 'ts_shift', 'ts_delta',
    'ts_rank', 'ts_argmax', 'ts_argmin', 'decay_linear', 'product', 'ts_av_diff',
    'ts_corr', 'ts_cov', 'ts_zscore',
    'tanh', 'sigmoid', 'sign', 'ts_sign', 'abs', 'log', 'sqrt', 'exp', 'power', 'sign_power',
    'clip', 'where', 'trade_when', 'indneutralize',
    'ema', 'sma', 'wma', 'rsi', 'macd', 'obv', 'atr',
    'boll_upper', 'boll_lower', 'boll_mid', 'max', 'min',
]
DEFAULT_OPERATORS_STR = ", ".join(ALL_OPERATORS)


def extract_operators(expr: str) -> list[str]:
    return sorted(set(_OP_RE.findall(expr.lower())))


def nesting_depth(expr: str) -> int:
    max_depth = depth = 0
    for ch in expr:
        if ch == '(':
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == ')':
            depth -= 1
    return max_depth


def signal_count(expr: str) -> int:
    # BUG-AUDIT (2026-06-09, BUG-MULTISIG-NARROW-VARS): the original
    # implementation only matched price / return columns via ``_VAR_RE``,
    # so the count for a factor like ``rank(roe) + rank(pe)`` was 0
    # (instead of 2). Use the union of the two regexes so fundamental
    # fields are counted too.
    extra = _extra_var_re()
    return len(set(_VAR_RE.findall(expr.lower())) | set(extra.findall(expr.lower())))


def has_nonlinear(expr: str) -> bool:
    return bool(re.search(r'\b(tanh|sigmoid|power|sign_power|log|sqrt|exp)\b', expr.lower()))


def is_multi_signal(expr: str) -> bool:
    """Check if expression has at least 2 different operators and 2 different variables.

    BUG-AUDIT (2026-06-09, BUG-MULTISIG-NARROW-VARS): the previous
    implementation used only the 9-field ``_VAR_RE`` regex, so a factor
    that referenced two distinct fundamental / money-flow columns
    (e.g. ``rank(roe) * ts_mean(pe, 20)``) was rejected as
    single-signal because ``vars_set`` was empty. Now merges the
    canonical field-registry matches so fundamental-only factors are
    correctly classified.
    """
    ops = set(extract_operators(expr))
    if len(ops) < 2:
        return False
    extra = _extra_var_re()
    vars_set = set(_VAR_RE.findall(expr.lower())) | set(extra.findall(expr.lower()))
    if len(vars_set) < 2:
        return False
    return True


def normalize_expr(expr: str) -> str:
    """Lightweight normalization: lowercase, strip, collapse whitespace."""
    return re.sub(r'\s+', '', expr.lower().strip())


def flat_text(result: dict) -> str:
    for c in result.get("content", []):
        if c.get("type") == "text":
            return c["text"]
    return "{}"


# ── McpClient ────────────────────────────────────────────────────────


@dataclass
class McpClient:
    proc: asyncio.subprocess.Process
    _msg_id: int = 0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def _request(self, method: str, params: dict | None = None) -> dict:
        async with self._lock:
            self._msg_id += 1
            req = {"jsonrpc": "2.0", "id": self._msg_id, "method": method, "params": params or {}}
            line = json.dumps(req, ensure_ascii=False) + "\n"
            self.proc.stdin.write(line.encode("utf-8"))
            await self.proc.stdin.drain()
            resp_bytes = await asyncio.wait_for(self.proc.stdout.readline(), timeout=180)
            resp = json.loads(resp_bytes.decode("utf-8"))
            if "error" in resp:
                raise RuntimeError(f"MCP error [{method}]: {resp['error']}")
            return resp["result"]

    async def initialize(self):
        return await self._request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "mcp-miner", "version": "1.0"},
        })

    async def list_tools(self) -> list[dict]:
        return (await self._request("tools/list"))["tools"]

    async def call_tool(self, name: str, args: dict | None = None) -> dict:
        return await self._request("tools/call", {"name": name, "arguments": args or {}})

    @classmethod
    async def spawn(cls, command: str, args: list[str]) -> "McpClient":
        proc = await asyncio.create_subprocess_exec(
            command, *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=PROJECT_ROOT,
        )
        proc.stdout._limit = 50 * 1024 * 1024
        client = cls(proc)
        await client.initialize()
        return client

    async def close(self):
        if self.proc.returncode is not None:
            return
        try:
            self.proc.stdin.close()
        except Exception as e:
            logger.debug(f"[Miner] stdin close 失败: {e}")
        try:
            await asyncio.wait_for(self.proc.wait(), timeout=5)
        except (asyncio.TimeoutError, ProcessLookupError):
            self.proc.kill()
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=3)
            except Exception as e:
                logger.debug(f"[Miner] proc wait 超时 kill 后失败: {e}")
        for pipe in (self.proc.stdout, self.proc.stderr):
            if pipe and not pipe.at_eof():
                try:
                    pipe.feed_eof()
                except Exception as e:
                    logger.debug(f"[Miner] pipe feed_eof 失败: {e}")


# ── McpConnectionPool ────────────────────────────────────────────────


class McpConnectionPool:
    """Multiple MCP server connections for parallel tool calls.

    Uses round-robin dispatch so concurrent ``gather_tool`` calls
    use different subprocesses and get true parallelism.
    """

    def __init__(self, clients: list[McpClient]):
        self.clients = clients
        self._rr = 0

    @classmethod
    async def create(cls, command: str, args: list[str], count: int = 2) -> "McpConnectionPool":
        clients = await asyncio.gather(*[
            McpClient.spawn(command, args)
            for _ in range(count)
        ])
        return cls(clients)

    def get(self) -> McpClient:
        c = self.clients[self._rr % len(self.clients)]
        self._rr += 1
        return c

    async def gather_tool(self, calls: list[tuple[str, dict]]) -> list[dict]:
        """Run N tool calls in parallel across pool connections.

        Args:
            calls: list of (method_name, arguments_dict)
        Returns:
            list of result dicts, same order as input calls
        """
        async def _do(method: str, args: dict) -> dict:
            return await self.get().call_tool(method, args)
        return await asyncio.gather(*[_do(m, a) for m, a in calls])

    async def close(self):
        for c in self.clients:
            await c.close()


# ── KnowledgeBase ────────────────────────────────────────────────────


class MinerKB:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        # BUG-AUDIT: MinerKB shares a single sqlite3.Connection across threads
        # (`check_same_thread=False`) but previously had no lock, so any two
        # threads issuing `execute()` concurrently would corrupt the
        # connection's internal state. Hold this lock for every operation
        # that touches `self._conn`.
        self._conn_lock = threading.RLock()
        self._init_db()

    def _init_db(self):
        self._conn.executescript("""
        CREATE TABLE IF NOT EXISTS factors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            expression TEXT NOT NULL,
            expression_normalized TEXT NOT NULL UNIQUE,
            universe TEXT DEFAULT 'csi500',
            start_date TEXT,
            end_date TEXT,
            score REAL,
            grade TEXT,
            ic_mean REAL,
            ic_ir REAL,
            rank_ic REAL,
            sharpe REAL,
            monotonicity REAL,
            turnover REAL,
            anti_overfit_score REAL,
            rolling_score REAL,
            report_path TEXT,
            status TEXT DEFAULT 'generated',
            source TEXT DEFAULT 'deepseek',
            parent_expression_id INTEGER,
            mutation_strategy TEXT,
            operator_set TEXT,
            operator_count INTEGER,
            nesting_depth INTEGER,
            signal_count INTEGER,
            has_nonlinear INTEGER DEFAULT 0,
            is_dead_branch INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_factors_normalized ON factors(expression_normalized);
        CREATE INDEX IF NOT EXISTS idx_factors_score ON factors(score DESC);
        CREATE INDEX IF NOT EXISTS idx_factors_parent ON factors(parent_expression_id);
        CREATE INDEX IF NOT EXISTS idx_factors_status ON factors(status);
        CREATE INDEX IF NOT EXISTS idx_factors_dead ON factors(is_dead_branch);

        CREATE TABLE IF NOT EXISTS rounds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            round_number INTEGER,
            strategy TEXT,
            parent_expression_id INTEGER,
            generated_expression TEXT,
            factor_id INTEGER,
            score REAL,
            is_duplicate INTEGER DEFAULT 0,
            status TEXT,
            duration_seconds REAL,
            error_message TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_rounds_number ON rounds(round_number);

        CREATE TABLE IF NOT EXISTS insights (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            insight_type TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT,
            confidence REAL DEFAULT 0.5,
            evidence_count INTEGER DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(insight_type, key)
        );
        CREATE INDEX IF NOT EXISTS idx_insights_confidence ON insights(confidence DESC);
        """)
        self._conn.commit()

    def close(self):
        # BUG-AUDIT: hold the connection lock while closing the underlying
        # connection so a concurrent read/write does not race with the
        # sqlite3.Connection.close() call.
        with self._conn_lock:
            self._conn.close()

    # ── factor CRUD ─────────────────────────────────────────────────

    def save_factor(self, expression: str, **kw) -> int | None:
        # BUG-AUDIT: hold the connection lock for the entire save_factor()
        # body so concurrent threads don't interleave SELECT/INSERT/COMMIT
        # against the same sqlite3.Connection.
        with self._conn_lock:
            normalized = normalize_expr(expression)
            existing = self._conn.execute(
                "SELECT id FROM factors WHERE expression_normalized = ?", (normalized,)
            ).fetchone()
            if existing:
                return None  # already exists

            ops = extract_operators(expression)
            row = {
                "expression": expression,
                "expression_normalized": normalized,
                "operator_set": json.dumps(ops),
                "operator_count": len(ops),
                "nesting_depth": nesting_depth(expression),
                "signal_count": signal_count(expression),
                "has_nonlinear": 1 if has_nonlinear(expression) else 0,
                "universe": kw.get("universe", "csi500"),
                "start_date": kw.get("start_date"),
                "end_date": kw.get("end_date"),
                "score": kw.get("score"),
                "grade": kw.get("grade"),
                "ic_mean": kw.get("ic_mean"),
                "ic_ir": kw.get("ic_ir"),
                "rank_ic": kw.get("rank_ic"),
                "sharpe": kw.get("sharpe"),
                "monotonicity": kw.get("monotonicity"),
                "turnover": kw.get("turnover"),
                "anti_overfit_score": kw.get("anti_overfit_score"),
                "rolling_score": kw.get("rolling_score"),
                "report_path": kw.get("report_path"),
                "status": kw.get("status", "generated"),
                "source": kw.get("source", "deepseek"),
                "parent_expression_id": kw.get("parent_expression_id"),
                "mutation_strategy": kw.get("mutation_strategy"),
            }
            cols = ", ".join(row.keys())
            vals = ", ".join("?" for _ in row)
            cur = self._conn.execute(f"INSERT OR IGNORE INTO factors ({cols}) VALUES ({vals})", list(row.values()))
            self._conn.commit()
            return cur.lastrowid

    def update_factor(self, factor_id: int, **kw):
        # BUG-AUDIT: hold the connection lock for the duration of the
        # UPDATE + COMMIT pair so a concurrent writer cannot interleave
        # between execute() and commit() and lose the write.
        with self._conn_lock:
            if not factor_id:
                return
            sets = ", ".join(f"{k} = ?" for k in kw)
            vals = list(kw.values()) + [factor_id]
            self._conn.execute(f"UPDATE factors SET {sets} WHERE id = ?", vals)
            self._conn.commit()

    def mark_dead_branch(self, factor_id: int, write_anti_pattern: bool = True):
        """Mark this factor and all descendants as dead branch.

        If `write_anti_pattern=True` (default), also upsert an `anti_pattern`
        insight for each operator family involved, so the next LLM prompt
        sees the family in `get_anti_patterns()` and the meta_evolution
        decision tree triggers the I1 anti-pattern EXPLORE branch.
        """
        # BUG-AUDIT: hold the connection lock for the whole recursive walk
        # so the SELECT/UPDATE/COMMIT sequence is atomic w.r.t. concurrent
        # threads. Re-entrant RLock makes the recursive call safe.
        with self._conn_lock:
            row = self._conn.execute(
                "SELECT operator_set, universe FROM factors WHERE id = ?", (factor_id,)
            ).fetchone()
            self._conn.execute("UPDATE factors SET is_dead_branch = 1 WHERE id = ?", (factor_id,))
            # Recursively mark descendants
            rows = self._conn.execute(
                "SELECT id FROM factors WHERE parent_expression_id = ? AND is_dead_branch = 0",
                (factor_id,)
            ).fetchall()
            for row in rows:
                self.mark_dead_branch(row["id"], write_anti_pattern=False)
            self._conn.commit()

            if write_anti_pattern and row is not None:
                try:
                    ops = json.loads(row["operator_set"] or "[]")
                    from qsearch.services.offline.family_failures import FamilyFailureCounter
                    fams = FamilyFailureCounter._ops_to_families(ops)
                    for fam in fams:
                        self.upsert_insight(
                            insight_type="anti_pattern",
                            key=f"dead_branch_family:{fam}:{row['universe'] or 'csi500'}",
                            value=f"family '{fam}' lineage marked dead_branch at factor #{factor_id}",
                            confidence=0.85,
                        )
                except Exception as e:
                    logger.warning(f"mark_dead_branch: anti_pattern upsert failed: {e}")

    def find_by_normalized(self, expression: str) -> dict | None:
        # BUG-AUDIT: hold the connection lock for the read so a concurrent
        # writer cannot tear the connection state mid-fetch.
        with self._conn_lock:
            row = self._conn.execute(
                "SELECT * FROM factors WHERE expression_normalized = ?", (normalize_expr(expression),)
            ).fetchone()
        return dict(row) if row else None

    # ── dedup ───────────────────────────────────────────────────────

    def _extract_operators_and_cols(self, expression: str) -> tuple[set, set, int, int]:
        """Extract operators, columns, nesting depth, signal count."""
        ops = set(extract_operators(expression))
        cols = set(_VAR_RE.findall(expression.lower()))
        depth = nesting_depth(expression)
        sigs = len(cols)
        return ops, cols, depth, sigs

    def check_duplicate(self, expression: str, similarity_threshold: float = 0.85) -> tuple[bool, str]:
        """Column-aware dedup. Returns (is_duplicate, reason)."""
        # BUG-AUDIT: hold the connection lock for the whole multi-query
        # dedup walk so another thread cannot insert / update factors
        # mid-comparison.
        with self._conn_lock:
            # L1: exact normalized match
            existing = self.find_by_normalized(expression)
            if existing:
                return True, f"L1 exact duplicate of factor #{existing['id']}"

            ops, cols, depth, sigs = self._extract_operators_and_cols(expression)

            # L2: same operators + same columns AND textually very similar
            # Use top-scoring + recent factors for broader coverage
            ref_rows = self._conn.execute(
                "SELECT id, expression FROM factors WHERE score IS NOT NULL AND score >= 30 "
                "ORDER BY score DESC LIMIT 100"
            ).fetchall()
            if len(ref_rows) < 50:
                ref_rows = self._conn.execute(
                    "SELECT id, expression FROM factors ORDER BY created_at DESC LIMIT 100"
                ).fetchall()
            for t in ref_rows:
                e = t["expression"]
                to, tc, td, ts = self._extract_operators_and_cols(e)
                if ops == to and cols == tc:
                    # Skip negation cases: -1*(expr) vs expr have opposite IC, not duplicates
                    if self._is_negation(normalize_expr(expression), normalize_expr(e)):
                        continue
                    sim = self._compute_similarity(expression, e)
                    if sim["overall_similarity"] >= similarity_threshold:
                        return True, f"L2 same ops+cols (sim={sim['overall_similarity']:.2f}) → factor #{t['id']}"

            # L3: text similarity (only against expressions with overlapping operators)
            for t in ref_rows:
                to, tc, td, ts = self._extract_operators_and_cols(t["expression"])
                if ops & to:  # at least one shared operator
                    # Skip negation cases
                    if self._is_negation(normalize_expr(expression), normalize_expr(t["expression"])):
                        continue
                    sim = self._compute_similarity(expression, t["expression"])
                    if sim["overall_similarity"] >= similarity_threshold:
                        return True, f"L3 similarity {sim['overall_similarity']:.2f} to factor #{t['id']}"

            return False, ""

    @staticmethod
    def _is_negation(a_norm: str, b_norm: str) -> bool:
        """Check if one expression is the negation of the other."""
        return a_norm == f"-1*({b_norm})" or b_norm == f"-1*({a_norm})" or \
               a_norm == f"-1*{b_norm}" or b_norm == f"-1*{a_norm}"

    @staticmethod
    def _compute_similarity(expr_a: str, expr_b: str) -> dict:
        """Lightweight expression similarity (text + operator overlap)."""
        a_norm = normalize_expr(expr_a)
        b_norm = normalize_expr(expr_b)
        from difflib import SequenceMatcher
        text_sim = SequenceMatcher(None, a_norm, b_norm).ratio()
        ops_a = set(extract_operators(expr_a))
        ops_b = set(extract_operators(expr_b))
        if not ops_a and not ops_b:
            op_sim = 1.0
        elif not ops_a or not ops_b:
            op_sim = 0.0
        else:
            op_sim = len(ops_a & ops_b) / len(ops_a | ops_b)
        overall = 0.5 * text_sim + 0.5 * op_sim
        return {"text_similarity": text_sim, "operator_overlap": op_sim, "overall_similarity": overall}

    # ── lineage ─────────────────────────────────────────────────────

    def check_dead_branch(self, parent_id: int | None) -> bool:
        """Check if a parent branch has 3+ consecutive score declines."""
        if not parent_id:
            return False
        # BUG-AUDIT: hold the connection lock for the recursive CTE so the
        # lineage walk is not interrupted by a concurrent writer.
        with self._conn_lock:
            chain = self._conn.execute("""
                WITH RECURSIVE lineage AS (
                    SELECT id, parent_expression_id, score, 0 as depth FROM factors WHERE id = ?
                    UNION ALL
                    SELECT f.id, f.parent_expression_id, f.score, l.depth + 1
                    FROM factors f JOIN lineage l ON f.parent_expression_id = l.id
                    WHERE l.depth < 10
                )
                SELECT id, score, depth FROM lineage ORDER BY depth
            """, (parent_id,)).fetchall()
        scores = [r["score"] for r in chain if r["score"] is not None]
        if len(scores) < 4:  # parent + 3 children
            return False
        declines = sum(1 for i in range(1, len(scores)) if scores[i] < scores[i - 1])
        if declines >= 3 and scores[-1] < scores[0] * 0.7:
            return True
        return False

    # ── queries ─────────────────────────────────────────────────────

    def get_recent_factors(self, n: int = 20) -> list[dict]:
        # BUG-AUDIT: hold the connection lock for the read so a concurrent
        # writer cannot tear the cursor.
        with self._conn_lock:
            return [dict(r) for r in self._conn.execute(
                "SELECT * FROM factors ORDER BY created_at DESC LIMIT ?", (n,)
            ).fetchall()]

    def get_best_factors(self, n: int = 5) -> list[dict]:
        with self._conn_lock:
            return [dict(r) for r in self._conn.execute(
                "SELECT * FROM factors WHERE status = 'backtested' ORDER BY score DESC LIMIT ?", (n,)
            ).fetchall()]

    def get_worst_factors(self, n: int = 5) -> list[dict]:
        with self._conn_lock:
            return [dict(r) for r in self._conn.execute(
                "SELECT * FROM factors WHERE status = 'backtested' AND score IS NOT NULL ORDER BY score ASC LIMIT ?", (n,)
            ).fetchall()]

    def get_recent_rounds(self, n: int = 20) -> list[dict]:
        with self._conn_lock:
            return [dict(r) for r in self._conn.execute(
                "SELECT r.*, f.expression, f.score as factor_score FROM rounds r "
                "LEFT JOIN factors f ON r.factor_id = f.id "
                "ORDER BY r.round_number DESC LIMIT ?", (n,)
            ).fetchall()]

    def get_effective_patterns(self, min_confidence: float = 0.5) -> list[dict]:
        with self._conn_lock:
            return [dict(r) for r in self._conn.execute(
                "SELECT * FROM insights WHERE insight_type IN ('top_operator','effective_pattern') "
                "AND confidence >= ? ORDER BY confidence DESC", (min_confidence,)
            ).fetchall()]

    def get_anti_patterns(self, min_confidence: float = 0.5) -> list[dict]:
        with self._conn_lock:
            return [dict(r) for r in self._conn.execute(
                "SELECT * FROM insights WHERE insight_type IN ('weak_operator','anti_pattern') "
                "AND confidence >= ? ORDER BY confidence DESC", (min_confidence,)
            ).fetchall()]

    # ── rounds ──────────────────────────────────────────────────────

    def save_round(self, round_number: int, **kw) -> int:
        # BUG-AUDIT: hold the connection lock around the INSERT/COMMIT
        # pair.
        with self._conn_lock:
            row = {
                "round_number": round_number,
                "strategy": kw.get("strategy"),
                "parent_expression_id": kw.get("parent_expression_id"),
                "generated_expression": kw.get("generated_expression"),
                "factor_id": kw.get("factor_id"),
                "score": kw.get("score"),
                "is_duplicate": 1 if kw.get("is_duplicate") else 0,
                "status": kw.get("status", "generated"),
                "duration_seconds": kw.get("duration_seconds"),
                "error_message": kw.get("error_message"),
            }
            cols = ", ".join(row.keys())
            vals = ", ".join("?" for _ in row)
            cur = self._conn.execute(f"INSERT INTO rounds ({cols}) VALUES ({vals})", list(row.values()))
            self._conn.commit()
            return cur.lastrowid

    # ── insights ────────────────────────────────────────────────────

    def upsert_insight(self, insight_type: str, key: str, value: str, confidence: float = 0.5):
        # BUG-AUDIT: hold the connection lock for the SELECT/UPDATE-or-INSERT
        # /COMMIT triple to make the read-then-write atomic. RLock is required
        # so that extract_insights() (which also holds the lock) can call
        # this method recursively.
        with self._conn_lock:
            existing = self._conn.execute(
                "SELECT id, evidence_count, confidence FROM insights WHERE insight_type = ? AND key = ?",
                (insight_type, key)
            ).fetchone()
            now = datetime.now().isoformat()
            if existing:
                new_count = existing["evidence_count"] + 1
                existing_conf = existing["confidence"] if existing["confidence"] is not None else 0.0
                new_confidence = min(confidence * new_count / (new_count + 1) + existing_conf / (new_count + 1), 1.0)
                self._conn.execute(
                    "UPDATE insights SET value = ?, confidence = ?, evidence_count = ?, updated_at = ? WHERE id = ?",
                    (value, new_confidence, new_count, now, existing["id"])
                )
            else:
                self._conn.execute(
                    "INSERT INTO insights (insight_type, key, value, confidence, evidence_count, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (insight_type, key, value, confidence, 1, now, now)
                )
            self._conn.commit()

    def extract_insights(self):
        """Periodic statistical analysis to find patterns."""
        # BUG-AUDIT: hold the connection lock for the whole insight extraction
        # walk so the SELECTs/INSERTs/UPDATEs against self._conn are not
        # interrupted by a concurrent writer. RLock lets us re-enter via
        # self.upsert_insight(...) without deadlocking.
        with self._conn_lock:
            # 1. Per-operator average score
            rows = self._conn.execute("""
                SELECT operator_set, score FROM factors
                WHERE status = 'backtested' AND score IS NOT NULL
            """).fetchall()
            op_scores: dict[str, list[float]] = {}
            for r in rows:
                for op in json.loads(r["operator_set"]):
                    op_scores.setdefault(op, []).append(r["score"])
            for op, scores in op_scores.items():
                if len(scores) >= 3:
                    avg = sum(scores) / len(scores)
                    if avg >= 45:
                        self.upsert_insight("top_operator", op,
                            f"avg_score={avg:.1f}, used {len(scores)} times",
                            confidence=min(len(scores) / 10, 1.0))
                    elif avg <= 25:
                        self.upsert_insight("weak_operator", op,
                            f"avg_score={avg:.1f}, used {len(scores)} times",
                            confidence=min(len(scores) / 10, 1.0))

            # 2. Single signal + no nonlinear → usually bad
            row = self._conn.execute("""
                SELECT AVG(score), COUNT(*) FROM factors
                WHERE signal_count = 1 AND has_nonlinear = 0 AND status = 'backtested' AND score IS NOT NULL
            """).fetchone()
            if row and row[1] >= 3:
                avg, cnt = row
                if avg < 30:
                    self.upsert_insight("anti_pattern", "single_signal_no_nonlinear",
                        f"avg_score={avg:.1f}, appeared {cnt} times",
                        confidence=min(cnt / 10, 1.0))

            # 3. Source effectiveness
            rows = self._conn.execute("""
                SELECT source, AVG(score), COUNT(*), MAX(score) FROM factors
                WHERE status = 'backtested' AND score IS NOT NULL
                GROUP BY source
            """).fetchall()
            for r in rows:
                src, avg, cnt, best = r
                if cnt >= 3:
                    self.upsert_insight("source_effectiveness", src,
                        f"avg_score={avg:.1f}, best={best:.1f}, count={cnt}",
                        confidence=min(cnt / 10, 1.0))

    # ── context builder ─────────────────────────────────────────────

    def build_kb_context(self, max_recent: int = 0) -> str:
        """Build context for LLM prompts: score cap warning, multi-dimensional best factors,
        untried operator combos."""
        # BUG-AUDIT: hold the connection lock for the entire context-build
        # so the direct self._conn.execute(...) reads and the calls into
        # self.get_best_factors / get_effective_patterns / get_anti_patterns /
        # get_worst_factors (which themselves re-acquire the same RLock)
        # see a consistent snapshot.
        with self._conn_lock:
            parts = []

            # ── 1. Score cap warning ──────────────────────────────────
            self._conn.execute(
                "SELECT COUNT(*) FROM factors WHERE status='backtested' AND score IS NOT NULL "
                "AND score >= 55 AND grade IN ('C','D')"
            ).fetchone()[0]
            parts.append("【评分封顶提醒】若best_score长期=59.9，说明最优因子全被Sharpe封顶了。")
            parts.append("突破59.9到A级(80+)的四个必要条件:")
            parts.append("  ① 正Sharpe: 必须有多信号复合+低换手，不能是简单单信号")
            parts.append("  ② 多信号复合: 至少用2种不同变量类型 (价+量 或 价+波动率 等)")
            parts.append("  ③ Cross-sectional外层: 用 rank(...) 或 zscore(...) 包裹")
            parts.append("  ④ 低换手(<0.35): 用较慢窗口(20~60天)，避免日内噪声")
            parts.append("")

            # ── 2. Positive Sharpe factors (uncapped path) ────────────
            pos = self._conn.execute(
                "SELECT expression, score, ic_mean, ic_ir, sharpe FROM factors "
                "WHERE status='backtested' AND score IS NOT NULL AND sharpe > 0 "
                "ORDER BY score DESC LIMIT 3"
            ).fetchall()
            if pos and pos[0]["sharpe"] > 0:
                parts.append("✅ 正Sharpe因子 (不受封顶限制):")
                for r in pos:
                    # BUG-AUDIT: sqlite returns NULL columns as None; ``:.4f``
                    # formatting on None raises TypeError. Coerce to 0.
                    ic_m = r["ic_mean"] if r["ic_mean"] is not None else 0.0
                    sh = r["sharpe"] if r["sharpe"] is not None else 0.0
                    parts.append(f"  - {r['expression'][:60]} → score={r['score']}, "
                                 f"IC={ic_m:.4f}, Sharpe={sh:.2f}")
                parts.append("")

            # ── 3. Best factors (with cap annotation) ─────────────────
            best = self.get_best_factors(3)
            if best:
                parts.append("📊 历史最优因子:")
                for f in best:
                    note = ""
                    if f.get("score", 0) >= 55 and f.get("score", 0) < 80:
                        note = " (可能被Sharpe封顶)"
                    # BUG-AUDIT: dict.get(key, 0) only returns 0 if the key
                    # is MISSING — if the key exists with a None value
                    # (which is what sqlite yields for a NULL column),
                    # ``:.4f`` formatting on None raises TypeError.
                    # Coerce None to 0.0 explicitly.
                    ic_m = f.get("ic_mean") if f.get("ic_mean") is not None else 0.0
                    ir_v = f.get("ic_ir") if f.get("ic_ir") is not None else 0.0
                    parts.append(f"  - {f['expression'][:60]} → score={f['score']}, "
                                 f"IC={ic_m:.4f}, IR={ir_v:.2f}{note}")
                parts.append("")

            # ── 4. Untried operator combinations (data-driven via OperatorCoverageMap) ──
            try:
                from qsearch.lib._coverage import OperatorCoverageMap
                cov = OperatorCoverageMap(self._conn)
                cold_pairs = cov.get_cold_pairs(min_attempts=0, limit=5)
                suggest_pairs = cov.suggest_explore_pairs(n=5, min_attempts_threshold=2)
                hot_pairs = cov.get_hot_pairs(top_n=3)
            except Exception as e:
                logger.warning(f"OperatorCoverageMap failed: {e}")
                cold_pairs, suggest_pairs, hot_pairs = [], [], []

            if cold_pairs:
                parts.append("🔄 从未尝试的算子组合:")
                for a, b in cold_pairs:
                    parts.append(f"  - {a} + {b}")
                parts.append("")
            if suggest_pairs:
                parts.append("💡 建议探索 (冷覆盖 + 历史有效邻居):")
                for a, b in suggest_pairs:
                    parts.append(f"  - {a} + {b}")
                parts.append("")
            if hot_pairs:
                parts.append("🔥 当前最热组合 (avg_score 排序):")
                for ps in hot_pairs:
                    parts.append(f"  - {ps}")
                parts.append("")

            # ── 5. Effective patterns ─────────────────────────────────
            eff = self.get_effective_patterns()
            if eff:
                parts.append("已知有效模式:")
                for e in eff[:3]:
                    src_detail = e.get('value', '')[:60]
                    parts.append(f"  - {e['key']}: {src_detail}")
                parts.append("")

            # ── 6. Anti-patterns ──────────────────────────────────────
            anti = self.get_anti_patterns()
            if anti:
                parts.append("已知低效模式 (应避免):")
                for a in anti[:3]:
                    parts.append(f"  - {a['key']}: {a['value'][:60]}")
                parts.append("")

            # ── 7. Worst factors ──────────────────────────────────────
            worst = self.get_worst_factors(3)
            if worst:
                parts.append("历史最差因子:")
                for f in worst:
                    parts.append(f"  - {f['expression'][:80]} → score={f['score']}")
                parts.append("")

            total = self._conn.execute("SELECT COUNT(*) FROM factors").fetchone()[0]
            if total:
                parts.append(f"知识库总计: {total} 个因子已尝试。\n")
            return "\n".join(parts)


# ── Strategy Engine ──────────────────────────────────────────────────


class StrategyEngine:
    """Adaptive strategy selection based on trajectory analysis.

    Uses local trajectory analysis (no external dependencies) to pick
    EXPLORE / EXPLOIT / RECOMBINE / SIMPLIFY.
    """

    def __init__(self, kb: MinerKB):
        self.kb = kb

    def _analyze_trajectory(self, records: list[dict]) -> dict:
        """Analyze score trajectory from recent rounds.

        Args:
            records: list of dicts with 'score' keys, chronological
        Returns:
            dict with diversity, convergence, stability, declines, best_score, best_expr
        """
        scores = [r.get("score") for r in records if r.get("score") is not None]
        if not scores:
            return {"diversity": 0.5, "convergence": 0.5, "stability": 1.0,
                    "declines": 0, "best_score": 0, "best_expr": "", "n": 0}

        mean = sum(scores) / len(scores)
        var = sum((s - mean) ** 2 for s in scores) / len(scores) if len(scores) > 1 else 0
        std = var ** 0.5
        diversity = min(std / (mean + 1e-6), 1.0) if mean > 0 else 0.5

        # convergence: linear regression slope normalized
        if len(scores) >= 3:
            xs = list(range(len(scores)))
            n = len(scores)
            slope = (n * sum(x * s for x, s in zip(xs, scores)) - sum(xs) * sum(scores)) / (
                n * sum(x * x for x in xs) - sum(xs) ** 2 + 1e-10
            )
            convergence = min(max(slope / 10, 0), 1.0) if slope > 0 else 0.0
        else:
            convergence = 0.3

        stability = min(1.0 - var / (mean ** 2 + 1e-6), 1.0) if mean > 0 else 0.5

        # consecutive declines from end
        declines = 0
        for i in range(len(scores) - 1, 0, -1):
            if scores[i] < scores[i - 1]:
                declines += 1
            else:
                break

        best_idx = max(range(len(scores)), key=lambda i: scores[i]) if scores else 0
        best_score = scores[best_idx] if scores else 0
        best_expr = records[best_idx].get("expression", "") if records else ""

        return {
            "diversity": max(diversity, 0.01),
            "convergence": max(convergence, 0.01),
            "stability": max(stability, 0.01),
            "declines": declines,
            "best_score": best_score,
            "best_expr": best_expr,
            "n": len(scores),
        }

    def select(self, current_score: float | None, current_expr: str = "", current_depth: int = 0,
               stuck_count: int = 0) -> str:
        """Select evolution strategy based on trajectory and current state.

        The `stuck_count` parameter tracks how many consecutive rounds produced
        no new backtested factor. When stuck for too long, force `explore`.

        Returns one of: 'explore', 'exploit', 'recombine', 'simplify', 'diversity_inject'
        """
        # Force escape hatch: when stuck, skip exploit/explore that produces only dupes
        if stuck_count >= 8:
            return "explore"
        if stuck_count >= 3:
            return "diversity_inject"

        # Operator diversity: if top-3 factors all use same tiny operator set → stuck in local optimum
        if stuck_count > 0:
            top3 = self.kb.get_best_factors(3)
            if len(top3) >= 3:
                all_ops = set()
                for f in top3:
                    for op in extract_operators(f.get("expression", "")):
                        all_ops.add(op)
                if len(all_ops) <= 4:
                    return "explore"

        # A-grade boost: if we have high-scoring factors, exploit them more often
        a_factors = self.kb.get_best_factors(3)
        if a_factors and a_factors[0].get("score", 0) >= 70:
            a_score = a_factors[0]["score"]
            recent_backtested = self.kb._conn.execute(
                "SELECT COUNT(*) FROM rounds WHERE status='backtested' AND round_number > "
                "(SELECT COALESCE(MAX(round_number),0) FROM rounds WHERE status='backtested') - 3"
            ).fetchone()[0]
            if a_score >= 80 and recent_backtested < 2:
                return "exploit"

        scored = self.kb.get_recent_factors(20)
        for f in scored:
            f["score"] = f.get("score")

        traj = self._analyze_trajectory(scored)

        score = current_score or traj["best_score"]

        # Decision tree
        if current_depth > 8:
            return "simplify"

        # If exploit has been failing for the entire stuck period, force explore earlier
        if stuck_count >= 3:
            recent_strategies = self.kb._conn.execute(
                "SELECT strategy FROM rounds WHERE round_number > "
                "(SELECT COALESCE(MAX(round_number),0) FROM rounds) - ? "
                "AND status = 'batch_failed' ORDER BY round_number DESC LIMIT ?",
                (stuck_count, stuck_count)
            ).fetchall()
            exploit_failures = sum(1 for r in recent_strategies if r[0] == "exploit")
            if exploit_failures >= 2:
                return "explore"

        # Exploit when score is decent (>=45) with stability, or high (>=55)
        if score >= 55 and traj["stability"] > 0.3:
            return "exploit"
        if score >= 45 and traj["stability"] > 0.6:
            return "exploit"
        if traj["declines"] >= 2 and traj["n"] >= 3:
            return "recombine"
        # Early stage: explore widely
        if score < 40 and traj["n"] <= 5:
            return "explore"
        # When stuck with mediocre scores, don't keep exploiting
        if stuck_count >= 4:
            return "explore"
        if traj["diversity"] > 0.6 and traj["convergence"] < 0.4:
            return "explore"
        if score >= 55 and traj["diversity"] < 0.3:
            return "exploit"
        # Acceptable range: only exploit if moderately high
        if 45 <= score < 55 and traj["stability"] > 0.7:
            return "exploit"
        if traj["best_score"] - score > 15 and traj["n"] >= 2:
            return "recombine"
        return "explore"


# ── Expression Generator ────────────────────────────────────────────


class ExpressionGenerator:
    def __init__(self, ds: McpClient, kb: MinerKB, config: MinerConfig):
        self.ds = ds
        self.kb = kb
        self.config = config
        self._operators_str = DEFAULT_OPERATORS_STR
        self._all_vars = ['close','open','high','low','volume','vwap','adv20','returns','cap']

    @staticmethod
    def _extract_expression(text: str) -> str | None:
        """Extract the factor expression from text that may contain Chinese explanation.

        BUG-AUDIT (2026-06-09, BUG-EXTRACT-INNER-EXPR): the previous
        implementation iterated ``reversed(matches)`` and returned the
        FIRST scanned expression, which for an LLM output like
        ``"rank(close) + ts_mean(volume, 20)"`` is the INNER expression
        ``"ts_mean(volume, 20)"`` rather than the full top-level
        expression. Downstream ``_ds_call`` would then save the inner
        expression as the factor — silently dropping the outer
        ``rank(...)`` wrapper and the ``+`` term. Fix: iterate forward
        (so the OUTERMOST operator at the start of the response is
        tried first). The scanner's ``valid_end`` is updated every
        time ``depth`` returns to 0 with a started group, so a trailing
        ``+ ts_mean(...)`` appended to the first expression is also
        captured.
        """
        matches = list(_OP_RE.finditer(text.lower()))
        if not matches:
            return None
        for m in matches:
            pos = m.start()
            depth = 0
            valid_end = 0
            started = False
            for i in range(pos, len(text)):
                ch = text[i]
                if ch == '(':
                    depth += 1
                    started = True
                elif ch == ')':
                    depth -= 1
                    if depth == 0 and started:
                        valid_end = i + 1
            if valid_end > 0:
                expr = text[pos:valid_end].strip()
                if _OP_RE.search(expr.lower()):
                    return expr
        return None

    async def _ds_call(self, prompt: str, system: str = "你是量化因子研究员。直接输出表达式，不要解释。算子名必须用rank/zscore/ts_mean方式，不要自创ts_前缀。",
                       temperature: float = 0.8, multiline: bool = False) -> str | None:
        """Call LLM and return clean expression, or None on failure.
        When multiline=True, returns the full raw content (caller should parse lines)."""
        args = {"prompt": prompt, "max_tokens": 4096, "temperature": temperature}
        if self.config.deepseek_model:
            args["model"] = self.config.deepseek_model
        if system:
            args["system"] = system
        try:
            r = await self.ds.call_tool("ask_deepseek", args)
            raw_text = flat_text(r)
            data = json.loads(raw_text)
            content = (data.get("content") or "").strip()
            if not content:
                return None
            if multiline:
                for tok in ("```json", "```python", "```text", "```", "`"):
                    content = content.replace(tok, "")
                return content.strip()
            for tok in ("```", "`", "表达式:", "Expression:"):
                content = content.replace(tok, "")
            content = content.strip().strip("'\"").strip()
            expr = self._extract_expression(content)
            if expr:
                return expr
            for sep in ("。", "\n", ". "):
                for segment in content.split(sep):
                    e = self._extract_expression(segment.strip())
                    if e:
                        return e
            return None
        except Exception as e:
            log(f"_ds_call error: {e}")
            return None

    def _top_operators(self, n: int = 5) -> list[str]:
        """Get n best-performing operators from KB, or random fallback."""
        rows = self.kb._conn.execute("""
            SELECT op, AVG(score) as avg FROM (
                SELECT json_each.value as op, score FROM factors,
                json_each(CASE WHEN operator_set IS NOT NULL THEN operator_set ELSE '[]' END)
                WHERE score IS NOT NULL
            ) GROUP BY op ORDER BY avg DESC LIMIT ?
        """, (n,)).fetchall()
        if rows and len(rows) >= 2:
            return [r[0] for r in rows]
        # Fallback: random operators for diversity
        return random.sample(ALL_OPERATORS, min(n, len(ALL_OPERATORS)))

    async def generate_explore(self) -> tuple[str, str]:
        """Explore: ask LLM for a new expression — focused, multi-example."""
        context = self.kb.build_kb_context()
        top_ops = self._top_operators(5)
        prompt = (
            f"生成一个全新的alpha因子，必须用至少2个算子组合。禁止单算子模式。\n\n"
            f"外层用 rank(...) 或 zscore(...) 做截面归一化，至少用2种变量。\n"
            f"算子: {self._operators_str}\n"
            f"变量: close, open, high, low, volume, vwap, adv20, returns, cap\n"
            f"示例: rank(zscore(ts_delta(close,20))) * sign_power(volume/adv20, 2)\n"
            f"直接输出一行表达式："
        )
        for attempt in range(2):
            expr = await self._ds_call(prompt, temperature=0.9)
            if expr:
                return expr, "explore"
            # Second attempt: simpler prompt without KB context
            prompt = (
                "生成一个多信号alpha因子。至少2个算子+2种变量+rank/zscore外层。\n"
                "算子: rank, zscore, ts_corr, ts_std, ts_delta, ts_mean, sign_power, tanh\n"
                "示例: rank(ts_corr(close, volume, 20)) * ts_delta(close, 10) / close\n"
                "直接输出一行："
            )
        return None, "explore"

    async def generate_exploit(self, best_factor: dict) -> tuple[str, str]:
        """Exploit: ask for a variant of the best factor."""
        expr = best_factor.get("expression", "")
        score = best_factor.get("score", 50)
        ops = extract_operators(expr)
        windows = re.findall(r'\d+', expr)
        windows_str = ', '.join(windows) if windows else '5, 10, 20, 40'

        # Use top-performing operators, not alphabetically first ones
        top_ops = self._top_operators(6)
        alt_ops = [op for op in top_ops if op not in ops][:3]
        if not alt_ops:
            alt_ops = [op for op in ALL_OPERATORS if op not in ops][:3]
        prompt = (
            f"任务：修改以下因子，生成新版本\n\n"
            f"原因子: {expr}  当前评分: {score}\n\n"
            f"建议方向（可多个组合）:\n"
            f"  - 在表达式外层套一个新算子（如 rank(...), zscore(...), ts_std(...)）\n"
            f"  - 替换 {ops[0] if ops else '算子'} 为 {', '.join(alt_ops)}\n"
            f"  - 改变窗口参数: {windows_str}\n"
            f"  - 引入第二个变量做成复合因子（用 ts_corr / ts_cov / + - * /）\n"
            f"  - 用 + - * / 组合两个不同因子\n\n"
            f"完整算子: {self._operators_str}\n算子名必须严格来自上述列表。常见幻觉写法会被拒: ts_abs→用abs, ts_log→用log, ts_sqrt→用sqrt, ts_tanh→用tanh, ts_sign→用sign, ts_sigmoid→用sigmoid。\n"
            f"直接输出新表达式："
        )
        for attempt in range(2):
            new_expr = await self._ds_call(prompt, temperature=0.4)
            if new_expr and normalize_expr(new_expr) != normalize_expr(expr):
                return new_expr, "exploit"
            if attempt == 0:
                log("exploit retry — trying stronger instruction...")
                top_ops_2 = self._top_operators(5)
                prompt = (
                    f"生成一个与以下因子不同的新因子。必须使用至少2个算子。\n"
                    f"原因子: {expr}\n"
                    f"不要用这些算子: {ops}\n"
                    f"推荐算子: {', '.join(top_ops_2)}\n"
                    f"可用变量: close, open, high, low, volume, vwap, adv20, returns, cap\n"
                    f"直接输出一行表达式："
                )
        return None, "exploit"

    async def generate_recombine(self) -> tuple[str, str]:
        """Recombine: crossover from top factors with structured guidance."""
        best = self.kb.get_best_factors(5)
        if len(best) < 2:
            return await self.generate_explore()

        items = []
        n = min(3, len(best))
        for i, f in enumerate(best[:n]):
            ops = extract_operators(f["expression"])
            cols = signal_count(f["expression"])
            items.append(f"因子{i+1}: {f['expression']}  score={f['score']}  算子: {ops}  变量数: {cols}")
        prompt = (
            f"任务：重组以下{n}个因子生成新表达式\n\n"
            f"{chr(10).join(items)}\n\n"
            f"建议: 把因子1的算子用到因子2的变量上，或将多个因子用*/+-组合。\n"
            f"完整算子: {self._operators_str}\n算子名必须严格来自上述列表。常见幻觉写法会被拒: ts_abs→用abs, ts_log→用log, ts_sqrt→用sqrt, ts_tanh→用tanh, ts_sign→用sign, ts_sigmoid→用sigmoid。\n"
            f"直接输出一行表达式："
        )
        expr = await self._ds_call(prompt, temperature=0.7)
        if expr:
            return expr, "recombine"
        return None, "recombine"

    async def generate_recombine_batch(self, n: int = 3) -> list[tuple[str, str]]:
        """Recombine: generate N crossover expressions from top factors in one call."""
        best = self.kb.get_best_factors(5)
        if len(best) < 2:
            return []

        items = []
        for i, f in enumerate(best[:min(3, len(best))]):
            ops = extract_operators(f["expression"])
            cols = signal_count(f["expression"])
            items.append(f"因子{i+1}: {f['expression']}  score={f['score']}  算子: {ops}  变量数: {cols}")
        prompt = (
            f"任务：重组以下因子生成{n}个新表达式\n\n"
            f"{chr(10).join(items)}\n\n"
            f"建议: 把因子1的算子用到因子2的变量上，或将多个因子用*/+-组合。\n"
            f"完整算子: {self._operators_str}\n算子名必须严格来自上述列表。常见幻觉写法会被拒: ts_abs→用abs, ts_log→用log, ts_sqrt→用sqrt, ts_tanh→用tanh, ts_sign→用sign, ts_sigmoid→用sigmoid。\n"
            f"直接输出{n}行表达式，每行一个："
        )
        raw = await self._ds_call(prompt, temperature=0.7, multiline=True)
        if raw:
            exprs = self._parse_multiline_expressions(raw)
            if len(exprs) >= 1:
                return [(e, "recombine") for e in exprs[:n]]
        return []

    async def generate_simplify(self, complex_factor: dict) -> tuple[str, str]:
        """Simplify: reduce complexity. Skip if expression is already simple."""
        expr = complex_factor.get("expression", "")
        depth = nesting_depth(expr)
        if depth < 3:
            return await self.generate_explore()
        prompt = (
            f"精简以下因子，减少嵌套层数。\n"
            f"当前: {expr}  (嵌套深度: {depth})\n"
            f"保持核心逻辑。\n"
            f"直接输出："
        )
        new_expr = await self._ds_call(prompt, temperature=0.3)
        return new_expr, "simplify" if new_expr else None

    async def generate_diversity_inject(self, n: int = 3) -> list[tuple[str, str]]:
        """Diversity injection: force the model to use specific random operators & columns.

        Called when too many consecutive failures/duplicates occur —
        breaks the model out of repetitive patterns."""
        # Blacklist operators that previously caused score errors
        error_ops_rows = self.kb._conn.execute(
            "SELECT DISTINCT json_each.value as op FROM factors, "
            "json_each(CASE WHEN operator_set IS NOT NULL THEN operator_set ELSE '[]' END) "
            "WHERE status='score_error'"
        ).fetchall()
        blacklisted_ops = set(r[0] for r in error_ops_rows)
        available_ops = [op for op in ALL_OPERATORS if op not in blacklisted_ops]
        rand_ops = random.sample(available_ops, min(3, len(available_ops)))
        rand_cols = random.sample(self._all_vars, min(2, len(self._all_vars)))
        # Get untried operator combinations from KB context
        context = self.kb.build_kb_context()
        untried_pairs = []
        for line in context.split("\n"):
            stripped = line.strip()
            if " + " in stripped and stripped.startswith("-"):
                pair = stripped.strip("- ")
                untried_pairs.append(pair)
        pair_hint = ""
        if untried_pairs:
            pair_hint = f"未尝试的组合(优先): {', '.join(untried_pairs[:3])}\n"

        prompt = (
            f"生成{n}个全新的alpha因子——必须避免一切常见的单算子模式。\n\n"
            f"【红线】任何一个只包含1个算子的因子都会被拒。每个必须≥2个算子。\n"
            f"【红线】不要输出 ts_delta, ts_mean, ts_std, ts_corr 这些已用尽的模式。\n"
            f"{pair_hint}"
            f"必须使用的算子: {', '.join(rand_ops)}\n"
            f"可用变量: {', '.join(rand_cols)}\n"
            f"可以用额外的算子组合成复合因子。\n"
            f"算子列表: {self._operators_str}\n算子名必须严格来自上述列表。常见幻觉写法会被拒: ts_abs→用abs, ts_log→用log, ts_sqrt→用sqrt, ts_tanh→用tanh, ts_sign→用sign, ts_sigmoid→用sigmoid。\n"
            f"直接输出{n}行，每行一个："
        )
        for attempt in range(2):
            # Dynamic temperature: increase when KB has many factors (stuck)
            kb_total = self.kb._conn.execute("SELECT COUNT(*) FROM factors").fetchone()[0]
            dyn_temp = min(1.0 + kb_total / 1000, 1.5)
            raw = await self._ds_call(prompt, temperature=dyn_temp, multiline=True)
            if raw:
                exprs = self._parse_multiline_expressions(raw)
                if len(exprs) >= 1:
                    return [(e, "diversity_inject") for e in exprs[:n]]
            # Try with different operators
            old_ops_str = ', '.join(rand_ops)
            old_cols_str = ', '.join(rand_cols)
            rand_ops = random.sample(ALL_OPERATORS, min(3, len(ALL_OPERATORS)))
            rand_cols = random.sample(self._all_vars, min(2, len(self._all_vars)))
            prompt = prompt.replace(old_ops_str, ', '.join(rand_ops)).replace(old_cols_str, ', '.join(rand_cols))
        return []

    async def generate_negate(self, factor: dict) -> tuple[str, str]:
        """Negate an existing factor to flip IC sign.

        If a factor has negative IC, -1 * factor will have positive IC.
        This is the simplest way to turn a consistently-wrong factor into a useful one.
        """
        expr = factor.get("expression", "")
        if not expr:
            return None, "negate"
        negated = f"-1 * ({expr})"
        log(f"negate: {expr} → {negated}")
        return negated, "negate"

    # ── Batch generation: multiple candidates per LLM call ──────

    @staticmethod
    def _parse_multiline_expressions(text: str) -> list[str]:
        """Split multi-line LLM output into individual expressions."""
        lines = text.strip().split("\n")
        exprs: list[str] = []
        for line in lines:
            line = line.strip()
            # Strip common separators
            for tok in ("```", "`", "- ", "1. ", "2. ", "3. ", "4. ", "5. ",
                        "表达式:", "Expression:", "因子:", "Alpha:"):
                line = line.replace(tok, "")
            line = line.strip()
            expr = ExpressionGenerator._extract_expression(line)
            if expr:
                exprs.append(expr)
        return exprs

    async def generate_explore_batch(self, n: int = 3) -> list[tuple[str, str]]:
        """Generate N candidate expressions in one LLM call."""
        context = self.kb.build_kb_context()
        top_ops = self._top_operators(5)
        untried_part = ""
        if "🔄" in context:
            for line in context.split("\n"):
                if " + " in line and line.strip().startswith("  -"):
                    untried_part = f"  未充分尝试的算子组合: {line.strip()}\n"

        prompt = (
            f"生成{n}个全新的alpha因子表达式，每个必须用至少2个不同算子组合。\n\n"
            f"【结构要求——不满足会被拒】\n"
            f"  - 至少2个算子，禁止单算子如 ts_delta(close,20) 或 zscore(volume)\n"
            f"  - 外层用 rank(...) 或 zscore(...) 做截面归一化\n"
            f"  - 至少用2种变量(比如价格+成交量)\n\n"
            f"算子: {self._operators_str}\n"
            f"变量: close, open, high, low, volume, vwap, adv20, returns, cap\n"
            f"不要自创算子。ts_abs→abs, ts_log→log, ts_sqrt→sqrt, ts_tanh→tanh\n\n"
            f"示例:\n"
            f"  rank(zscore(ts_delta(close,20))) * sign_power(volume/adv20, 2)\n"
            f"  rank(ts_corr(close, volume, 20)) * ts_delta(close, 10) / close\n"
            f"  tanh(rank(ts_delta(close,20)/close)) * zscore(volume/adv20)\n"
            f"  decay_linear(rank(ts_corr(vwap, volume, 10)), 5)\n"
            f"  rank(where(ts_rank(volume,20)>0.7, ts_delta(close,10)/close, 0))\n\n"
            f"直接输出{n}行："
        )
        for attempt in range(2):
            # Dynamic temperature: increase when stuck (many factors in KB)
            kb_total = self.kb._conn.execute("SELECT COUNT(*) FROM factors").fetchone()[0]
            dyn_temp = min(0.9 + kb_total / 500, 1.5)
            raw = await self._ds_call(prompt, temperature=dyn_temp, multiline=True)
            if raw:
                exprs = self._parse_multiline_expressions(raw)
                if len(exprs) >= 1:
                    return [(e, "explore") for e in exprs[:n]]
            # Retry: simpler prompt
            prompt = (
                f"生成{n}个不同的多信号alpha因子，每行一个。\n"
                f"每个必须至少用2个算子+2种变量+rank/zscore外层。\n"
                f"算子: rank, zscore, ts_corr, ts_std, ts_delta, ts_mean, sign_power, tanh, decay_linear\n"
                f"示例: rank(ts_delta(close,20)/close) * sign_power(volume/adv20, 2)\n"
                f"直接输出："
            )
        return []

    async def generate_exploit_batch(self, best_factors: list[dict], n: int = 3) -> list[tuple[str, str]]:
        """Exploit: ask for N variants of up to 2 best factors in one call."""
        if not best_factors:
            return await self.generate_explore_batch(n)

        items = []
        for f in best_factors[:2]:
            expr = f.get("expression", "")
            score = f.get("score", 50)
            ops = extract_operators(expr)
            items.append(f"因子: {expr}  score={score}")
        top_ops = self._top_operators(6)

        prompt = (
            f"基于以下因子生成{n}个新版本，每个必须用至少2个算子组合:\n\n"
            f"{chr(10).join(items)}\n\n"
            f"修改方向: 外层套rank/zscore, 替换算子为 {', '.join(top_ops[:4])}, 引入第二个变量复合\n"
            f"算子: {self._operators_str}\n变量: close, open, high, low, volume, vwap, adv20, returns, cap\n"
            f"直接输出{n}行："
        )
        for attempt in range(2):
            raw = await self._ds_call(prompt, temperature=0.4, multiline=True)
            if raw:
                exprs = self._parse_multiline_expressions(raw)
                if len(exprs) >= 1:
                    return [(e, "exploit") for e in exprs[:n]]
            prompt = (
                f"生成{n}个多信号alpha因子，不要照抄下面的算子 {', '.join(extract_operators(best_factors[0]['expression']) if best_factors else [])}\n"
                f"每个至少2个算子+2种变量类型，用rank/zscore做外层。\n"
                f"推荐算子: {', '.join(top_ops[:5])}\n"
                f"直接输出一行一个："
            )
        return await self.generate_explore_batch(n)


# ── Round Executor (batch-parallel) ──────────────────────────────────


class RoundExecutor:
    """Execute one mining round with batch generation and parallel validation/scoring.

    Each round generates N candidate expressions in one LLM call,
    validates and scores them in parallel via the MCP connection pool,
    then runs the full backtest pipeline on the best-scoring candidate.
    """

    def __init__(self, pool: McpConnectionPool, ds: McpClient, kb: MinerKB,
                 config: MinerConfig, generator: ExpressionGenerator):
        self.pool = pool
        self.ds = ds
        self.kb = kb
        self.config = config
        self.gen = generator
        self._batch_size = getattr(config, 'batch_size', 3)

    async def _validate_one(self, expr: str) -> tuple[str | None, str | None]:
        """Validate one expression with 15s timeout. Returns (None, None) on success,
        or (status, error_message) on failure."""
        # Client-side pre-check: reject invented operators immediately
        if _INVALID_OPS_RE.search(expr):
            bad = _INVALID_OPS_RE.findall(expr)
            return "validation_failed", f"invalid operator(s): {', '.join(bad)}"
        try:
            r = await asyncio.wait_for(
                self.pool.get().call_tool("validate_expression", {
                    "expression": expr, "mode": "local",
                }),
                timeout=15,
            )
            val = flat_text(r)
            if "error" in val.lower() or "invalid" in val.lower() or "不合法" in val or "不支持" in val or "无效" in val:
                return "validation_failed", val[:200]
            return None, None
        except asyncio.TimeoutError:
            return "validation_timed_out", "timeout (15s)"
        except Exception as e:
            return "error", f"validate: {e}"

    async def _score_one(self, expr: str) -> dict | None:
        """Score one expression. Returns score_data dict or None."""
        try:
            r = await self.pool.get().call_tool("score_factor", {
                "expression": expr, "universe": self.config.universe,
                "start_date": self.config.start_date, "end_date": self.config.end_date,
            })
            data = json.loads(flat_text(r) or "{}")
            if "error" in data:
                return None
            return data
        except Exception as e:
            log(f"score error for {expr[:40]}: {e}")
            return None

    async def _eval_candidate(self, expr: str, strategy: str,
                              parent_id: int | None = None) -> dict | None:
        """Evaluate a single candidate: dedup → validate → score → save.
        Returns the result dict if scored, or None if it failed validation/duplicate."""
        # Dedup
        is_dup, reason = self.kb.check_duplicate(expr, similarity_threshold=self.config.dedup_similarity_threshold)
        if is_dup:
            log(f"dedup reject: {reason[:80]} | {expr[:60]}")
            return None  # dup

        # Multi-signal gate: reject simple single-signal factors early
        # These always get Sharpe-capped at 59.9 so scoring them is a waste
        # Exception: negate strategy is always allowed (flipping IC sign is valid)
        if strategy != "negate" and not is_multi_signal(expr):
            log(f"reject single-signal ({strategy}): {expr[:60]}")
            return None

        # Validate
        val_status, val_err = await self._validate_one(expr)
        if val_status in ("validation_failed",):
            log(f"valid fail: {val_err[:80]} | {expr[:60]}")
            return None

        # Save factor record
        fid = self.kb.save_factor(expr, source=strategy,
                                   parent_expression_id=parent_id,
                                   status="validated", universe=self.config.universe,
                                   start_date=self.config.start_date,
                                   end_date=self.config.end_date)
        if fid is None:
            return None  # race: already exists

        # Score
        score_data = await self._score_one(expr)
        if score_data is None:
            self.kb.update_factor(fid, status="score_error")
            return None

        score = score_data.get("score", 0)
        grade = score_data.get("grade", "?")
        key_m = score_data.get("key_metrics", {})

        if score < self.config.min_score_threshold:
            self.kb.update_factor(fid, score=score, grade=grade,
                                    ic_mean=key_m.get("ic_mean"), ic_ir=key_m.get("ic_ir"),
                                    monotonicity=key_m.get("monotonicity"),
                                    status="scored_below_threshold")
            log(f"score {score:.1f} < {self.config.min_score_threshold} threshold: {expr[:60]}")
            return None

        # Timed out validate but scored above threshold — retry with longer timeout
        if val_status == "validation_timed_out":
            try:
                r_retry = await asyncio.wait_for(
                    self.pool.get().call_tool("validate_expression", {
                        "expression": expr, "mode": "local",
                    }),
                    timeout=30,
                )
                val_retry = flat_text(r_retry)
                if "error" not in val_retry.lower() and "invalid" not in val_retry.lower():
                    val_status = None  # passed on retry
            except Exception:
                pass

        return {
            "factor_id": fid,
            "expression": expr,
            "score": score,
            "grade": grade,
            "key_m": key_m,
            "val_status": val_status,
        }

    async def run(self, round_num: int, strategy: str) -> dict:
        """Execute one round: batch-generate → parallel-validate → parallel-score → pick-best → backtest."""
        t0 = time.time()
        result: dict = {
            "round_number": round_num,
            "strategy": strategy,
            "expression": None, "factor_id": None,
            "score": None, "status": "error", "error": None,
        }
        parent_id = None

        # ── 1. Generate batch of N candidates ──────────────────────
        candidates: list[tuple[str, str]] = []
        try:
            if strategy == "exploit":
                bests = self.kb.get_best_factors(3)
                if bests:
                    candidates = await self.gen.generate_exploit_batch(bests, n=self._batch_size)
                    parent_id = bests[0]["id"]
                else:
                    candidates = await self.gen.generate_explore_batch(self._batch_size)
            elif strategy == "recombine":
                candidates = await self.gen.generate_recombine_batch(self._batch_size)
            elif strategy == "simplify":
                # Find the most complex factor in KB to simplify
                complex_rows = self.kb._conn.execute(
                    "SELECT id, expression, nesting_depth FROM factors "
                    "WHERE status = 'backtested' AND score IS NOT NULL "
                    "ORDER BY nesting_depth DESC LIMIT 3"
                ).fetchall()
                complex_factor = dict(complex_rows[0]) if complex_rows else {}
                if complex_factor and complex_factor.get("nesting_depth", 0) >= 3:
                    c = await self.gen.generate_simplify(complex_factor)
                    if c[0]:
                        candidates = [c]
                    parent_id = complex_factor.get("id")
                else:
                    candidates = await self.gen.generate_explore_batch(self._batch_size)
            elif strategy == "negate":
                # Pick factor with most negative IC whose negation isn't already in KB
                neg_rows = self.kb._conn.execute(
                    "SELECT id, expression, ic_mean, score FROM factors "
                    "WHERE status = 'backtested' AND ic_mean IS NOT NULL AND ic_mean < 0 "
                    "ORDER BY ic_mean ASC"
                ).fetchall()
                target = None
                for nr in neg_rows:
                    neg_norm = normalize_expr(f"-1 * ({nr['expression']})")
                    exists = self.kb._conn.execute(
                        "SELECT 1 FROM factors WHERE expression_normalized = ?", (neg_norm,)
                    ).fetchone()
                    if not exists:
                        target = dict(nr)
                        break
                if target:
                    c = await self.gen.generate_negate(target)
                    if c[0]:
                        candidates = [c]
                    parent_id = target["id"]
                    log(f"negate: factor #{target['id']} IC={target['ic_mean']:.4f} → negated")
                else:
                    candidates = await self.gen.generate_explore_batch(self._batch_size)
            elif strategy == "diversity_inject":
                candidates = await self.gen.generate_diversity_inject(self._batch_size)
            else:  # explore
                candidates = await self.gen.generate_explore_batch(self._batch_size)
        except Exception as e:
            log(f"generate FAILED: {e}")
            result["error"] = f"generate: {e}"
            self._finish_round(result, t0)
            return result

        if not candidates:
            log("empty candidate list from generator")
            result["error"] = "generate: empty"
            self._finish_round(result, t0)
            return result

        exprs = [e for e, s in candidates]
        strat = candidates[0][1] if candidates else strategy
        result["generated_expression"] = exprs[0]

        # Intra-batch dedup: remove near-duplicates within same batch
        seen_norms: set = set()
        unique_pairs: list[tuple] = []
        for e, s in candidates:
            n = normalize_expr(e)
            if n not in seen_norms:
                seen_norms.add(n)
                unique_pairs.append((e, s))
        if len(unique_pairs) < len(candidates):
            log(f"intra-batch dedup removed {len(candidates) - len(unique_pairs)} duplicate(s)")
            candidates = unique_pairs
            exprs = [e for e, s in candidates]

        # ── 2. Evaluate all candidates in parallel via pool ─────────
        eval_results = await asyncio.gather(*[
            self._eval_candidate(expr, strat, parent_id=parent_id)
            for expr in exprs
        ])
        scored = [r for r in eval_results if r is not None]

        if not scored:
            log(f"all {len(candidates)} candidates failed/duplicate/below-threshold")
            for e, s in candidates:
                log(f"  rejected: [{s}] {e[:80]}")
            result["status"] = "batch_failed"
            result["error"] = "all_candidates_failed"
            self._finish_round(result, t0)
            return result

        # ── 3. Pick best candidate ─────────────────────────────────
        best_scored = max(scored, key=lambda r: r["score"])
        best_expr = best_scored["expression"]
        best_fid = best_scored["factor_id"]
        best_score = best_scored["score"]
        best_grade = best_scored["grade"]
        best_key_m = best_scored["key_m"]

        result["expression"] = best_expr
        result["factor_id"] = best_fid
        result["score"] = best_score
        result["parent_expression_id"] = parent_id

        log(f"best of {len(scored)} scored: score={best_score} ({best_grade}) — {best_expr[:50]}")

        # ── 4. Run anti-overfit, rolling, full backtest on best (parallel) ────
        async def _safe_call(name: str, args: dict, timeout: int = 300) -> dict:
            try:
                r = await asyncio.wait_for(self.pool.get().call_tool(name, args), timeout=timeout)
                data = json.loads(flat_text(r) or "{}")
                if "error" not in data:
                    return data
            except Exception as e:
                log(f"{name} error: {e}")
            return {}

        overfit_coro = _safe_call("run_anti_overfit", {
            "expression": best_expr, "universe": self.config.universe,
            "start_date": self.config.start_date, "end_date": self.config.end_date,
            "holding_period": 5, "neutralize_industry": True, "neutralize_cap": True,
        })
        rolling_coro = _safe_call("run_rolling_validation", {
            "expression": best_expr, "universe": self.config.universe,
            "start_date": "2020-01-01", "end_date": self.config.end_date,
            "holding_period": 5, "neutralize_industry": True, "neutralize_cap": True,
        })
        backtest_coro = _safe_call("run_backtest", {
            "expression": best_expr, "universe": self.config.universe,
            "start_date": self.config.start_date, "end_date": self.config.end_date,
            "n_groups": 5, "holding_period": 5, "benchmark": "hs300",
            "neutralize_industry": True, "neutralize_cap": True,
        })

        overfit_data, rolling_data, bt_data = await asyncio.gather(
            overfit_coro, rolling_coro, backtest_coro,
        )
        if overfit_data:
            log(f"anti_overfit score={overfit_data.get('score')}")
        if rolling_data:
            log(f"rolling score={rolling_data.get('score')}")
        if bt_data:
            log("backtest done")

        # ── 5. Update KB with full results ─────────────────────────
        bs = bt_data.get("backtest_summary", bt_data) if "error" not in bt_data else {}
        bm = bt_data.get("metrics", bt_data)

        self.kb.update_factor(best_fid,
            score=best_score, grade=best_grade,
            ic_mean=bs.get("ic_mean", best_key_m.get("ic_mean")),
            ic_ir=bs.get("ic_ir", best_key_m.get("ic_ir")),
            rank_ic=bs.get("rank_ic_mean"),
            sharpe=bm.get("sharpe"),
            monotonicity=bs.get("monotonicity_score", best_key_m.get("monotonicity")),
            turnover=bs.get("turnover"),
            anti_overfit_score=overfit_data.get("score"),
            rolling_score=rolling_data.get("score"),
            report_path=bt_data.get("report_path"),
            status="backtested",
        )

        # Dead branch check
        if parent_id and self.kb.check_dead_branch(parent_id):
            self.kb.mark_dead_branch(parent_id)
            log(f"DEAD BRANCH: parent #{parent_id}")

        result["status"] = "backtested"
        result["grade"] = best_grade

        log(f"result: score={best_score} grade={best_grade} "
            f"IC={bs.get('ic_mean', best_key_m.get('ic_mean',0)):.4f} "
            f"Sharpe={bm.get('sharpe',0):.2f} "
            f"overfit={overfit_data.get('score','?')} "
            f"rolling={rolling_data.get('score','?')}")
        log(f"report: {bt_data.get('report_path', 'N/A')}")

        self._finish_round(result, t0)
        return result

    def _finish_round(self, result: dict, t0: float):
        result["duration_seconds"] = round(time.time() - t0, 1)
        self.kb.save_round(
            round_number=result["round_number"],
            strategy=result.get("strategy"),
            parent_expression_id=result.get("parent_expression_id"),
            generated_expression=result.get("expression") or result.get("generated_expression"),
            factor_id=result.get("factor_id"),
            score=result.get("score"),
            is_duplicate=result.get("status") == "duplicate",
            status=result["status"],
            duration_seconds=result["duration_seconds"],
            error_message=result.get("error"),
        )
        banner(f"Round {result['round_number']} — {result['status']} ({result['duration_seconds']}s)")


# ── main loop ────────────────────────────────────────────────────────


def log(msg: str):
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] {msg}", file=LOG)


def banner(title: str):
    sep = "=" * 50
    print(f"\n{sep}\n  {title}\n{sep}", file=LOG)


async def main_loop(config: MinerConfig):
    banner(f"Factor Miner starting — KB: {config.kb_path}  pool={config.pool_size}")

    # ── Start MCP server pool + LLM server ─────────────────────────
    pool = await McpConnectionPool.create(
        "python3", ["-m", "qsearch"], count=config.pool_size,
    )
    ds = await McpClient.spawn("python3", ["qsearch/api/mcp_llm.py"])
    log(f"MCP pool started: {config.pool_size} connections | LLM: 1")

    # ── Verify tools ───────────────────────────────────────────────
    q_tools = await pool.get().list_tools()
    d_tools = await ds.list_tools()
    log(f"qsearch: {len(q_tools)} tools | deepseek: {len(d_tools)} tool(s)")

    # ── Init KB ────────────────────────────────────────────────────
    kb = MinerKB(config.kb_path)
    engine = StrategyEngine(kb)
    gen = ExpressionGenerator(ds, kb, config)
    runner = RoundExecutor(pool, ds, kb, config, gen)

    # ── Load existing factors count ────────────────────────────────
    # BUG-AUDIT (2026-06-03): wrap conn.execute() in the connection lock.
    # MinerKB._conn has check_same_thread=False and uses an RLock to
    # serialise all DB access; calling _conn.execute() without the lock
    # can corrupt the connection's prepared-statement cache if a writer
    # thread (e.g. save_factor / upsert_insight) is mid-transaction.
    with kb._conn_lock:
        existing_count = kb._conn.execute("SELECT COUNT(*) FROM factors").fetchone()[0]
        total_scored = kb._conn.execute(
            "SELECT COUNT(*) FROM factors WHERE score IS NOT NULL"
        ).fetchone()[0]
    log(f"KB loaded: {existing_count} factors ({total_scored} scored)")

    # ── Main loop ──────────────────────────────────────────────────
    round_num = 0
    err_retries = 0    # consecutive errors/timeouts
    stuck_count = 0    # rounds since last new backtested factor
    with kb._conn_lock:
        last_factor_count = kb._conn.execute(
            "SELECT COUNT(*) FROM factors WHERE status = 'backtested'"
        ).fetchone()[0]

    try:
        while True:
            round_num += 1
            if config.max_rounds > 0 and round_num > config.max_rounds:
                banner(f"Reached max_rounds={config.max_rounds}, stopping")
                break

            banner(f"Round {round_num}  (batch={config.batch_size})")
            t_round = time.time()

            # ── Strategy selection ────────────────────────────────
            best = kb.get_best_factors(1)
            current_score = best[0]["score"] if best else None
            current_expr = best[0]["expression"] if best else ""
            current_depth = nesting_depth(current_expr) if current_expr else 0
            current_ic = best[0].get("ic_mean") if best else None

            if current_ic is not None and current_ic < 0:
                strategy = "negate"
                log(f"best factor IC={current_ic:.4f} < 0 → negate strategy")
            else:
                # Check for negative-IC factors whose negation isn't already in KB.
                # BUG-AUDIT (2026-06-03): hold _conn_lock for the SELECTs.
                with kb._conn_lock:
                    neg_candidates = kb._conn.execute(
                        "SELECT id, expression, ic_mean FROM factors "
                        "WHERE status='backtested' AND ic_mean IS NOT NULL AND ic_mean < -0.005 "
                        "ORDER BY ic_mean ASC LIMIT 3"
                    ).fetchall()
                has_fresh_negate = False
                for nr in neg_candidates:
                    neg_norm = normalize_expr(f"-1 * ({nr['expression']})")
                    # BUG-AUDIT (2026-06-03): hold _conn_lock per probe.
                    with kb._conn_lock:
                        exists = kb._conn.execute(
                            "SELECT 1 FROM factors WHERE expression_normalized = ?", (neg_norm,)
                        ).fetchone()
                    if not exists:
                        has_fresh_negate = True
                        break
                if has_fresh_negate:
                    strategy = "negate"
                    log("found un-negated negative-IC factor → negate strategy")
                else:
                    strategy = engine.select(current_score, current_expr, current_depth,
                                             stuck_count=stuck_count)
            log(f"strategy={strategy}, best_score={current_score}, "
                f"stuck={stuck_count}, err={err_retries}")

            # Force diversity injection when stuck for many rounds
            if stuck_count >= 5:
                log(f"stuck={stuck_count} ≥ 5 → forcing diversity_inject round")
                strategy = "diversity_inject"

            # ── Execute round (batch-parallel) ────────────────────
            result = await runner.run(round_num, strategy)

            # ── Track progress ────────────────────────────────────
            # BUG-AUDIT (2026-06-03): hold _conn_lock for the count probe.
            with kb._conn_lock:
                new_factor_count = kb._conn.execute(
                    "SELECT COUNT(*) FROM factors WHERE status = 'backtested'"
                ).fetchone()[0]
            if new_factor_count > last_factor_count:
                stuck_count = 0
                last_factor_count = new_factor_count
                log(f"new backtested factor! total={new_factor_count}")
            else:
                stuck_count += 1

            # ── Error handling ────────────────────────────────────
            if result["status"] in ("error",):
                err_retries += 1
                if err_retries >= 2:
                    log(f"{err_retries} errors → forced explore next round")
                    err_retries = 0
            else:
                err_retries = 0

            # ── Batch failure → inject diversity → explore fallback ──
            if result["status"] == "batch_failed":
                log("batch all failed → trying diversity injection")
                result = await runner.run(round_num, "diversity_inject")
                if result["status"] == "batch_failed":
                    log("diversity also failed → trying explore")
                    result = await runner.run(round_num, "explore")

            # ── Periodic insight extraction ───────────────────────
            if round_num % config.insight_interval == 0:
                log("extracting insights...")
                kb.extract_insights()
                # BUG-AUDIT (2026-06-03): hold _conn_lock for the count probe.
                with kb._conn_lock:
                    total = kb._conn.execute("SELECT COUNT(*) FROM factors").fetchone()[0]
                log(f"KB now has {total} factors")
                for f in kb.get_best_factors(3):
                    log(f"  ★ #{f['id']} score={f['score']} — {f['expression'][:60]}")

            # ── Sleep between rounds ──────────────────────────────
            elapsed = time.time() - t_round
            if elapsed < config.sleep_seconds:
                await asyncio.sleep(config.sleep_seconds - elapsed)

    except KeyboardInterrupt:
        banner("Interrupted by user")
    except Exception as e:
        log(f"FATAL: {e}")
        traceback.print_exc(file=LOG)
    finally:
        banner("Shutting down")
        # BUG-AUDIT (2026-06-03): hold _conn_lock for shutdown probes.
        with kb._conn_lock:
            total = kb._conn.execute("SELECT COUNT(*) FROM factors").fetchone()[0]
            scored = kb._conn.execute(
                "SELECT COUNT(*) FROM factors WHERE status = 'backtested'"
            ).fetchone()[0]
        log(f"Session: {round_num} rounds, KB: {total} factors ({scored} backtested)")
        best = kb.get_best_factors(1)
        if best:
            log(f"Best: score={best[0]['score']} — {best[0]['expression']}")
        kb.close()
        await pool.close()
        await ds.close()
        ds.proc = None
        await asyncio.sleep(0.1)


# ── entry ────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="MCP Factor Miner")
    parser.add_argument("--kb-path", default="data/miner_kb.db", help="Knowledge base path")
    parser.add_argument("--max-rounds", type=int, default=-1, help="Max rounds (-1=infinite)")
    parser.add_argument("--sleep", type=float, default=2.0, help="Seconds between rounds")
    parser.add_argument("--threshold", type=float, default=35.0, help="Min score threshold")
    parser.add_argument("--universe", default="csi500", help="Default universe")
    parser.add_argument("--model", default="", help="DeepSeek model")
    parser.add_argument("--pool-size", type=int, default=2, help="Parallel MCP server connections")
    parser.add_argument("--batch-size", type=int, default=3, help="Candidates per round")
    args = parser.parse_args()

    cfg = MinerConfig(
        kb_path=args.kb_path,
        max_rounds=args.max_rounds,
        sleep_seconds=args.sleep,
        min_score_threshold=args.threshold,
        universe=args.universe,
        deepseek_model=args.model,
        pool_size=args.pool_size,
        batch_size=args.batch_size,
    )

    try:
        asyncio.run(main_loop(cfg))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
