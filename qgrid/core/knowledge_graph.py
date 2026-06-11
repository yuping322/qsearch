"""KnowledgeGraph for the Research Loop.

Stores nodes and edges in the *same* database as :class:`HypothesisZoo`
(``hypothesis_zoo.db``). Node types: ``hypothesis | experiment | finding | rule | failure``.
Edge types: ``tests | confirms | refutes | derives_from | produces | supersedes``.

This graph captures the *epistemic* layer (hypothesis ↔ experiment ↔ finding)
on top of the :class:`HypothesisZoo`'s plain record storage. It is intentionally
lightweight — a generic directed graph that downstream code can query for
derivation chains, contradictions, and successful patterns.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


_VALID_NODE_TYPES = {"hypothesis", "experiment", "finding", "rule", "failure"}
_VALID_EDGE_TYPES = {"tests", "confirms", "refutes", "derives_from", "produces", "supersedes"}


def _now_iso() -> str:
    """ISO-8601 UTC timestamp (timezone-aware; see research_loop.py note)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _gen_id(prefix: str = "kg") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class KnowledgeGraph:
    """Directed graph layered on top of :class:`HypothesisZoo`.

    Reuses the same SQLite file so the graph survives alongside the
    hypothesis/experiment tables in a single, self-contained database.
    """

    def __init__(self, db_path: str = "hypothesis_zoo.db") -> None:
        self.db_path = db_path
        # BUG-AUDIT (2026-06-05): guard the shared sqlite3.Connection with
        # a thread lock. The connection is opened with
        # ``check_same_thread=False`` so it CAN be shared across threads,
        # but concurrent execute() calls on a single connection are not
        # safe in SQLite (writes interleave, cursor state collides).
        # All public methods must acquire ``self._lock`` before touching
        # ``self._conn``.
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()
        # BUG-AUDIT (2026-06-06, BUG-KG-CLOSE): track whether the
        # connection has been closed so that public methods can reject
        # use-after-close with a clear RuntimeError instead of producing
        # a confusing sqlite3.ProgrammingError from the dead connection.
        self._closed: bool = False
        logger.info("KnowledgeGraph opened at %s", db_path)

    # ── Schema ────────────────────────────────────────────────

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS kg_nodes (
                id TEXT PRIMARY KEY,
                type TEXT NOT NULL,
                properties TEXT DEFAULT '{}',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS kg_edges (
                id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL REFERENCES kg_nodes(id),
                target_id TEXT NOT NULL REFERENCES kg_nodes(id),
                type TEXT NOT NULL,
                properties TEXT DEFAULT '{}',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_kg_node_type ON kg_nodes(type)")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_kg_edge_source ON kg_edges(source_id)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_kg_edge_target ON kg_edges(target_id)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_kg_edge_type ON kg_edges(type)"
        )
        logger.debug("KnowledgeGraph schema ensured")

    # ── Node ops ──────────────────────────────────────────────

    def add_node(self, type_: str, properties: dict) -> str:
        """Insert a node. ``type_`` must be one of :data:`_VALID_NODE_TYPES`.

        Returns the auto-generated node id.

        BUG-AUDIT (2026-06-06, BUG-KG-LOCK): the docstring at line 48
        declares "All public methods must acquire ``self._lock`` before
        touching ``self._conn``", but no method actually did. With
        ``check_same_thread=False`` on the connection, concurrent
        threads calling ``add_node`` race on the cursor state (a single
        sqlite3.Connection.cursor() is not safe for concurrent
        ``.execute()``). Fix: wrap the ``self._conn.execute(...)`` call
        in ``with self._lock:``.
        """
        if type_ not in _VALID_NODE_TYPES:
            logger.warning(
                "add_node: unknown type %r (allowed: %s) — storing anyway",
                type_, sorted(_VALID_NODE_TYPES),
            )
        if self._closed:
            raise RuntimeError("KnowledgeGraph is closed")
        node_id = _gen_id("n")
        now = _now_iso()
        try:
            with self._lock:
                self._conn.execute(
                    "INSERT INTO kg_nodes (id, type, properties, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        node_id,
                        type_,
                        json.dumps(properties or {}, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
            logger.debug("KG node %s type=%s", node_id, type_)
            return node_id
        except sqlite3.Error as e:
            logger.exception("Failed to insert KG node: %s", e)
            raise

    def get_node(self, node_id: str) -> dict | None:
        """Return ``{id, type, properties, created_at, updated_at}`` or ``None``.

        BUG-AUDIT (2026-06-06, BUG-KG-LOCK): see ``add_node``. The
        previous code touched ``self._conn`` without acquiring
        ``self._lock`` despite the docstring contract on line 48.
        """
        if self._closed:
            raise RuntimeError("KnowledgeGraph is closed")
        with self._lock:
            cur = self._conn.execute("SELECT * FROM kg_nodes WHERE id=?", (node_id,))
            row = cur.fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "type": row["type"],
            "properties": _safe_json(row["properties"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_nodes(self, type_: str | None = None) -> list[dict]:
        """Enumerate nodes, optionally filtered by ``type_``.

        BUG-AUDIT (2026-06-06, BUG-KG-LOCK): see ``add_node``.
        """
        if self._closed:
            raise RuntimeError("KnowledgeGraph is closed")
        with self._lock:
            if type_ is None:
                cur = self._conn.execute("SELECT * FROM kg_nodes ORDER BY created_at")
            else:
                cur = self._conn.execute(
                    "SELECT * FROM kg_nodes WHERE type=? ORDER BY created_at", (type_,)
                )
            rows = cur.fetchall()
        return [
            {
                "id": r["id"],
                "type": r["type"],
                "properties": _safe_json(r["properties"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    # ── Edge ops ──────────────────────────────────────────────

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        type_: str,
        properties: dict | None = None,
    ) -> str:
        """Insert a directed edge. ``type_`` must be one of :data:`_VALID_EDGE_TYPES`."""
        if type_ not in _VALID_EDGE_TYPES:
            logger.warning(
                "add_edge: unknown type %r (allowed: %s) — storing anyway",
                type_, sorted(_VALID_EDGE_TYPES),
            )
        if self._closed:
            raise RuntimeError("KnowledgeGraph is closed")
        edge_id = _gen_id("e")
        try:
            with self._lock:
                self._conn.execute(
                    "INSERT INTO kg_edges (id, source_id, target_id, type, properties, "
                    "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        edge_id,
                        source_id,
                        target_id,
                        type_,
                        json.dumps(properties or {}, ensure_ascii=False),
                        _now_iso(),
                    ),
                )
            logger.debug(
                "KG edge %s: %s -%s-> %s", edge_id, source_id, type_, target_id
            )
            return edge_id
        except sqlite3.Error as e:
            logger.exception("Failed to insert KG edge: %s", e)
            raise

    def get_related(
        self,
        node_id: str,
        edge_type: str | None = None,
        depth: int = 1,
    ) -> list[dict]:
        """BFS up to ``depth`` hops, return list of dicts ``{node, via_edge}``.

        Edges are followed in **both** directions. ``edge_type`` filters which
        edge kinds to traverse; ``None`` means "all edges".
        """
        if depth < 1:
            return []
        if self._closed:
            raise RuntimeError("KnowledgeGraph is closed")
        visited: set[str] = {node_id}
        frontier: list[tuple[str, int]] = [(node_id, 0)]
        results: list[dict] = []
        edge_filter_sql = "AND type=?" if edge_type is not None else ""
        edge_params = (edge_type,) if edge_type is not None else ()

        while frontier:
            current, d = frontier.pop(0)
            if d >= depth:
                continue
            with self._lock:
                cur = self._conn.execute(
                    f"SELECT * FROM kg_edges WHERE (source_id=? OR target_id=?) "
                    f"{edge_filter_sql}",
                    (current, current, *edge_params),
                )
                edges_for_current = cur.fetchall()
            for edge in edges_for_current:
                other = (
                    edge["target_id"] if edge["source_id"] == current
                    else edge["source_id"]
                )
                if other in visited:
                    continue
                visited.add(other)
                node = self.get_node(other)
                if node is None:
                    continue
                results.append(
                    {
                        "node": node,
                        "via_edge": {
                            "id": edge["id"],
                            "type": edge["type"],
                            "direction": "out" if edge["source_id"] == current else "in",
                        },
                        "depth": d + 1,
                    }
                )
                frontier.append((other, d + 1))
        return results

    def get_edges(
        self,
        node_id: str | None = None,
        edge_type: str | None = None,
    ) -> list[dict]:
        """List edges, optionally filtered by endpoint and/or type.

        BUG-AUDIT (2026-06-06, BUG-KG-LOCK): see ``add_node``.
        """
        if self._closed:
            raise RuntimeError("KnowledgeGraph is closed")
        sql = "SELECT * FROM kg_edges WHERE 1=1"
        params: list[Any] = []
        if node_id is not None:
            sql += " AND (source_id=? OR target_id=?)"
            params.extend([node_id, node_id])
        if edge_type is not None:
            sql += " AND type=?"
            params.append(edge_type)
        with self._lock:
            cur = self._conn.execute(sql, params)
            rows = cur.fetchall()
        return [
            {
                "id": r["id"],
                "source_id": r["source_id"],
                "target_id": r["target_id"],
                "type": r["type"],
                "properties": _safe_json(r["properties"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ── Higher-level queries ──────────────────────────────────

    def get_hypothesis_chain(self, hyp_id: str) -> list[dict]:
        """Recursively find all hypotheses derived from ``hyp_id`` (BFS via
        ``derives_from`` edges, traversing forward and backward).

        Each result is a dict ``{node, depth, direction}``. The starting node
        is *not* included.
        """
        if self._closed:
            raise RuntimeError("KnowledgeGraph is closed")
        results: list[dict] = []
        visited: set[str] = {hyp_id}
        frontier: list[tuple[str, int, str]] = [(hyp_id, 0, "self")]
        while frontier:
            current, depth, direction = frontier.pop(0)
            with self._lock:
                cur = self._conn.execute(
                    "SELECT * FROM kg_edges WHERE type='derives_from' "
                    "AND (source_id=? OR target_id=?)",
                    (current, current),
                )
                edges_for_current = cur.fetchall()
            for edge in edges_for_current:
                other = (
                    edge["target_id"] if edge["source_id"] == current
                    else edge["source_id"]
                )
                if other in visited:
                    continue
                visited.add(other)
                node = self.get_node(other)
                if node is None:
                    continue
                next_dir = "child" if edge["source_id"] == current else "parent"
                results.append(
                    {
                        "node": node,
                        "depth": depth + 1,
                        "direction": next_dir,
                        "via_edge_id": edge["id"],
                    }
                )
                frontier.append((other, depth + 1, next_dir))
        return results

    def get_contradictions(self) -> list[dict]:
        """Return all refutes-edges with both endpoints fully expanded.

        Useful for "show me which old rules have been overruled".

        BUG-AUDIT (2026-06-06, BUG-KG-LOCK): see ``add_node``.
        """
        if self._closed:
            raise RuntimeError("KnowledgeGraph is closed")
        with self._lock:
            cur = self._conn.execute("SELECT * FROM kg_edges WHERE type='refutes'")
            rows = cur.fetchall()
        out: list[dict] = []
        for r in rows:
            out.append(
                {
                    "edge": {
                        "id": r["id"],
                        "type": r["type"],
                        "properties": _safe_json(r["properties"]),
                        "created_at": r["created_at"],
                    },
                    "source": self.get_node(r["source_id"]),
                    "target": self.get_node(r["target_id"]),
                }
            )
        return out

    def get_successful_patterns(self) -> list[dict]:
        """Return nodes that participate in at least one ``confirms`` edge.

        A successful pattern = a hypothesis/finding that has been *confirmed*
        by some experiment.

        BUG-AUDIT (2026-06-06, BUG-KG-LOCK): see ``add_node``.
        """
        if self._closed:
            raise RuntimeError("KnowledgeGraph is closed")
        with self._lock:
            cur = self._conn.execute("SELECT * FROM kg_edges WHERE type='confirms'")
            rows = cur.fetchall()
        seen: set[str] = set()
        out: list[dict] = []
        for r in rows:
            for nid in (r["source_id"], r["target_id"]):
                if nid in seen:
                    continue
                seen.add(nid)
                node = self.get_node(nid)
                if node is None:
                    continue
                out.append(
                    {
                        "node": node,
                        "confirms_edge": {
                            "id": r["id"],
                            "source_id": r["source_id"],
                            "target_id": r["target_id"],
                            "created_at": r["created_at"],
                        },
                    }
                )
        return out

    # ── Lifecycle ─────────────────────────────────────────────

    def archive_older_than(self, days: int, node_types: list[str] | None = None) -> int:
        """Delete KG nodes older than ``days`` (and their edges).

        L1: prevents the graph from growing unbounded across many runs. We
        only delete node+edge pairs whose **source** node is old and matches
        ``node_types`` (defaults to all). Returns the number of nodes
        deleted.

        Edges are removed via FK-less cascade (manual). To preserve
        provenance, archived nodes are NOT migrated to another table — once
        gone, they're gone. Use cautiously.
        """
        if days <= 0:
            raise ValueError(f"days must be > 0, got {days}")
        if self._closed:
            raise RuntimeError("KnowledgeGraph is closed")
        from datetime import timedelta
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(
            timespec="seconds"
        )
        # Build optional type filter
        type_clause = ""
        params: list[Any] = [cutoff]
        if node_types:
            placeholders = ",".join("?" for _ in node_types)
            type_clause = f" AND type IN ({placeholders})"
            params.extend(node_types)
        with self._lock:
            cur = self._conn.execute(
                f"SELECT id FROM kg_nodes WHERE created_at < ?{type_clause}", params
            )
            old_ids = [r["id"] for r in cur.fetchall()]
        if not old_ids:
            return 0
        placeholders = ",".join("?" for _ in old_ids)
        try:
            with self._lock, self._conn:
                self._conn.execute(
                    f"DELETE FROM kg_edges WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})",
                    old_ids + old_ids,
                )
                self._conn.execute(
                    f"DELETE FROM kg_nodes WHERE id IN ({placeholders})", old_ids
                )
        except sqlite3.Error as e:
            logger.exception("archive_older_than failed: %s", e)
            return 0
        logger.info("KnowledgeGraph: archived %d nodes older than %d days", len(old_ids), days)
        return len(old_ids)

    def close(self) -> None:
        try:
            self._conn.close()
            logger.debug("KnowledgeGraph closed")
        except sqlite3.Error as e:
            logger.warning("Error closing KnowledgeGraph: %s", e)
        # BUG-AUDIT (2026-06-06, BUG-KG-CLOSE): set the flag on both
        # success and error paths so that use-after-close is detected
        # even if the underlying close() call failed. The flag is
        # idempotent — calling close() twice is safe.
        self._closed = True


def _safe_json(value: Any) -> Any:
    """Decode a JSON column; return raw value on corruption (never crash)."""
    if not value:
        return {} if value in (None, "", "{}", "[]") else value
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        logger.warning("Corrupt JSON column value, returning raw: %r", value)
        return value
