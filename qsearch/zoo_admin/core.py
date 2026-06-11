"""ZooAdmin facade: a single instance that exposes ingest, analyze, partition, cleanup, push, backfill, stats.

Usage:
    from qsearch.zoo_admin import ZooAdmin

    admin = ZooAdmin(db_path="alpha_zoo.db")
    admin.analyze.stats(pool="csi500", output="output/report.md", fmt="md")
    p1_p5 = admin.partition.pools(top_n=10)
    admin.cleanup.junk(target="triple_negative", dry_run=True)
    admin.push.top(top_n=10, dry_run=True)
    stats = admin.stats.snapshot()  # CI gate: assert stats["total"] >= 500
"""
from __future__ import annotations

import logging
import sqlite3
from typing import Any

from qsearch.engine.zoo_stats import compute_db_stats
from qsearch.zoo_admin.analyze import AnalyzeService
from qsearch.zoo_admin.backfill import BackfillService
from qsearch.zoo_admin.cleanup import CleanupService
from qsearch.zoo_admin.ingest import IngestService
from qsearch.zoo_admin.partition import PartitionService
from qsearch.zoo_admin.push import PushService

logger = logging.getLogger(__name__)


class StatsService:
    """SSOT wrapper around compute_db_stats (read-only snapshot for CI gates)."""

    def __init__(self, db_path: str):
        self.db_path = db_path

    def snapshot(self, db_path: str | None = None) -> dict:
        """Return a full alpha_zoo.db stats dict (see compute_db_stats)."""
        p = db_path or self.db_path
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            return compute_db_stats(conn.cursor())
        finally:
            conn.close()

    def total(self, db_path: str | None = None) -> int:
        p = db_path or self.db_path
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            return conn.execute("SELECT COUNT(*) FROM alpha_zoo").fetchone()[0]
        finally:
            conn.close()


class ZooAdmin:
    """Unified facade for ingestion + post-ingestion analysis on alpha_zoo.db.

    Sub-services are lazy-instantiated so callers can opt into the
    one they need without paying the import cost of the rest.
    """

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or "alpha_zoo.db"
        self._ingest: IngestService | None = None
        self._analyze: AnalyzeService | None = None
        self._partition: PartitionService | None = None
        self._cleanup: CleanupService | None = None
        self._push: PushService | None = None
        self._backfill: BackfillService | None = None
        self._stats: StatsService | None = None

    @property
    def ingest(self) -> IngestService:
        if self._ingest is None:
            self._ingest = IngestService(db_path=self.db_path)
        return self._ingest

    @property
    def analyze(self) -> AnalyzeService:
        if self._analyze is None:
            self._analyze = AnalyzeService(db_path=self.db_path)
        return self._analyze

    @property
    def partition(self) -> PartitionService:
        if self._partition is None:
            self._partition = PartitionService(db_path=self.db_path)
        return self._partition

    @property
    def cleanup(self) -> CleanupService:
        if self._cleanup is None:
            self._cleanup = CleanupService(db_path=self.db_path)
        return self._cleanup

    @property
    def push(self) -> PushService:
        if self._push is None:
            self._push = PushService(db_path=self.db_path)
        return self._push

    @property
    def backfill(self) -> BackfillService:
        if self._backfill is None:
            self._backfill = BackfillService(db_path=self.db_path)
        return self._backfill

    @property
    def stats(self) -> StatsService:
        if self._stats is None:
            self._stats = StatsService(db_path=self.db_path)
        return self._stats
