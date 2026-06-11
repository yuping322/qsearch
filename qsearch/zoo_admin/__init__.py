"""QuantGPT alpha_zoo.db unified ingestion + post-ingestion analysis.

Public surface:
  - ZooAdmin  (facade in core.py)
  - IngestService, AnalyzeService, PartitionService, CleanupService,
    PushService, BackfillService, StatsService

CLI entry:
  python -m qsearch.zoo_admin <subcommand> [args]

The legacy scripts in `scripts/` are kept as thin 5-line wrappers that
delegate here, preserving every CLI flag and behavior. New callers should
use this module directly.
"""
from qsearch.zoo_admin.analyze import AnalyzeService
from qsearch.zoo_admin.backfill import BackfillService
from qsearch.zoo_admin.cleanup import CleanupService
from qsearch.zoo_admin.core import StatsService, ZooAdmin
from qsearch.zoo_admin.ingest import IngestService
from qsearch.zoo_admin.partition import PartitionService
from qsearch.zoo_admin.push import PushService

__all__ = [
    "ZooAdmin",
    "StatsService",
    "IngestService",
    "AnalyzeService",
    "PartitionService",
    "CleanupService",
    "PushService",
    "BackfillService",
]
