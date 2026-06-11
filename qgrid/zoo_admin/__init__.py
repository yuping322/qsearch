"""QuantGPT alpha_zoo.db unified ingestion + post-ingestion analysis.

Public surface:
  - ZooAdmin  (facade in core.py)
  - IngestService, AnalyzeService, PartitionService, CleanupService,
    PushService, BackfillService, StatsService

CLI entry:
  python -m qgrid.zoo_admin <subcommand> [args]

The legacy scripts in `scripts/` are kept as thin 5-line wrappers that
delegate here, preserving every CLI flag and behavior. New callers should
use this module directly.
"""
from qgrid.zoo_admin.analyze import AnalyzeService
from qgrid.zoo_admin.backfill import BackfillService
from qgrid.zoo_admin.cleanup import CleanupService
from qgrid.zoo_admin.core import StatsService, ZooAdmin
from qgrid.zoo_admin.ingest import IngestService
from qgrid.zoo_admin.partition import PartitionService
from qgrid.zoo_admin.push import PushService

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
