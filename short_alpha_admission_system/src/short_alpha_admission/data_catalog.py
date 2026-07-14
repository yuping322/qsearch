from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import pyarrow.parquet as pq

from .cards import StrategyCard


@dataclass(frozen=True)
class SourceSnapshot:
    logical_name: str
    paths: tuple[str, ...]
    file_count: int
    byte_count: int
    date_min: str | None
    date_max: str | None
    fingerprint: str
    status: str
    issues: tuple[str, ...]
    known_at_policy: str | None
    unit_contract: str | None


def _file_fingerprint(paths: list[Path]) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    for path in paths:
        stat = path.stat()
        total += stat.st_size
        digest.update(str(path).encode())
        digest.update(str(stat.st_size).encode())
        digest.update(str(stat.st_mtime_ns).encode())
    return total, digest.hexdigest()


def _date_range(paths: list[Path]) -> tuple[str | None, str | None]:
    values: list[pd.Timestamp] = []
    for path in paths:
        try:
            parquet = pq.ParquetFile(path)
            names = parquet.schema.names
            date_col = next((col for col in ("trade_date", "date", "上榜日") if col in names), None)
            if date_col is None:
                continue
            index = names.index(date_col)
            for group_index in range(parquet.metadata.num_row_groups):
                stats = parquet.metadata.row_group(group_index).column(index).statistics
                if stats is not None and stats.has_min_max:
                    values.extend(pd.to_datetime([stats.min, stats.max], errors="coerce").dropna().tolist())
        except Exception:
            continue
    if not values:
        return None, None
    values = pd.to_datetime(values)
    return str(values.min().date()), str(values.max().date())


def _paths_for_source(root: Path, logical_name: str) -> list[Path]:
    data = root / "data"
    mapping = {
        "stock_daily": [data / "stocks"],
        "benchmark_csi1000": [data / "benchmark" / "benchmark_csi1000.parquet"],
        "daily_basic": [data / "tushare" / "daily_basic"],
        "daily_basic.turnover_rate_f": [data / "tushare" / "daily_basic"],
        "stk_limit": [data / "tushare" / "stk_limit"],
        "moneyflow": [data / "tushare" / "moneyflow"],
        "lhb_detail_summary": [data / "tushare" / "lhb_detail" / "lhb_detail_full.parquet", data / "lhb_full.parquet"],
        "industry_pit.sw2021_membership_daily": [data / "industry_pit" / "sw2021_membership_daily.parquet"],
        "option_pcr": [data / "cross_asset" / "option_pcr.parquet", data / "option" / "option_pcr.parquet", data / "options" / "option_pcr.parquet"],
        "e5c_factor_cache": [root.parent / "analysis_v2" / "data_cache" / "factors"],
        "stock_basic": [data / "tushare" / "stock_basic"],
    }
    matches: list[Path] = []
    for candidate in mapping.get(logical_name, []):
        if candidate.is_file():
            matches.append(candidate)
        elif candidate.is_dir():
            matches.extend(sorted(candidate.rglob("*.parquet")))
    return matches


def _missing_required_columns(paths: list[Path], logical_name: str) -> list[str]:
    expected = {
        "stock_daily": {"trade_date", "close"},
        "benchmark_csi1000": {"trade_date", "close", "daily_return"},
        "daily_basic": {"trade_date"},
        "daily_basic.turnover_rate_f": {"trade_date", "turnover_rate_f"},
        "stk_limit": {"trade_date"},
        "moneyflow": {"trade_date"},
        "lhb_detail_summary": {"上榜日", "代码"},
        "industry_pit.sw2021_membership_daily": {"trade_date"},
        "option_pcr": {"trade_date", "pcr_volume"},
    }.get(logical_name)
    if not expected or not paths:
        return []
    try:
        columns = set(pq.ParquetFile(paths[0]).schema.names)
    except Exception:
        return [f"schema_unreadable:{paths[0].name}"]
    if logical_name == "daily_basic.turnover_rate_f" and ("turnover_rate_f" in columns or "turnover_rate" in columns):
        expected = expected - {"turnover_rate_f"}
    return [f"missing_column:{column}" for column in sorted(expected - columns)]


def snapshot_sources(root: Path, cards: Iterable[StrategyCard], start: str, end: str | None) -> list[SourceSnapshot]:
    source_specs: dict[str, dict[str, object]] = {}
    for card in cards:
        for spec in card.data_sources:
            name = str(spec.get("logical_name", ""))
            if name:
                source_specs[name] = spec
    snapshots: list[SourceSnapshot] = []
    for name, spec in sorted(source_specs.items()):
        paths = _paths_for_source(root, name)
        size, fingerprint = _file_fingerprint(paths) if paths else (0, "missing")
        date_min, date_max = _date_range(paths) if paths else (None, None)
        issues: list[str] = []
        status = "PASS"
        schema_issues = _missing_required_columns(paths, name)
        if schema_issues:
            status, issues = "BLOCK", schema_issues
        if not paths:
            status, issues = "BLOCK", ["source_missing"]
        elif status == "PASS" and date_max and end and date_max < start:
            status, issues = "BLOCK", ["source_ends_before_run"]
        elif status == "PASS" and end and date_min and date_min > end:
            status, issues = "BLOCK", ["source_starts_after_run"]
        elif status == "PASS" and date_min and date_min > start:
            status, issues = "WARN", ["source_starts_after_run_start"]
        elif status == "PASS" and end and date_max and date_max < end:
            status, issues = "WARN", ["source_ends_before_run_end"]
        known_at = spec.get("known_at")
        if "assumed" in str(known_at) or name in {"lhb_detail_summary", "option_pcr"}:
            status = "WARN" if status == "PASS" else status
            issues.append("source_publish_time_assumed")
        unit = spec.get("unit") or ("moneyflow_source_units_pending_audit" if name == "moneyflow" else None)
        snapshots.append(SourceSnapshot(
            logical_name=name, paths=tuple(str(p) for p in paths), file_count=len(paths),
            byte_count=size, date_min=date_min, date_max=date_max, fingerprint=fingerprint,
            status=status, issues=tuple(sorted(set(issues))), known_at_policy=str(known_at) if known_at else None,
            unit_contract=str(unit) if unit else None,
        ))
    return snapshots


def snapshot_json(snapshots: Iterable[SourceSnapshot]) -> dict[str, object]:
    rows = [asdict(item) for item in snapshots]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()
    return {"schema_version": "data_snapshot/1.0", "snapshot_sha256": digest, "sources": rows}
