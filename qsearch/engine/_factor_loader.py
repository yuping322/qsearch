"""Factor loading utilities from alpha_zoo DB.

Lifts the query_factors / load_pool_factors logic from scripts/bt_v17
and scripts/backtest_v11_unified into reusable qgrid.engine primitives.

Design contract:
    1. `query_factors()` queries alpha_zoo.db directly (no quantgpt
       dependency) and returns a list of normalized factor dicts.
    2. `load_pool_factors()` is a higher-level wrapper that adds
       family-based filtering and cross-pool IC enrichment.
    3. Both functions are pure SQLite → Python list conversions.
       No side effects, no global state.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from qsearch.engine._factor_family import classify_fields

logger = logging.getLogger(__name__)


@dataclass
class FactorRecord:
    """A normalized factor record returned by the loader.

    Attributes match the columns most frequently used by backtest
    scripts so callers can drop-in replace their hand-rolled dicts.
    """

    expression: str
    normalized_expr: str
    sharpe: float
    rank_ic: float
    ic_ir: float
    turnover: float
    fields: set[str]
    families: set[str]
    operator_family: str
    stock_pool: str
    metric_path: str
    n_dates_evaluated: int
    source: str
    # Optional extras (may be NaN / missing)
    max_drawdown: Optional[float] = None
    annual_return: Optional[float] = None
    oos_rank_ic: Optional[float] = None
    oos_ic_ir: Optional[float] = None
    calibrated_ic: Optional[float] = None
    calibrated_ir: Optional[float] = None
    cross_pool_ic: Optional[str] = None
    cross_pool_score: Optional[float] = None
    wq_sharpe: Optional[float] = None
    wq_fitness: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a flat dict (for JSON serialization / logging)."""
        return {
            "expression": self.expression,
            "sharpe": self.sharpe,
            "rank_ic": self.rank_ic,
            "ic_ir": self.ic_ir,
            "turnover": self.turnover,
            "fields": sorted(self.fields),
            "families": sorted(self.families),
            "operator_family": self.operator_family,
            "stock_pool": self.stock_pool,
            "metric_path": self.metric_path,
            "n_dates": self.n_dates_evaluated,
            "source": self.source,
        }


# ── Default DB path resolution ──────────────────────────────────────


def _resolve_db_path(db_path: str | Path | None) -> Path:
    """Return an absolute Path for the DB.

    If ``db_path`` is None, tries (in order):
        1. ``./alpha_zoo.db``
        2. ``./data/alpha_zoo.db``
    """
    if db_path is not None:
        return Path(db_path).resolve()
    candidates = [Path("alpha_zoo.db"), Path("data") / "alpha_zoo.db"]
    for c in candidates:
        if c.exists():
            return c.resolve()
    # Fallback to first candidate (will raise FileNotFoundError later)
    return candidates[0].resolve()


# ── Core query primitive ────────────────────────────────────────────


def query_factors(
    db_path: str | Path | None = None,
    *,
    stock_pool: Optional[str] = None,
    min_rank_ic: float = 0.0,
    min_sharpe: float = 0.0,
    min_n_dates: int = 0,
    metric_paths: tuple[str, ...] = ("full", "final"),
    sources: Optional[list[str]] = None,
    operator_family: Optional[str] = None,
    max_results: int = 150,
    sort_by: str = "composite",
) -> list[FactorRecord]:
    """Query alpha_zoo.db and return a list of FactorRecords.

    Args:
        db_path: Path to the SQLite DB. If None, auto-resolves.
        stock_pool: Filter by pool name (e.g. "csi500").
        min_rank_ic: Minimum |rank_ic| (absolute value). Default 0
                     = no IC filter.
        min_sharpe: Minimum |sharpe|. Default 0 = no Sharpe filter.
        min_n_dates: Minimum ``n_dates_evaluated``. Default 0.
        metric_paths: Tuple of metric_path values to include.
                      Default ("full", "final").
        sources: Optional list of source strings to include.
        operator_family: Optional exact-match filter on operator_family.
        max_results: Max rows to return. Default 150.
        sort_by: Sorting key. "composite" = |sharpe|·|rank_ic|
                 (default), "sharpe", "rank_ic", "ic_ir".

    Returns:
        List of FactorRecord, sorted by ``sort_by`` descending.

    Raises:
        FileNotFoundError: If the DB does not exist.
        sqlite3.Error: On DB query errors.
    """
    db = _resolve_db_path(db_path)
    if not db.exists():
        raise FileNotFoundError(f"alpha_zoo DB not found: {db}")

    # Build WHERE clause dynamically
    conditions: list[str] = []
    params: list[Any] = []

    if stock_pool is not None:
        conditions.append("stock_pool = ?")
        params.append(stock_pool)
    if metric_paths:
        placeholders = ", ".join("?" for _ in metric_paths)
        conditions.append(f"metric_path IN ({placeholders})")
        params.extend(metric_paths)
    if min_rank_ic > 0:
        conditions.append("ABS(rank_ic) >= ?")
        params.append(min_rank_ic)
    if min_sharpe > 0:
        conditions.append("ABS(sharpe) >= ?")
        params.append(min_sharpe)
    if min_n_dates > 0:
        conditions.append("n_dates_evaluated >= ?")
        params.append(min_n_dates)
    if sources:
        placeholders = ", ".join("?" for _ in sources)
        conditions.append(f"source IN ({placeholders})")
        params.extend(sources)
    if operator_family is not None:
        conditions.append("operator_family = ?")
        params.append(operator_family)

    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Sorting
    sort_map = {
        "composite": "ABS(sharpe) * ABS(rank_ic) DESC",
        "sharpe": "ABS(sharpe) DESC",
        "rank_ic": "ABS(rank_ic) DESC",
        "ic_ir": "ABS(ic_ir) DESC",
    }
    order_by = sort_map.get(sort_by, sort_map["composite"])

    sql = f"""
        SELECT
            expression,
            normalized_expr,
            sharpe,
            rank_ic,
            ic_ir,
            turnover,
            fields,
            operator_family,
            stock_pool,
            metric_path,
            n_dates_evaluated,
            source,
            max_drawdown,
            annual_return,
            oos_rank_ic,
            oos_ic_ir,
            calibrated_ic,
            calibrated_ir,
            cross_pool_ic,
            cross_pool_score,
            wq_sharpe,
            wq_fitness
        FROM alpha_zoo
        WHERE {where_clause}
        ORDER BY {order_by}
        LIMIT ?
    """
    params.append(max_results)

    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    cur = conn.execute(sql, params)
    rows = cur.fetchall()
    conn.close()

    records: list[FactorRecord] = []
    seen_norm: set[str] = set()

    for r in rows:
        norm = (r["normalized_expr"] or "").replace(" ", "").lower()[:80]
        if norm in seen_norm:
            continue
        seen_norm.add(norm)

        # Parse fields JSON or comma-separated string
        raw_fields = r["fields"] or "[]"
        try:
            field_list: list[str] = json.loads(raw_fields)
        except json.JSONDecodeError:
            field_list = [f.strip('"[] \'') for f in raw_fields.split(",") if f.strip()]

        fields_set = set(field_list)
        families = classify_fields(fields_set)

        def _f(col: str, _r=r) -> float:
            v = _r[col]
            if v is None:
                return 0.0
            try:
                return float(v)
            except (ValueError, TypeError):
                return 0.0

        def _f_opt(col: str, _r=r) -> Optional[float]:
            v = _r[col]
            if v is None:
                return None
            try:
                return float(v)
            except (ValueError, TypeError):
                return None

        records.append(
            FactorRecord(
                expression=r["expression"] or "",
                normalized_expr=r["normalized_expr"] or "",
                sharpe=_f("sharpe"),
                rank_ic=_f("rank_ic"),
                ic_ir=_f("ic_ir"),
                turnover=_f("turnover"),
                fields=fields_set,
                families=families,
                operator_family=r["operator_family"] or "",
                stock_pool=r["stock_pool"] or "",
                metric_path=r["metric_path"] or "",
                n_dates_evaluated=int(r["n_dates_evaluated"] or 0),
                source=r["source"] or "",
                max_drawdown=_f_opt("max_drawdown"),
                annual_return=_f_opt("annual_return"),
                oos_rank_ic=_f_opt("oos_rank_ic"),
                oos_ic_ir=_f_opt("oos_ic_ir"),
                calibrated_ic=_f_opt("calibrated_ic"),
                calibrated_ir=_f_opt("calibrated_ir"),
                cross_pool_ic=r["cross_pool_ic"] or None,
                cross_pool_score=_f_opt("cross_pool_score"),
                wq_sharpe=_f_opt("wq_sharpe"),
                wq_fitness=_f_opt("wq_fitness"),
            )
        )

    return records


# ── Higher-level pool loader ────────────────────────────────────────


def load_pool_factors(
    stock_pool: str,
    db_path: str | Path | None = None,
    *,
    max_count: int = 20,
    min_rank_ic: float = 0.02,
    min_sharpe: float = 0.8,
    min_n_dates: int = 100,
    max_turnover: float = 0.70,
    metric_paths: tuple[str, ...] = ("full", "final"),
    require_fields: bool = True,
) -> list[FactorRecord]:
    """Load the top-N factors for a specific pool, with sensible defaults.

    This is the high-level wrapper that backtest scripts typically
    call. It applies the common gate thresholds (IC, Sharpe, turnover,
    n_dates) and returns the best ``max_count`` factors sorted by
    composite score.

    Args:
        stock_pool: Pool name (e.g. "csi500", "sz50").
        db_path: Path to alpha_zoo.db. Auto-resolved if None.
        max_count: Max factors to return. Default 20.
        min_rank_ic: Minimum |rank_ic|. Default 0.02.
        min_sharpe: Minimum |sharpe|. Default 0.8.
        min_n_dates: Minimum ``n_dates_evaluated``. Default 100.
        max_turnover: Maximum turnover (exclude high-turnover factors).
                      Default 0.70.
        metric_paths: Which metric_path values to accept.
                      Default ("full", "final").
        require_fields: If True, skip factors with empty field sets.
                        Default True.

    Returns:
        List of FactorRecord, sorted by composite score descending.
    """
    records = query_factors(
        db_path=db_path,
        stock_pool=stock_pool,
        min_rank_ic=min_rank_ic,
        min_sharpe=min_sharpe,
        min_n_dates=min_n_dates,
        metric_paths=metric_paths,
        max_results=max_count * 3,  # over-fetch then filter
        sort_by="composite",
    )

    # Post-filter: turnover cap + field requirement
    filtered: list[FactorRecord] = []
    for rec in records:
        if rec.turnover > max_turnover:
            continue
        if require_fields and not rec.fields:
            continue
        filtered.append(rec)

    return filtered[:max_count]
