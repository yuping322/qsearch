"""Field backfill: calibrated_ic/ir, cross-pool v3, WQ metrics.

Consolidates:
  - scripts/backfill_calibrated_ic.py  → BackfillService.calibrated_ic()
  - scripts/backfill_cross_pool_v3.py  → BackfillService.cross_pool_v3()
  - scripts/wq_recompute_ab.py  → BackfillService.wq_metrics()
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from qsearch.zoo_admin._db import open_db

logger = logging.getLogger(__name__)

DEFAULT_DB = "alpha_zoo.db"
DEFAULT_BACKFILL_V3_DB = str(Path("data") / "alpha_zoo.db")
CURSOR_PATH = Path("scripts") / ".backfill_v3.cursor"


# ═══════════════════════════════════════════════════════════════════════
# 1. Calibrated IC/IR backfill
# ═══════════════════════════════════════════════════════════════════════


def _backfill_calibrated_ic(db_path: str, dry_run: bool = False) -> dict:
    """Compute calibrated_ic / calibrated_ir for rows missing them.

    Uses qsearch.core.calibration (SSOT) for the actual translation.
    """
    from qsearch.core.calibration import calibrate_ic, calibrate_ir

    with open_db(db_path, mode="ro") as conn:
        existing = {row[1] for row in conn.execute("PRAGMA table_info(alpha_zoo)").fetchall()}

    need_cols = []
    for col, dtype in (("calibrated_ic", "REAL DEFAULT 0.0"),
                       ("calibrated_ir", "REAL DEFAULT 0.0")):
        if col not in existing:
            need_cols.append((col, dtype))

    conn = sqlite3.connect(f"file:{db_path}?mode=rw", uri=True)
    try:
        cur = conn.cursor()
        for col, dtype in need_cols:
            if not dry_run:
                cur.execute(f"ALTER TABLE alpha_zoo ADD COLUMN {col} {dtype}")
            logger.info("[schema] would add column %s %s (dry_run=%s)", col, dtype, dry_run)

        n_total = cur.execute("SELECT COUNT(*) FROM alpha_zoo").fetchone()[0]
        n_missing = cur.execute(
            "SELECT COUNT(*) FROM alpha_zoo "
            "WHERE calibrated_ic IS NULL OR calibrated_ic = 0.0"
        ).fetchone()[0]
        logger.info("Total rows: %d, needing backfill: %d", n_total, n_missing)

        if dry_run or n_missing == 0:
            return {"n_total": n_total, "n_missing": n_missing, "updated": 0, "dry_run": dry_run}

        rows = cur.execute(
            "SELECT id, rank_ic, ic_ir, calibrated_ic, calibrated_ir FROM alpha_zoo"
        ).fetchall()
        updated = 0
        for rid, ric, iir, cur_cic, cur_cir in rows:
            new_cic = calibrate_ic(ric)
            new_cir = calibrate_ir(iir)
            if (cur_cic or 0.0) != new_cic or (cur_cir or 0.0) != new_cir:
                cur.execute(
                    "UPDATE alpha_zoo SET calibrated_ic = ?, calibrated_ir = ? WHERE id = ?",
                    (new_cic, new_cir, rid),
                )
                updated += 1
        conn.commit()
        return {"n_total": n_total, "n_missing": n_missing, "updated": updated, "dry_run": False}
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════════════
# 2. Cross-pool v3 backfill
# ═══════════════════════════════════════════════════════════════════════


def _ensure_cross_pool_columns(conn: sqlite3.Connection) -> None:
    existing = {row[1] for row in conn.execute("PRAGMA table_info(alpha_zoo)").fetchall()}
    new_cols = [
        ("wq_cross_results", "TEXT DEFAULT ''"),
        ("cross_pool_ic", "TEXT DEFAULT ''"),
        ("cross_pool_score", "REAL DEFAULT 0.0"),
        ("cross_pool_pass", "INTEGER DEFAULT 0"),
    ]
    for col, dtype in new_cols:
        if col not in existing:
            conn.execute(f"ALTER TABLE alpha_zoo ADD COLUMN {col} {dtype}")
    conn.commit()


def _read_cursor() -> str:
    if CURSOR_PATH.exists():
        return CURSOR_PATH.read_text().strip()
    return ""


def _write_cursor(last_id: str) -> None:
    CURSOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    CURSOR_PATH.write_text(last_id)


def _read_targets(conn: sqlite3.Connection, include_already: bool, limit: int) -> list[dict]:
    where = "" if include_already else "WHERE wq_cross_results IS NULL OR wq_cross_results = ''"
    q = f"SELECT id, expression, stock_pool, horizon FROM alpha_zoo {where} ORDER BY stock_pool, id"
    cur = conn.execute(q)
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    if limit > 0:
        rows = rows[:limit]
    return rows


def _backfill_cross_pool_v3(
    db_path: str = DEFAULT_BACKFILL_V3_DB,
    pools: list[str] | None = None,
    limit: int = 0,
    workers: int = 4,
    include_already: bool = False,
    dry_run: bool = False,
) -> dict:
    """Backfill wq_cross_results, cross_pool_ic, cross_pool_score, cross_pool_pass."""
    from qsearch.wq.validate import CROSS_POOLS, evaluate_factor_cross_pool_v3, load_data

    conn = sqlite3.connect(f"file:{db_path}?mode=rw", uri=True)
    try:
        _ensure_cross_pool_columns(conn)
        targets = _read_targets(conn, include_already, limit)
        if pools:
            targets = [t for t in targets if t["stock_pool"] in pools]

        logger.info("Backfill cross-pool v3: %d targets (include_already=%s, dry_run=%s)",
                    len(targets), include_already, dry_run)

        if dry_run:
            return {"n_targets": len(targets), "dry_run": True}

        if not targets:
            return {"n_targets": 0, "n_done": 0, "n_err": 0, "dry_run": False}

        # 一次性把全部 targets 作为一个 batch 喂给 batch API.
        # wrapper 内部按 cross_pool 串行加载 data (4 pool × 1 load = 4 loads),
        # 每个 pool 内 4 worker 并行评估所有 factors.
        factors = [
            {"id": t["id"], "expression": t["expression"],
             "stock_pool": t["stock_pool"], "horizon": t["horizon"]}
            for t in targets
        ]
        try:
            results = evaluate_factor_cross_pool_v3(
                factors=factors,
                pools=pools or CROSS_POOLS,
                workers=workers,
            )
        except Exception as e:
            logger.error("evaluate_factor_cross_pool_v3 failed: %s", e)
            return {"n_targets": len(targets), "n_done": 0, "n_err": len(targets), "dry_run": False}

        # 写回 DB (单连接事务, COALESCE 不覆盖已有值)
        cur = conn.cursor()
        n_done = 0
        n_err = 0
        for fid, r in results.items():
            try:
                cur.execute("""
                    UPDATE alpha_zoo
                    SET wq_cross_results = COALESCE(NULLIF(?, ''), wq_cross_results),
                        cross_pool_ic    = COALESCE(NULLIF(?, ''), cross_pool_ic),
                        cross_pool_score = COALESCE(?, cross_pool_score),
                        cross_pool_pass  = COALESCE(?, cross_pool_pass),
                        wq_submittable   = COALESCE(?, wq_submittable)
                    WHERE id = ?
                """, (
                    r.get("wq_cross_results", ""),
                    r.get("cross_pool_ic", ""),
                    r.get("cross_pool_score", 0.0),
                    r.get("cross_pool_pass", 0),
                    r.get("wq_submittable", 0),
                    fid,
                ))
                n_done += 1
            except Exception as e:
                logger.warning("ERR writing %s: %s", fid[:12], e)
                n_err += 1
        conn.commit()
        logger.info("Wrote %d factors to %s (err=%d)", n_done, db_path, n_err)
        return {"n_targets": len(targets), "n_done": n_done, "n_err": n_err, "dry_run": False}
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════════════
# 3. WQ recompute for A/B-grade factors
# ═══════════════════════════════════════════════════════════════════════


def _get_ab_factors(db_path: str, threshold: float = 0.60) -> list[dict]:
    """A/B grade factors (aggregate_score >= 0.60, excl all_a)."""
    conn = sqlite3.connect(db_path)
    query = """
        SELECT id, expression, stock_pool, horizon,
            ROUND(rank_ic, 4) as rank_ic,
            ROUND(sharpe, 2) as alpha_sharpe,
            ROUND(turnover, 4) as alpha_turnover,
            ROUND(ic_ir, 4) as ic_ir,
            ROUND((0.35*percentile_effectiveness
                 + 0.25*percentile_stability
                 + 0.20*percentile_turnover
                 + 0.10*percentile_diversity
                 + 0.10*(1.0 - COALESCE(llm_overfitting_score,0)/100.0)), 4) as agg_score
        FROM alpha_zoo
        WHERE stock_pool != 'all_a'
          AND metric_path = 'full'
          AND rank_ic IS NOT NULL
          AND (0.35*percentile_effectiveness
             + 0.25*percentile_stability
             + 0.20*percentile_turnover
             + 0.10*percentile_diversity
             + 0.10*(1.0 - COALESCE(llm_overfitting_score,0)/100.0)) >= ?
        ORDER BY agg_score DESC, stock_pool, id
    """
    factors = pd.read_sql(query, conn, params=(threshold,)).to_dict("records")
    conn.close()
    return factors


def _eval_one_factor(factor: dict, df: pd.DataFrame, all_dates: list) -> dict:
    from qsearch.services.expression import parse_expression
    from qsearch.wq.simulate import wq_simulate
    from qsearch.wq.validate import build_work_df

    factor_id = factor["id"]
    expr = factor["expression"]
    horizon = factor["horizon"]
    pool = factor["stock_pool"]

    try:
        fn = parse_expression(expr)
        fv = fn(df)
        work_df = build_work_df(df, fv)
        rebal_dates = all_dates[::horizon]
        wq = wq_simulate(work_df, list(rebal_dates))
    except Exception as e:
        wq = {
            "wq_sharpe": 0.0, "wq_turnover": 0.0, "wq_returns": 0.0,
            "wq_fitness": 0.0, "wq_max_weight": 0.0,
            "wq_rating": "Error", "margin_bps": 0.0,
            "submittable": False, "sub_universe": {}, "wq_is_tests": {},
            "error": str(e),
        }
    return wq


def _write_wq_results(results: list[dict], db_path: str) -> int:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(alpha_zoo)")
    existing = {row[1] for row in cur.fetchall()}
    new_cols = [
        "wq_status", "wq_sharpe", "wq_fitness", "wq_turnover",
        "wq_returns", "wq_max_weight", "wq_rating", "wq_submittable",
        "wq_best_pool", "wq_best_sharpe", "wq_best_fitness",
        "wq_best_mode", "wq_flipped", "wq_cross_results",
    ]
    for col in new_cols:
        if col not in existing:
            try:
                cur.execute(f"ALTER TABLE alpha_zoo ADD COLUMN {col} TEXT")
            except Exception:
                pass

    n = 0
    for r in results:
        status = json.dumps({
            "wq_sharpe": r.get("wq_sharpe"),
            "wq_fitness": r.get("wq_fitness"),
            "wq_turnover": r.get("wq_turnover"),
            "wq_returns": r.get("wq_returns"),
            "wq_max_weight": r.get("wq_max_weight"),
            "wq_rating": r.get("wq_rating"),
            "submittable": r.get("submittable"),
            "wq_is_tests": r.get("wq_is_tests"),
            "sub_universe": r.get("sub_universe"),
            "error": r.get("error", ""),
        })
        cur.execute("""
            UPDATE alpha_zoo
            SET wq_status=?, wq_sharpe=?, wq_fitness=?, wq_turnover=?,
                wq_returns=?, wq_max_weight=?, wq_rating=?, wq_submittable=?
            WHERE id=?
        """, (
            status,
            r.get("wq_sharpe", 0.0),
            r.get("wq_fitness", 0.0),
            r.get("wq_turnover", 0.0),
            r.get("wq_returns", 0.0),
            r.get("wq_max_weight", 0.0),
            r.get("wq_rating", ""),
            1 if r.get("submittable") else 0,
            r["id"],
        ))
        n += 1
    conn.commit()
    conn.close()
    return n


def _backfill_wq_metrics(
    db_path: str = DEFAULT_DB,
    threshold: float = 0.60,
    limit: int = 0,
    start: str = "2023-01-01",
    end: str = "2025-12-31",
    dry_run: bool = False,
) -> dict:
    """R13 Item 4: WQ recompute for A+B grade factors (excl all_a)."""
    from qsearch.wq.validate import load_data

    db_path = str(Path(db_path).resolve())
    factors = _get_ab_factors(db_path, threshold=threshold)
    if limit > 0:
        factors = factors[:limit]
    if not factors:
        return {"n_total": 0, "n_submittable": 0, "n_errored": 0, "dry_run": dry_run}

    by_grade = Counter("A" if f["agg_score"] >= 0.80 else "B" for f in factors)
    logger.info("Loaded %d A/B-grade factors from %s (A=%d, B=%d)",
                len(factors), Path(db_path).name, by_grade["A"], by_grade["B"])

    pool_groups: dict[str, list[dict]] = defaultdict(list)
    for f in factors:
        pool_groups[f["stock_pool"]].append(f)

    all_results: list[dict] = []
    n_err = 0
    for pool in sorted(pool_groups):
        pool_fs = pool_groups[pool]
        try:
            df = load_data(pool, start, end)
        except Exception as e:
            logger.warning("SKIP %s: %s", pool, e)
            for f in pool_fs:
                all_results.append({"id": f["id"], "stock_pool": pool, "error": str(e)})
            n_err += len(pool_fs)
            continue
        all_dates = sorted(df["trade_date"].unique())
        for f_info in pool_fs:
            wq = _eval_one_factor(f_info, df, all_dates)
            all_results.append({"id": f_info["id"], "stock_pool": pool, **wq})
            if wq.get("error"):
                n_err += 1

    n_submittable = sum(1 for r in all_results if r.get("submittable"))
    if not dry_run and all_results:
        written = _write_wq_results(all_results, db_path)
        logger.info("Wrote %d WQ results to %s", written, db_path)
    return {
        "n_total": len(all_results),
        "n_submittable": n_submittable,
        "n_errored": n_err,
        "dry_run": dry_run,
    }


# ═══════════════════════════════════════════════════════════════════════
# Service class
# ═══════════════════════════════════════════════════════════════════════


class BackfillService:
    """Field backfill facade.

    Methods:
        calibrated_ic(db_path, dry_run)
        cross_pool_v3(db_path, pools, limit, workers, include_already, dry_run)
        wq_metrics(db_path, threshold, limit, start, end, dry_run)
    """

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or DEFAULT_DB

    def calibrated_ic(self, db_path: str | None = None, dry_run: bool = False) -> dict:
        return _backfill_calibrated_ic(db_path or self.db_path, dry_run=dry_run)

    def cross_pool_v3(
        self,
        db_path: str | None = None,
        pools: list[str] | None = None,
        limit: int = 0,
        workers: int = 4,
        include_already: bool = False,
        dry_run: bool = False,
    ) -> dict:
        return _backfill_cross_pool_v3(
            db_path=db_path or DEFAULT_BACKFILL_V3_DB,
            pools=pools, limit=limit, workers=workers,
            include_already=include_already, dry_run=dry_run,
        )

    def wq_metrics(
        self,
        db_path: str | None = None,
        threshold: float = 0.60,
        limit: int = 0,
        start: str = "2023-01-01",
        end: str = "2025-12-31",
        dry_run: bool = False,
    ) -> dict:
        return _backfill_wq_metrics(
            db_path=db_path or self.db_path,
            threshold=threshold, limit=limit, start=start, end=end, dry_run=dry_run,
        )


# ═══════════════════════════════════════════════════════════════════════
# CLI entry points
# ═══════════════════════════════════════════════════════════════════════


def cli_main_calibrated_ic(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill calibrated_ic / calibrated_ir")
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    svc = BackfillService(db_path=args.db)
    result = svc.calibrated_ic(dry_run=args.dry_run)
    logger.info("Result: %s", result)
    return 0


def cli_main_cross_pool_v3(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill cross-pool v3 validation")
    parser.add_argument("--db", default=DEFAULT_BACKFILL_V3_DB)
    parser.add_argument("--pools", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include-already-populated", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    svc = BackfillService(db_path=args.db)
    result = svc.cross_pool_v3(
        pools=args.pools, limit=args.limit, workers=args.workers,
        include_already=args.include_already_populated, dry_run=args.dry_run,
    )
    logger.info("Result: %s", result)
    return 0


def cli_main_wq_metrics(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WQ recompute for A/B grade factors")
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--write-db", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    svc = BackfillService(db_path=args.db)
    result = svc.wq_metrics(
        threshold=args.threshold, limit=args.limit,
        start=args.start, end=args.end, dry_run=not args.write_db,
    )
    logger.info("Result: %s", result)
    return 0
