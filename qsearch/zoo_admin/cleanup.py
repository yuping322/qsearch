"""Destructive DB cleanup: triple-negative (junk) + zombie hypothesis dedup.

Consolidates:
  - scripts/cleanup_alpha_zoo.py  → CleanupService.junk()  (alpha_zoo.db)
  - scripts/cleanup_zoo.py        → CleanupService.hypothesis()  (hypothesis_zoo.db)

All destructive operations go through the shared backup_db() helper
in qsearch.zoo_admin._db so the WAL-checkpoint + sidecar-cleanup
pattern is uniform across the project.
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qsearch.engine.zoo_stats import (
    TRIPLE_NEG_SQL,
    compute_db_stats,
)
from qsearch.zoo_admin._db import backup_db, open_db, vacuum

logger = logging.getLogger(__name__)

TRIPLE_NEG_LABEL = "rank_ic<0 AND sharpe<0 AND ic_ir<0 (三重负)"
DEFAULT_DB = "alpha_zoo.db"
BACKUP_DIR = "backups"


# ═══════════════════════════════════════════════════════════════════════
# Triple-negative cleanup (alpha_zoo.db)
# ═══════════════════════════════════════════════════════════════════════


def fetch_triple_negative_ids(cur: sqlite3.Cursor) -> list[str]:
    return [r[0] for r in cur.execute(
        f"SELECT id FROM alpha_zoo WHERE {TRIPLE_NEG_SQL}"
    ).fetchall()]


def print_report(stats: dict, *, label: str = "CLEANUP REPORT") -> None:
    print("=" * 70)
    print(f"{label}  (alpha_zoo.db)")
    print("=" * 70)

    s = stats
    pct = s["to_del"] * 100 / s["total"] if s["total"] else 0
    print(f"\n[1] 总体")
    print(f"  当前 total: {s['total']}")
    print(f"  拟删除 ({TRIPLE_NEG_LABEL}): {s['to_del']}  ({pct:.1f}%)")
    print(f"  拟保留: {s['to_keep']}")

    print(f"\n[2] 按 source x stock_pool 分布")
    print(f"  {'source':<14} {'stock_pool':<14} {'total':>6} {'to_del':>6} {'pct':>5} {'keep':>6}")
    print("  " + "-" * 58)
    for r in s["by_source_pool"]:
        p = r[3] * 100 / r[2] if r[2] else 0
        print(f"  {r[0]:<14} {r[1]:<14} {r[2]:>6} {r[3]:>6} {p:>4.0f}% {r[2] - r[3]:>6}")

    print(f"\n[3] 关键指标对比  (清理前 vs 清理后)")
    labels = ["avg_rank_ic", "avg_sharpe", "avg_ic_ir", "avg_ic_win_rate",
              "rank_ic>0 count", "sharpe>0 count", "P1+|rank_ic|>=0.01",
              "P2+|rank_ic|>=0.02", "sharpe>=1.0 count", "sharpe>=2.0 count"]
    print(f"  {'指标':<28} {'清理前':>14} {'清理后':>14} {'改善'}")
    print("  " + "-" * 70)
    for i, lab in enumerate(labels):
        b, a = s["agg_all"][i], s["agg_keep"][i]
        if isinstance(b, float):
            diff = f"{(a - b):+.4f}"
            print(f"  {lab:<28} {b:>14.4f} {a:>14.4f} {diff:>12}")
        else:
            diff = f"{(a - b):+d}"
            print(f"  {lab:<28} {b:>14} {a:>14} {diff:>12}")

    print(f"\n[4] P1 池影响  (|rank_ic|>=0.02, full eval)")
    print(f"  P1 当前: {s['p1_total']} | 其中三重负: {s['p1_junk']} | 删后 P1: {s['p1_total'] - s['p1_junk']}")

    print(f"\n[5] 推送候选池影响")
    print(f"  可推送候选: {s['push_total']} | 其中三重负: {s['push_junk']} | 删后: {s['push_total'] - s['push_junk']}")

    print(f"\n[6] subtree_index 引用检查")
    refs_distinct, refs_total = s["subtree_refs"]
    print(f"  拟删的 {s['to_del']} 个 entry 中:")
    print(f"    被 subtree_index 引用的 distinct entry: {refs_distinct}")
    print(f"    subtree_index 中指向这些 entry 的总行数: {refs_total}")

    print(f"\n[7] parent_id 关系  (哪些拟删因子是其他因子的 parent)")
    print(f"  拟删的 {s['to_del']} 个 entry 中，有子代因子的: {s['parents_with_child']}")
    if s["parents_with_child"] == 0:
        print(f"  → 删除不会破坏 alpha_zoo 表的 lineage")

    print(f"\n[8] 与云端 quant-gpt.com 对账")
    if s["cloud_inventory_path"]:
        print(f"  基准: {Path(s['cloud_inventory_path']).name} (云端 {s['cloud_total']} factors)")
        print(f"  本地三重负 {s['to_del']} 个 expression:")
        print(f"    与云端重叠: {s['cloud_overlap']}")
        print(f"    其中云端 active: {s['cloud_active_overlap']} (这些不该删!)")
        print(f"    其中云端 rejected: {s['cloud_rejected_overlap']} (确认无效)")
        if s["cloud_active_overlap"] == 0:
            print(f"  → 云端 0 冲突，清理安全")
        else:
            print(f"  ⚠️  存在云端 active 冲突！需要保留")
    else:
        print(f"  未找到 output/cloud_inventory_latest.json，跳过对账")

    print(f"\n[9] 拟删因子的创建时间分布")
    print(f"  最早: {s['time_earliest'] or 'N/A'}")
    print(f"  最晚: {s['time_latest'] or 'N/A'}")
    for k in sorted(s["time_by_month"]):
        print(f"    {k}: {s['time_by_month'][k]}")

    print(f"\n[10] 拟删样例 (前 15 条)")
    print(f"  {'id':<14} {'rank_ic':>9} {'sharpe':>8} {'ic_ir':>8} {'source':<14} {'pool':<10} expression")
    print("  " + "-" * 120)
    for r in s["samples"]:
        expr = r[6][:60] + "..." if len(r[6]) > 60 else r[6]
        print(f"  {r[0]:<14} {r[1]:>9.4f} {r[2]:>8.3f} {r[3]:>8.3f} {r[4]:<14} {r[5]:<10} {expr}")

    print(f"\n[11] 清理后最强 10 条 (按 |rank_ic|)")
    print(f"  {'rank_ic':>9} {'sharpe':>8} {'ic_ir':>8} {'source':<14} {'pool':<10} expression")
    print("  " + "-" * 120)
    for r in s["keep_top"]:
        expr = r[5][:60] + "..." if len(r[5]) > 60 else r[5]
        print(f"  {r[0]:>9.4f} {r[1]:>8.3f} {r[2]:>8.3f} {r[3]:<14} {r[4]:<10} {expr}")
    print()


def apply_triple_negative_cleanup(db_path: Path) -> dict:
    """Transaction: DELETE triple-negative + VACUUM. Returns stats.

    Calls backup_db() first (WAL checkpoint + sidecar cleanup + timestamped copy).
    """
    conn = sqlite3.connect(str(db_path), isolation_level=None, timeout=30.0)
    cur = conn.cursor()
    backup_path: Path | None = None
    try:
        ids = fetch_triple_negative_ids(cur)
        logger.info("拟删 %d 条", len(ids))

        backup_path = backup_db(db_path, backup_dir=BACKUP_DIR, prefix="alpha_zoo")

        cur.execute("BEGIN IMMEDIATE")
        try:
            cur.execute(f"DELETE FROM alpha_zoo WHERE {TRIPLE_NEG_SQL}")
            deleted = cur.rowcount
            cur.execute("COMMIT")
            logger.info("DELETE 完成: %d 行", deleted)
        except Exception:
            cur.execute("ROLLBACK")
            raise

        vacuum(conn)
        logger.info("VACUUM 完成")

        new_stats = compute_db_stats(cur)
    finally:
        conn.close()

    return {
        "deleted": deleted,
        "backup": str(backup_path) if backup_path else None,
        "after": new_stats,
    }


# ═══════════════════════════════════════════════════════════════════════
# Hypothesis cleanup (hypothesis_zoo.db)
# ═══════════════════════════════════════════════════════════════════════


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def cleanup_hypothesis(db_path: str = "hypothesis_zoo.db", dry_run: bool = False) -> dict:
    """Apply the hypothesis_zoo.db cleanup. Idempotent.

    Fixes:
      1. Zombie 'testing' rows: move to 'inconclusive'
      2. Duplicates (same statement+type): keep earliest, mark rest 'deprecated'
      3. Backfill empty prediction
      4. Backfill empty rationale
    """
    conn = sqlite3.connect(db_path, isolation_level=None, timeout=30.0)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    stats = {
        "zombie_testing": 0,
        "duplicates_merged": 0,
        "predictions_backfilled": 0,
        "rationales_backfilled": 0,
    }

    # 1. Zombie 'testing' rows
    testing_rows = cur.execute(
        "SELECT id, confidence FROM hypotheses WHERE status='testing'"
    ).fetchall()
    testing_ids = [r["id"] for r in testing_rows]
    if testing_ids:
        logger.info(
            "Found %d zombie 'testing' rows; moving → 'inconclusive'",
            len(testing_ids),
        )
        if not dry_run:
            now = _now_iso()
            cur.executemany(
                "UPDATE hypotheses SET status='inconclusive', updated_at=?, "
                "rationale = CASE WHEN rationale IS NULL OR TRIM(rationale)='' "
                "  THEN '[cleanup ' || ? || '] testing → inconclusive: no experiment completed' "
                "  ELSE rationale || ' | [cleanup ' || ? || '] testing → inconclusive: no experiment completed' "
                "END "
                "WHERE id=?",
                [(now, now, now, i) for i in testing_ids],
            )
            stats["zombie_testing"] = len(testing_ids)
            stats["rationales_backfilled"] += sum(
                1 for r in testing_rows if not (r["confidence"] and r["confidence"] > 0)
            )

    # 2. Dedup
    dups = cur.execute(
        """
        SELECT statement, hypothesis_type, COUNT(*) AS cnt,
               MIN(created_at) AS earliest,
               GROUP_CONCAT(id, '|') AS ids
        FROM hypotheses
        WHERE status != 'deprecated'
        GROUP BY statement, hypothesis_type
        HAVING cnt > 1
        """
    ).fetchall()
    total_merged = 0
    for d in dups:
        ids = d["ids"].split("|")
        rows = cur.execute(
            f"SELECT id, created_at FROM hypotheses WHERE id IN ({','.join('?'*len(ids))}) "
            f"ORDER BY created_at",
            ids,
        ).fetchall()
        winner = rows[0]["id"]
        losers = [r["id"] for r in rows[1:]]
        logger.info(
            "Dup cluster: stmt='%s' type=%s count=%d — keeping %s, deprecating %s",
            d["statement"][:50], d["hypothesis_type"], d["cnt"],
            winner, ",".join(losers),
        )
        if not dry_run:
            now = _now_iso()
            for lid in losers:
                cur.execute(
                    "UPDATE hypotheses SET status='deprecated', updated_at=?, "
                    "rationale = CASE WHEN rationale IS NULL OR TRIM(rationale)='' "
                    "  THEN '[cleanup ' || ? || '] deprecated as duplicate of ' || ? "
                    "  ELSE rationale || ' | [cleanup ' || ? || '] deprecated as duplicate of ' || ? "
                    "END "
                    "WHERE id=?",
                    (now, now, winner, now, winner, lid),
                )
            total_merged += len(losers)
    stats["duplicates_merged"] = total_merged

    # 3. Backfill empty prediction
    empty_pred = cur.execute(
        "SELECT id, status FROM hypotheses "
        "WHERE prediction IS NULL OR TRIM(prediction)='' "
        "AND status != 'deprecated'"
    ).fetchall()
    if empty_pred:
        logger.info("Backfilling %d empty prediction fields", len(empty_pred))
        if not dry_run:
            now = _now_iso()
            for r in empty_pred:
                if r["status"] == "confirmed":
                    pred = "Expected: rank_ic ≥ 0.04, IC_IR ≥ 0.5 (CONFIRMED in prior run)"
                elif r["status"] == "refuted":
                    pred = "Expected: rank_ic ≥ 0.02 (REFUTED — no signal observed)"
                elif r["status"] == "inconclusive":
                    pred = "Expected: rank_ic ≥ 0.02, IC_IR ≥ 0.3 (INCONCLUSIVE — needs re-run)"
                else:
                    pred = "Expected: rank_ic ≥ 0.02, IC_IR ≥ 0.3 (default gate)"
                cur.execute(
                    "UPDATE hypotheses SET prediction=?, updated_at=? WHERE id=?",
                    (pred, now, r["id"]),
                )
            stats["predictions_backfilled"] = len(empty_pred)

    # 4. Backfill empty rationale
    empty_rat = cur.execute(
        "SELECT id, status FROM hypotheses "
        "WHERE rationale IS NULL OR TRIM(rationale)='' "
        "AND status != 'deprecated'"
    ).fetchall()
    if empty_rat:
        logger.info("Backfilling %d empty rationale fields", len(empty_rat))
        if not dry_run:
            now = _now_iso()
            for r in empty_rat:
                rat = (
                    f"[cleanup {now}] Rationale backfill: row was inserted "
                    f"with no rationale. Status={r['status']}. "
                    f"See status field for verdict."
                )
                cur.execute(
                    "UPDATE hypotheses SET rationale=?, updated_at=? WHERE id=?",
                    (rat, now, r["id"]),
                )
            stats["rationales_backfilled"] += len(empty_rat)

    conn.close()
    return stats


# ═══════════════════════════════════════════════════════════════════════
# Service class
# ═══════════════════════════════════════════════════════════════════════


class CleanupService:
    """Destructive DB cleanup facade.

    Methods:
        junk(target="triple_negative"|"all", dry_run=True, db_path=...)
            → triple-negative removal (uses compute_db_stats + apply)
        hypothesis(dry_run=True, db_path=...)
            → hypothesis_zoo.db dedup/backfill (idempotent)
        backup(db_path=..., keep_last=5)
            → explicit backup (with prune)
    """

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or DEFAULT_DB

    def junk(
        self,
        target: str = "triple_negative",
        dry_run: bool = True,
        db_path: str | None = None,
    ) -> dict:
        """Clean alpha_zoo.db junk factors.

        target:
            "triple_negative" → only the rank_ic<0 AND sharpe<0 AND ic_ir<0 cluster
        """
        if target != "triple_negative":
            raise ValueError(f"Unknown cleanup target: {target}. Use 'triple_negative'.")

        db = db_path or self.db_path
        db_p = Path(db).resolve()
        if not db_p.exists():
            raise FileNotFoundError(f"alpha_zoo.db not found: {db_p}")

        with open_db(db_p, mode="ro") as conn:
            stats = compute_db_stats(conn.cursor())

        if dry_run:
            print_report(stats, label="CLEANUP DRY-RUN REPORT")
            print(f"判定标准: {TRIPLE_NEG_LABEL}")
            print(f"模式: DRY-RUN (未修改 db)")
            print(f"要执行清理: pass dry_run=False")
            return {"mode": "dry-run", "stats": stats}

        print_report(stats, label="CLEANUP APPLY  (执行前)")
        result = apply_triple_negative_cleanup(db_p)
        logger.info("已删除 %d 条三重负", result["deleted"])
        logger.info("备份: %s", result["backup"])
        print_report(result["after"], label="CLEANUP APPLY  (执行后)")
        print(f"\n[最终结果]")
        print(f"  备份: {result['backup']}")
        print(f"  删除行数: {result['deleted']}")
        print(f"  清理后 total: {result['after']['total']}")
        print(f"  清理后三重负: {result['after']['to_del']}")
        return {"mode": "apply", **result}

    def hypothesis(self, dry_run: bool = True, db_path: str = "hypothesis_zoo.db") -> dict:
        """Clean hypothesis_zoo.db (zombie testing rows + dedup + backfill). Idempotent."""
        if not Path(db_path).exists():
            raise FileNotFoundError(f"hypothesis_zoo.db not found: {db_path}")
        logger.info("Cleanup %s (dry_run=%s)", db_path, dry_run)
        stats = cleanup_hypothesis(db_path=db_path, dry_run=dry_run)
        logger.info("Cleanup complete: %s", json.dumps(stats, ensure_ascii=False))
        return stats

    def backup(
        self,
        db_path: str | None = None,
        keep_last: int = 5,
        backup_dir: str = BACKUP_DIR,
        prefix: str = "alpha_zoo",
    ) -> dict:
        """Explicit backup. Returns the backup path + prune count."""
        from qsearch.zoo_admin._db import prune_backups

        db = db_path or self.db_path
        path = backup_db(db, backup_dir=backup_dir, prefix=prefix)
        pruned = prune_backups(backup_dir, keep_last=keep_last, prefix=prefix)
        return {"backup": str(path) if path else None, "pruned": pruned}


# ═══════════════════════════════════════════════════════════════════════
# CLI entry points
# ═══════════════════════════════════════════════════════════════════════


def cli_main_junk(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="alpha_zoo.db 三重负因子清理工具（参考 quant-gpt.com 云端对账）",
    )
    parser.add_argument("--db", default=DEFAULT_DB, help="alpha_zoo.db 路径")
    parser.add_argument("--dry-run", action="store_true", help="只跑统计 + 报告，不修改 db")
    parser.add_argument("--apply", action="store_true", help="执行清理：备份 → DELETE → VACUUM")
    parser.add_argument("--report-only", action="store_true", help="只打印统计报告")
    args = parser.parse_args(argv)

    apply = bool(args.apply) and not (args.dry_run or args.report_only)
    svc = CleanupService(db_path=args.db)
    try:
        svc.junk(target="triple_negative", dry_run=not apply, db_path=args.db)
        return 0
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1


def cli_main_hypothesis(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="hypothesis_zoo.db cleanup (dedup + backfill).")
    parser.add_argument("--dry-run", action="store_true", help="Print what would change.")
    parser.add_argument("--db", default="hypothesis_zoo.db")
    args = parser.parse_args(argv)

    svc = CleanupService()
    try:
        svc.hypothesis(dry_run=args.dry_run, db_path=args.db)
        return 0
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1
