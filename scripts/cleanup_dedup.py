#!/usr/bin/env python3
"""cleanup_dedup.py — 因子去重与清理。

处理内容:
  1. 标记 factors_harmful.yaml 中的因子为 DEPRECATED
  2. 合并重复表达式（归一化后相同），保留层级最高的
  3. 输出清理报告

用法:
    python scripts/cleanup_dedup.py [--db-path governor.db]
    python scripts/cleanup_dedup.py --dry-run  # 仅预览不写库
"""

import argparse
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime

import yaml

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def mark_harmful(conn, dry_run: bool = False) -> dict:
    """标记 factors_harmful.yaml 中的因子为 DEPRECATED。"""
    harmful_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "strategies", "factors_harmful.yaml"
    )
    if not os.path.exists(harmful_path):
        logger.warning(f"  [SKIP] {harmful_path} not found")
        return {"marked": 0, "skipped": 0, "not_found": []}

    with open(harmful_path) as f:
        data = yaml.safe_load(f)
    harmful_names = {f["name"] for f in data.get("harmful_factors", [])}

    now = datetime.now().isoformat()
    marked = 0
    skipped = 0
    not_found = []

    for name in sorted(harmful_names):
        row = conn.execute(
            "SELECT fd.id, ft.tier FROM factor_definitions fd LEFT JOIN factor_tier ft ON ft.factor_id = fd.id WHERE fd.name = ?",
            (name,)
        ).fetchone()
        if not row:
            not_found.append(name)
            continue
        if row["tier"] == "DEPRECATED":
            skipped += 1
            continue
        if dry_run:
            logger.info(f"  [DRY-RUN] Would mark {name} as DEPRECATED (currently {row['tier']})")
            marked += 1
            continue
        conn.execute("DELETE FROM factor_tier WHERE factor_id = ?", (row["id"],))
        conn.execute(
            "INSERT INTO factor_tier (factor_id, tier, reason, demoted_at) VALUES (?, 'DEPRECATED', ?, ?)",
            (row["id"], "Harmful factor from factors_harmful.yaml", now)
        )
        marked += 1

    return {"marked": marked, "skipped": skipped, "not_found": not_found}


def dedup_expressions(conn, dry_run: bool = False) -> dict:
    """合并重复表达式，保留层级最高的定义。"""
    rows = conn.execute("""
        SELECT fd.id, fd.name, fd.normalized_expr, fd.expression,
               COALESCE(ft.tier, 'L4') as tier,
               COALESCE(ft.best_sharpe, 0) as sharpe,
               COALESCE(ft.n_pools_evaluated, 0) as n_pools
        FROM factor_definitions fd
        LEFT JOIN factor_tier ft ON ft.factor_id = fd.id
        ORDER BY fd.normalized_expr,
                 CASE ft.tier WHEN 'L1' THEN 5 WHEN 'L2' THEN 4 WHEN 'L3' THEN 3 WHEN 'L4' THEN 2 WHEN 'DEPRECATED' THEN 1 ELSE 0 END DESC,
                 sharpe DESC
    """).fetchall()

    # Group by normalized expression
    groups = defaultdict(list)
    for r in rows:
        groups[r["normalized_expr"]].append(r)

    kept = 0
    removed = 0
    removed_details = []

    for expr, group in groups.items():
        if len(group) <= 1:
            kept += 1
            continue
        # Keep the first one (highest tier, then best sharpe)
        best = group[0]
        for duplicate in group[1:]:
            if dry_run:
                logger.info(f"  [DRY-RUN] Would remove duplicate: {duplicate['name']} (expr={expr[:40]}...), keeping: {best['name']}")
                removed += 1
                continue
            # Remove duplicate tier entry first
            conn.execute("DELETE FROM factor_tier WHERE factor_id = ?", (duplicate["id"],))
            # Remove duplicate definition
            conn.execute("DELETE FROM factor_definitions WHERE id = ?", (duplicate["id"],))
            removed += 1
            removed_details.append({
                "removed_name": duplicate["name"],
                "removed_tier": duplicate["tier"],
                "kept_name": best["name"],
                "expr": expr[:60],
            })
        kept += 1

    return {"kept": kept, "removed": removed, "details": removed_details}


def print_report(harmful_result: dict, dedup_result: dict):
    """打印清理报告。"""
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  因子清理报告")
    print(f"  {datetime.now().isoformat()}")
    print(sep)

    print(f"\n  ▸ 有害因子标记:")
    print(f"    新标记 DEPRECATED: {harmful_result['marked']}")
    print(f"    已标记跳过:       {harmful_result['skipped']}")
    if harmful_result["not_found"]:
        print(f"    DB 中未找到:      {len(harmful_result['not_found'])}")
        for n in harmful_result["not_found"][:10]:
            print(f"      - {n}")

    print(f"\n  ▸ 重复表达式合并:")
    print(f"    保留:   {dedup_result['kept']}")
    print(f"    移除:   {dedup_result['removed']}")
    if dedup_result["details"][:10]:
        print(f"    示例:")
        for d in dedup_result["details"][:10]:
            print(f"      移除 {d['removed_name']} ({d['removed_tier']}) → 保留 {d['kept_name']}")

    print(f"\n{sep}")


def main():
    parser = argparse.ArgumentParser(description="Cleanup and deduplicate factors")
    parser.add_argument("--db-path", default="governor.db", help="Governor database path")
    parser.add_argument("--dry-run", action="store_true", help="Preview only, no DB writes")
    args = parser.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from qsearch.governor.governor_db import GovernorDB

    db = GovernorDB(args.db_path)
    db.init_schema()

    with db._get_conn() as conn:
        # Step 1: Mark harmful factors
        logger.info("Marking harmful factors as DEPRECATED...")
        harmful_result = mark_harmful(conn, dry_run=args.dry_run)
        if not args.dry_run:
            conn.commit()

        # Step 2: Deduplicate expressions
        logger.info("Deduplicating expressions...")
        dedup_result = dedup_expressions(conn, dry_run=args.dry_run)
        if not args.dry_run:
            conn.commit()

    print_report(harmful_result, dedup_result)
    db.close()


if __name__ == "__main__":
    main()
