"""Partition alpha_zoo.db into 5 usability pools (P1-P5) + cloud cross-check.

Consolidates scripts/partition_local_factors.py.

Pools:
  P1  Main push        metric_path='full' AND rank_ic >= 0.02
  P2  Pending OOS      metric_path='l0_only' AND ABS(ic_ir) >= 0.3
  P3  Observation      metric_path='full' AND ABS(rank_ic) < 0.02
  P4  10jqka candidates results-*.json with tier in {A+,A,B} and ≥1 pool rank_ic >= 0.02
  P5  Known issues     max_industry_weight > 0.4 OR wq_status='oos_unstable' OR wq_rating='Needs Improvement'

SQL constants come from qsearch.engine.zoo_stats (P1_FILTER_SQL); the rest
are defined here as SQL_P2/SQL_P3/SQL_P5 to keep schema-specific columns local.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qsearch.engine.zoo_stats import P1_FILTER_SQL
from qsearch.zoo_admin._db import open_db
from qsearch.zoo_admin.report import now_iso

logger = logging.getLogger(__name__)

# ── Constants ──
PRIMARY_UNIVERSES = ("csi500", "hs300")
ALL_UNIVERSES_ORDER = ("csi500", "hs300", "csi1000", "all_a", "csi2000", "sz50", "small_scale")

OUT_DIR = "output"

# ── Pool-specific SQL (P1 uses SSOT from zoo_stats) ──
SQL_P1 = f"""
SELECT id, expression, stock_pool, rank_ic, ic_ir, sharpe, turnover,
       ic_win_rate, oos_rank_ic, oos_ic_ir, max_industry_weight,
       source, created_at, metric_path
FROM alpha_zoo
WHERE {P1_FILTER_SQL}
ORDER BY rank_ic DESC
"""

SQL_P2 = """
SELECT id, expression, stock_pool, rank_ic, ic_ir, sharpe, turnover,
       source, created_at, metric_path
FROM alpha_zoo
WHERE metric_path = 'l0_only' AND ABS(ic_ir) >= 0.3
ORDER BY ABS(ic_ir) DESC
"""

SQL_P3 = """
SELECT id, expression, stock_pool, rank_ic, ic_ir, sharpe, turnover,
       source, created_at, metric_path
FROM alpha_zoo
WHERE metric_path = 'full' AND rank_ic < 0.02
ORDER BY rank_ic ASC
"""

SQL_P5 = """
SELECT id, expression, stock_pool, rank_ic, ic_ir, sharpe, turnover,
       max_industry_weight, wq_status, wq_rating, wq_sharpe, wq_fitness,
       source, created_at
FROM alpha_zoo
WHERE (max_industry_weight > 0.4
       OR wq_status = 'oos_unstable'
       OR wq_rating = 'Needs Improvement')
ORDER BY stock_pool, rank_ic DESC
"""


# ═══════════════════════════════════════════════════════════════════════
# Pure helpers (no DB)
# ═══════════════════════════════════════════════════════════════════════


def rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict]:
    return [{k: r[k] for k in r.keys()} for r in rows]


def by_universe(records: list[dict]) -> dict[str, list[dict]]:
    """Group records by stock_pool, preserving order."""
    groups: dict[str, list[dict]] = {u: [] for u in ALL_UNIVERSES_ORDER}
    for r in records:
        u = r.get("stock_pool", "?")
        groups.setdefault(u, []).append(r)
    return groups


def summarize_pool(records: list[dict], top_n: int = 10,
                   ref_only_universes: tuple[str, ...] = ("csi1000", "all_a", "csi2000", "sz50", "small_scale")) -> dict:
    """Build per-pool structured result with by-universe breakdown."""
    by_u = by_universe(records)
    pool: dict = {"total": len(records), "by_universe": {}}

    for u in ALL_UNIVERSES_ORDER:
        recs = by_u.get(u, [])
        if not recs:
            continue
        entry = {
            "count": len(recs),
            "rank_ic_avg": round(sum(abs(r.get("rank_ic") or 0) for r in recs) / len(recs), 4),
            "ic_ir_avg": round(sum((r.get("ic_ir") or 0) for r in recs) / len(recs), 3),
        }
        if u not in ref_only_universes:
            entry["top_by_rank_ic"] = recs[:top_n]
        else:
            entry["ref_only"] = True
        pool["by_universe"][u] = entry

    return pool


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ═══════════════════════════════════════════════════════════════════════
# 10jqka (P4) handling
# ═══════════════════════════════════════════════════════════════════════


def load_10jqka_results(mining_dir: str) -> list[dict]:
    """Read all results-*.json from the 10jqka mining directory."""
    pattern = os.path.join(mining_dir, "results-*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        logger.warning("No 10jqka results JSON found at %s", pattern)
        return []
    full_files = [f for f in files if "full" in os.path.basename(f)]
    target = full_files[-1] if full_files else files[-1]
    logger.info("Loading 10jqka results from %s", os.path.basename(target))
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def partition_10jqka(records: list[dict]) -> dict:
    """Filter 10jqka results to A/B tier with ≥1 pool having rank_ic >= 0.02."""
    candidates = []
    skipped = 0
    for r in records:
        tier = r.get("tier", "")
        if tier not in ("A", "B", "A+"):
            skipped += 1
            continue
        pools = r.get("pools", {}) or {}
        passing = []
        for pool_name, pool_data in pools.items():
            if not isinstance(pool_data, dict):
                continue
            status = pool_data.get("status")
            if status != "ok":
                continue
            ric = pool_data.get("rank_ic_mean")
            if ric is None:
                ric = pool_data.get("ic_mean")
            if ric is None:
                continue
            if abs(ric) >= 0.02:
                passing.append({
                    "pool": pool_name,
                    "rank_ic": round(ric, 4),
                    "ic_ir": round(pool_data.get("ic_ir") or 0, 3),
                    "sharpe": pool_data.get("long_short_sharpe"),
                })
        if not passing:
            continue
        candidates.append({
            "file": r.get("file"),
            "expression": r.get("expression"),
            "theme": r.get("theme"),
            "10jqka_ref": r.get("10jqka_ref"),
            "tier": tier,
            "passing_pools": passing,
        })

    by_u: dict[str, list] = {u: [] for u in PRIMARY_UNIVERSES}
    for c in candidates:
        for pp in c["passing_pools"]:
            if pp["pool"] in PRIMARY_UNIVERSES:
                by_u[pp["pool"]].append({
                    "expression": c["expression"],
                    "tier": c["tier"],
                    "rank_ic": pp["rank_ic"],
                    "ic_ir": pp["ic_ir"],
                    "sharpe": pp["sharpe"],
                    "10jqka_ref": c.get("10jqka_ref"),
                    "file": c.get("file"),
                })
    for u in by_u:
        by_u[u].sort(key=lambda x: -abs(x["rank_ic"]))

    tier_counts: dict[str, int] = {}
    for c in candidates:
        tier_counts[c["tier"]] = tier_counts.get(c["tier"], 0) + 1

    return {
        "total_in_json": len(records),
        "tier_counts": tier_counts,
        "candidates_with_pool_rank_ic_ge_0.02": len(candidates),
        "csi500": by_u.get("csi500", []),
        "hs300": by_u.get("hs300", []),
        "all_candidates": candidates,
    }


# ═══════════════════════════════════════════════════════════════════════
# Cross-check
# ═══════════════════════════════════════════════════════════════════════


def load_cloud_expressions(cloud_json_path: str) -> tuple[set[str], dict]:
    """Return (set of cloud expressions, full cloud data)."""
    with open(cloud_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    exprs = {f["expression"] for f in data.get("factors", []) if f.get("expression")}
    return exprs, data


def cross_check(p1_records: list[dict], cloud_data: dict) -> dict:
    """Compute local vs cloud differences for P1 (full + rank_ic >= 0.02)."""
    by_u_p1 = by_universe(p1_records)
    result: dict = {
        "cloud_total": len(cloud_data.get("factors", [])),
        "cloud_by_universe": cloud_data.get("summary", {}).get("by_universe", {}),
        "by_universe": {},
    }

    cloud_by_universe_exprs: dict[str, set[str]] = defaultdict(set)
    for f in cloud_data.get("factors", []):
        u = f.get("universe", "?")
        cloud_by_universe_exprs[u].add(f.get("expression", ""))

    for u in PRIMARY_UNIVERSES + ("csi1000", "all_a", "csi2000", "sz50", "small_scale"):
        local_recs = by_u_p1.get(u, [])
        if not local_recs and u not in cloud_by_universe_exprs:
            continue
        cloud_u_exprs = cloud_by_universe_exprs.get(u, set())
        local_only = [r for r in local_recs if r.get("expression") not in cloud_u_exprs]
        both = [r for r in local_recs if r.get("expression") in cloud_u_exprs]
        cloud_only_exprs = cloud_u_exprs - {r.get("expression", "") for r in local_recs}
        result["by_universe"].setdefault(u, {
            "local_total_p1": len(local_recs),
            "cloud_total": len(cloud_u_exprs),
            "local_only_count": len(local_only),
            "both_count": len(both),
            "cloud_only_count": len(cloud_only_exprs),
            "push_candidates": local_only,
            "already_pushed": [{"expression": r["expression"], "rank_ic": r.get("rank_ic")}
                               for r in both],
            "cloud_only_expressions": sorted(cloud_only_exprs),
        })

    return result


def render_cross_check_md(cross: dict) -> str:
    """Build human-readable cross-check report (markdown)."""
    lines: list[str] = []
    lines.append("# Cross-Check: Local P1 vs Cloud")
    lines.append("")
    lines.append(f"_Generated at {now_iso()}_")
    lines.append("")
    lines.append("## Cloud overview")
    lines.append(f"- Total cloud factors: **{cross['cloud_total']}**")
    lines.append(f"- By universe: `{cross['cloud_by_universe']}`")
    lines.append("")

    for u in PRIMARY_UNIVERSES:
        sub = cross["by_universe"].get(u, {})
        if not sub:
            continue
        lines.append(f"## Universe: {u}")
        lines.append(f"- Local P1 (full, rank_ic ≥ 0.02): **{sub['local_total_p1']}**")
        lines.append(f"- Cloud (all statuses):          **{sub['cloud_total']}**")
        lines.append(f"- Local ∩ Cloud (已提交):        **{sub['both_count']}**")
        lines.append(f"- Cloud − Local (幽灵 factor):   **{sub['cloud_only_count']}**")
        lines.append("")
        lines.append(f"### 🟢 推荐推送 (Local-only) — Top 10 by rank_ic")
        cands = sub.get("push_candidates", [])[:10]
        if not cands:
            lines.append("_None — all local P1 factors already on cloud._")
        else:
            lines.append("")
            lines.append("| Rank | rank_ic | ic_ir | sharpe | turnover | expression |")
            lines.append("|-----:|--------:|------:|-------:|---------:|------------|")
            for i, c in enumerate(cands, 1):
                lines.append(
                    f"| {i} | {c.get('rank_ic', 0):.4f} | "
                    f"{c.get('ic_ir', 0):.3f} | "
                    f"{(c.get('sharpe') or 0):.3f} | "
                    f"{(c.get('turnover') or 0):.3f} | "
                    f"`{(c.get('expression') or '')[:80]}` |"
                )
        lines.append("")

        if sub.get("cloud_only_expressions"):
            lines.append(f"### 👻 幽灵 factor (Cloud-only) — {sub['cloud_only_count']}")
            for expr in sub["cloud_only_expressions"][:10]:
                lines.append(f"- `{expr[:100]}`")
            if sub["cloud_only_count"] > 10:
                lines.append(f"- _... and {sub['cloud_only_count'] - 10} more_")
            lines.append("")

    other_us = [u for u in cross["by_universe"].keys() if u not in PRIMARY_UNIVERSES]
    if other_us:
        lines.append("## Other universes (compact)")
        lines.append("")
        lines.append("| Universe | Local P1 | Cloud | Local-only (push) | Both |")
        lines.append("|----------|---------:|------:|------------------:|-----:|")
        for u in other_us:
            sub = cross["by_universe"][u]
            lines.append(
                f"| {u} | {sub['local_total_p1']} | {sub['cloud_total']} | "
                f"{sub['local_only_count']} | {sub['both_count']} |"
            )
        lines.append("")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════
# Console summary
# ═══════════════════════════════════════════════════════════════════════


def print_summary(inventory: dict) -> None:
    print()
    print("=" * 70)
    print(f"LOCAL FACTOR POOL INVENTORY")
    print("=" * 70)
    print(f"Total in alpha_zoo: {inventory['total_zoo']}")

    for pool_name in ("P1", "P2", "P3", "P4", "P5"):
        pool = inventory[pool_name]
        if pool_name == "P4":
            print()
            print(f"P4 (10jqka candidates):")
            print(f"  Total in JSON: {pool.get('total_in_json')}")
            print(f"  Tier counts:   {pool.get('tier_counts')}")
            print(f"  ≥1 pool rank_ic ≥ 0.02: {pool.get('candidates_with_pool_rank_ic_ge_0.02')}")
            print(f"  csi500: {len(pool.get('csi500', []))}  hs300: {len(pool.get('hs300', []))}")
        else:
            print()
            print(f"{pool_name}: total={pool['total']}")
            for u in PRIMARY_UNIVERSES:
                if u in pool["by_universe"]:
                    sub = pool["by_universe"][u]
                    print(f"  {u:8s}  {sub['count']:3d}  "
                          f"(rank_ic_avg={sub['rank_ic_avg']}, ic_ir_avg={sub['ic_ir_avg']})")
            for u in ALL_UNIVERSES_ORDER:
                if u in PRIMARY_UNIVERSES:
                    continue
                if u in pool["by_universe"]:
                    sub = pool["by_universe"][u]
                    tag = " [ref]" if sub.get("ref_only") else ""
                    print(f"  {u:8s}  {sub['count']:3d}{tag}  (rank_ic_avg={sub['rank_ic_avg']})")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════
# Service class
# ═══════════════════════════════════════════════════════════════════════


class PartitionService:
    """5-pool partition + cross-check facade."""

    def __init__(self, db_path: str | None = None, out_dir: str = OUT_DIR):
        self.db_path = db_path or "alpha_zoo.db"
        self.out_dir = out_dir

    def pools(
        self,
        db_path: str | None = None,
        jqka_dir: str | None = None,
        top: int = 10,
        cross_check_path: str | None = None,
    ) -> dict:
        """Build the full P1-P5 inventory. Returns the inventory dict.

        Writes:
          output/local_pool_inventory_<ts>.json
          output/local_pool_inventory_latest.json
          [if cross_check_path] output/cross_check_<ts>.json + .md
                               output/cross_check_latest.json + .md
        """
        db = db_path or self.db_path
        if not os.path.exists(db):
            raise FileNotFoundError(f"alpha_zoo.db not found: {db}")
        jqka_dir = jqka_dir or os.path.join("docs", "knowledge", "10jqka_mining")

        with open_db(db, mode="ro") as conn:
            if "alpha_zoo" not in [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()]:
                raise RuntimeError(f"alpha_zoo table missing in {db}")
            total = conn.execute("SELECT COUNT(*) FROM alpha_zoo").fetchone()[0]
            p1_rows = conn.execute(SQL_P1).fetchall()
            p2_rows = conn.execute(SQL_P2).fetchall()
            p3_rows = conn.execute(SQL_P3).fetchall()
            p5_rows = conn.execute(SQL_P5).fetchall()

        p1 = summarize_pool(rows_to_dicts(p1_rows), top_n=top)
        p2 = summarize_pool(rows_to_dicts(p2_rows), top_n=top)
        p3 = summarize_pool(rows_to_dicts(p3_rows), top_n=top)
        p5 = summarize_pool(rows_to_dicts(p5_rows), top_n=top)

        jqka_records = load_10jqka_results(jqka_dir)
        p4 = partition_10jqka(jqka_records)

        inventory = {
            "generated_at": _ts(),
            "db_path": db,
            "total_zoo": total,
            "P1": p1,
            "P2": p2,
            "P3": p3,
            "P4": p4,
            "P5": p5,
        }

        os.makedirs(self.out_dir, exist_ok=True)
        out_path = os.path.join(self.out_dir, f"local_pool_inventory_{_ts()}.json")
        latest_path = os.path.join(self.out_dir, "local_pool_inventory_latest.json")
        for p in (out_path, latest_path):
            with open(p, "w", encoding="utf-8") as f:
                json.dump(inventory, f, ensure_ascii=False, indent=2)
        logger.info("Wrote %s", out_path)

        print_summary(inventory)

        if cross_check_path:
            if not os.path.exists(cross_check_path):
                logger.error("Cloud inventory not found: %s", cross_check_path)
                raise FileNotFoundError(cross_check_path)
            logger.info("Cross-checking against %s", cross_check_path)
            _, cloud_data = load_cloud_expressions(cross_check_path)
            cross = cross_check(rows_to_dicts(p1_rows), cloud_data)
            cross["generated_at"] = _ts()
            cross["source_pool_inventory"] = latest_path
            cross["source_cloud_inventory"] = cross_check_path

            json_path = os.path.join(self.out_dir, f"cross_check_{_ts()}.json")
            md_path = os.path.join(self.out_dir, f"cross_check_{_ts()}.md")
            latest_json = os.path.join(self.out_dir, "cross_check_latest.json")
            latest_md = os.path.join(self.out_dir, "cross_check_latest.md")

            for p in (json_path, latest_json):
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(cross, f, ensure_ascii=False, indent=2)
            for p in (md_path, latest_md):
                Path(p).write_text(render_cross_check_md(cross), encoding="utf-8")

            logger.info("Wrote %s / %s", json_path, md_path)

            # Console summary for cross-check
            print()
            print("=" * 70)
            print("CROSS-CHECK SUMMARY")
            print("=" * 70)
            for u in PRIMARY_UNIVERSES:
                sub = cross["by_universe"].get(u, {})
                if not sub:
                    continue
                print(f"  {u:8s}  push_candidates={sub['local_only_count']:3d}  "
                      f"already_pushed={sub['both_count']:3d}  "
                      f"ghost_factors={sub['cloud_only_count']:3d}")
            print()
            print(f"Read full report: {md_path}")
            print("=" * 70)

            inventory["cross_check"] = cross

        return inventory


# ═══════════════════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════════════════


def cli_main_pools(argv: list[str] | None = None) -> int:
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Partition local alpha_zoo.db into 5 usability pools.")
    ap.add_argument("--db", default=str(_PROJECT_ROOT / "alpha_zoo.db"))
    ap.add_argument("--jqka-dir", dest="jqka_dir",
                    default=str(_PROJECT_ROOT / "docs" / "knowledge" / "10jqka_mining"))
    ap.add_argument("--top", type=int, default=10,
                    help="Top-N records to keep per (pool, universe)")
    ap.add_argument("--cross-check", metavar="CLOUD_JSON", default=None,
                    help="Path to output/cloud_inventory_*.json for diff")
    args = ap.parse_args(argv)

    svc = PartitionService(db_path=args.db)
    try:
        svc.pools(
            jqka_dir=args.jqka_dir,
            top=args.top,
            cross_check_path=args.cross_check,
        )
        return 0
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1
