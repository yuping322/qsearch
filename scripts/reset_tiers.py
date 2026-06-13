#!/usr/bin/env python3
"""Reset factor tier system to a clean baseline.

Fixes the issues caused by import_active_factors_to_tier.py's bulk-classification:
- L1 factors that lack proper cross-pool validation → demoted to L3
- DEPRECATED factors with sharpe >= -0.3 → moved to L4 (need reassessment)
- Retains L3 and L4 as-is

After reset, run the proper lifecycle pipeline to promote factors correctly.
"""

import logging
import sys
import os
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("reset_tiers")

from datetime import datetime
from qsearch.governor.governor_db import GovernorDB

def reset_tiers(db_path="governor.db", dry_run=False):
    db = GovernorDB(db_path)
    db.init_schema()
    now = datetime.now().isoformat()
    stats = {"l1_to_l3": 0, "l1_kept": 0, "dep_to_l4": 0, "dep_kept": 0, "l2_reset": 0}

    with db._get_conn() as conn:
        # 1. L1 audit: demote factors that lack real cross-pool validation
        l1_rows = conn.execute("""
            SELECT ft.factor_id, fd.name, ft.n_pools_evaluated, ft.cross_pool_sharpe_mean,
                   ft.best_sharpe, ft.ic_half_life, ft.reason
            FROM factor_tier ft
            JOIN factor_definitions fd ON fd.id = ft.factor_id
            WHERE ft.tier = 'L1'
        """).fetchall()

        for row in l1_rows:
            d = dict(row)
            fid = d["factor_id"]
            name = d["name"]
            n_pools = d["n_pools_evaluated"] or 0
            sharpe = d["best_sharpe"] or 0
            hl = d["ic_half_life"] or 0
            reason = d["reason"] or ""
            cross_mean = d["cross_pool_sharpe_mean"] or 0

            # Keep in L1 only if:
            #   - n_pools >= 3 (cross-pool validated)
            #   - AND ic_half_life > 0 (has real half-life)
            #   - AND cross_pool_sharpe_mean >= 0.5
            if n_pools >= 3 and hl > 0 and cross_mean >= 0.5:
                logger.info(f"[KEEP L1] {name}: pools={n_pools}, hl={hl:.1f}, cross_mean={cross_mean:.3f}")
                stats["l1_kept"] += 1
            else:
                # Demote to L3
                reason = f"[RESET] Demoted from L1: pools={n_pools}, hl={hl:.1f}, cross_mean={cross_mean:.3f}, orig={reason[:40]}"
                logger.info(f"[DEMOTE L1→L3] {name}: {reason}")
                if not dry_run:
                    conn.execute("DELETE FROM factor_tier WHERE factor_id = ?", (fid,))
                    conn.execute(
                        "INSERT INTO factor_tier (factor_id, tier, reason, last_evaluated_at) VALUES (?, 'L3', ?, ?)",
                        (fid, reason, now),
                    )
                stats["l1_to_l3"] += 1

        # 2. L2 audit: reset all (they should be empty anyway, but let's check)
        l2_rows = conn.execute("SELECT factor_id FROM factor_tier WHERE tier = 'L2'").fetchall()
        for row in l2_rows:
            fid = row["factor_id"]
            reason = f"[RESET] L2 factors reset during baseline"
            logger.info(f"[RESET L2→L3] factor_id={fid}")
            if not dry_run:
                conn.execute("DELETE FROM factor_tier WHERE factor_id = ?", (fid,))
                conn.execute(
                    "INSERT INTO factor_tier (factor_id, tier, reason, last_evaluated_at) VALUES (?, 'L3', ?, ?)",
                    (fid, reason, now),
                )
            stats["l2_reset"] += 1

        # 3. DEPRECATED audit: keep only genuine harmful factors (sharpe < -0.3)
        dep_rows = conn.execute("""
            SELECT ft.factor_id, fd.name, ft.best_sharpe, ft.reason
            FROM factor_tier ft
            JOIN factor_definitions fd ON fd.id = ft.factor_id
            WHERE ft.tier = 'DEPRECATED'
        """).fetchall()

        for row in dep_rows:
            d = dict(row)
            fid = d["factor_id"]
            name = d["name"]
            sharpe = d["best_sharpe"] or 0

            if sharpe < -0.3:
                stats["dep_kept"] += 1
                continue

            # sharpe >= -0.3 → move to L4 for reassessment
            reason = f"[RESET] Moved from DEPRECATED: sharpe={sharpe:.3f} (needs reassessment)"
            logger.info(f"[DEP→L4] {name}: sharpe={sharpe:.3f}")
            if not dry_run:
                conn.execute("DELETE FROM factor_tier WHERE factor_id = ?", (fid,))
                conn.execute(
                    "INSERT INTO factor_tier (factor_id, tier, reason, last_evaluated_at, best_sharpe) VALUES (?, 'L4', ?, ?, ?)",
                    (fid, reason, now, sharpe),
                )
            stats["dep_to_l4"] += 1

        conn.commit() if not dry_run else None

    # Summary
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  TIER RESET SUMMARY")
    print(f"  {datetime.now().isoformat()}")
    print(f"{sep}")
    print(f"  L1→L3 demoted:    {stats['l1_to_l3']}")
    print(f"  L1 kept:          {stats['l1_kept']}")
    print(f"  L2 reset:         {stats['l2_reset']}")
    print(f"  DEP→L4 moved:     {stats['dep_to_l4']}")
    print(f"  DEP kept (harmful): {stats['dep_kept']}")

    # New counts
    if not dry_run:
        for t in ["L1", "L2", "L3", "L4", "DEPRECATED"]:
            c = conn.execute("SELECT COUNT(*) as cnt FROM factor_tier WHERE tier = ?", (t,)).fetchone()["cnt"]
            print(f"  New {t}: {c}")
    print(f"{sep}")

    db.close()
    return stats

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Reset factor tiers")
    parser.add_argument("--db-path", default="governor.db")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    reset_tiers(args.db_path, args.dry_run)
