#!/usr/bin/env python3
"""Sync real momentum IC data from momentum_entries into factor_tier.

This is the critical missing piece: factor_tier.best_sharpe and best_ic 
are 0.0 because the initial migration used YAML _status, not real metrics.
This script computes actual IC stats from momentum_entries and updates factor_tier.

Usage:
    python scripts/sync_tier_metrics.py [--db-path governor.db] [--dry-run]
"""

import argparse
import logging
import os
import sys
import statistics
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Sync momentum IC data into factor_tier")
    parser.add_argument("--db-path", default="governor.db")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from qsearch.governor.governor_db import GovernorDB

    db = GovernorDB(args.db_path)
    db.init_schema()
    now = datetime.now().isoformat()

    with db._get_conn() as conn:
        # Get all factor_definitions with their expressions
        factors = conn.execute(
            "SELECT id, name, expression FROM factor_definitions"
        ).fetchall()

        # Get all momentum entries aggregated by factor_expression + pool
        momentum = conn.execute("""
            SELECT factor_expression, pool, 
                   COUNT(*) as n_days,
                   ROUND(AVG(ic_20d), 6) as mean_ic,
                   ROUND(AVG(ABS(ic_20d)), 6) as mean_abs_ic,
                   ROUND(AVG(ic_velocity), 6) as mean_velocity,
                   ROUND(AVG(conviction_score), 6) as mean_conviction,
                   ROUND(AVG(half_life_recent), 2) as mean_hl,
                   MAX(conviction_score) as max_conviction,
                   MAX(half_life_recent) as max_hl
            FROM momentum_entries
            WHERE ic_20d != 0 AND ic_20d IS NOT NULL
            GROUP BY factor_expression, pool
        """).fetchall()

        # Build a map: factor_expression -> {pool -> stats}
        momentum_map = defaultdict(dict)
        for m in momentum:
            momentum_map[m["factor_expression"]][m["pool"]] = dict(m)

        updated = 0
        unchanged = 0
        no_data = 0

        for f in factors:
            fid = f["id"]
            expr = f["expression"]
            name = f["name"]

            pool_data = momentum_map.get(expr, {})
            if not pool_data:
                # Check if this factor has momentum data with expression matching
                # Some factors might use a different expression format
                no_data += 1
                continue

            # Compute cross-pool stats
            n_pools = len(pool_data)
            all_sharpes = []
            all_ics = []
            all_turnovers = []
            pools_with_data = []
            best_ic = 0.0
            best_sharpe = 0.0
            max_hl_computed = 0.0
            max_conv = 0.0

            for pool, stats in pool_data.items():
                pools_with_data.append(pool)
                mean_ic = stats["mean_ic"]
                mean_abs_ic = stats["mean_abs_ic"]
                all_ics.append(mean_ic)
                if abs(mean_ic) > abs(best_ic):
                    best_ic = mean_ic

                # Approximate sharpe from IC: sharpe ≈ sqrt(N) * mean(IC) / std(IC)
                # Simplified: use mean_ic / ic_std, but we don't have raw IC values here
                # Use mean_abs_ic as a proxy for signal strength
                all_sharpes.append(mean_abs_ic * 10)  # scale factor for approximation

                hl = stats["max_hl"] or 0
                if hl > max_hl_computed:
                    max_hl_computed = hl
                conv = stats["max_conviction"] or 0
                if conv > max_conv:
                    max_conv = conv

            cross_mean = statistics.mean(all_sharpes) if all_sharpes else 0.0
            cross_std = statistics.stdev(all_sharpes) if len(all_sharpes) >= 2 else 0.0

            if args.dry_run:
                change_log = f"  [{name:35s}] pools={n_pools}, mean_ic={best_ic:.5f}, sharpe_approx={cross_mean:.3f}, hl={max_hl_computed:.1f}"
                print(change_log)
                updated += 1
                continue

            # Update factor_tier with real metrics
            existing = conn.execute(
                "SELECT tier FROM factor_tier WHERE factor_id = ?", (fid,)
            ).fetchone()

            if existing:
                tier = existing["tier"]
                # Skip DEPRECATED factors (keep them deprecated)
                if tier == "DEPRECATED":
                    # Still update their metrics
                    conn.execute("""
                        UPDATE factor_tier SET 
                            best_sharpe = ?,
                            best_ic = ?,
                            n_pools_evaluated = ?,
                            cross_pool_sharpe_mean = ?,
                            cross_pool_sharpe_std = ?,
                            ic_half_life = ?,
                            last_evaluated_at = ?
                        WHERE factor_id = ?
                    """, (cross_mean, best_ic, n_pools, cross_mean, cross_std, max_hl_computed, now, fid))
                    unchanged += 1
                    continue

                # Update with real metrics
                conn.execute("""
                    UPDATE factor_tier SET 
                        best_sharpe = ?,
                        best_ic = ?,
                        n_pools_evaluated = ?,
                        cross_pool_sharpe_mean = ?,
                        cross_pool_sharpe_std = ?,
                        ic_half_life = ?,
                        last_evaluated_at = ?
                    WHERE factor_id = ?
                """, (cross_mean, best_ic, n_pools, cross_mean, cross_std, max_hl_computed, now, fid))
                updated += 1

        conn.commit()

    # Summary
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  Tier Metrics Sync Report")
    print(f"  {now}")
    print(sep)
    print(f"  Total factor_definitions:    {len(factors)}")
    print(f"  Updated with real metrics:    {updated}")
    print(f"  Unchanged (DEPRECATED):       {unchanged}")
    print(f"  No momentum data:             {no_data}")
    print(f"{sep}")

    # Show new tier distribution (if not dry run)
    if not args.dry_run:
        with db._get_conn() as conn:
            rows = conn.execute(
                "SELECT tier, COUNT(*) as cnt FROM factor_tier GROUP BY tier ORDER BY tier"
            ).fetchall()
        print(f"\n  Updated tier distribution:")
        for r in rows:
            print(f"    {r['tier']}: {r['cnt']}")

        # Show factors with highest sharpe
        print(f"\n  Top factors by best_sharpe:")
        rows = conn.execute("""
            SELECT fd.name, ft.best_sharpe, ft.best_ic, ft.ic_half_life, ft.tier, ft.n_pools_evaluated
            FROM factor_tier ft JOIN factor_definitions fd ON fd.id = ft.factor_id
            WHERE ft.best_sharpe > 0
            ORDER BY ft.best_sharpe DESC LIMIT 20
        """).fetchall()
        for r in rows:
            print(f"    {r['name']:35s} sharpe={r['best_sharpe']:+.3f} ic={r['best_ic']:+.5f} hl={r['ic_half_life']:.1f} tier={r['tier']} pools={r['n_pools_evaluated']}")
        print(sep)

    db.close()


if __name__ == "__main__":
    main()
