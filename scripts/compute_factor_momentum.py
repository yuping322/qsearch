#!/usr/bin/env python3
"""Batch compute momentum indicators for all factors with IC data.

Reads raw IC values from momentum_entries, computes all momentum indicators
(ic_velocity, ic_acceleration, half_life, conviction_score, etc.),
and updates the latest row for each factor×pool.

Usage:
    python scripts/compute_factor_momentum.py              # all pools
    python scripts/compute_factor_momentum.py --pool hs300 # single pool
"""
import argparse
import logging
import sys
import os
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("compute_momentum")

from qsearch.governor.governor_db import GovernorDB
from qsearch.governor.config import GovernorConfig
from qsearch.governor.factor_momentum import MomentumComputer, DailyRanker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="governor.db")
    parser.add_argument("--pool", default=None, help="Single pool")
    parser.add_argument("--max-factors", type=int, default=0, help="Limit for testing")
    args = parser.parse_args()

    pools = [args.pool] if args.pool else ["hs300", "csi500", "csi1000"]
    db = GovernorDB(args.db_path)
    config = GovernorConfig(db_path=args.db_path)
    
    # MomentumComputer needs an atlas. We use a minimal stub — atlas
    # entries are Priority 1 but will be empty, so it falls through to
    # Priority 2 (momentum_entries) which is what we just computed.
    from qsearch.governor.regime_atlas import AtlasBuilder
    atlas = AtlasBuilder(db, data_provider=None, expression_utils=None, config=config)
    
    # Use DailyRanker which wraps MomentumComputer + lifecycle
    ranker = DailyRanker(db, atlas, config)

    total_ok = 0
    total_failed = 0

    for pool in pools:
        # Get all unique factor expressions that have IC data in this pool
        with db._get_conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT factor_expression FROM momentum_entries WHERE pool = ? ORDER BY factor_expression",
                (pool,),
            ).fetchall()
        
        factors = [r["factor_expression"] for r in rows]
        logger.info("Pool %s: %d factors with IC data", pool, len(factors))
        
        if args.max_factors:
            factors = factors[:args.max_factors]
            logger.info("LIMITED to %d factors", len(factors))
        
        pool_ok = 0
        pool_failed = 0
        
        for i, expr in enumerate(factors):
            t0 = time.time()
            try:
                snapshot = ranker.compute_and_store(expr, pool)
                dt = time.time() - t0
                
                if snapshot is not None:
                    pool_ok += 1
                    if pool_ok <= 10 or pool_ok % 100 == 0:
                        logger.info(
                            "  OK[%d/%d] %s: ic_20d=%.4f vel=%.6f conv=%.3f hl=%.1f (%.1fs)",
                            pool_ok, len(factors), expr[:50],
                            snapshot.ic_20d, snapshot.ic_velocity,
                            snapshot.conviction_score, snapshot.half_life_recent, dt,
                        )
                else:
                    pool_failed += 1
                    if pool_failed <= 5:
                        logger.debug("  FAIL[%d] %s: no snapshot (%.1fs)", pool_failed, expr[:50], dt)
            except Exception as e:
                pool_failed += 1
                if pool_failed <= 5:
                    logger.debug("  FAIL[%d] %s: %s (%.1fs)", pool_failed, expr[:50], e, time.time() - t0)
        
        logger.info("Pool %s: %d OK, %d FAILED", pool, pool_ok, pool_failed)
        total_ok += pool_ok
        total_failed += pool_failed

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  MOMENTUM COMPUTATION SUMMARY")
    print(f"  {datetime.now().isoformat()}")
    print(f"{sep}")
    print(f"  Total OK:     {total_ok}")
    print(f"  Total FAILED: {total_failed}")
    print(f"{sep}")
    
    db.close()


if __name__ == "__main__":
    main()
