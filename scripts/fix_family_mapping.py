#!/usr/bin/env python3
"""Fix non-standard family names in strategies/governor.db active_factors.

Maps families from factor_definitions (root governor.db) to the standard
FAMILIES list used by ActiveFactorsManager/ingestion.py.

Usage:
    python scripts/fix_family_mapping.py
"""

import logging
import sqlite3
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_DB = REPO_ROOT / "strategies" / "governor.db"

# Standard families from ingestion.py FAMILIES
STANDARD_FAMILIES = {
    "momentum", "reversal", "value", "growth", "quality",
    "volatility", "liquidity", "size", "seasonality",
    "cross_sectional", "ts_corr", "ts_delta", "ts_decay_linear",
    "smoothing",
    "ts_volatility", "arithmetic", "fundamental", "technical",
    "sentiment", "flow", "unknown",
}

# Non-standard → standard family mapping
# Based on expression analysis of each factor
FAMILY_MAP = {
    # momentum_* → momentum (these are just different lookback windows)
    "momentum_short": "momentum",
    "momentum_medium": "momentum",
    "momentum_long": "momentum",

    # price/volume/return correlation → cross_sectional (correlation-based signals)
    "price_volume_correlation": "cross_sectional",
    "return_volume_correlation": "cross_sectional",

    # volume_volatility → volatility
    "volume_volatility": "volatility",

    # field → cross_sectional (raw field expressions like sqrt(returns), vwap)
    "field": "cross_sectional",

    # transform → cross_sectional (simple transforms like negate, abs, log)
    "transform": "cross_sectional",

    # window_agg → smoothing (ts_rank is a windowed ranking/smoothing op)
    "window_agg": "smoothing",
}


def main():
    logger.info(f"Target DB: {TARGET_DB}")

    conn = sqlite3.connect(str(TARGET_DB))
    conn.row_factory = sqlite3.Row

    # Find all non-standard families
    rows = conn.execute(
        "SELECT DISTINCT family FROM active_factors ORDER BY family"
    ).fetchall()
    all_families = set(r["family"] for r in rows)
    non_standard = all_families - STANDARD_FAMILIES

    logger.info(f"Standard families: {len(STANDARD_FAMILIES)}")
    logger.info(f"All families in DB: {len(all_families)}")
    logger.info(f"Non-standard families: {len(non_standard)}")

    stats = {"fixed": 0, "skipped": 0, "errors": 0}
    for fam in sorted(non_standard):
        cnt = conn.execute(
            "SELECT COUNT(*) as cnt FROM active_factors WHERE family = ?",
            (fam,),
        ).fetchone()["cnt"]

        new_fam = FAMILY_MAP.get(fam)
        if new_fam is None:
            logger.warning(f"  {fam:30s} cnt={cnt:5d} → NO MAPPING, skipping")
            stats["skipped"] += cnt
            continue

        conn.execute(
            "UPDATE active_factors SET family = ? WHERE family = ?",
            (new_fam, fam),
        )
        stats["fixed"] += cnt
        logger.info(f"  {fam:30s} cnt={cnt:5d} → {new_fam}")

    conn.commit()

    # Verify no non-standard families remain
    remaining = conn.execute(
        "SELECT DISTINCT family FROM active_factors ORDER BY family"
    ).fetchall()
    remaining_fams = set(r["family"] for r in remaining)
    still_bad = remaining_fams - STANDARD_FAMILIES

    logger.info(f"\n=== Summary ===")
    logger.info(f"  Fixed:   {stats['fixed']}")
    logger.info(f"  Skipped: {stats['skipped']}")
    logger.info(f"  Errors:  {stats['errors']}")

    if still_bad:
        logger.warning(f"  Remaining non-standard: {sorted(still_bad)}")
    else:
        logger.info(f"  All families now standard ✓")

    # Show final distribution
    final = conn.execute(
        "SELECT family, COUNT(*) as cnt FROM active_factors GROUP BY family ORDER BY cnt DESC"
    ).fetchall()
    logger.info(f"\n=== Final family distribution ===")
    for r in final:
        logger.info(f"  {r['family']:30s} {r['cnt']:5d}")

    conn.close()


if __name__ == "__main__":
    main()
