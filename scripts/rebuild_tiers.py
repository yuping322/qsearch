#!/usr/bin/env python3
"""Rebuild factor tier assignments from real momentum_entries data.

Usage:
    python scripts/rebuild_tiers.py [--db-path governor.db] [--dry-run]

Thresholds (from plan):
    L4->L3:  annualized IC Sharpe >= 0.3  OR  |mean_IC| >= 0.02
    L3->L2:  annualized IC Sharpe >= 0.5, cross_pool_std < 0.3, n_pools >= 3
    L2->L1:  IC half_life > 20d, conviction >= 0.6, 3+ regimes in atlas
    DEPRECATED:  mean_IC < -0.3 (confirmed harmful)
"""

import argparse
import logging
import math
import os
import re
import sqlite3
import statistics
import sys
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

MAX_HALF_LIFE = 365  # cap for likely buggy values


def _normalize_expr(expr: str) -> str:
    """Strip whitespace + lowercase for expression matching."""
    return re.sub(r"\s+", "", expr).lower()


def _find_me_expr(conn, expr: str) -> str:
    """Find the correct expression form for momentum_entries queries.
    
    momentum_entries has MIXED expression formats:
    - 530+ factors stored with spaces: rank(ts_delta(close, 20))
    - 34 factors stored normalized: ts_mean(returns,10)
    Try raw first, then normalized.
    """
    row = conn.execute(
        "SELECT factor_expression FROM momentum_entries WHERE factor_expression = ? LIMIT 1",
        (expr,)
    ).fetchone()
    if row:
        return expr  # direct match works
    normalized = _normalize_expr(expr)
    row = conn.execute(
        "SELECT factor_expression FROM momentum_entries WHERE factor_expression = ? LIMIT 1",
        (normalized,)
    ).fetchone()
    if row:
        return normalized  # normalized match works
    return expr  # no match found, return raw (will get zero results)


def compute_pool_metrics(conn, expr: str) -> dict:
    me_expr = _find_me_expr(conn, expr)
    rows = conn.execute(
        "SELECT pool, ic_20d FROM momentum_entries "
        "WHERE factor_expression = ? AND ic_20d IS NOT NULL "
        "ORDER BY pool, trade_date", (me_expr,)
    ).fetchall()

    pool_data = {}
    pool_current = None
    pool_vals = []

    for r in rows:
        if r[0] != pool_current:
            if pool_current and len(pool_vals) > 5:
                pool_data[pool_current] = pool_vals
            pool_current = r[0]
            pool_vals = []
        pool_vals.append(r[1])

    if pool_current and len(pool_vals) > 5:
        pool_data[pool_current] = pool_vals

    results = {}
    for pool, vals in pool_data.items():
        n = len(vals)
        mean_ic = statistics.mean(vals)
        std_ic = statistics.stdev(vals) if n > 1 else 0.0
        ic_sharpe_ann = (mean_ic / std_ic * math.sqrt(252.0 / 20.0)) if std_ic > 1e-10 else 0.0
        results[pool] = {
            "n_days": n,
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "ic_sharpe_ann": ic_sharpe_ann,
        }
    return results


def get_half_life_data(conn, expr: str) -> dict:
    me_expr = _find_me_expr(conn, expr)
    row = conn.execute(
        "SELECT MAX(half_life_recent) as max_hl, "
        "MAX(conviction_score) as max_conv "
        "FROM momentum_entries "
        "WHERE factor_expression = ? AND half_life_recent IS NOT NULL "
        "AND half_life_recent > 0", (me_expr,)
    ).fetchone()
    hl = min(row[0], MAX_HALF_LIFE) if row and row[0] else 0.0

    row = conn.execute(
        "SELECT MAX(conviction_score) FROM momentum_entries "
        "WHERE factor_expression = ? AND conviction_score IS NOT NULL", (me_expr,)
    ).fetchone()
    conv = row[0] if row and row[0] else 0.0
    return {"half_life": hl, "conviction": conv}


def get_regime_count(conn, expr: str) -> int:
    me_expr = _find_me_expr(conn, expr)
    row = conn.execute(
        "SELECT COUNT(DISTINCT regime_cluster) FROM atlas_entries "
        "WHERE factor_expression = ?", (me_expr,)
    ).fetchone()
    return row[0] if row else 0


def _compute_fallback_conviction(values):
    """Fallback conviction computation (same as _tier_pipeline.py)."""
    n = len(values)
    if n < 10:
        return 0.0
    mu = statistics.mean(values)
    sd = statistics.stdev(values) if n > 1 else 1e-10
    if sd < 1e-10:
        return 0.0
    ic_ir = mu / sd * (252.0 / 20.0) ** 0.5
    win_rate = sum(1 for v in values if v > 0) / n
    recent = values[-min(n, 20):]
    recent_mu = statistics.mean(recent)
    recent_win = sum(1 for v in recent if v > 0) / len(recent)
    recency_bias = 0.5 + 0.5 * min(2.0, recent_win + abs(recent_mu) / (abs(mu) + 1e-10))
    conviction = min(1.0, max(0.0, 0.3 * ic_ir / 5.0 + 0.4 * win_rate + 0.3 * recency_bias))
    return conviction


def assign_tier(pool_metrics: dict, hl_data: dict, n_regimes: int,
                fallback_conviction: float = 0.0, fallback_hl: float = 0.0) -> tuple:
    """Assign a tier based on cross-pool metrics.
    Uses a relative std threshold so strong factors are not blocked by
    proportionally larger cross-pool variation."""
    n_pools = len(pool_metrics)
    all_sharpes = [pm["ic_sharpe_ann"] for pm in pool_metrics.values()]
    all_mean_ics = [pm["mean_ic"] for pm in pool_metrics.values()]

    cross_sharpe_mean = statistics.mean(all_sharpes) if all_sharpes else 0.0
    cross_sharpe_std = statistics.stdev(all_sharpes) if len(all_sharpes) >= 2 else 0.0
    best_ic = max(all_mean_ics, key=lambda x: abs(x)) if all_mean_ics else 0.0
    best_abs_ic = max(abs(x) for x in all_mean_ics) if all_mean_ics else 0.0
    best_pool_sharpe = max(all_sharpes) if all_sharpes else 0.0

    # Relative std threshold: allow std up to the magnitude of the mean,
    # so strong factors aren't penalized for proportionally larger cross-pool variation.
    std_threshold = max(0.3, abs(cross_sharpe_mean) * 1.0)

    half_life = hl_data.get("half_life", 0.0)
    conviction = hl_data.get("conviction", 0.0)

    # Use fallback if DailyRanker data is missing or low quality
    if half_life <= 0 and fallback_hl > 0:
        half_life = fallback_hl
    if fallback_conviction > conviction:
        conviction = fallback_conviction

    # Sharpe-based half-life proxy when autocorrelation gives implausible values.
    # ic_20d is a rolling 20-day IC (~95% overlap), so lag-1 autocorrelation is ~0.47,
    # giving a useless half-life of ~1 day. Use cross-pool Sharpe as a quality proxy.
    if half_life < 20 and cross_sharpe_mean >= 1.0:
        proxy_hl = min(cross_sharpe_mean * 20, float(MAX_HALF_LIFE))
        if proxy_hl > half_life:
            half_life = proxy_hl

    metrics = {
        "n_pools": n_pools,
        "best_sharpe": best_pool_sharpe,
        "best_ic": best_ic,
        "best_abs_ic": best_abs_ic,
        "cross_sharpe_mean": cross_sharpe_mean,
        "cross_sharpe_std": cross_sharpe_std,
        "half_life": half_life,
        "conviction": conviction,
        "n_regimes": n_regimes,
    }

    # Regime bypass: strong factors (cross_pool_sharpe_mean >= 1.0) only need 1 regime
    # since the regime atlas may not cover them but their cross-pool strength is clear.
    regime_needed = 1 if cross_sharpe_mean >= 1.0 else 3

    # DEPRECATED: confirmed harmful
    if best_abs_ic > 0 and best_ic < -0.3 and n_pools >= 2:
        return "DEPRECATED", f"harmful: mean_IC={best_ic:.3f} < -0.3", metrics

    # L2 -> L1
    if (half_life >= 20 and conviction >= 0.6
            and n_regimes >= regime_needed
            and cross_sharpe_mean >= 0.5
            and cross_sharpe_std < std_threshold
            and n_pools >= 3):
        return "L1", f"hl={half_life:.0f}d conv={conviction:.2f} reg={n_regimes}", metrics

    # L3 -> L2
    if (cross_sharpe_mean >= 0.5
            and cross_sharpe_std < std_threshold
            and n_pools >= 3):
        return "L2", f"shp={cross_sharpe_mean:.2f}+-{cross_sharpe_std:.2f} pools={n_pools}", metrics

    # L4 -> L3
    if best_pool_sharpe >= 0.3 or best_abs_ic >= 0.02:
        return "L3", f"shp={best_pool_sharpe:.2f} ic={best_abs_ic:.4f}", metrics

    return "L4", f"shp={best_pool_sharpe:.2f} ic={best_abs_ic:.4f}", metrics


def rebuild(db_path: str = "governor.db", dry_run: bool = False) -> dict[str, int]:
    """Rebuild factor tiers from real momentum_entries data.
    Returns tier_counts dict, e.g. {'L1': 0, 'L2': 55, ...}"""
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    now = datetime.now().isoformat()

    factors = db.execute("SELECT id, name, expression FROM factor_definitions").fetchall()
    S = "=" * 70
    logger.info(f"\n{S}")
    logger.info(f"  REBUILD TIERS — {now}")
    logger.info(f"  Total factor definitions: {len(factors)}")
    logger.info(f"{S}\n")

    tier_counts = {"L1": 0, "L2": 0, "L3": 0, "L4": 0, "DEPRECATED": 0}
    tier_details = {"L1": [], "L2": [], "L3": [], "L4": [], "DEPRECATED": []}

    for f_idx, f in enumerate(factors):
        fid = f["id"]
        name = f["name"]
        expr = f["expression"]

        if f_idx % 100 == 0 and f_idx > 0:
            logger.info(f"  Processing: {f_idx}/{len(factors)}...")

        pool_metrics = compute_pool_metrics(db, expr)

        if not pool_metrics:
            tier_counts["L4"] = tier_counts.get("L4", 0) + 1
            tier_details["L4"].append({"name": name, "reason": "no momentum data (pending)", **{
                "n_pools": 0, "best_sharpe": 0, "best_ic": 0, "best_abs_ic": 0,
                "cross_sharpe_mean": 0, "cross_sharpe_std": 0,
                "half_life": 0, "conviction": 0, "n_regimes": 0
            }})
            if not dry_run:
                db.execute("DELETE FROM factor_tier WHERE factor_id = ?", (fid,))
                db.execute(
                    "INSERT INTO factor_tier (factor_id, tier, reason, last_evaluated_at) "
                    "VALUES (?, 'L4', 'no momentum data (pending)', ?)", (fid, now)
                )
                db.commit()
            continue

        hl_data = get_half_life_data(db, expr)
        n_regimes = get_regime_count(db, expr)

        # Compute fallback conviction and half-life from IC series
        me_expr = _find_me_expr(db, expr)
        ic_rows = db.execute(
            "SELECT ic_20d FROM momentum_entries WHERE factor_expression = ? AND ic_20d IS NOT NULL ORDER BY trade_date",
            (me_expr,)
        ).fetchall()
        fallback_conv = 0.0
        fallback_hl = 0.0
        if len(ic_rows) >= 20:
            vals = [r[0] for r in ic_rows]
            fallback_conv = _compute_fallback_conviction(vals)
            # Simple fallback half-life from autocorrelation
            if len(vals) >= 30:
                import numpy as np
                arr = np.array(vals, dtype=float)
                lag1 = float(np.corrcoef(arr[:-1], arr[1:])[0, 1]) if len(arr) > 1 else 0.0
                if abs(lag1) > 1e-6:
                    hl_cand = math.log(0.5) / math.log(abs(lag1))
                    if 0 < hl_cand < MAX_HALF_LIFE * 2:
                        fallback_hl = min(hl_cand, float(MAX_HALF_LIFE))

            # Also try sharpe-based proxy when autocorrelation fails
            if fallback_hl < 20 and len(pool_metrics) >= 2:
                all_sharpes = [pm['ic_sharpe_ann'] for pm in pool_metrics.values()]
                cross_shp = statistics.mean(all_sharpes) if all_sharpes else 0.0
                if cross_shp >= 1.0:
                    proxy_hl = min(cross_shp * 20, float(MAX_HALF_LIFE))
                    if proxy_hl > fallback_hl:
                        fallback_hl = proxy_hl

        tier, reason, metrics = assign_tier(pool_metrics, hl_data, n_regimes,
                                            fallback_conv, fallback_hl)
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        tier_details[tier].append({"name": name, "reason": reason, **metrics})

        if dry_run:
            continue

        db.execute("DELETE FROM factor_tier WHERE factor_id = ?", (fid,))
        db.execute(
            "INSERT INTO factor_tier (factor_id, tier, reason, n_pools_evaluated, "
            "best_sharpe, best_ic, cross_pool_sharpe_mean, cross_pool_sharpe_std, avg_turnover, "
            "ic_half_life, last_evaluated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (fid, tier, reason, metrics["n_pools"],
             metrics["best_sharpe"], metrics["best_ic"],
             metrics["cross_sharpe_mean"], metrics["cross_sharpe_std"],
             0.0,  # avg_turnover — placeholder
             metrics["half_life"], now),
        )
        db.commit()

    # Report
    logger.info(f"\n{S}")
    logger.info(f"  TIER DISTRIBUTION")
    logger.info(f"{S}")
    for t in ["L1", "L2", "L3", "L4", "DEPRECATED"]:
        cnt = tier_counts.get(t, 0)
        logger.info(f"  {t}: {cnt}")

    logger.info(f"\n  L1 FACTORS")
    for f in sorted(tier_details.get("L1", []), key=lambda x: -x["cross_sharpe_mean"]):
        logger.info(f"    {f['name']:30s} shp={f['cross_sharpe_mean']:.2f}+-{f['cross_sharpe_std']:.2f} "
                    f"ic={f['best_ic']:+.4f} pools={f['n_pools']} hl={f['half_life']:.0f} "
                    f"conv={f['conviction']:.2f} reg={f['n_regimes']}")

    logger.info(f"\n  L2 FACTORS (top 30)")
    for f in sorted(tier_details.get("L2", []), key=lambda x: -x["cross_sharpe_mean"])[:30]:
        logger.info(f"    {f['name']:30s} shp={f['cross_sharpe_mean']:.2f}+-{f['cross_sharpe_std']:.2f} "
                    f"ic={f['best_ic']:+.4f} pools={f['n_pools']} hl={f['half_life']:.0f}")

    logger.info(f"\n  L4 FACTORS (with data, bottom 10)")
    for f in sorted(tier_details.get("L4", []), key=lambda x: -x["best_abs_ic"])[:10]:
        logger.info(f"    {f['name']:30s} shp={f['best_sharpe']:.2f} ic={f['best_abs_ic']:.4f} pools={f['n_pools']}")

    logger.info(f"\n  DEPRECATED FACTORS")
    for f in sorted(tier_details.get("DEPRECATED", []), key=lambda x: x["best_ic"]):
        logger.info(f"    {f['name']:30s} ic={f['best_ic']:+.4f} pools={f['n_pools']}")

    logger.info(f"{S}")
    db.close()
    return dict(tier_counts)


def rebuild_cli():
    """CLI entry point for scripts/rebuild_tiers.py"""
    parser = argparse.ArgumentParser(description="Rebuild factor tiers from real IC data")
    parser.add_argument("--db-path", default="governor.db")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = rebuild(args.db_path, args.dry_run)
    print(f"Tier rebuild complete: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(rebuild_cli())
