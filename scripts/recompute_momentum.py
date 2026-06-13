#!/usr/bin/env python3
"""Batch recompute ALL momentum indicators for EVERY entry in momentum_entries.

The existing data has raw daily IC (stored as ic_20d), but momentum indicators
(velocity, half_life, conviction, etc.) were only computed for the LATEST entry
per factor×pool due to a bug in _get_ic_series(). This script recomputes
momentum for every entry, sliding-window style.

Usage:
    python scripts/recompute_momentum.py              # all pools
    python scripts/recompute_momentum.py --pool hs300 # single pool
    python scripts/recompute_momentum.py --dry-run    # preview only
"""
import argparse
import logging
import sys
import os
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("recompute_momentum")

import numpy as np
import pandas as pd
from qsearch.governor.governor_db import GovernorDB
from qsearch.governor.config import GovernorConfig


def compute_momentum_for_series(ic_values: np.ndarray) -> dict:
    """Compute all momentum indicators for the LAST position of an IC series.
    
    ic_values: chronological array of daily IC values (length N).
    Returns dict with all momentum indicators. Returns zeros if insufficient data.
    """
    n = len(ic_values)
    config = GovernorConfig()
    result = {
        "ic_20d": 0.0,
        "ic_velocity": 0.0,
        "ic_acceleration": 0.0,
        "ic_sharpe_60d": 0.0,
        "ic_win_trend": 0.0,
        "regime_alignment": 0.5,  # default until atlas is built
        "cusum_stat": 0.0,
        "decay_slope": 0.0,
        "half_life_recent": 0.0,
        "conviction_score": 0.0,
    }
    
    if n < config.rolling_window:  # 60 days minimum
        if n >= 20:
            result["ic_20d"] = float(ic_values[-20:].mean())
        return result
    
    # ic_20d: mean of last 20 daily IC values
    ic_20d = float(ic_values[-20:].mean())
    result["ic_20d"] = ic_20d
    
    # ic_velocity: (20d mean - previous 20d mean) / 20
    if n >= 40:
        ic_20d_prev = float(ic_values[-40:-20].mean())
        ic_velocity = (ic_20d - ic_20d_prev) / 20.0
        result["ic_velocity"] = ic_velocity
    else:
        ic_velocity = 0.0
        result["ic_velocity"] = 0.0
    
    # ic_acceleration: (velocity - previous velocity) / 20
    if n >= 60:
        ic_20d_lag20 = float(ic_values[-40:-20].mean())
        ic_20d_lag40 = float(ic_values[-60:-40].mean())
        ic_velocity_prev = (ic_20d_lag20 - ic_20d_lag40) / 20.0
        ic_acceleration = (ic_velocity - ic_velocity_prev) / 20.0
        result["ic_acceleration"] = ic_acceleration
    
    # ic_sharpe_60d: mean/std over last 60
    ic_60d = ic_values[-60:]
    ic_sharpe_60d = float(ic_60d.mean() / (ic_60d.std() + 1e-8))
    result["ic_sharpe_60d"] = ic_sharpe_60d
    
    # ic_win_trend: fraction of positive IC in last 20
    ic_win_trend = float((ic_values[-20:] > 0).mean())
    result["ic_win_trend"] = ic_win_trend
    
    # cusum_stat
    if n >= 60:
        cusum_stat = _compute_cusum(ic_values[-60:])
        result["cusum_stat"] = cusum_stat
    else:
        cusum_stat = 0.0
    
    # decay_slope: linear fit over long_window (120)
    window = min(config.long_window, n)
    if window > 1:
        x = np.arange(window)
        y = ic_values[-window:]
        try:
            slope = float(np.polyfit(x, y, 1)[0])
            result["decay_slope"] = slope
        except Exception:
            pass
    
    # half_life: autocorrelation-based
    if n >= 30:
        half_life = _estimate_half_life(ic_values[-60:])
        result["half_life_recent"] = half_life
    
    # conviction: weighted combination
    conviction = _compute_conviction(
        ic_velocity, 0.5, ic_sharpe_60d, cusum_stat,
        config,
    )
    result["conviction_score"] = conviction
    
    return result


def _compute_cusum(ic_window: np.ndarray, k: float = 0.5) -> float:
    """CUSUM statistic for structural break detection."""
    target_mean = np.mean(ic_window)
    target_std = np.std(ic_window) + 1e-8
    if target_std < 1e-10:
        return 0.0
    cusum_pos = 0.0
    cusum_neg = 0.0
    max_stat = 0.0
    for x in ic_window:
        cusum_pos = max(0, cusum_pos + (x - target_mean) / target_std - k)
        cusum_neg = min(0, cusum_neg + (x - target_mean) / target_std + k)
        max_stat = max(max_stat, abs(cusum_pos), abs(cusum_neg))
    return float(max_stat)


def _estimate_half_life(ic_window: np.ndarray) -> float:
    """Half-life from 20-day rolling mean autocorrelation.
    
    Raw daily IC is typically mean-reverting (r1<0), so we smooth
    with a 20-day rolling mean before computing autocorrelation.
    This reveals the signal's true persistence. Clamped to [1, 365].
    """
    if len(ic_window) < 40:
        return 0.0
    recent = ic_window[-60:] if len(ic_window) >= 60 else ic_window
    if len(recent) < 21:
        return 0.0
    smoothed = np.convolve(recent, np.ones(20)/20, mode='valid')
    if len(smoothed) < 10:
        return 0.0
    if np.std(smoothed) < 1e-10:
        return 0.0
    try:
        r1 = np.corrcoef(smoothed[:-1], smoothed[1:])[0, 1]
        if r1 is None or np.isnan(r1) or r1 <= 0 or r1 >= 1:
            return 0.0
        half_life = -np.log(2) / np.log(float(r1))
        return float(np.clip(half_life, 1, 365))
    except Exception:
        return 0.0


def _compute_conviction(ic_velocity, regime_alignment, ic_sharpe_60d, cusum_stat, config):
    """Weighted conviction score."""
    break_penalty = max(0, 1.0 - cusum_stat / 5.0) if cusum_stat > 2.0 else 1.0
    score = (
        config.ic_velocity_weight * np.tanh(ic_velocity * 500)
        + config.regime_alignment_weight * regime_alignment
        + config.ic_sharpe_weight * np.clip(ic_sharpe_60d / 2.0, 0, 1)
        + config.break_penalty_weight * break_penalty
    )
    return float(np.clip(score, 0, 1))


def update_momentum_in_db(db, entries: list[dict]):
    """Batch update momentum entries."""
    with db._get_conn() as conn:
        conn.executemany("""
            INSERT OR REPLACE INTO momentum_entries
            (factor_expression, pool, trade_date,
             ic_20d, ic_velocity, ic_acceleration, ic_sharpe_60d,
             ic_win_trend, regime_alignment, cusum_stat,
             decay_slope, half_life_recent, conviction_score)
            VALUES
            (:factor_expression, :pool, :trade_date,
             :ic_20d, :ic_velocity, :ic_acceleration, :ic_sharpe_60d,
             :ic_win_trend, :regime_alignment, :cusum_stat,
             :decay_slope, :half_life_recent, :conviction_score)
        """, entries)
        conn.commit()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="governor.db")
    parser.add_argument("--pool", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-factors", type=int, default=0)
    args = parser.parse_args()

    db = GovernorDB(args.db_path)
    config = GovernorConfig()

    pools = [args.pool] if args.pool else ["hs300", "csi500", "csi1000"]

    total_updated = 0
    total_skipped = 0

    for pool in pools:
        # Get all factor expressions for this pool
        with db._get_conn() as conn:
            # Only process entries with properly formatted dates (YYYY-MM-DD)
            rows = conn.execute(
                """SELECT DISTINCT me.factor_expression, 
                          COUNT(*) as total,
                          SUM(CASE WHEN me.trade_date GLOB '????-??-??' THEN 1 ELSE 0 END) as valid_dates
                   FROM momentum_entries me
                   WHERE me.pool = ?
                   GROUP BY me.factor_expression
                   ORDER BY me.factor_expression""",
                (pool,),
            ).fetchall()

        logger.info("Pool %s: %d factors", pool, len(rows))

        factors = [(r["factor_expression"], r["total"], r["valid_dates"]) for r in rows]
        if args.max_factors:
            factors = factors[:args.max_factors]

        for idx, (expr, total, valid) in enumerate(factors):
            t0 = time.time()
            
            # Read ALL IC values for this factor×pool, sorted chronologically
            with db._get_conn() as conn:
                ic_rows = conn.execute(
                    """SELECT trade_date, ic_20d
                       FROM momentum_entries
                       WHERE factor_expression = ? AND pool = ?
                         AND trade_date GLOB '????-??-??'
                       ORDER BY trade_date ASC""",
                    (expr, pool),
                ).fetchall()

            if not ic_rows:
                total_skipped += 1
                continue

            dates = [r["trade_date"] for r in ic_rows]
            ic_vals = np.array([r["ic_20d"] for r in ic_rows], dtype=float)

            if len(ic_vals) < 20:
                total_skipped += 1
                continue

            # Compute momentum for each position in the series
            updates = []
            for i in range(len(ic_vals)):
                series = ic_vals[:i + 1]  # growing window
                mom = compute_momentum_for_series(series)
                mom["factor_expression"] = expr
                mom["pool"] = pool
                mom["trade_date"] = dates[i]
                updates.append(mom)

            if args.dry_run:
                last = updates[-1]
                logger.info("  [DRY] %s-%s: %d entries, last: ic_20d=%.4f vel=%.6f conv=%.3f hl=%.1f",
                           expr[:50], pool, len(updates),
                           last["ic_20d"], last["ic_velocity"],
                           last["conviction_score"], last["half_life_recent"])
                continue

            # Batch update
            try:
                update_momentum_in_db(db, updates)
                dt = time.time() - t0
                total_updated += len(updates)
                if idx % 50 == 0 or idx == len(factors) - 1:
                    logger.info("  [%d/%d] %s-%s: %d entries updated (%.1fs)",
                               idx + 1, len(factors), expr[:40], pool, len(updates), dt)
            except Exception as e:
                logger.error("  [%d/%d] FAILED %s: %s", idx + 1, len(factors), expr[:40], e)
                total_skipped += 1

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  RECOMPUTE SUMMARY")
    print(f"  {datetime.now().isoformat()}")
    print(f"{sep}")
    print(f"  Total updated: {total_updated}")
    print(f"  Total skipped: {total_skipped}")
    print(f"{sep}")

    db.close()


if __name__ == "__main__":
    main()
