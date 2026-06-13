#!/usr/bin/env python3
"""
Merge QuantGPT factor data from strategies/governor.db into main governor.db

CRITICAL FINDING:
  Main governor.db momentum_entries stops at 2025-12-31 (6 months stale).
  QuantGPT has data through 2026-06-08 — fills the 2026 gap.
  Main has NO momentum data for csi1000/csi2000 pools at all.
  Main has NO daily_ic_entries / lifecycle / ensemble / capacity data.

This script is the ACTUAL merge into production database, unlike the
earlier migration which only wrote to strategies/governor.db.

Usage: cd /Users/fengzhi/Downloads/git2/qsearch && python3 strategies/merge_into_main.py
"""

import sqlite3
from datetime import datetime
import sys
import os

MAIN_DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "governor.db")
MIGRATED_DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "strategies", "governor.db")

CORE_FACTORS = [
    ("rank(-ts_std(rank(amount), 20))", "AmountStd", "volume_volatility", "L1"),
    ("ts_mean(returns, 10)", "Mom10", "momentum_short", "L1"),
    ("ts_mean(returns, 20)", "Mom20", "momentum_medium", "L2"),
    ("rank(ts_corr(returns, volume, 20))", "VolCorr", "return_volume_correlation", "L2"),
    ("-ts_mean(returns, 5)", "Rev5", "momentum_short", "L3"),
    ("rank(negate(ts_corr(close, volume, 10)))", "CorrCV10", "price_volume_correlation", "L3"),
    ("ts_mean(returns, 40)", "Mom40", "momentum_long", "L3"),
    ("rank(negate(ts_corr(close, volume, 5)))", "CorrCV5", "price_volume_correlation", "L4"),
    ("rank(negate(ts_corr(close, volume, 20)))", "CorrCV20", "price_volume_correlation", "L4"),
    ("rank(-atr(5))", "LowVol5", "volatility", "L4"),
    ("rank(-atr(10))", "LowVol10", "volatility", "L4"),
    ("rank(-atr(20))", "LowVol20", "volatility", "L4"),
    ("rank(-atr(30))", "LowVol30", "volatility", "L4"),
    ("rank(-atr(60))", "LowVol60", "volatility", "L4"),
    ("rank(-ts_std(rank(returns), 13))", "StdRet13", "volatility", "L4"),
    ("rank(-ts_std(rank(returns), 15))", "StdRet15", "volatility", "L4"),
]

MAIN_POOLS = ["hs300", "csi500", "csi1000", "csi2000"]


def merge():
    t0 = datetime.now()
    print(f"[{t0.strftime('%H:%M:%S')}] Starting merge...")
    print(f"  Main DB ({os.path.getsize(MAIN_DB)/1024/1024:.0f}MB): {MAIN_DB}")
    print(f"  Source DB ({os.path.getsize(MIGRATED_DB)/1024/1024:.0f}MB): {MIGRATED_DB}")

    main = sqlite3.connect(MAIN_DB)
    main.row_factory = sqlite3.Row
    main.execute("PRAGMA journal_mode=WAL")
    main.execute("PRAGMA synchronous=OFF")
    main.execute("PRAGMA cache_size=-800000")  # 800MB cache

    print(f"  Attaching source database...")
    main.execute(f"ATTACH DATABASE '{MIGRATED_DB}' AS m")

    # ── 1. Create daily_ic_entries table if not exists ──
    main.execute("""
        CREATE TABLE IF NOT EXISTS daily_ic_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            factor_expression TEXT NOT NULL,
            pool TEXT NOT NULL,
            trade_date TEXT NOT NULL,
            ic_value REAL,
            n_stocks INTEGER,
            UNIQUE(factor_expression, pool, trade_date)
        )
    """)
    print("  ✓ daily_ic_entries table created")

    # ── 2. Merge momentum_entries ──
    # For hs300/csi500: fills 2026 gap (main stops at 2025-12-31)
    # For csi1000/csi2000: completely new pools (main has zero)
    print("  Merging momentum_entries...")
    main.execute("""
        INSERT OR IGNORE INTO momentum_entries
        (factor_expression, pool, trade_date, ic_20d, ic_velocity, ic_acceleration,
         ic_sharpe_60d, ic_win_trend, regime_alignment, cusum_stat, decay_slope,
         half_life_recent, conviction_score)
        SELECT factor_expression, pool, trade_date, ic_20d, ic_velocity, ic_acceleration,
               ic_sharpe_60d, ic_win_trend, regime_alignment, cusum_stat, decay_slope,
               half_life_recent, conviction_score
        FROM m.momentum_entries
        WHERE pool IN ('hs300', 'csi500', 'csi1000', 'csi2000')
    """)
    main.commit()

    # ── 3. Merge daily_ic_entries ──
    print("  Merging daily_ic_entries...")
    main.execute("""
        INSERT OR IGNORE INTO daily_ic_entries
        (factor_expression, pool, trade_date, ic_value, n_stocks)
        SELECT factor_expression, pool, trade_date, ic_value, n_stocks
        FROM m.daily_ic_entries
    """)
    main.commit()

    # ── 4. Merge lifecycle_entries ──
    print("  Merging lifecycle_entries...")
    main.execute("""
        INSERT OR IGNORE INTO lifecycle_entries
        (factor_expression, pool, stage, started_at, ended_at)
        SELECT factor_expression, pool, stage, started_at, ended_at
        FROM m.lifecycle_entries
    """)
    main.commit()

    # ── 5. Merge ensemble_entries ──
    print("  Merging ensemble_entries...")
    before_ens = main.execute("SELECT COUNT(*) FROM ensemble_entries").fetchone()[0]
    main.execute("""
        INSERT OR REPLACE INTO ensemble_entries
        (trade_date, pool, factor_weights, conviction_score, n_factors, status)
        SELECT trade_date, pool, factor_weights, conviction_score, n_factors, status
        FROM m.ensemble_entries
    """)
    main.commit()

    # ── 6. Merge capacity_entries ──
    print("  Merging capacity_entries...")
    main.execute("""
        INSERT OR IGNORE INTO capacity_entries
        (factor_expression, pool, max_aum, expected_slippage, liquidity_score, updated_at)
        SELECT factor_expression, pool, max_aum, expected_slippage, liquidity_score, updated_at
        FROM m.capacity_entries
    """)
    main.commit()

    # ── 7. Add QuantGPT factor definitions ──
    print("  Adding factor definitions...")
    added_defs = 0
    for expr, name, family, tier in CORE_FACTORS:
        existing = main.execute(
            "SELECT id FROM factor_definitions WHERE name=? OR expression=?",
            (name, expr)
        ).fetchone()
        if not existing:
            main.execute("""
                INSERT INTO factor_definitions
                (name, expression, normalized_expr, family, operators, fields, status, created_at)
                VALUES (?, ?, ?, ?, '[]', '[]', 'active', ?)
            """, (name, expr, expr.replace(" ", "").lower(), family, datetime.now().isoformat()))
            added_defs += 1
    main.commit()
    print(f"    Added {added_defs} new factor definitions")

    # ── 8. Add QuantGPT core factors to active_factors ──
    print("  Adding to active_factors...")
    now = datetime.now().isoformat()
    added_active = 0
    for expr, name, family, tier in CORE_FACTORS:
        for pool in MAIN_POOLS:
            exists = main.execute(
                "SELECT COUNT(*) FROM active_factors WHERE expression=? AND pool=? AND status='active'",
                (expr, pool)
            ).fetchone()[0]
            if exists == 0:
                main.execute("""
                    INSERT INTO active_factors
                    (expression, normalized_expr, family, operators, fields, pool, horizon,
                     added_at, status, tier)
                    VALUES (?, ?, ?, '[]', '[]', ?, 5, ?, 'active', ?)
                """, (expr, expr.replace(" ", "").lower(), family, pool, now, tier))
                added_active += 1
    main.commit()
    print(f"    Added {added_active} new active_factors entries")

    # ── 9. Detach and close ──
    main.execute("DETACH DATABASE m")
    main.close()

    elapsed = (datetime.now() - t0).total_seconds()
    print(f"\n✅ Merge complete in {elapsed:.1f}s")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("MERGE SUMMARY")
    print("=" * 60)
    
    conn = sqlite3.connect(MAIN_DB)
    conn.row_factory = sqlite3.Row
    
    tables_to_check = [
        "momentum_entries", "daily_ic_entries", "lifecycle_entries",
        "ensemble_entries", "capacity_entries", "active_factors",
        "factor_definitions", "regime_entries"
    ]
    for table in tables_to_check:
        try:
            total = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            by_pool = conn.execute(
                f"SELECT pool, COUNT(*) as cnt FROM {table} GROUP BY pool ORDER BY cnt DESC"
            ).fetchall()
            pool_info = ", ".join([f"{r['pool']}:{r['cnt']}" for r in by_pool]) if by_pool else "no pool data"
            print(f"  {table:25s}: {total:>8d} entries  [{pool_info}]")
        except Exception as e:
            print(f"  {table:25s}: ERROR - {e}")
    
    # Show latest momentum dates by pool
    print("\n  Latest momentum_entries dates:")
    for pool in ["hs300", "csi500", "csi1000", "csi2000", "sz50"]:
        row = conn.execute(
            "SELECT MAX(trade_date) as max_date FROM momentum_entries WHERE pool=?",
            (pool,)
        ).fetchone()
        if row and row['max_date']:
            print(f"    {pool:12s}: {row['max_date']}")
        else:
            print(f"    {pool:12s}: NO DATA")
    
    # Show ensemble signals
    print("\n  Ensemble signals:")
    ens = conn.execute(
        "SELECT trade_date, pool, conviction_score FROM ensemble_entries ORDER BY trade_date DESC LIMIT 5"
    ).fetchall()
    for e in ens:
        print(f"    {e['trade_date']} {e['pool']:10s} conviction={e['conviction_score']:.3f}")
    
    conn.close()

    print(f"\n{'=' * 60}")
    print(f"Changes effective immediately for Governor system.")
    print(f"Next step: verify with governor momentum rank/lifecycle commands.")


if __name__ == "__main__":
    merge()
