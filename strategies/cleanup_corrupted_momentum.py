#!/usr/bin/env python3
"""
Clean up corrupted momentum_entries in main governor.db caused by merge.

Issue: merge_into_main.py copied entries with:
  1. Timestamp-formatted trade_dates ('2026-05-26 00:00:00') — 288 entries
  2. Numeric trade_dates ('104', '115', '116'...) — 3,581 entries

These are invalid and must be removed.
"""

import sqlite3
import os

MAIN_DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "governor.db")

def cleanup():
    conn = sqlite3.connect(MAIN_DB)
    conn.execute("PRAGMA journal_mode=WAL")

    # Delete entries with numeric or timestamp trade_dates
    result = conn.execute("""
        DELETE FROM momentum_entries
        WHERE trade_date NOT GLOB '20[0-9][0-9]-[0-1][0-9]-[0-3][0-9]'
    """)
    deleted = result.rowcount

    # Verify the rest are clean
    remaining = conn.execute("SELECT COUNT(*) FROM momentum_entries").fetchone()[0]
    invalid = conn.execute("""
        SELECT COUNT(*) FROM momentum_entries
        WHERE trade_date NOT GLOB '20[0-9][0-9]-[0-1][0-9]-[0-3][0-9]'
    """).fetchone()[0]

    conn.commit()
    conn.close()

    print(f"Deleted {deleted} corrupted entries")
    print(f"Remaining valid entries: {remaining}")
    print(f"Remaining invalid entries: {invalid}")

    # Show date range by pool
    conn2 = sqlite3.connect(MAIN_DB)
    rows = conn2.execute("""
        SELECT pool, MIN(trade_date), MAX(trade_date), COUNT(*)
        FROM momentum_entries GROUP BY pool ORDER BY pool
    """).fetchall()
    print("\nMomentum entries by pool:")
    for r in rows:
        print(f"  {r[0]:12s}: {r[3]:>8d} entries  [{r[1]} to {r[2]}]")
    conn2.close()

if __name__ == "__main__":
    cleanup()
