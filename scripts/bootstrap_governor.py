#!/usr/bin/env python3
"""
bootstrap_governor.py — Bootstrap the Governor system with real data.

This script seeds the governor.db with:
  1. regime_entries — 6D regime vectors for all 4 pools (CSI500/HS300/CSI1000/SZ50)
  2. atlas_entries — regime-specific IC performance for all 67 active factors
  3. momentum_entries — daily IC series for all active factors
  4. lifecycle_entries — initial lifecycle stages
  5. ensemble_entries — first adaptive ensemble signal

Then runs the adaptive ensemble to generate today's signal.
"""

import json, os, sys, time, logging, math
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "governor.db")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

POOLS = ["csi500", "hs300", "csi1000", "sz50"]
START = "2023-06-01"
END = "2026-06-10"


def load_active_expressions(db):
    """Load all active factor expressions from governor.db."""
    import sqlite3
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT id, expression, family, pool, source_theme FROM active_factors WHERE status='active' ORDER BY id"
    ).fetchall()
    conn.close()
    return [{"id": r[0], "expression": r[1], "family": r[2], "pool": r[3], "source_theme": r[4]} for r in rows]


def seed_regime_entries(db, dp):
    """Seed regime_entries table with 6D regime vectors for all pools."""
    import sqlite3
    from qsearch.core.regime import detect_regime_historical

    conn = sqlite3.connect(db)
    total = 0
    for pool in POOLS:
        logger.info(f"  Computing regime vectors for {pool}...")
        df = detect_regime_historical(pool=pool, start=START, end=END)
        if df is None or len(df) == 0:
            logger.warning(f"  No regime data for {pool}")
            continue

        col_map = [
            ("trend_raw", -1, 1),
            ("vol_raw", 0, 1),
            ("liq_raw", 0, 1),
            ("style_raw", -1, 1),
            ("size_raw", -1, 1),
            ("disp_raw", 0, 1),
        ]

        rows_to_insert = []
        for _, row in df.iterrows():
            vec = {}
            for col, dmin, dmax in col_map:
                val = row.get(col)
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    val = 0.0
                vec[col.split("_")[0]] = float(val)
            rows_to_insert.append({
                "trade_date": str(row["trade_date"])[:10],
                "pool": pool,
                "trend": vec.get("trend", 0.0),
                "volatility": vec.get("vol", 0.0),
                "liquidity": vec.get("liq", 0.0),
                "style": vec.get("style", 0.0),
                "size": vec.get("size", 0.0),
                "dispersion": vec.get("disp", 0.0),
                "regime_cluster": 0,
            })

        if rows_to_insert:
            conn.executemany("""
                INSERT OR REPLACE INTO regime_entries
                (trade_date, pool, trend, volatility, liquidity, style, size, dispersion, regime_cluster)
                VALUES (:trade_date, :pool, :trend, :volatility, :liquidity, :style, :size, :dispersion, :regime_cluster)
            """, rows_to_insert)
            conn.commit()
            total += len(rows_to_insert)
            logger.info(f"    Inserted {len(rows_to_insert)} regime entries for {pool}")

    conn.close()
    logger.info(f"  Total regime entries seeded: {total}")
    return total


def compute_ic_for_factor(expr, df, pool):
    """Compute daily cross-sectional Rank IC for a factor expression."""
    from qsearch.lib.expression import parse_expression
    from qsearch.services.offline.batch_ic import _cross_sectional_ic_numpy, _compute_forward_returns_per_stock

    try:
        fv = parse_expression(expr)(df)
        if fv is None:
            return None, None

        if hasattr(fv, 'index') and hasattr(fv.index, 'names') and len(fv.index.names) >= 2:
            dft = df.set_index(["trade_date", "stock_code"])
            dft["_fv"] = fv
            dft = dft.reset_index()
            fv_array = dft["_fv"].values
        else:
            fv_array = fv.values if hasattr(fv, 'values') else np.array(fv)

        if len(fv_array) != len(df):
            return None, None

        fwd_ret = _compute_forward_returns_per_stock(df, holding_period=5)
        valid_fwd = ~np.isnan(fwd_ret)
        if not valid_fwd.any():
            return None, None

        ic_series = _cross_sectional_ic_numpy(
            fv_array, fwd_ret, df["trade_date"].values, valid_fwd
        )

        if len(ic_series) == 0:
            return None, None

        return ic_series, df["trade_date"].unique()
    except Exception as e:
        logger.debug(f"    IC compute error for {expr[:50]}: {e}")
        return None, None


def seed_atlas_and_momentum(db, dp):
    """Seed atlas_entries and momentum_entries for all active factors."""
    import sqlite3
    from qsearch.lib.expression import parse_expression
    from qsearch.services.offline.batch_ic import _cross_sectional_ic_numpy, _compute_forward_returns_per_stock

    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row

    factors = load_active_expressions(db)
    logger.info(f"  Processing {len(factors)} active factors...")

    # Load regime data
    regime_data = {}
    for pool in POOLS:
        rows = conn.execute(
            "SELECT trade_date, trend, volatility, liquidity, style, size, dispersion, regime_cluster FROM regime_entries WHERE pool=? ORDER BY trade_date",
            (pool,)
        ).fetchall()
        if rows:
            regime_data[pool] = [dict(r) for r in rows]

    # Load price data once per pool
    pool_dfs = {}
    for pool in POOLS:
        logger.info(f"  Loading {pool} price data...")
        df = dp.load_price_data(pool, START, END)
        if df is not None and len(df) > 100:
            df = df.copy()
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            df = df.sort_values(["stock_code", "trade_date"])
            df["daily_ret"] = df.groupby("stock_code", group_keys=False)["close"].transform(
                lambda x: x.pct_change()
            ).fillna(0.0)
            pool_dfs[pool] = df
            logger.info(f"    {len(df)} rows, {df['stock_code'].nunique()} stocks, {df['trade_date'].nunique()} dates")

    atlas_count = 0
    momentum_count = 0

    for fi, factor in enumerate(factors):
        expr = factor["expression"]

        for pool in POOLS:
            if pool not in pool_dfs:
                continue
            df = pool_dfs[pool]

            ic_series, dates = compute_ic_for_factor(expr, df, pool)
            if ic_series is None or len(ic_series) < 20:
                continue

            # Seed atlas_entries
            pool_regimes = regime_data.get(pool, [])
            if pool_regimes:
                regime_dates = {r["trade_date"][:10]: r["regime_cluster"] for r in pool_regimes}
                unique_dates = sorted(df["trade_date"].unique())
                ic_by_regime = defaultdict(list)

                for i, date in enumerate(unique_dates):
                    if i >= len(ic_series):
                        break
                    date_str = str(date)[:10]
                    cluster = regime_dates.get(date_str, 0)
                    ic_by_regime[cluster].append(float(ic_series[i]))

                for cluster, ic_vals in ic_by_regime.items():
                    if len(ic_vals) < 5:
                        continue
                    ic_mean = float(np.mean(ic_vals))
                    ic_std = float(np.std(ic_vals)) if len(ic_vals) > 1 else 0.001
                    ic_ir = ic_mean / ic_std if ic_std > 1e-8 else 0.0
                    ic_win_rate = float(np.sum(np.array(ic_vals) > 0) / len(ic_vals))

                    conn.execute("""
                        INSERT OR REPLACE INTO atlas_entries
                        (factor_expression, pool, regime_cluster, ic_mean, ic_ir, ic_win_rate,
                         ls_sharpe, ls_return, turnover, n_observations, ic_stability, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, 0.0, 0.0, 0.0, ?, 0.0, ?)
                    """, (expr, pool, int(cluster), round(ic_mean, 6), round(ic_ir, 4),
                          round(ic_win_rate, 4), len(ic_vals), datetime.now().isoformat()))
                    atlas_count += 1

            # Seed momentum_entries
            unique_dates = sorted(df["trade_date"].unique())
            for i, date in enumerate(unique_dates):
                if i >= len(ic_series):
                    break
                ic_val = float(ic_series[i])

                lookback = min(20, i + 1)
                if lookback >= 5:
                    recent_ic = ic_series[max(0, i - 19):i + 1]
                    ic_20d = float(np.mean(recent_ic))
                    ic_velocity = float(np.mean(recent_ic[-5:]) - np.mean(recent_ic[:5])) / max(5, 1) if len(recent_ic) >= 10 else 0.0
                    ic_sharpe_60d = float(np.mean(recent_ic) / (np.std(recent_ic) + 1e-8))
                    ic_win_trend = float(np.sum(recent_ic > 0) / len(recent_ic))
                else:
                    ic_20d = ic_val
                    ic_velocity = 0.0
                    ic_sharpe_60d = 0.0
                    ic_win_trend = 0.5 if ic_val > 0 else 0.0

                regime_alignment = 0.5
                cusum_stat = 0.0
                decay_slope = 0.0
                half_life_recent = 0.0
                conviction_score = 0.0

                try:
                    conn.execute("""
                        INSERT OR REPLACE INTO momentum_entries
                        (factor_expression, pool, trade_date, ic_20d, ic_velocity, ic_acceleration,
                         ic_sharpe_60d, ic_win_trend, regime_alignment, cusum_stat, decay_slope,
                         half_life_recent, conviction_score)
                        VALUES (?, ?, ?, ?, ?, 0.0, ?, ?, ?, ?, ?, ?, ?)
                    """, (expr, pool, str(date)[:10], round(ic_20d, 6), round(ic_velocity, 8),
                          round(ic_sharpe_60d, 4), round(ic_win_trend, 4),
                          round(regime_alignment, 4), round(cusum_stat, 4),
                          round(decay_slope, 8), round(half_life_recent, 4),
                          round(conviction_score, 4)))
                    momentum_count += 1
                except Exception:
                    pass

            conn.commit()

        if (fi + 1) % 10 == 0:
            logger.info(f"    Processed {fi + 1}/{len(factors)} factors...")

    conn.close()
    logger.info(f"  Atlas entries seeded: {atlas_count}")
    logger.info(f"  Momentum entries seeded: {momentum_count}")
    return atlas_count, momentum_count


def seed_lifecycle(db):
    """Seed lifecycle_entries for all active factors."""
    import sqlite3
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row

    factors = load_active_expressions(db)
    count = 0
    for factor in factors:
        expr = factor["expression"]
        for pool in POOLS:
            existing = conn.execute(
                "SELECT id FROM lifecycle_entries WHERE factor_expression=? AND pool=?",
                (expr, pool)
            ).fetchone()
            if existing:
                continue
            conn.execute("""
                INSERT INTO lifecycle_entries
                (factor_expression, pool, stage, started_at, ended_at)
                VALUES (?, ?, 'discovery', ?, NULL)
            """, (expr, pool, datetime.now().isoformat()))
            count += 1
    conn.commit()
    conn.close()
    logger.info(f"  Lifecycle entries seeded: {count}")
    return count


def generate_ensemble_signal(db):
    """Generate today's adaptive ensemble signal."""
    import sqlite3
    from qsearch.governor.adaptive_ensemble import AdaptiveEnsemble
    from qsearch.governor.config import GovernorConfig
    from qsearch.governor.data_provider import GovernorDataProvider
    from qsearch.governor.regime_atlas import AtlasBuilder
    from qsearch.governor.governor_db import GovernorDB

    gdb = GovernorDB(db)
    gdb.init_schema()
    config = GovernorConfig()
    dp = GovernorDataProvider(data_dir=DATA_DIR)
    builder = AtlasBuilder(gdb, dp, None, config)

    for pool in POOLS:
        logger.info(f"\n  Generating ensemble signal for {pool}...")
        for version in [2, 3, 4]:
            try:
                ensemble = AdaptiveEnsemble(gdb, builder, dp, None, config, version=version)
                signal = ensemble.generate_today_signal(pool, n_stocks=20, version=version)
                logger.info(f"    V{version}: status={signal.status}, conviction={signal.conviction:.4f}, "
                           f"factors={len(signal.factors_used)}, stocks={len(signal.stocks)}")
                if signal.factors_used:
                    for f in signal.factors_used[:5]:
                        logger.info(f"      - {f[:80]}")
            except Exception as e:
                logger.warning(f"    V{version} failed: {e}")

    gdb.close()


def main():
    t0 = time.time()
    print("=" * 80)
    print("  GOVERNOR BOOTSTRAP")
    print(f"  Started: {datetime.now().isoformat()}")
    print("=" * 80)

    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=DATA_DIR)

    # Step 1: Seed regime entries
    print("\n\n  --- STEP 1: Seed Regime Entries ---")
    n_regime = seed_regime_entries(DB_PATH, dp)
    print(f"  Result: {n_regime} regime entries")

    # Step 2: Seed atlas and momentum entries
    print("\n\n  --- STEP 2: Seed Atlas & Momentum Entries ---")
    n_atlas, n_momentum = seed_atlas_and_momentum(DB_PATH, dp)
    print(f"  Result: {n_atlas} atlas entries, {n_momentum} momentum entries")

    # Step 3: Seed lifecycle entries
    print("\n\n  --- STEP 3: Seed Lifecycle Entries ---")
    n_lifecycle = seed_lifecycle(DB_PATH)
    print(f"  Result: {n_lifecycle} lifecycle entries")

    # Step 4: Generate ensemble signal
    print("\n\n  --- STEP 4: Generate Ensemble Signal ---")
    generate_ensemble_signal(DB_PATH)

    elapsed = time.time() - t0
    print(f"\n{'=' * 80}")
    print(f"  Bootstrap complete in {elapsed:.1f}s")
    print(f"  Next: run 'python -m qsearch.governor.main momentum rank --pool csi500'")
    print(f"        run 'python -m qsearch.governor.main ensemble signal --pool csi500'")


if __name__ == "__main__":
    main()
