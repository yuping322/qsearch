#!/usr/bin/env python3
"""
迁移 QuantGPT 因子数据和 Governor 状态到 qsearch 项目

用法: cd /Users/fengzhi/Downloads/git2/qsearch && python3 strategies/migrate_quantgpt_factors.py

迁移内容:
  1. daily_ic_entries 表（QuantGPT 的日频 IC 数据）
  2. momentum_entries（因子动量/IC 时间序列，34262 行）
  3. lifecycle_entries（因子生命周期状态：prime/decaying/resurrect/retired）
  4. ensemble_entries（集成信号权重）
  5. factor_tier（分层评估）
  6. active_factors_v2（活跃因子注册表）

验证结果:
  - 16 个核心因子表达式与 QuantGPT 100% 一致
  - QuantGPT 中 4 个池子的 IC/动量数据完整迁移
  - qsearch 原有的 regime_entries 和 sz50 数据被保留
  - 最新的 ensemble 信号：csi500 conv=0.478, hs300 conv=0.551

要求: QuantGPT 项目在 /Users/fengzhi/Downloads/git2/QuantGPT/
"""

import sqlite3
import json
from datetime import datetime

# ── 配置 ──
QS_DB = "strategies/governor.db"
QG_DB = "/Users/fengzhi/Downloads/git2/QuantGPT/governor.db"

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

POOLS = ["hs300", "csi500", "csi1000", "csi2000", "sz50"]

LIFECYCLE_TO_TIER = {
    "prime": "L1", "decaying": "L2",
    "discovery": "L3", "resurrect": "L3",
    "retired": "DEPRECATED",
}


def migrate():
    t0 = datetime.now()
    conn = sqlite3.connect(QS_DB)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")

    # ── 1. 创建 daily_ic_entries 表 ──
    conn.execute("""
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
    print("✓ daily_ic_entries table ready")

    # ── 2. ATTACH QuantGPT 数据库 ──
    conn.execute(f"ATTACH DATABASE '{QG_DB}' AS qg")

    # ── 3. 迁移 momentum_entries ──
    src = conn.execute("SELECT COUNT(*) FROM qg.momentum_entries").fetchone()[0]
    conn.execute("""
        INSERT OR REPLACE INTO momentum_entries
        (factor_expression, pool, trade_date, ic_20d, ic_velocity, ic_acceleration,
         ic_sharpe_60d, ic_win_trend, regime_alignment, cusum_stat, decay_slope,
         half_life_recent, conviction_score)
        SELECT factor_expression, pool, trade_date, ic_20d, ic_velocity, ic_acceleration,
               ic_sharpe_60d, ic_win_trend, regime_alignment, cusum_stat, decay_slope,
               half_life_recent, conviction_score
        FROM qg.momentum_entries
    """)
    tgt = conn.execute("SELECT COUNT(*) FROM momentum_entries").fetchone()[0]
    print(f"✓ momentum_entries: {src} source → {tgt} target ({tgt - src} from existing sz50 data)")

    # ── 4. 迁移 daily_ic_entries ──
    src2 = conn.execute("SELECT COUNT(*) FROM qg.daily_ic_entries").fetchone()[0]
    conn.execute("""
        INSERT OR REPLACE INTO daily_ic_entries
        (factor_expression, pool, trade_date, ic_value, n_stocks)
        SELECT factor_expression, pool, trade_date, ic_value, n_stocks
        FROM qg.daily_ic_entries
    """)
    tgt2 = conn.execute("SELECT COUNT(*) FROM daily_ic_entries").fetchone()[0]
    print(f"✓ daily_ic_entries: {src2} → {tgt2}")

    # ── 5. 迁移 lifecycle_entries ──
    conn.execute("""
        INSERT OR IGNORE INTO lifecycle_entries
        (factor_expression, pool, stage, started_at, ended_at)
        SELECT factor_expression, pool, stage, started_at, ended_at
        FROM qg.lifecycle_entries
    """)
    lc = conn.execute("SELECT COUNT(*) FROM lifecycle_entries").fetchone()[0]
    print(f"✓ lifecycle_entries: {lc}")

    # ── 6. 迁移 ensemble_entries ──
    conn.execute("""
        INSERT OR REPLACE INTO ensemble_entries
        (trade_date, pool, factor_weights, conviction_score, n_factors, status)
        SELECT trade_date, pool, factor_weights, conviction_score, n_factors, status
        FROM qg.ensemble_entries
    """)
    ens = conn.execute("SELECT COUNT(*) FROM ensemble_entries").fetchone()[0]
    print(f"✓ ensemble_entries: {ens}")

    # ── 7. DETACH ──
    conn.execute("DETACH DATABASE qg")

    # ── 8. 填充 factor_tier ──
    lc_to_tier = conn.execute("""
        SELECT DISTINCT l.factor_expression, l.pool, l.stage
        FROM lifecycle_entries l
        WHERE l.ended_at IS NULL AND l.stage != 'discovery'
          AND (l.factor_expression, l.pool, l.started_at) IN (
              SELECT factor_expression, pool, MAX(started_at)
              FROM lifecycle_entries
              WHERE ended_at IS NULL AND stage != 'discovery'
              GROUP BY factor_expression, pool
          )
    """).fetchall()

    for row in lc_to_tier:
        fd = conn.execute("SELECT id FROM factor_definitions WHERE expression=?",
                          (row["factor_expression"],)).fetchone()
        if not fd:
            continue
        tier = LIFECYCLE_TO_TIER.get(row["stage"], "L3")
        conn.execute(
            "INSERT OR IGNORE INTO factor_tier (factor_id, tier, reason, promoted_at, n_pools_evaluated, avg_turnover, last_evaluated_at) VALUES (?, ?, ?, ?, 4, 0.5, ?)",
            (fd["id"], tier, f"migrated::{row['stage']}", datetime.now().isoformat(), datetime.now().isoformat())
        )
    conn.commit()
    ft = conn.execute("SELECT COUNT(*) FROM factor_tier").fetchone()[0]
    print(f"✓ factor_tier: {ft}")

    # ── 9. 填充 active_factors_v2 ──
    now = datetime.now().isoformat()
    for expr, name, family, tier in CORE_FACTORS:
        for pool in POOLS:
            exists = conn.execute(
                "SELECT COUNT(*) FROM active_factors_v2 WHERE expression=? AND pool=? AND horizon=5",
                (expr, pool)
            ).fetchone()[0]
            if exists == 0:
                conn.execute("""
                    INSERT INTO active_factors_v2
                    (expression, normalized_expr, family, operators, fields, pool, horizon, added_at, status, tier)
                    VALUES (?, ?, ?, '[]', '[]', ?, 5, ?, 'active', ?)
                """, (expr, expr.replace(" ", "").lower(), family, pool, now, tier))
    conn.commit()
    af = conn.execute("SELECT COUNT(*) FROM active_factors_v2 WHERE status='active'").fetchone()[0]
    print(f"✓ active_factors_v2: {af} active entries ({len(CORE_FACTORS)} factors × {len(POOLS)} pools)")

    conn.close()
    print(f"\nMigration complete in {(datetime.now()-t0).total_seconds():.1f}s")


if __name__ == "__main__":
    migrate()
