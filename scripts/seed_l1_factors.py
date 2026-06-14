#!/usr/bin/env python3
"""seed_l1_factors.py — 注入 FACTOR_INVENTORY.md 的 57 个 L1 因子到 governor.db.

执行:
  python scripts/seed_l1_factors.py [--db PATH] [--dry-run]

作用:
  - 清理现有 source_theme='FACTOR_INVENTORY_L1' 的条目
  - 注入 57 个 L1 因子到 active_factors 表
  - 非 pool-specific 因子注入 4 个池 (hs300, csi500, csi1000, csi2000)
  - pool-specific 因子仅注入指定池
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import sys
from pathlib import Path
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("seed_l1")

# ── 配置 ──
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "governor.db"
POOLS = ["hs300", "csi500", "csi1000", "csi2000"]
DEFAULT_IC = 0.035

# ── 57 个 L1 因子定义 ──
# 每个条目: (name, expression, style, family, pool_specific)
# pool_specific: None 表示所有池, 否则为指定池列表

L1_FACTORS: list[tuple[str, str, str, str, list[str] | None]] = [
    # ── 简单技术因子 (18) ──
    ("macd_dif_signal", "rank(macd_dif_10d_20d)", "tech", "tech", None),
    ("rsi_14d_oversold", "rank(rsi(close, 14) - 50)", "tech", "tech", None),
    ("volume_20d_mean_ratio", "rank(volume / ts_mean(volume, 20))", "tech", "tech", None),
    ("return_20d_momentum", "rank(ts_mean(returns, 20))", "tech", "tech", None),
    ("obv_accumulate", "rank(obv(close, volume))", "tech", "tech", None),
    ("bollinger_upper_breakout", "rank(close / boll_mid(close, 20) - 1)", "tech", "tech", None),
    ("sigmoid_volatility", "rank(sigmoid(ts_zscore(close, 20)))", "tech", "tech", None),
    ("tanh_normalized_vol", "rank(tanh(ts_zscore(close, 60)))", "tech", "tech", None),
    ("sqrt_volume_surge", "rank(sqrt(volume / ts_mean(volume, 20)))", "tech", "tech", None),
    ("power_03_momentum", "rank(sign_power(ts_delta(close, 20), 0.3))", "tech", "tech", None),
    ("ts_rank_momentum5", "rank(ts_rank(close, 5))", "tech", "tech", None),
    ("ts_rank_momentum20", "rank(ts_rank(close, 20))", "tech", "tech", None),
    ("ts_rank_momentum60", "rank(ts_rank(close, 60))", "tech", "tech", None),
    ("ts_cov_return_volume", "rank(ts_cov(returns, volume, 20))", "tech", "tech", None),
    ("ts_decay_ret_momentum", "rank(ts_decay_linear(returns, 10))", "tech", "tech", None),
    ("ts_zscore_trend", "rank(ts_zscore(close, 20))", "tech", "tech", None),
    ("margin_buy_intensity", "rank(margin_buy_amount / amount)", "tech", "tech", None),
    ("downside_vol_ratio", "rank(ts_mean(returns, 20) / ts_std(returns, 20))", "lowvol", "lowvol", None),

    # ── 通用 quantgpt 因子 (6) ──
    ("qg_mpc_margin_mom_13",
     "rank(-1 * ts_corr(ts_delta(margin_buy_amount, 13), ts_sum(returns, 13), 10))",
     "moneyflow", "quantgpt", None),
    ("qg_mpc_price_conv_5",
     "rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_delta(close, 5), 8))",
     "moneyflow", "quantgpt", None),
    ("qg_mpc_margin_mom_5",
     "rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_sum(returns, 5), 10))",
     "moneyflow", "quantgpt", None),
    ("qg_quality_val_combo",
     "rank(rank(rank(-1*ts_corr(ts_delta(current_ratio,10),ts_sum(returns,10),5))) + rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))))",
     "quality", "quantgpt", None),
    ("qg_roe_mom_20",
     "rank(-1 * ts_corr(ts_delta(roe, 20), ts_sum(returns, 20), 5))",
     "quality", "quantgpt", None),
    ("qg_bps_val_mom",
     "rank(rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))) + rank(rank(rank(netprofit_yoy)*rank(-skew(close,25)))))",
     "quality", "quantgpt", None),

    # ── Pool-specific quantgpt 因子 (12) ──
    # bpsval variants (csi1000)
    ("qg2_bpsval_L1_csi1000h5_s9_1",
     "rank(rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))) + rank(rank(rank(netprofit_yoy)*rank(-skew(close,25)))))",
     "composite", "quantgpt", ["csi1000"]),
    ("qg2_bpsval_L1_csi1000h5_s8_2",
     "rank(rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))) + rank(rank(rank(netprofit_yoy)*rank(-skew(close,25)))))",
     "composite", "quantgpt", ["csi1000"]),
    # mp conv variants (csi1000)
    ("qg2_mpc_L1_csi1000h5_s10_1",
     "rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_sum(returns, 5), 10))",
     "composite", "quantgpt", ["csi1000"]),
    ("qg2_mpc_L1_csi1000h5_s10_2",
     "rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_delta(close, 5), 8))",
     "composite", "quantgpt", ["csi1000"]),
    ("qg2_mpc_L1_csi1000h5_s9_1",
     "rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_sum(returns, 5), 10))",
     "composite", "quantgpt", ["csi1000"]),
    ("qg2_mpc_L1_csi1000h5_s9_2",
     "rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_delta(close, 5), 8))",
     "composite", "quantgpt", ["csi1000"]),
    # qualval variants (2 csi1000 + 1 csi500 + 1 csi1000)
    ("qg2_qualval_L1_csi1000h5_s10_1",
     "rank(rank(rank(-1*ts_corr(ts_delta(current_ratio,10),ts_sum(returns,10),5))) + rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))))",
     "composite", "quantgpt", ["csi1000"]),
    ("qg2_qualval_L1_csi1000h5_s10_2",
     "rank(rank(rank(-1*ts_corr(ts_delta(current_ratio,10),ts_sum(returns,10),5))) + rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))))",
     "composite", "quantgpt", ["csi1000"]),
    ("qg2_qualval_L1_csi500h5_s10_3",
     "rank(rank(rank(-1*ts_corr(ts_delta(current_ratio,10),ts_sum(returns,10),5))) + rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))))",
     "composite", "quantgpt", ["csi500"]),
    ("qg2_qualval_L1_csi1000h5_s9_4",
     "rank(rank(rank(-1*ts_corr(ts_delta(current_ratio,10),ts_sum(returns,10),5))) + rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))))",
     "composite", "quantgpt", ["csi1000"]),
    # roeret variants (csi1000)
    ("qg2_roeret_L1_csi1000h5_s9_1",
     "rank(-1 * ts_corr(ts_delta(roe, 20), ts_sum(returns, 20), 5))",
     "composite", "quantgpt", ["csi1000"]),
    ("qg2_roeret_L1_csi1000h5_s9_2",
     "rank(-1 * ts_corr(ts_delta(roe, 20), ts_sum(returns, 20), 5))",
     "composite", "quantgpt", ["csi1000"]),

    # ── 基础动量/波动因子 (21) ──
    ("AmountStd", "rank(-ts_std(rank(amount), 20))", "tech", "volatility", None),
    ("Mom10", "ts_mean(returns, 10)", "momentum", "momentum", None),
    ("VolCorr", "rank(ts_corr(returns, volume, 20))", "tech", "momentum", None),
    ("Mom5", "ts_mean(returns, 5)", "tech", "smoothing", None),
    ("Mom60", "ts_mean(returns, 60)", "tech", "smoothing", None),
    ("VolStd10", "rank(volume/ts_mean(volume, 10))", "lowvol", "smoothing", None),
    ("Mom20", "ts_mean(returns, 20)", "momentum", "momentum", None),
    ("Mom40", "ts_mean(returns, 40)", "momentum", "momentum", None),
    ("CorrCV10", "rank(negate(ts_corr(close, volume, 10)))", "tech", "momentum", None),
    ("CorrCV5", "rank(negate(ts_corr(close, volume, 5)))", "tech", "momentum", None),
    ("CorrCV20", "rank(negate(ts_corr(close, volume, 20)))", "tech", "momentum", None),
    ("LowVol5", "rank(-atr(5))", "lowvol", "volatility", None),
    ("LowVol10", "rank(-atr(10))", "lowvol", "volatility", None),
    ("LowVol14", "rank(-atr(14))", "lowvol", "volatility", None),
    ("LowVol20", "rank(-atr(20))", "lowvol", "volatility", None),
    ("LowVol30", "rank(-atr(30))", "lowvol", "volatility", None),
    ("LowVol60", "rank(-atr(60))", "lowvol", "volatility", None),
    ("StdRet13", "rank(-ts_std(rank(returns), 13))", "lowvol", "volatility", None),
    ("StdRet15", "rank(-ts_std(rank(returns), 15))", "lowvol", "volatility", None),
    ("Rev5", "-ts_mean(returns, 5)", "momentum", "reversal", None),
    ("VolAmt", "rank(amount/ts_mean(amount, 20))", "tech", "volume", None),
]


def normalize_expr(expression: str) -> str:
    if not expression:
        return ""
    return re.sub(r"\s+", "", expression).lower()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Inject FACTOR_INVENTORY L1 factors into governor.db")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to governor.db")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be done without modifying")
    args = parser.parse_args()

    db_path = args.db
    dry_run = args.dry_run

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")

    # Ensure schema exists
    from qsearch.governor.ingestion import ActiveFactorsManager
    ActiveFactorsManager.init_schema(conn)

    # 1. Clean up existing FACTOR_INVENTORY_L1 entries
    existing = conn.execute(
        "SELECT COUNT(*) as cnt FROM active_factors WHERE source_theme = 'FACTOR_INVENTORY_L1'"
    ).fetchone()["cnt"]
    logger.info("[Seed] Existing FACTOR_INVENTORY_L1 entries: %d", existing)

    if not dry_run:
        conn.execute("DELETE FROM active_factors WHERE source_theme = 'FACTOR_INVENTORY_L1'")
        conn.commit()
        logger.info("[Seed] Cleared %d old FACTOR_INVENTORY_L1 entries", existing)

    # 2. Inject fresh factors
    now = datetime.now().isoformat()
    inserted = 0
    skipped = 0

    for name, expression, style, family, pool_specific in L1_FACTORS:
        pools = pool_specific if pool_specific else POOLS
        normalized = normalize_expr(expression)

        for pool in pools:
            # Check if already exists (by expression + pool)
            existing_row = conn.execute(
                "SELECT id FROM active_factors WHERE normalized_expr = ? AND pool = ?",
                (normalized, pool),
            ).fetchone()
            if existing_row:
                skipped += 1
                continue

            if dry_run:
                logger.info("  Would insert: %s (pool=%s, family=%s)", name, pool, family)
                inserted += 1
                continue

            try:
                conn.execute(
                    """INSERT INTO active_factors
                       (expression, normalized_expr, family, operators, fields,
                        pool, horizon, source_file, source_theme, source_group, added_at, status, tier,
                        offline_rank_ic, offline_ic_ir, offline_sharpe, offline_turnover)
                       VALUES (?, ?, ?, '[]', '[]', ?, 5, 'seed_l1_factors.py',
                               'FACTOR_INVENTORY_L1', ?, ?, 'active', 'L1', ?, 0, 0, 0)""",
                    (
                        expression,
                        normalized,
                        family,
                        pool,
                        "",      # source_group: empty per grill decision
                        now,
                        DEFAULT_IC,
                    ),
                )
                inserted += 1
            except sqlite3.IntegrityError:
                skipped += 1
                continue

        if not dry_run and inserted % 20 == 0:
            conn.commit()

    if not dry_run:
        conn.commit()

    # 3. Verify
    total = conn.execute(
        "SELECT COUNT(*) as cnt FROM active_factors WHERE source_theme = 'FACTOR_INVENTORY_L1'"
    ).fetchone()["cnt"]

    by_pool = conn.execute(
        "SELECT pool, COUNT(*) as cnt FROM active_factors WHERE source_theme = 'FACTOR_INVENTORY_L1' GROUP BY pool"
    ).fetchall()

    by_family = conn.execute(
        "SELECT family, COUNT(*) as cnt FROM active_factors WHERE source_theme = 'FACTOR_INVENTORY_L1' GROUP BY family ORDER BY cnt DESC"
    ).fetchall()

    logger.info("")
    logger.info("=" * 50)
    logger.info("  Seed Summary")
    logger.info("=" * 50)
    logger.info("  Total injected:  %d", total)
    logger.info("  Newly inserted:  %d", inserted)
    logger.info("  Skipped (dup):   %d", skipped)
    logger.info("")
    logger.info("  By pool:")
    for r in by_pool:
        logger.info("    %s: %d", r["pool"], r["cnt"])
    logger.info("")
    logger.info("  By family:")
    for r in by_family:
        logger.info("    %s: %d", r["family"], r["cnt"])

    conn.close()


if __name__ == "__main__":
    main()
