#!/usr/bin/env python3
"""
Generate daily factor panel for the top cross-asset factors (2021-01-01 ~ 2026-06-20).
使用 v6.1 挖掘出的最佳因子,输出天级别因子数据.

Output:
  output/daily_factors_csi500.csv   — multi-factor daily panel
  output/daily_factors_meta.csv     — factor definitions / metadata
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("generate_factors")

from qsearch.lib.expression import compute_factor_values
from qsearch.data.provider import DataProvider

# ── 1. 因子定义 ──
# Each entry: (name, expression, description, category, horizon_peak)
FACTORS = [
    # ── Baseline stock-only (no cross-asset) ──
    ("baseline_amount", "rank(amount)",
     "成交额排序 — Stock-only baseline: cross-sectional rank of daily amount",
     "BASELINE", 20),
    ("baseline_adv20", "rank(adv20)",
     "20日均量排序 — Stock-only baseline: cross-sectional rank of 20d avg volume",
     "BASELINE", 20),
    ("baseline_mom20", "rank(ts_mean(returns,20))",
     "20日动量排序 — Stock-only baseline: cross-sectional rank of 20d avg return",
     "BASELINE", 20),

    # ── Top v6.1 CA-gated amount — IC=0.069 ──
    ("sig_if_basis_amount",
     "sigmoid((-1)*ts_zscore(if_basis,20))*rank(amount)",
     "IF基差门控成交额 — 当if_basis正向(contango)时放量信号增强, 反向(backwardation)时衰减",
     "CA_AMOUNT", 20),
    ("v4like_fear_amount",
     "where(qvix_300>1.5*ts_mean(qvix_300,20), -rank(amount), rank(amount))",
     "恐慌反转成交额 — 当300隐波超过均值1.5倍时反向做成交额, 否则正向",
     "CA_AMOUNT", 20),
    ("v4like_basis_amount",
     "where(if_basis<0, -rank(amount), rank(amount))",
     "基差反转成交额 — if_basis为负(backwardation)时反向做成交额",
     "CA_AMOUNT", 10),
    ("ca_2sig_amount",
     "(sigmoid((-1)*ts_zscore(if_basis,20))*rank(amount)+sigmoid((-1)*ts_zscore(qvix_300,20))*rank(amount))/2",
     "双CA门控成交额均值 — if_basis × qvix 双门控成交额等权平均",
     "CA_AMOUNT", 20),
    ("dual_sig_amount",
     "sigmoid((-1)*ts_zscore(if_basis,20))*sigmoid((-1)*ts_zscore(qvix_300,20))*rank(amount)",
     "双CA门控成交额乘积 — 仅当 if_basis 和 qvix 同时看多时放量",
     "CA_AMOUNT", 20),

    # ── CA-gated momentum (ρ ~0.33 with amount = genuinely orthogonal) ──
    ("sig_if_basis_mom20",
     "sigmoid((-1)*ts_zscore(if_basis,20))*rank(ts_mean(returns,20))",
     "IF基差门控动量 — 基差正向时放大动量信号, 负向时衰减",
     "CA_MOMENTUM", 10),
    ("sig_qvix_mom20",
     "sigmoid((-1)*ts_zscore(qvix_300,20))*rank(ts_mean(returns,20))",
     "隐波门控动量 — 隐波低位时放大动量信号, 高位时衰减",
     "CA_MOMENTUM", 10),
    ("fear_mom_rev",
     "where(qvix_300>ts_mean(qvix_300,20), rank(-ts_mean(returns,20)), rank(ts_mean(returns,20)))",
     "恐慌动量反转 — 隐波高位时做动量反转, 低位时做动量延续",
     "CA_MOMENTUM", 10),

    # ── CA-gated dual turnover ──
    ("dual_sig_turnover",
     "sigmoid((-1)*ts_zscore(if_basis,20))*sigmoid((-1)*ts_zscore(qvix_300,20))*rank(turnover_rate_f)",
     "双CA门控换手率 — if_basis 和 qvix 同时看多时高换手股票",
     "CA_TURNOVER", 20),

    # ── Money flow (needs moneyflow data) ──
    ("sig_qvix_bigorder",
     "sigmoid((-1)*ts_zscore(qvix_300,20))*rank(big_order_net_pct)",
     "隐波门控大单净流入 — 隐波低位时跟随大单, 高位时反向",
     "CA_MONEYFLOW", 10),
    ("sig_if_basis_bigorder",
     "sigmoid((-1)*ts_zscore(if_basis,20))*rank(big_order_net_pct)",
     "基差门控大单净流入 — 基差正向时跟随大单",
     "CA_MONEYFLOW", 10),

    # ── Value + CA gate (needs daily_basic) ──
    ("sig_qvix_value",
     "sigmoid((-1)*ts_zscore(qvix_300,20))*rank(-pe)",
     "隐波门控低估值 — 隐波低位时更重视低PE股票(价值溢价在平静市更强)",
     "CA_VALUE", 20),
    ("sig_if_basis_value",
     "sigmoid((-1)*ts_zscore(if_basis,20))*rank(-pe)",
     "基差门控低估值 — 基差正向时更重视低PE股票",
     "CA_VALUE", 20),
    ("neglected_stocks",
     "rank(zscore(-total_mv)*zscore(-turnover_rate_f))",
     "被忽视小盘股 — 小市值+低换手 (低关注度溢价)",
     "CA_VALUE", 20),

    # ── Triple composite (needs moneyflow) ──
    ("triple_bear_amount",
     "where(if_basis<0 and qvix_300>ts_mean(qvix_300,20) and big_order_net_pct<0, -rank(amount), rank(amount))",
     "三重看空成交额 — 基差负+隐波高+大单净流出 → 做空高成交额股票",
     "CA_COMPOSITE", 10),
    ("triple_bull_amount",
     "where(if_basis>0 and qvix_300<ts_mean(qvix_300,20) and big_order_net_pct>0, rank(amount), -rank(amount))",
     "三重看多成交额 — 基差正+隐波低+大单净流入 → 做多高成交额股票",
     "CA_COMPOSITE", 20),
]


# ── 2. 数据加载 (同 v6.1) ──

def load_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    dp = DataProvider(cache_dir="data")
    logger.info("Loading %s %s~%s ...", pool, start_date, end_date)
    t0 = time.time()
    df = dp.load_price_data(pool, start_date, end_date)
    logger.info("Loaded base: %d rows, %d stocks, %d dates (%.1fs)",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique(),
                time.time() - t0)

    # Merge daily_basic
    try:
        basic_df = _load_tushare_parquet_dir("daily_basic", start_date, end_date)
        if len(basic_df) > 0:
            keep_cols = ["stock_code", "trade_date", "pe", "pb", "total_mv", "circ_mv",
                         "turnover_rate_f", "volume_ratio"]
            available = [c for c in keep_cols if c in basic_df.columns]
            df = df.merge(basic_df[available], on=["stock_code", "trade_date"], how="left")
            logger.info("  Merged daily_basic: %d cols", len(available))
    except Exception as e:
        logger.warning("  daily_basic merge failed: %s", e)

    # Merge moneyflow
    try:
        flow_df = _load_tushare_parquet_dir("moneyflow", start_date, end_date)
        if len(flow_df) > 0:
            flow_cols = [c for c in flow_df.columns if c not in ("stock_code", "trade_date")]
            df = df.merge(flow_df, on=["stock_code", "trade_date"], how="left")
            if all(c in df.columns for c in ["buy_lg_amount", "sell_lg_amount", "amount"]):
                big_net = (df["buy_lg_amount"].fillna(0) - df["sell_lg_amount"].fillna(0))
                if "buy_elg_amount" in df.columns and "sell_elg_amount" in df.columns:
                    big_net += df["buy_elg_amount"].fillna(0) - df["sell_elg_amount"].fillna(0)
                df["big_order_net_pct"] = big_net / df["amount"].replace(0, np.nan) * 100
                df["big_order_net_pct"] = df["big_order_net_pct"].clip(-100, 100)
                flow_cols.append("big_order_net_pct")
            logger.info("  Merged moneyflow: %d cols", len(flow_cols))
    except Exception as e:
        logger.warning("  moneyflow merge failed: %s", e)

    logger.info("Final: %d rows, %d cols", len(df), len(df.columns))
    return df


def _load_tushare_parquet_dir(api_name: str, start_date: str, end_date: str) -> pd.DataFrame:
    data_dir = Path("data") / "tushare" / api_name
    if not data_dir.exists():
        return pd.DataFrame()
    parts = []
    for fpath in sorted(data_dir.glob("*.parquet")):
        try:
            pdf = pd.read_parquet(fpath)
            if pdf.empty:
                continue
            if "trade_date" in pdf.columns:
                pdf["trade_date"] = pd.to_datetime(pdf["trade_date"])
                if start_date:
                    pdf = pdf[pdf["trade_date"] >= pd.Timestamp(start_date)]
                if end_date:
                    pdf = pdf[pdf["trade_date"] <= pd.Timestamp(end_date)]
            if len(pdf) > 0:
                parts.append(pdf)
        except Exception:
            pass
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


# ── 3. Main ──

def main():
    pool = "csi500"
    start_date = "2021-01-01"
    end_date = "2026-06-20"

    logger.info("=" * 60)
    logger.info("Generate Daily Factor Data — v6.1 Top Factors")
    logger.info("  Pool:  %s", pool)
    logger.info("  Date:  %s ~ %s", start_date, end_date)
    logger.info("=" * 60)

    # Load data
    df = load_data(pool, start_date, end_date)
    if len(df) < 100:
        logger.error("Insufficient data")
        return

    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # Build result DataFrame with id cols
    result = df[["trade_date", "stock_code"]].copy()
    result["trade_date"] = pd.to_datetime(result["trade_date"]).dt.strftime("%Y-%m-%d")

    # Compute each factor
    total = len(FACTORS)
    success = 0
    meta_rows = []

    for idx, (name, expr, desc, cat, horizon) in enumerate(FACTORS):
        t0 = time.time()
        try:
            v = compute_factor_values(expr, df)
            if v is None or not isinstance(v, pd.Series):
                logger.warning("  [%d/%d] %s: no output", idx + 1, total, name)
                continue
            if v.nunique() <= 1:
                logger.warning("  [%d/%d] %s: constant value", idx + 1, total, name)
                continue
            result[name] = v.values
            dt = time.time() - t0
            coverage = v.notna().mean() * 100
            logger.info("  [%d/%d] %s: %.1fs, coverage=%.0f%%",
                        idx + 1, total, name, dt, coverage)
            meta_rows.append({
                "name": name, "expression": expr, "category": cat,
                "description": desc, "horizon_peak_days": horizon,
                "compute_time_s": round(dt, 2), "coverage_pct": round(coverage, 1),
            })
            success += 1
        except Exception as e:
            logger.warning("  [%d/%d] %s FAILED: %s", idx + 1, total, name, e)

    # Save panel CSV
    out_path = Path("output") / f"daily_factors_{pool}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False, float_format="%.6f")
    logger.info("Saved %s: %d rows × %d cols", out_path, result.shape[0], result.shape[1])

    # Save meta CSV
    meta_path = Path("output") / f"daily_factors_meta.csv"
    pd.DataFrame(meta_rows).to_csv(meta_path, index=False)
    logger.info("Saved %s: %d factors", meta_path, len(meta_rows))

    # Summary
    n_stocks = result["stock_code"].nunique()
    n_dates = result["trade_date"].nunique()
    print()
    print("=" * 60)
    print(f"  DONE: {success}/{total} factors computed")
    print(f"  Panel: {result.shape[0]} rows, {n_stocks} stocks, {n_dates} dates")
    print(f"  Output: output/daily_factors_{pool}.csv")
    print(f"  Meta:   output/daily_factors_meta.csv")
    print("=" * 60)

    # Print quick stats for each factor
    print()
    print(f"  {'Name':30s} {'Mean':>8s} {'Std':>8s} {'Min':>8s} {'Max':>8s} {'Cov%':>6s}")
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")
    for name, _, _, _, _ in FACTORS:
        if name in result.columns:
            s = result[name]
            print(f"  {name:30s} {s.mean():8.4f} {s.std():8.4f} {s.min():8.4f} {s.max():8.4f} {s.notna().mean()*100:5.0f}%")


if __name__ == "__main__":
    main()
