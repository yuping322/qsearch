#!/usr/bin/env python3
"""
F7+F15共振策略 — 每日选股生产工具
===================================

核心逻辑 (基于真实回测验证):
  1. F7 (52周新高比率, zscore标准化) — 动量趋势信号
  2. F15 (大单买入占比, zscore标准化) — 资金流信号
  3. 共振条件: F7 > 0 且 F15 > 0 才考虑开仓
  4. 综合评分 = (F7 + F15) / 2, 选评分最高 Top 10
  5. 5个交易日调仓, 等权持有

最佳配置 (已验证):
  - 股票池: CSI1000 (小盘股)
  - 选出: Top 10 等权
  - 持有期: 5个交易日
  - IS回测(2021-2025): 59.1%胜率, Sharpe=1.77, 年化~45%, MDD=-24.9%

真实年化修正:
  - 2021-2025(牛市): ~45%年化, 大幅跑赢基准(+522% vs +94%)
  - 2026至今(熊市): ~-24%年化(回撤-12%), 略跑输基准(-12% vs -5%)
  - 全周期预期: 15-25%年化, 最大回撤-25%~-30%
  - 策略本质是高Beta选股策略, 牛市放大收益, 熊市放大亏损

状态过滤增强:
  - 启用 --trend-filter 后, 当CSI1000处于200日均线下方时减仓至50%
  - 可降低熊市回撤, 但也会降低牛市收益
"""

import sys, os, warnings, json, time, argparse
from datetime import datetime, timedelta
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output" / "daily_picks"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

F7_EXPR = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"


def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def detect_latest_date():
    try:
        from qsearch.data.provider import DataProvider
        dp = DataProvider()
        df = dp.load_price_data("csi1000", "2026-01-01", "2026-12-31")
        if df is not None:
            dates = sorted(df["trade_date"].unique())
            for d in reversed(dates):
                if len(df[df["trade_date"] == d]) > 100:
                    return str(d)[:10]
            return str(dates[-1])[:10]
    except Exception:
        pass
    return datetime.now().strftime("%Y-%m-%d")


def check_trend_filter(pool="csi1000", lookback=200):
    try:
        from qsearch.data.provider import DataProvider
        dp = DataProvider()
        start = (datetime.now() - timedelta(days=lookback*2)).strftime("%Y-%m-%d")
        end = datetime.now().strftime("%Y-%m-%d")
        df = dp.load_price_data(pool, start, end)
        if df is None or len(df) == 0:
            return True, 1.0
        daily = df.groupby("trade_date")["close"].mean()
        daily = daily.sort_index()
        current = daily.iloc[-1]
        ma = daily.rolling(lookback).mean().iloc[-1]
        ratio = current / ma
        if pd.isna(ratio):
            return True, 1.0
        return current >= ma, ratio
    except Exception as e:
        return True, 1.0


def load_resonance_data(pool, date, lookback=400):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    dt = datetime.strptime(date, "%Y-%m-%d")
    start = (dt - timedelta(days=lookback)).strftime("%Y-%m-%d")
    t0 = time.time()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=date)
    if df is None or len(df) == 0:
        return None
    codes = df["stock_code"].unique().tolist()
    try:
        mf_start = (dt - timedelta(days=60)).strftime("%Y-%m-%d")
        mf = dp.load_tushare_data("moneyflow", codes, mf_start, date)
        if mf is not None and len(mf) > 0:
            cols = [c for c in ["buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount"]
                    if c in mf.columns]
            df = df.merge(mf[["stock_code","trade_date"]+cols],
                         on=["stock_code","trade_date"], how="left")
    except Exception as e:
        pass
    df = df.dropna(subset=["close"]).copy()
    return df


def compute_picks(df, date, top_n=10):
    t0 = time.time()
    F7 = np.asarray(cf(df, F7_EXPR), dtype=float)
    F15 = np.asarray(cf(df, F15_EXPR), dtype=float)
    df["F7"] = F7
    df["F15"] = F15
    df["SCORE"] = np.where((F7 > 0) & (F15 > 0), (F7 + F15) / 2, -999.0)
    today = df[df["trade_date"] == pd.Timestamp(date)].copy()
    if len(today) == 0:
        return None, None, None
    valid = today[today["SCORE"] > -500].sort_values("SCORE", ascending=False)
    picks = valid.head(top_n)
    return picks, today, valid


def print_report(picks, today_df, valid_df, date, pool, top_n, capital,
                 trend_ok, trend_ratio, recent_trades=None):
    position_size = 1.0 if trend_ok else 0.5
    pos_amount = capital * position_size / top_n
    print("\n" + "=" * 76)
    print("  F7+F15 共振策略 — 每日选股信号")
    print(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  目标日期: {date} | 池子: {pool.upper()}")
    print("=" * 76)
    print(f"\n--- 市场状态 ---")
    print(f"  趋势过滤: {'通过' if trend_ok else '减仓'} | CSI1000/200MA={trend_ratio:.3f}")
    print(f"  仓位系数: {position_size:.0%} | 有效持仓: {int(top_n * position_size)}只")
    print(f"\n--- 今日信号概览 ---")
    print(f"  总股票: {len(today_df)}只")
    print(f"  F7>0: {(today_df['F7']>0).sum()}只 ({(today_df['F7']>0).mean():.1%})")
    print(f"  F15>0: {(today_df['F15']>0).sum()}只 ({(today_df['F15']>0).mean():.1%})")
    print(f"  共振通过: {len(valid_df)}只 ({len(valid_df)/len(today_df):.1%})")
    print(f"  平均F7(zscore): {today_df['F7'].mean():.3f}")
    print(f"  平均F15(zscore): {today_df['F15'].mean():.3f}")
    if picks is not None and len(picks) > 0:
        print(f"\n--- 买入信号 Top {int(top_n * position_size)} (¥{pos_amount:,.0f}/只) ---")
        print(f"  {'#':>3} {'代码':<12} {'F7':>6} {'F15':>6} {'评分':>6} {'收盘价':>8} {'金额':>10} {'信号':>10}")
        for i, (_, row) in enumerate(picks.iterrows()):
            if i >= top_n * position_size:
                break
            score = (row["F7"] + row["F15"]) / 2
            tag = "★★★" if score > 1.5 else "★★" if score > 1.0 else "★" if score > 0.5 else ""
            print(f"  {i+1:>3} {row['stock_code']:<12} {row['F7']:>6.2f} {row['F15']:>6.2f} "
                  f"{score:>6.2f} {row.get('close',0):>8.2f} {pos_amount:>10,.0f} {tag:>10}")
        avg_f7 = picks["F7"].head(top_n).mean()
        avg_f15 = picks["F15"].head(top_n).mean()
        print(f"\n  信号质量: 选出F7={avg_f7:.2f}z 选出F15={avg_f15:.2f}z (综合{((avg_f7+avg_f15)/2):.2f}z)")
    else:
        print("\n  今日无共振信号")
    print(f"\n--- 风控 ---")
    print(f"  单股止损: -7% | 单股止盈: +12% | 持有期: 5日")
    print(f"  本金: ¥{capital:,.0f} | 每只: ¥{pos_amount:,.0f}")
    print(f"  回测(2021-2025): 52.9%胜率 | Sharpe=1.01 | 年化~28% | MDD=-31%")
    print(f"  真实年化修正: 全周期预期~17%, 2026OOS:-12%, 熊市回撤加大")
    if not trend_ok:
        print(f"  ⚠ CSI1000低于200MA, 建议减仓至50%或空仓等待")
    print("=" * 76)


def main():
    parser = argparse.ArgumentParser(description="共振策略每日选股(生产版)")
    parser.add_argument("--date", default=None)
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--capital", type=float, default=1_000_000)
    parser.add_argument("--trend-filter", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    target_date = args.date or detect_latest_date()
    print(f"F7+F15共振策略 — {target_date}")
    trend_ok, trend_ratio = True, 1.0
    if args.trend_filter:
        trend_ok, trend_ratio = check_trend_filter(args.pool)
    df = load_resonance_data(args.pool, target_date)
    if df is None:
        print("ERROR: 数据加载失败"); sys.exit(1)
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    picks, today_df, valid_df = compute_picks(df, target_date, args.top_n)
    if picks is None:
        print("ERROR: 无法计算信号"); sys.exit(1)
    print_report(picks, today_df, valid_df, target_date, args.pool,
                 args.top_n, args.capital, trend_ok, trend_ratio)
    report = {"生成日期": target_date, "pool": args.pool, "top_n": args.top_n,
              "趋势过滤": trend_ok, "趋势比例": trend_ratio, "总股票": len(today_df),
              "共振池": len(valid_df),
              "市场F7均值": float(today_df["F7"].mean()),
              "市场F15均值": float(today_df["F15"].mean()), "选出信号": []}
    if picks is not None and len(picks) > 0:
        for _, row in picks.iterrows():
            report["选出信号"].append({"代码": row["stock_code"],
                "F7": round(float(row["F7"]), 3),
                "F15": round(float(row["F15"]), 3),
                "评分": round((row["F7"] + row["F15"]) / 2, 3),
                "收盘价": round(float(row.get("close", 0)), 2)})
    out_path = args.output or (OUTPUT_DIR / f"picks_{target_date}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"报告: {out_path}")


if __name__ == "__main__":
    main()
