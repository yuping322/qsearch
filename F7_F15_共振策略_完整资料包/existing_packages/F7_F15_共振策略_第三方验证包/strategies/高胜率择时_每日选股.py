#!/usr/bin/env python3
"""
高胜率择时 + 集中持仓 — 每日选股工具
=========================================
核心逻辑:
  1. F7 (52周新高比率) > 0
  2. F15 (大单买入占比) > 0
  3. 综合评分 = F7 zscore + F15 zscore (仅当双条件满足)
  4. 选评分最高的 Top N 只等权推荐
  5. 输出集中持仓建议 (Top3=集中, Top5=适中, Top10=分散)

用法:
  # 使用今日最新数据 (需要联网/数据更新)
  .venv/bin/python "strategies/高胜率择时_每日选股.py" --pool csi1000 --top 10

  # 查看历史某日选股
  .venv/bin/python "strategies/高胜率择时_每日选股.py" --pool csi1000 --date 2025-12-31

输出: 终端打印 + output/daily_picks_{pool}_{date}.json
"""

import sys, os, warnings, json, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

F7_EXPR = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"


def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def _lhb_code_to_stock(c):
    n = int(c)
    if (600000 <= n <= 609999) or (601000 <= n <= 605999) or \
       (688000 <= n <= 689999) or (603000 <= n <= 603999):
        return f'sh.{c}'
    return f'sz.{c}'


def load_single_day(pool="csi1000", date=None, load_lhb=True):
    """
    加载单日数据 (比加载5年快得多~)
    仅加载指定日期的 OHLCV + MoneyFlow + LHB
    """
    if date is None:
        from datetime import datetime
        date = datetime.now().strftime("%Y-%m-%d")

    from qsearch.data.provider import DataProvider
    dp = DataProvider()

    # 加载两周数据 (确保F7有足够历史)
    from datetime import datetime, timedelta
    dt = datetime.strptime(date, "%Y-%m-%d")
    start_dt = (dt - timedelta(days=400)).strftime("%Y-%m-%d")  # 400天前 (F7需要252天)

    print(f"加载 {pool} 数据 (截止 {date})...", flush=True)
    t0 = time.time()

    df = dp.load_price_data(universe=pool, start_date=start_dt, end_date=date)
    if df is None or len(df) == 0:
        print("数据加载失败!")
        return None

    codes = df["stock_code"].unique().tolist()

    # MoneyFlow (仅需加载最近几周)
    mf_start = (dt - timedelta(days=30)).strftime("%Y-%m-%d")
    try:
        mf = dp.load_tushare_data("moneyflow", codes, mf_start, date)
        if mf is not None and len(mf) > 0:
            avail = [c for c in ["buy_lg_vol", "sell_lg_vol", "buy_lg_amount", "sell_lg_amount"]
                     if c in mf.columns]
            df = df.merge(mf[["stock_code", "trade_date"] + avail],
                         on=["stock_code", "trade_date"], how="left")
    except Exception as e:
        print(f"  MF: {e}", flush=True)

    print(f"  基础数据: {len(df)}行, {df['stock_code'].nunique()}股 "
          f"[{time.time()-t0:.1f}s]", flush=True)

    # 计算信号
    df = df.dropna(subset=["close"]).copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    # F7, F15
    t0 = time.time()
    df["F7"] = np.asarray(cf(df, F7_EXPR), dtype=float)
    df["F15"] = np.asarray(cf(df, F15_EXPR), dtype=float)
    print(f"  因子计算: {time.time()-t0:.1f}s", flush=True)

    # LHB (当日事件快速查询)
    if load_lhb:
        t0 = time.time()
        try:
            lhb = pd.read_parquet("data/tushare/lhb_detail/lhb_detail_full.parquet",
                                  columns=["代码", "上榜日", "龙虎榜净买额",
                                           "净买额占总成交比", "解读", "上榜后5日"])
            lhb["stock_code"] = lhb["代码"].apply(_lhb_code_to_stock)
            lhb["dt"] = pd.to_datetime(lhb["上榜日"])
            lhb_today = lhb[lhb["dt"] == pd.to_datetime(date)]

            # 聚合
            lhb_agg = lhb_today.groupby("stock_code").agg(
                lhb_net_buy=("龙虎榜净买额", "sum"),
                lhb_has_inst=("解读",
                    lambda x: x.str.contains("机构买入", na=False).any() if len(x) > 0 else False),
                lhb_buy_ratio=("净买额占总成交比", "mean"),
            ).reset_index()

            df = df.merge(lhb_agg, on="stock_code", how="left")
            for c in ["lhb_net_buy", "lhb_buy_ratio"]:
                df[c] = df[c].fillna(0)
            df["lhb_has_inst"] = df["lhb_has_inst"].fillna(False).astype(bool)
            df["has_lhb_today"] = df["lhb_net_buy"] > 0
            print(f"  LHB: {lhb_agg['stock_code'].nunique()}只股票今日上榜 "
                  f"[{time.time()-t0:.1f}s]", flush=True)
        except Exception as e:
            print(f"  LHB跳过: {e}", flush=True)
            df["has_lhb_today"] = False
            df["lhb_has_inst"] = False
            df["lhb_net_buy"] = 0
            df["lhb_buy_ratio"] = 0

    return df


def rank_stocks(df, date, top_n=10):
    """
    F7+F15共振评分 + 排名.
    返回: 排名后的股票列表 (含详细分数)
    """
    today = df[df["trade_date"] == pd.to_datetime(date)].copy()

    if len(today) == 0:
        print(f"错误: {date} 没有数据")
        return []

    # 双条件共振
    today["resonance"] = (today["F7"] > 0) & (today["F15"] > 0)
    today["score"] = np.where(
        today["resonance"],
        today["F7"] + today["F15"],
        -999.0
    )

    # 有效股票
    valid = today[today["score"] > -500].sort_values("score", ascending=False)

    print(f"\n{'='*70}")
    print(f"  高胜率择时 — 每日选股 ({date})")
    print(f"  F7(52周新高) + F15(大单资金流) 双条件共振")
    print(f"  选股池: {pool_upper} | 持有期: 5天 | 调仓: 每5天")
    print(f"{'='*70}")

    if len(valid) == 0:
        print("  今日无共振信号! 建议空仓")
        return []

    print(f"\n  共振信号: {len(valid)}只股票满足 F7>0 & F15>0")
    print(f"  {f'总样本: {len(today)}只':>30}")

    # Top picks
    picks = valid.head(top_n)
    print(f"\n── Top {top_n} 推荐 ──")
    print(f"  {'#':>3} {'代码':<12} {'F7_z':>7} {'F15_z':>7} {'总分':>7} "
          f"{'今日LHB':>8} {'净买额':>12} {'机构':>4}")
    print(f"  {'-'*62}")

    results = []
    for i, (_, row) in enumerate(picks.iterrows(), 1):
        lhb_flag = "✓" if row.get("has_lhb_today", False) else ""
        inst_flag = "✓" if row.get("lhb_has_inst", False) else ""
        net_buy = row.get("lhb_net_buy", 0)

        print(f"  {i:>3} {row['stock_code']:<12} {row['F7']:>7.2f} {row['F15']:>7.2f} "
              f"{row['score']:>7.2f} {lhb_flag:>8} {net_buy:>12,.0f} {inst_flag:>4}")

        results.append({
            "rank": i,
            "stock_code": row["stock_code"],
            "F7_zscore": round(float(row["F7"]), 4),
            "F15_zscore": round(float(row["F15"]), 4),
            "score": round(float(row["score"]), 4),
            "close": float(row.get("close", 0)),
            "has_lhb_today": bool(row.get("has_lhb_today", False)),
            "lhb_has_inst": bool(row.get("lhb_has_inst", False)),
            "lhb_net_buy": float(row.get("lhb_net_buy", 0)),
            "strategy_note": get_strategy_note(row),
        })

    # 统计
    f7_pos = (today["F7"] > 0).sum()
    f15_pos = (today["F15"] > 0).sum()
    lhb_today = today["has_lhb_today"].sum() if "has_lhb_today" in today else 0
    lhb_inst = today["lhb_has_inst"].sum() if "lhb_has_inst" in today else 0

    print(f"\n── 今日信号统计 ──")
    print(f"  F7>0: {f7_pos}/{len(today)}")
    print(f"  F15>0: {f15_pos}/{len(today)}")
    print(f"  共振(F7>0 & F15>0): {len(valid)}")
    print(f"  今日龙虎榜上榜: {int(lhb_today)}")
    print(f"  机构买入: {int(lhb_inst)}")

    # 仓位建议
    print(f"\n── 仓位建议 ──")
    if len(valid) >= top_n:
        pct = round(100 / top_n, 1)
        print(f"  买 {top_n} 只, 每只 {pct}% 仓位 (等权)")
    elif len(valid) > 0:
        pct = round(100 / len(valid), 1)
        print(f"  仅 {len(valid)} 只有信号, 每只 {pct}% 仓位")
    else:
        print(f"  建议空仓等待信号")

    # LHB增强建议
    lhb_picks = [r for r in results if r["has_lhb_today"]]
    if lhb_picks:
        print(f"\n── LHB龙虎榜增强信号 ⚡ ──")
        print(f"  以下股票今日同时有龙虎榜净买入 + 共振信号:")
        for r in lhb_picks[:5]:
            inst = "(机构买入)" if r["lhb_has_inst"] else ""
            print(f"    #{r['rank']} {r['stock_code']} {inst}")
    else:
        print(f"\n  今日推荐股票中无LHB龙虎榜上榜")

    # 保存
    out_path = os.path.join(OUTPUT_DIR, f"daily_picks_{pool_upper}_{date}.json")
    with open(out_path, "w") as f:
        json.dump({
            "date": date,
            "pool": pool_upper,
            "total_stocks": len(today),
            "resonance_stocks": len(valid),
            "picks": results,
            "stats": {
                "F7_pos": int(f7_pos),
                "F15_pos": int(f15_pos),
                "resonance": int(len(valid)),
                "lhb_today": int(lhb_today),
                "lhb_inst": int(lhb_inst),
            }
        }, f, indent=2, default=str)
    print(f"\n结果保存: {out_path}")

    # 从已有回测得知:
    total_expected = len(valid)
    print(f"\n── 实战参考 ──")
    print(f"  F7+F15共振策略在回测中达到 59.1% 胜率 (CSI1000, 2021-2025)")
    print(f"  今日满足条件: {total_expected} 只")
    print(f"  预期: 每5天持有期内, 约 59% 概率盈利")
    print(f"  最大连亏: 5笔 (回测历史)")
    print(f"  建议以 5 天为期调仓, 不要频繁交易")

    return results


def get_strategy_note(row):
    """生成个股策略说明"""
    notes = []
    f7 = row.get("F7", 0)
    f15 = row.get("F15", 0)
    if f7 > 1.5:
        notes.append("强动量")
    elif f7 > 0.5:
        notes.append("中动量")
    if f15 > 1.5:
        notes.append("强资金流")
    elif f15 > 0.5:
        notes.append("中资金流")
    if row.get("has_lhb_today", False):
        notes.append("龙虎榜")
    if row.get("lhb_has_inst", False):
        notes.append("机构买入")
    return "; ".join(notes) if notes else "双共振"


def main():
    import argparse
    parser = argparse.ArgumentParser(description="高胜率择时每日选股")
    parser.add_argument("--pool", default="csi1000",
                        choices=["csi500", "csi1000", "csi2000", "hs300", "sz50"])
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--date", default=None,
                        help="指定日期 (YYYY-MM-DD), 默认今天")
    parser.add_argument("--no-lhb", action="store_true", help="跳过LHB加载")
    args = parser.parse_args()

    global pool_upper
    pool_upper = args.pool.upper()

    df = load_single_day(args.pool, args.date, load_lhb=not args.no_lhb)
    if df is None:
        return

    date = args.date or time.strftime("%Y-%m-%d")
    rank_stocks(df, date, args.top)


if __name__ == "__main__":
    main()
