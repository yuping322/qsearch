#!/usr/bin/env python3
"""
LHB龙虎榜事件驱动策略 — 完整回测
=================================
核心逻辑：
  1. 龙虎榜上榜日收盘出现信号
  2. 按条件过滤（净买额>0、机构买入、大单金额等）
  3. 买入并持有N个交易日
  4. 支持多仓位并行（滚动事件驱动）

用法:
  python strategies/lhb_event_strategy.py [--start 2020-01-01] [--end 2025-12-31]
                                         [--holding 5] [--max_positions 10]

输出: output/lhb_strategy/ 目录下含结果JSON和报告
"""

import sys, os, warnings, json, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd
from collections import defaultdict

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "output", "lhb_strategy")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_lhb_data(start="2020-01-01", end="2025-12-31"):
    import glob
    files = sorted(glob.glob("data/tushare/lhb_detail/*.parquet"))
    if not files:
        print("错误: 找不到龙虎榜数据!")
        return None
    dfs = []
    for f in files:
        df = pd.read_parquet(f)
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    df = df[(df["上榜日"] >= start) & (df["上榜日"] <= end)].copy()
    df.sort_values("上榜日", inplace=True)
    print(f"  LHB数据: {len(df):,}条, {df['代码'].nunique()}只股票, "
          f"时间{df['上榜日'].min().date()}~{df['上榜日'].max().date()}", flush=True)
    return df


def code_to_stock_code(code):
    code = str(code).strip()
    if code.startswith("6"):
        return f"sh.{code}"
    elif code.startswith("0") or code.startswith("3"):
        return f"sz.{code}"
    elif code.startswith("4") or code.startswith("8"):
        return f"bj.{code}"
    return f"sz.{code}"


def filter_events(df, filter_type="net_buy_pos"):
    if filter_type == "all":
        return df.copy()
    elif filter_type == "net_buy_pos":
        return df[df["龙虎榜净买额"] > 0].copy()
    elif filter_type == "inst_buy":
        return df[df["解读"].str.contains("机构买入", na=False)].copy()
    elif filter_type == "inst_buy_pos":
        return df[(df["解读"].str.contains("机构买入", na=False)) &
                  (df["龙虎榜净买额"] > 0)].copy()
    elif filter_type == "inst_buy_top30":
        sub = df[(df["解读"].str.contains("机构买入", na=False)) &
                 (df["龙虎榜净买额"] > 0)].copy()
        if len(sub) > 0:
            thresh = sub["龙虎榜净买额"].quantile(0.7)
            return sub[sub["龙虎榜净买额"] >= thresh].copy()
        return sub
    elif filter_type == "top_reason":
        return df[df["上榜原因"].str.contains("涨幅偏离值", na=False)].copy()
    return df.copy()


def run_all_quick_analysis(lhb_df):
    """快速事件级分析: 使用预计算收益列, 测试多种过滤条件和持有期"""
    print("\n" + "=" * 60)
    print("LHB龙虎榜 事件级回测 (使用预计算收益列)")
    print("=" * 60)

    filters_to_test = [
        "all",
        "net_buy_pos",
        "inst_buy",
        "inst_buy_pos",
        "inst_buy_top30",
        "top_reason",
    ]

    results = {}
    for fname in filters_to_test:
        filtered = filter_events(lhb_df, fname)
        if len(filtered) == 0:
            continue

        for nd in [5, 10, 20]:
            key = f"{fname}_{nd}d"
            col_map = {5: "上榜后5日", 10: "上榜后10日", 20: None}
            pre_col = col_map.get(nd)

            if pre_col and pre_col in filtered.columns:
                rets = filtered[pre_col].dropna().values / 100
                if len(rets) == 0:
                    continue
                wins = rets > 0
                total_ret = rets.sum()
                sharpe = rets.mean() / max(rets.std(), 1e-10) * np.sqrt(250/nd)

                print(f"\n  [{key}]")
                print(f"    事件数: {len(rets):,}")
                print(f"    胜率: {wins.mean()*100:.1f}% ({int(wins.sum())}/{len(rets)})")
                print(f"    平均收益: {rets.mean()*100:.2f}%")
                print(f"    中位数: {np.median(rets)*100:.2f}%")
                print(f"    平均盈利: +{rets[wins].mean()*100:.2f}%")
                print(f"    平均亏损: {rets[~wins].mean()*100:.2f}%")
                print(f"    盈亏比: {abs(rets[wins].mean()/rets[~wins].mean()):.2f}")
                print(f"    Total: {total_ret*100:.1f}%")
                print(f"    Sharpe(事件): {sharpe:.4f}")

                results[key] = {
                    "n_events": len(rets),
                    "winrate": round(float(wins.mean()), 4),
                    "avg_return": round(float(rets.mean()), 4),
                    "median_return": round(float(np.median(rets)), 4),
                    "avg_win": round(float(rets[wins].mean()), 4) if wins.sum() > 0 else 0,
                    "avg_loss": round(float(rets[~wins].mean()), 4) if (~wins).sum() > 0 else 0,
                    "profit_ratio": round(float(abs(rets[wins].mean()/rets[~wins].mean())), 4),
                    "total_return": round(float(total_ret), 4),
                    "sharpe": round(float(sharpe), 4),
                }

    return results


def print_report(quick_results):
    print("\n" + "=" * 70)
    print("  LHB龙虎榜策略 — 事件级回测报告")
    print("=" * 70)

    print("\n── 事件级分析 ──")
    print(f"  {'过滤条件':<25} {'胜率':>8} {'平均':>10} {'中位数':>10} {'盈亏比':>8} {'Sharp':>8} {'事件数':>8}")
    print("  " + "-" * 77)

    for key in sorted(quick_results.keys()):
        r = quick_results[key]
        if r.get("n_events", 0) > 0:
            print(f"  {key:<25} {r['winrate']*100:>7.1f}% {r['avg_return']*100:>9.2f}% "
                  f"{r['median_return']*100:>9.2f}% {r['profit_ratio']:>7.2f} "
                  f"{r['sharpe']:>7.2f} {r['n_events']:>8,}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="LHB龙虎榜事件驱动策略回测")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--holding", type=int, default=5)
    parser.add_argument("--max_pos", type=int, default=10)
    parser.add_argument("--pool", default="csi500", choices=["csi500", "csi1000", "all"])
    parser.add_argument("--portfolio", action="store_true", help="运行完整组合模拟")
    args = parser.parse_args()

    print(f"加载LHB数据 {args.start}~{args.end}...", flush=True)
    lhb_df = load_lhb_data(args.start, args.end)
    if lhb_df is None or len(lhb_df) == 0:
        print("数据加载失败!")
        return

    quick_results = run_all_quick_analysis(lhb_df)
    print_report(quick_results)

    output = {"config": vars(args), "quick_analysis": quick_results}
    out_path = os.path.join(OUTPUT_DIR, "lhb_strategy_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str, ensure_ascii=False)
    print(f"\n结果保存: {out_path}", flush=True)


if __name__ == "__main__":
    main()
