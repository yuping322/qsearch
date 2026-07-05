#!/usr/bin/env python3
"""
F7+F15 共振策略 — 实盘表现追踪 & 绩效报告
=============================================
每天运行，追踪已选股票的表现并生成绩效报告。

用法:
  python strategies/track_resonance_performance.py [--days 30]

输出: 终端报告 + output/performance/ 下的 JSON + 图表
"""

import sys, os, warnings, json, time, argparse
from datetime import datetime, timedelta
from pathlib import Path
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output" / "performance"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_pick_history(lookback_days=90):
    """Load previous daily picks JSON files from output/daily_picks/"""
    picks_dir = ROOT / "output" / "daily_picks"
    if not picks_dir.exists():
        print(f"No picks directory at {picks_dir}")
        return []
    files = sorted(picks_dir.glob("picks_*.json"))
    cutoff = datetime.now() - timedelta(days=lookback_days)
    history = []
    for f in files:
        try:
            date_str = f.stem.replace("picks_", "")
            pick_date = datetime.strptime(date_str, "%Y-%m-%d")
            if pick_date < cutoff:
                continue
            with open(f) as fh:
                data = json.load(fh)
            history.append({"date": date_str, "data": data})
        except Exception:
            continue
    return history


def compute_forward_returns(picks_history):
    """For each pick date, check actual forward 5-day return from price data."""
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    results = []
    for entry in picks_history:
        date = entry["date"]
        signals = entry["data"].get("选出信号", [])
        if not signals:
            continue
        codes = [s["代码"] for s in signals]
        end = (datetime.strptime(date, "%Y-%m-%d") + timedelta(days=15)).strftime("%Y-%m-%d")
        price = dp.load_price_data("csi1000", date, end)
        if price is None:
            continue
        entry_prices = price[price["trade_date"] == pd.Timestamp(date)].set_index("stock_code")["close"]
        for s in signals:
            code = s["代码"]
            entry_p = entry_prices.get(code)
            if entry_p is None or np.isnan(entry_p):
                continue
            stock_data = price[price["stock_code"] == code].sort_values("trade_date")
            if len(stock_data) < 2:
                continue
            # Find exit price 5 trading days later
            dates = stock_data["trade_date"].unique()
            if len(dates) < 6:
                exit_p = stock_data.iloc[-1]["close"]
            else:
                exit_p = stock_data[stock_data["trade_date"] == dates[5]]["close"].values[0]
            ret = exit_p / entry_p - 1
            results.append({
                "date": date, "code": code, "entry": float(entry_p), "exit": float(exit_p),
                "return": float(ret), "F7": s.get("F7", 0), "F15": s.get("F15", 0),
                "score": s.get("评分", 0)
            })
    return results


def report(results, benchmark_results=None):
    trades = results
    rets = np.array([t["return"] for t in trades])
    wins = rets > 0
    cum = (1 + rets).cumprod()
    nav = cum[-1] if len(cum) > 0 else 1.0
    dd = ((cum / np.maximum.accumulate(cum)) - 1).min() if len(cum) > 0 else 0
    sharpe = rets.mean() / max(rets.std(), 1e-10) * np.sqrt(250/5) if len(rets) > 0 else 0
    print("=" * 70)
    print("  F7+F15 共振策略 — 实盘追踪报告")
    print("=" * 70)
    print(f"\n── 统计期: {trades[0]['date'] if trades else 'N/A'} ~ {trades[-1]['date'] if trades else 'N/A'}")
    print(f"── 总信号数: {len(rets)}")
    if len(rets) > 0:
        print(f"── 胜率: {wins.mean()*100:.1f}% ({int(wins.sum())}胜/{int((~wins).sum())}负)")
        print(f"── 平均收益: {rets.mean()*100:.2f}%")
        print(f"── 平均盈利: {rets[wins].mean()*100:.2f}%")
        print(f"── 平均亏损: {rets[~wins].mean()*100:.2f}%")
        print(f"── 累计NAV: {nav:.4f}x")
        print(f"── 期间Sharpe: {sharpe:.3f}")
        print(f"── 期间最大回撤: {dd*100:.1f}%")
        top_idx = np.argsort(-rets)[:5]
        print(f"\n── Top5最佳: {[(trades[int(i)]['code'], f'{rets[int(i)]*100:.2f}%') for i in top_idx]}")
        worst_idx = np.argsort(rets)[:5]
        print(f"── Top5最差: {[(trades[int(i)]['code'], f'{rets[int(i)]*100:.2f}%') for i in worst_idx]}")
    return {
        "n_trades": len(rets), "win_rate": round(float(wins.mean()), 4) if len(rets) > 0 else 0,
        "avg_return": round(float(rets.mean()), 4) if len(rets) > 0 else 0,
        "nav": round(float(nav), 4), "sharpe": round(float(sharpe), 4),
        "max_dd": round(float(dd), 4), "trades": trades[:100]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90, help="回顾天数")
    args = parser.parse_args()
    print(f"F7+F15共振策略实盘追踪 — 回顾{args.days}天")
    history = load_pick_history(args.days)
    if not history:
        print("未找到历史选股记录，先运行 resonance_daily_picks.py")
        return
    results = compute_forward_returns(history)
    if not results:
        print("无法计算收益（数据不足）")
        return
    report_data = report(results)
    out_path = OUTPUT_DIR / "performance_report.json"
    with open(out_path, "w") as f:
        json.dump(report_data, f, indent=2, default=str)
    print(f"\n报告保存: {out_path}")


if __name__ == "__main__":
    main()
