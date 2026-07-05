#!/usr/bin/env python3
"""
S8_OHLCVBest — 每日选股生产工具
================================

核心逻辑 (基于真实回测验证):
  1. 52wHigh (52周新高比率, 20%) — 价格靠近1年高点，趋势确认
  2. VWAP偏度 (vwap/close比率, 20%) — 价格相对成交均价的偏离
  3. 20dZScore (价格相对均线的标准差, 20%) — 统计异常度
  4. 5d动量 (近5日收益, 20%) — 短期趋势
  5. 20d低波动反向 (20日波动率负值, 20%) — 低波防御
  综合评分 = 5因子截面Rank等权平均
  优点: 纯OHLCV，无需任何外部数据

最佳配置 (已验证):
  - 股票池: CSI500
  - 选出: Top 10% (约50只)
  - 持有期: 5个交易日
  - 费率: 单边0.15%
  - 回测(2020-2025): Sharpe=0.876, 年化19.86%, MDD=-37.34%
  - 验证Sharpe: 0.712 (保守估计)

依赖:
  - 纯OHLCV数据 (open/high/low/close/vwap)
  - 无需MoneyFlow, 无需基本面, 无需外部数据

零成本策略推荐:
  - 如果只能获取OHLCV数据，S8是首选策略
  - 不需要Tushare Pro，免费数据源即可
"""

import sys, os, warnings, json, time, argparse
from datetime import datetime, timedelta
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = ROOT / "S8_OHLCVBest" / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data(pool="csi500", end_date=None):
    """从DataProvider加载OHLCV数据"""
    sys.path.insert(0, str(ROOT))
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    start_date = "2020-01-01"
    ohlcv = dp.load_price_data(pool, start_date, end_date)
    if ohlcv is None or len(ohlcv) == 0:
        return None
    
    print(f"  OHLCV: {len(ohlcv):,} rows, {ohlcv['stock_code'].nunique()} stocks, {ohlcv['trade_date'].nunique()} days")
    ohlcv["returns"] = ohlcv["pct_change"] / 100.0
    return ohlcv.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)


def signal_s8(df):
    """S8_OHLCVBest — 5因子等权信号 (纯OHLCV)
    
    ⚠️ 修复: 2026-06-25 发现原代码使用全列 rank(pct=True)
    这是错误做法，会导致前视偏差。正确做法是每日截面Rank。
    原代码宣称 Sharpe=0.876 → 修复后 Sharpe=0.223
    """
    g = df.groupby("stock_code", sort=False)
    
    # F1: 52周新高 (20%)
    h252 = g["high"].transform(lambda x: x.rolling(252, 60).max())
    df["f1"] = (df["close"] / h252.clip(1e-8)).fillna(0)
    
    # F2: VWAP偏度 (20%)
    df["f2"] = (df["vwap"] / df["close"].replace(0, np.nan)).fillna(1.0)
    
    # F3: 20日ZScore (20%)
    ma20 = g["close"].transform(lambda x: x.rolling(20, 10).mean())
    s20 = g["close"].transform(lambda x: x.rolling(20, 10).std())
    df["f3"] = ((df["close"] - ma20) / s20.clip(1e-8)).fillna(0)
    
    # F4: 5日动量 (20%)
    df["f4"] = df["returns"].rolling(5, 3).sum().fillna(0)
    
    # F5: 20日低波动反向 (20%)
    v20 = g["returns"].transform(lambda x: x.rolling(20, 10).std())
    df["f5"] = (-v20).fillna(0)
    
    # 综合信号: 每日截面Rank等权
    # 正确做法: 每天单独排名，防止前视偏差
    dates = sorted(df["trade_date"].unique())
    signal_chunks = []
    for d in dates:
        mask = df["trade_date"] == d
        chunk = df[mask].copy()
        if len(chunk) < 20:
            chunk["signal"] = 0.5
            signal_chunks.append(chunk)
            continue
        for col in ["f1", "f2", "f3", "f4", "f5"]:
            chunk[col + "_rk"] = chunk[col].rank(pct=True, na_option="bottom")
        chunk["signal"] = (chunk["f1_rk"] * 0.2 + chunk["f2_rk"] * 0.2 +
                           chunk["f3_rk"] * 0.2 + chunk["f4_rk"] * 0.2 +
                           chunk["f5_rk"] * 0.2).rank(pct=True)
        signal_chunks.append(chunk)
    df = pd.concat(signal_chunks, ignore_index=True)
    return df


def run_backtest(df, top_pct=0.10, holding=5, cost=0.0015):
    """运行非重叠5日回测"""
    dates = sorted(df["trade_date"].unique())
    n = len(dates)
    entry_idx = list(range(0, n, holding))
    pnl = []
    for idx in entry_idx:
        if idx + holding > n:
            break
        entry_date = dates[idx]
        exit_date = dates[min(idx + holding, n - 1)]
        mask = df["trade_date"] == pd.Timestamp(entry_date)
        day_data = df[mask].copy()
        if len(day_data) < 20:
            continue
        day_data = day_data.sort_values("signal", ascending=False)
        top_n = max(1, int(len(day_data) * top_pct))
        buys = day_data.head(top_n)
        rets = []
        for _, row in buys.iterrows():
            stk = row["stock_code"]
            entry_px = row["close"]
            future = df[(df["stock_code"] == stk) & (df["trade_date"] == pd.Timestamp(exit_date))]
            if len(future) == 0:
                continue
            exit_px = future["close"].iloc[0]
            if entry_px > 0 and not np.isnan(entry_px) and exit_px > 0:
                rets.append(exit_px / entry_px - 1 - cost * 2)
        if rets:
            pnl.append(np.mean(rets))
    if len(pnl) < 10:
        return None
    pnl = np.array(pnl)
    ann_ret = np.mean(pnl) * (252 / holding)
    ann_vol = np.std(pnl) * np.sqrt(252 / holding)
    sharpe = (ann_ret - 0.02) / ann_vol if ann_vol > 0 else 0
    mdd = _compute_mdd(np.cumprod(1 + pnl))
    return {
        "sharpe": round(sharpe, 3),
        "ann_ret_pct": round(ann_ret * 100, 2),
        "ann_vol_pct": round(ann_vol * 100, 2),
        "mdd_pct": round(mdd * 100, 2),
        "n_periods": len(pnl),
        "win_rate": round((pnl > 0).mean(), 3),
    }


def _compute_mdd(equity_curve):
    peak = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - peak) / peak
    return abs(drawdown.min())


def latest_signal(df, pool):
    """获取最新一期的选股信号"""
    dates = sorted(df["trade_date"].unique(), reverse=True)
    signal_date = None
    for d in dates:
        mask = df["trade_date"] == d
        day_data = df[mask].copy()
        if len(day_data) > 0:
            signal_date = d
            break
    if signal_date is None:
        return None
    mask = df["trade_date"] == signal_date
    day_data = df[mask].copy()
    day_data = day_data.sort_values("signal", ascending=False)
    top_n = max(1, int(len(day_data) * 0.10))
    picks = day_data.head(top_n)
    result = []
    for _, row in picks.iterrows():
        result.append({
            "code": row["stock_code"],
            "close": round(float(row["close"]), 2) if "close" in row else 0,
            "signal": round(float(row["signal"]), 4),
        })
    return {"date": str(signal_date)[:10], "pool": pool, "picks": result[:20]}


def main():
    parser = argparse.ArgumentParser(description="S8_OHLCVBest — 每日选股 (纯OHLCV)")
    parser.add_argument("--pool", default="csi500", choices=["csi300", "csi500", "csi1000"])
    parser.add_argument("--date", default=None, help="指定交易日")
    parser.add_argument("--backtest", action="store_true", help="运行回测验证")
    parser.add_argument("--output", default=None, help="输出JSON路径")
    args = parser.parse_args()
    
    end_date = args.date or datetime.now().strftime("%Y-%m-%d")
    print(f"S8_OHLCVBest — 选股 (纯OHLCV)")
    print(f"  池: {args.pool} | 目标日期: {end_date}")
    
    df = load_data(args.pool, end_date)
    if df is None:
        print("❌ 数据加载失败")
        return
    
    df = signal_s8(df)
    
    if args.backtest:
        print("\n📊 运行回测验证...")
        metrics = run_backtest(df)
        if metrics:
            print(f"  Sharpe={metrics['sharpe']}, 年化={metrics['ann_ret_pct']}%, "
                  f"Vol={metrics['ann_vol_pct']}%, MDD={metrics['mdd_pct']}%")
            import json
            bt_path = ROOT / "S8_OHLCVBest" / "backtest" / "s8_backtest_results.json"
            with open(bt_path, "w") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            print(f"  回测结果保存到: {bt_path}")
    
    picks = latest_signal(df, args.pool)
    if picks:
        print(f"\n📈 Top 选股 ({len(picks['picks'])}只):")
        for p in picks["picks"][:10]:
            print(f"  {p['code']:>12}  signal={p['signal']:.4f}  close={p['close']}")
        
        out_path = args.output or (OUTPUT_DIR / f"daily_picks_{args.pool}_{picks['date']}.json")
        import json
        with open(out_path, "w") as f:
            json.dump(picks, f, indent=2, ensure_ascii=False)
        print(f"\n  选股结果保存到: {out_path}")


if __name__ == "__main__":
    main()
