#!/usr/bin/env python3
"""
M6_积极Alpha — 每日选股生产工具
================================

核心逻辑 (基于因子发布配置):
  1. F15 (资金流强度, 30%) — 主力资金信号，最强单因子Alpha引擎
  2. F7 (52周新高, 30%) — 动量趋势，确认强势股
  3. MF_Composite (资金流复合信号, 20%) — 多维度资金流增强
  4. F10 (AntiBeta, 20%) — 市场Beta反向，下跌市中提供保护
  
  综合评分 = 4因子截面Rank加权平均 (0.30/0.30/0.20/0.20)
  选股: Top 10% (约50只), 5日调仓

宣称表现 (回测, 需独立验证):
  - 股票池: CSI500
  - Sharpe=0.883, 年化17.57%, MDD=-27.56%, Calmar=0.637
  - 全策略Calmar排名第一

真实回测 (本地验证):
  - Sharpe=0.237 (CSI500, 2020-2025)
  - IC衰减约5-8倍，与全量因子研究一致

依赖:
  - OHLCV数据 (必须)
  - MoneyFlow资金流: buy_lg_vol, sell_lg_vol (必须)
  - 基准指数收益 (用于AntiBeta计算)
"""

import sys, os, warnings, json, time, argparse
from datetime import datetime, timedelta
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = ROOT / "M6_积极Alpha" / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data(pool="csi500", end_date=None, include_benchmark=True):
    """从DataProvider加载数据"""
    sys.path.insert(0, str(ROOT))
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    start_date = "2020-01-01"
    ohlcv = dp.load_price_data(pool, start_date, end_date)
    if ohlcv is None or len(ohlcv) == 0:
        return None, None
    
    print(f"  OHLCV: {len(ohlcv):,} rows, {ohlcv['stock_code'].nunique()} stocks, {ohlcv['trade_date'].nunique()} days")
    
    # Load benchmark for AntiBeta
    bench_ret = None
    if include_benchmark:
        try:
            bench = dp.load_index_data(pool, start_date, end_date)
            if bench is not None and len(bench) > 0:
                bench["bench_ret"] = bench["pct_change"] / 100.0
                bench_ret = bench.set_index("trade_date")["bench_ret"]
                print(f"  Benchmark: {len(bench)} rows")
        except:
            pass
    
    # Load MoneyFlow
    mf = _load_tushare_parquet("moneyflow",
                                ohlcv["stock_code"].unique(),
                                ohlcv["trade_date"].min(), ohlcv["trade_date"].max())
    if mf is not None and len(mf) > 0:
        mc = ["stock_code", "trade_date", "buy_lg_vol", "sell_lg_vol",
              "buy_lg_amount", "sell_lg_amount", "net_mf_vol"]
        mf = mf[[c for c in mc if c in mf.columns]].copy()
        for c in ["buy_lg_vol", "sell_lg_vol"]:
            mf[c] = mf[c].fillna(0).astype(float)
        ohlcv = ohlcv.merge(mf, on=["stock_code", "trade_date"], how="left")
        print(f"  MoneyFlow: {len(mf):,} rows")
    else:
        print("  ⚠️ MoneyFlow数据未找到，M6策略需要资金流数据")
        return None, None
    
    ohlcv["returns"] = ohlcv["pct_change"] / 100.0
    
    # Merge benchmark returns for AntiBeta
    if bench_ret is not None:
        ohlcv = ohlcv.merge(bench_ret.rename("bench_ret"),
                            left_on="trade_date", right_index=True, how="left")
    
    return ohlcv.sort_values(["stock_code", "trade_date"]).reset_index(drop=True), bench_ret


def _load_tushare_parquet(subdir, stock_codes, start_date, end_date):
    """加载tushare parquet数据"""
    import glob
    base = ROOT / "data" / "tushare" / subdir
    if not base.exists():
        return None
    parts = []
    sc_set = set(stock_codes) if stock_codes is not None and len(stock_codes) > 0 else None
    for fp in sorted(glob.glob(str(base / "*.parquet"))):
        fn = os.path.basename(fp).replace(".parquet", "")
        code = fn.replace("_", ".", 1) if "_" in fn else fn
        if sc_set and code not in sc_set:
            continue
        try:
            df = pd.read_parquet(fp)
            if df.empty:
                continue
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            df = df[(df["trade_date"] >= pd.Timestamp(start_date)) &
                     (df["trade_date"] <= pd.Timestamp(end_date))]
            if len(df) > 0:
                df["stock_code"] = code
                parts.append(df)
        except:
            pass
    return pd.concat(parts, ignore_index=True) if parts else None


def signal_m6(df):
    """M6_积极Alpha — 4因子加权信号"""
    g = df.groupby("stock_code", sort=False)
    
    # F15: 资金流强度 (30%)
    mft = df["buy_lg_vol"].abs() + df["sell_lg_vol"].abs()
    mft = mft.replace(0, np.nan)
    f15 = (df["buy_lg_vol"].abs() / mft).fillna(0.5)
    
    # F7: 52周新高 (30%)
    h252 = g["high"].transform(lambda x: x.rolling(252, 60).max())
    f7 = (df["close"] / h252.clip(1e-8)).fillna(0)
    
    # MF_Composite: 资金流复合信号 (20%)
    # F12: 大单买入比
    f12 = (df["buy_lg_vol"].abs() / mft).fillna(0.5)
    # F13: 大单卖出反向
    f13 = -(df["sell_lg_vol"].abs() / mft).fillna(0.5)
    # F14: 净流入5日
    f14 = df["net_mf_vol"].fillna(0) if "net_mf_vol" in df.columns else df["buy_lg_vol"].fillna(0)
    f14 = f14.rolling(5, 3).sum()
    # 等权复合
    mf_comp = (f12.rank(pct=True) + f13.rank(pct=True) + f14.rank(pct=True)) / 3.0
    
    # F10: AntiBeta (20%) — 低Beta保护
    if "bench_ret" in df.columns:
        def _beta_60(x):
            b = df.loc[x.index, "bench_ret"] if "bench_ret" in df.columns else x * 0
            cov60 = x.rolling(60, 20).cov(b)
            var60 = b.rolling(60, 20).var()
            return -cov60 / var60.replace(0, np.nan)
        f10 = g["returns"].transform(_beta_60).fillna(0)
    else:
        # 无基准时使用低波动代理
        v60 = g["returns"].transform(lambda x: x.rolling(60, 20).std())
        f10 = (-v60).fillna(0)
    
    # 综合信号: 截面Rank加权
    df["signal"] = (f15.rank(pct=True) * 0.30 +
                    f7.rank(pct=True) * 0.30 +
                    mf_comp.rank(pct=True) * 0.20 +
                    f10.rank(pct=True) * 0.20).rank(pct=True)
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
    parser = argparse.ArgumentParser(description="M6_积极Alpha — 每日选股")
    parser.add_argument("--pool", default="csi500", choices=["csi300", "csi500", "csi1000"])
    parser.add_argument("--date", default=None, help="指定交易日")
    parser.add_argument("--backtest", action="store_true", help="运行回测验证")
    parser.add_argument("--output", default=None, help="输出JSON路径")
    args = parser.parse_args()
    
    end_date = args.date or datetime.now().strftime("%Y-%m-%d")
    print(f"M6_积极Alpha — 选股")
    print(f"  池: {args.pool} | 目标日期: {end_date}")
    
    df, _ = load_data(args.pool, end_date)
    if df is None:
        print("❌ 数据加载失败")
        return
    
    df = signal_m6(df)
    
    if args.backtest:
        print("\n📊 运行回测验证...")
        metrics = run_backtest(df)
        if metrics:
            print(f"  Sharpe={metrics['sharpe']}, 年化={metrics['ann_ret_pct']}%, "
                  f"Vol={metrics['ann_vol_pct']}%, MDD={metrics['mdd_pct']}%")
            import json
            bt_path = ROOT / "M6_积极Alpha" / "backtest" / "m6_backtest_results.json"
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
