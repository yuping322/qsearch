#!/usr/bin/env python3
"""
Fusion v2 — S3(F15资金流 50%) + S4(F7 52周新高 50%) + 波动率风控
================================================================
从 v1 诊断改进: 2026年S1(F15+REV5双高)完全失效(-58%), v2彻底去掉S1

策略定义:
  S3: F15资金流   (buy_lg_vol / (buy_lg_vol+sell_lg_vol) zscore)
  S4: F7 52周新高  (close / ts_max(high, 252) zscore)
  Fusion: 综合评分 = 0.50×rank(F15) + 0.50×rank(F7)
  波动率风控: CSI500 20日波动率 > 历史80百分位 → 仓位减半
  持仓: Top N 只等权, 非重叠5日持有

用法:
  .venv/bin/python strategies/fusion_v2.py --backtest      # 全历史回测
  .venv/bin/python strategies/fusion_v2.py --picks         # 今日选股
  .venv/bin/python strategies/fusion_v2.py --backtest --picks

输出: output/fusion_v2/ 目录下 metrics/NAV/选股
"""

import sys, os, warnings, json, time, argparse
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "output", "fusion_v2")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 因子表达式 ──
F7_EXPR  = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"

# ── 融合权重 (S1=0%, S3=50%, S4=50%) ──
W_S3 = 0.50  # F15资金流
W_S4 = 0.50  # F7 52周新高

# ── 波动率风控参数 ──
VOL_WINDOW = 20
VOL_PERCENTILE = 0.80
VOL_REDUCE_FACTOR = 0.50

# ── 回测参数 ──
HOLDING = 5
TOP_N = 20
COST = 0.0015


def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def rank_norm(series):
    s = pd.Series(series).rank(pct=True)
    return s.fillna(0.5)


def compute_csi500_vol_filter(dates, df, window=VOL_WINDOW, pct=VOL_PERCENTILE):
    """CSI500等权20日波动率 > 80百分位 → 仓位乘数0.5"""
    daily_ret = []
    for d in dates:
        sub = df[df["trade_date"] == d]
        rets = sub["pct_change"].dropna() / 100.0
        daily_ret.append(rets.mean() if len(rets) > 0 else 0.0)
    ret_series = pd.Series(daily_ret, index=dates)
    vol_series = ret_series.rolling(window).std() * np.sqrt(252)
    vol_pct = vol_series.expanding().rank(pct=True)
    vol_filter = {}
    for d in dates:
        v = vol_pct.get(pd.Timestamp(d))
        vol_filter[d] = VOL_REDUCE_FACTOR if (v is not None and not pd.isna(v) and v > pct) else 1.0
    n_reduce = sum(1 for m in vol_filter.values() if m < 1.0)
    print(f"  波动率风控: {len(vol_filter)}个交易日, {n_reduce}日减仓({n_reduce/len(vol_filter)*100:.1f}%)", flush=True)
    return vol_filter


def load_data(pool="csi500", start="2023-10-01", end="2026-06-22"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    print(f"[数据] 加载 {pool}: {start}~{end}", flush=True)
    t0 = time.time()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        print("数据加载失败!")
        return None
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    codes = df["stock_code"].unique().tolist()
    print(f"  OHLCV: {len(df):,}行, {len(codes)}股 [{time.time()-t0:.1f}s]", flush=True)
    t1 = time.time()
    try:
        mf = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf is not None and len(mf) > 0:
            mf["trade_date"] = pd.to_datetime(mf["trade_date"])
            cols = ["stock_code", "trade_date", "buy_lg_vol", "sell_lg_vol",
                    "buy_lg_amount", "sell_lg_amount"]
            avail = [c for c in cols if c in mf.columns]
            df = df.merge(mf[avail], on=["stock_code", "trade_date"], how="left")
            print(f"  资金流: {len(mf):,}行 [{time.time()-t1:.1f}s]", flush=True)
        else:
            print(f"  资金流: 无数据", flush=True)
    except Exception as e:
        print(f"  资金流警告: {e}", flush=True)
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    return df


def compute_factors(df):
    t0 = time.time()
    df["F7_z"] = np.asarray(cf(df, F7_EXPR), dtype=float)
    df["F15_z"] = np.asarray(cf(df, F15_EXPR), dtype=float)
    dates = sorted(df["trade_date"].unique())
    fusion_scores, s3_scores, s4_scores = {}, {}, {}
    for d in dates:
        mask = df["trade_date"] == d
        sub = df.loc[mask].copy()
        if len(sub) < 20:
            fusion_scores[d] = pd.Series(0.0, index=sub.index)
            s3_scores[d] = pd.Series(0.0, index=sub.index)
            s4_scores[d] = pd.Series(0.0, index=sub.index)
            continue
        f15_norm = rank_norm(sub["F15_z"])
        f7_norm = rank_norm(sub["F7_z"])
        combined = W_S3 * f15_norm + W_S4 * f7_norm
        fusion_scores[d] = pd.Series(combined.values, index=sub.index)
        s3_scores[d] = pd.Series(f15_norm.values, index=sub.index)
        s4_scores[d] = pd.Series(f7_norm.values, index=sub.index)
    df["fusion_score"] = np.nan
    df["S3_score"] = np.nan
    df["S4_score"] = np.nan
    for d in dates:
        df.loc[fusion_scores[d].index, "fusion_score"] = fusion_scores[d].values
        df.loc[s3_scores[d].index, "S3_score"] = s3_scores[d].values
        df.loc[s4_scores[d].index, "S4_score"] = s4_scores[d].values
    for fwd in [1, 5, 10]:
        df[f"fwd{fwd}"] = df.groupby("stock_code")["close"].transform(
            lambda x, f=fwd: x.shift(-f) / x - 1)
    print(f"  因子计算: {time.time()-t0:.1f}s", flush=True)
    print(f"  时间范围: {dates[0]} ~ {dates[-1]}, {len(dates)}交易日", flush=True)
    return df, dates


def backtest_fusion(df, dates, vol_filter, holding=HOLDING, top_n=TOP_N, cost=COST):
    rb_dates = dates[::holding]
    daily_returns, benchmark_returns = [], []
    nav_series = []
    trade_records = []
    all_dates_data = {}
    for d in dates:
        sub = df[df["trade_date"] == d].dropna(subset=["fusion_score"])
        all_dates_data[d] = sub
    cum_strat, cum_bm = 1.0, 1.0
    nav_series.append((rb_dates[0], cum_strat, cum_bm, 1.0))
    for i in range(len(rb_dates) - 1):
        rb_date, next_date = rb_dates[i], rb_dates[i+1]
        day_data = all_dates_data.get(rb_date)
        if day_data is None or len(day_data) < top_n:
            continue
        pos_mult = vol_filter.get(rb_date, 1.0)
        day_data = day_data.sort_values("fusion_score", ascending=False)
        n_select = max(3, int(top_n * pos_mult))
        selected = day_data.head(n_select)
        selected_codes = selected["stock_code"].tolist()
        hold_dates = [d for d in dates if rb_date < d <= next_date]
        for hd in hold_dates:
            hd_data = all_dates_data.get(hd)
            if hd_data is None:
                continue
            rets = []
            for sc in selected_codes:
                row = hd_data[hd_data["stock_code"] == sc]
                if len(row) == 0: continue
                r = row["pct_change"].iloc[0] / 100.0
                if np.isfinite(r): rets.append(r)
            if rets:
                day_ret = np.mean(rets) - cost / holding
                daily_returns.append(day_ret)
                cum_strat *= (1 + day_ret)
            else:
                daily_returns.append(0.0)
            bm_rets = hd_data["pct_change"] / 100.0
            bm_rets = bm_rets[np.isfinite(bm_rets)]
            bm_ret = bm_rets.mean() if len(bm_rets) > 0 else 0.0
            benchmark_returns.append(bm_ret)
            cum_bm *= (1 + bm_ret)
            nav_series.append((hd, cum_strat, cum_bm, pos_mult))
        # 记录交易
        period_returns = []
        for sc in selected_codes:
            row = day_data[day_data["stock_code"] == sc]
            if len(row) == 0: continue
            entry_close = row["close"].iloc[0]
            if np.isnan(entry_close) or entry_close == 0: continue
            exit_data = df[(df["stock_code"] == sc) & (df["trade_date"] == next_date)]
            if len(exit_data) == 0: continue
            ret = exit_data["close"].iloc[0] / entry_close - 1
            if np.isfinite(ret): period_returns.append(ret - cost * 2)
        if period_returns:
            trade_records.append({
                "entry": str(rb_date)[:10], "exit": str(next_date)[:10],
                "n_stocks": len(selected_codes), "pos_pct": pos_mult,
                "avg_ret": round(float(np.mean(period_returns)), 4),
            })
    nav_df = pd.DataFrame(nav_series, columns=["date","strategy_nav","benchmark_nav","position_pct"])
    nav_df.to_csv(os.path.join(OUTPUT_DIR, "nav_series.csv"), index=False)
    return daily_returns, benchmark_returns, trade_records


def compute_metrics(daily_returns, benchmark_returns, name="Fusion v2"):
    dr, br = np.array(daily_returns), np.array(benchmark_returns)
    if len(dr) == 0: return {"error":"无交易记录"}
    ann_ret = float(np.mean(dr) * 252)
    bm_ann_ret = float(np.mean(br) * 252) if len(br) > 0 else 0
    sharpe = float(np.mean(dr) / np.std(dr) * np.sqrt(252)) if np.std(dr) > 0 else 0
    bm_sharpe = float(np.mean(br) / np.std(br) * np.sqrt(252)) if len(br) > 0 and np.std(br) > 0 else 0
    cum = np.cumprod(1 + dr)
    running_max = np.maximum.accumulate(cum)
    drawdown = cum / running_max - 1
    mdd = float(np.min(drawdown))
    calmar = ann_ret / abs(mdd) if mdd < 0 else 0
    win_rate = float(np.mean(dr > 0))
    volatility = float(np.std(dr) * np.sqrt(252))
    dates_idx = pd.date_range(start="2023-10-01", periods=len(dr), freq="B")[:len(dr)]
    dr_series = pd.Series(dr, index=dates_idx)
    yearly = {}
    for yr in sorted(set(dr_series.index.year)):
        yr_dr = dr_series[dr_series.index.year == yr]
        if len(yr_dr) > 0:
            yr_a = float(yr_dr.mean() * 252)
            yr_s = float(yr_dr.mean() / yr_dr.std() * np.sqrt(252)) if yr_dr.std() > 0 else 0
            yearly[str(yr)] = {"ann_ret": round(yr_a * 100, 2), "sharpe": round(yr_s, 3)}
    excess = dr - br if len(br) == len(dr) else dr
    return {
        "strategy": name, "period": f"{len(dr)}交易日",
        "ann_return_pct": round(ann_ret*100,2), "benchmark_ann_return_pct": round(bm_ann_ret*100,2),
        "excess_ann_return_pct": round(float(np.mean(excess)*252)*100,2),
        "sharpe": round(sharpe,3), "benchmark_sharpe": round(bm_sharpe,3),
        "max_drawdown_pct": round(mdd*100,2), "calmar": round(calmar,3),
        "win_rate_pct": round(win_rate*100,2), "volatility_pct": round(volatility*100,2),
        "yearly": yearly,
    }


def compute_correlation(df, dates):
    cors = []
    for d in dates:
        sub = df[df["trade_date"] == d].dropna(subset=["S3_score","S4_score"])
        if len(sub) < 30: continue
        c = sub["S3_score"].corr(sub["S4_score"])
        if np.isfinite(c): cors.append(c)
    return {"S3_F15_vs_S4_F7_corr": round(float(np.mean(cors)),4), "corr_std": round(float(np.std(cors)),4)} if cors else {}


def get_recent_picks(df, dates, n_days=10, top_n=TOP_N, save=True):
    recent_dates = sorted(set(dates))[-n_days:]
    picks = {}
    for d in recent_dates:
        sub = df[df["trade_date"] == d].dropna(subset=["fusion_score"]).copy()
        if len(sub) == 0: continue
        sub = sub.sort_values("fusion_score", ascending=False)
        top = sub.head(top_n)
        picks[str(d)[:10]] = [{"stock_code":r["stock_code"],"fusion_score":round(float(r["fusion_score"]),4),
            "F15_z":round(float(r["F15_z"]),3),"F7_z":round(float(r["F7_z"]),3),
            "close":round(float(r["close"]),2),"pct_change":round(float(r.get("pct_change",0)),2)}
            for _,r in top.iterrows()]
    if save and picks:
        with open(os.path.join(OUTPUT_DIR,"recent_picks.json"),"w") as f:
            json.dump(picks,f,indent=2,ensure_ascii=False)
    return picks


def main():
    parser = argparse.ArgumentParser(description="Fusion v2")
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--start", default="2023-10-01")
    parser.add_argument("--end", default="2026-06-22")
    parser.add_argument("--backtest", action="store_true")
    parser.add_argument("--picks", action="store_true")
    parser.add_argument("--top", type=int, default=TOP_N)
    parser.add_argument("--holding", type=int, default=HOLDING)
    args = parser.parse_args()
    if not args.backtest and not args.picks:
        args.backtest = True
        args.picks = True
    print("="*70)
    print("  Fusion v2: S3(F15资金流 50%) + S4(F7新高 50%) + 波动率风控")
    print(f"  股票池: {args.pool} | 持有期: {args.holding}日 | 选股: Top{args.top}")
    print(f"  回测期: {args.start} ~ {args.end}")
    print(f"  波动率风控: {VOL_WINDOW}日窗口 > {VOL_PERCENTILE*100:.0f}百分位 -> 仓位{VOL_REDUCE_FACTOR*100:.0f}%")
    print("="*70)
    df = load_data(args.pool, args.start, args.end)
    if df is None: return
    df, dates = compute_factors(df)
    corr = compute_correlation(df, dates)
    if corr:
        print(f"\n[相关性] S3(F15) vs S4(F7) 截面日均相关性: {corr['S3_F15_vs_S4_F7_corr']}")
    vol_filter = compute_csi500_vol_filter(dates, df)
    if args.backtest:
        print(f"\n[回测] 运行中...", flush=True)
        t0 = time.time()
        daily_rets, bm_rets, trades = backtest_fusion(df, dates, vol_filter, holding=args.holding, top_n=args.top)
        print(f"  回测完成: {time.time()-t0:.1f}s, {len(daily_rets)}个交易日", flush=True)
        metrics = compute_metrics(daily_rets, bm_rets)
        print(f"\n{'='*50}")
        print(f"  Fusion v2 绩效")
        print(f"{'='*50}")
        print(f"  年化收益:    {metrics['ann_return_pct']:.2f}%")
        print(f"  基准收益:    {metrics['benchmark_ann_return_pct']:.2f}%")
        print(f"  超额收益:    {metrics['excess_ann_return_pct']:.2f}%")
        print(f"  Sharpe:      {metrics['sharpe']}")
        print(f"  基准Sharpe:  {metrics['benchmark_sharpe']}")
        print(f"  最大回撤:    {metrics['max_drawdown_pct']:.2f}%")
        print(f"  Calmar:      {metrics['calmar']}")
        print(f"  胜率:        {metrics['win_rate_pct']:.1f}%")
        print(f"  波动率:      {metrics['volatility_pct']:.2f}%")
        print(f"\n  逐年表现:")
        for yr, yd in metrics.get("yearly", {}).items():
            print(f"    {yr}: 收益{yd['ann_ret']:.2f}%  Sharpe={yd['sharpe']}")
        print(f"  交易记录: {len(trades)}笔")
        result = {"metrics":metrics,"correlation":corr,
                  "vol_filter":{"window":VOL_WINDOW,"percentile":VOL_PERCENTILE,"reduce_factor":VOL_REDUCE_FACTOR},
                  "n_trades":len(trades),"config":{"weights":{"S3":W_S3,"S4":W_S4},"pool":args.pool,"holding":args.holding,"top_n":args.top}}
        with open(os.path.join(OUTPUT_DIR,"backtest_result.json"),"w") as f:
            json.dump(result,f,indent=2,ensure_ascii=False)
        print(f"\n  结果已保存: {os.path.join(OUTPUT_DIR,'backtest_result.json')}", flush=True)
    if args.picks:
        print(f"\n[选股] 最近交易日选股...", flush=True)
        picks = get_recent_picks(df, dates, n_days=15, top_n=args.top)
        print(f"\n{'='*50}")
        print(f"  Fusion v2 | 最近选股")
        print(f"{'='*50}")
        for dt_str in sorted(picks.keys(), reverse=True)[:5]:
            stocks = picks[dt_str]
            print(f"\n  【{dt_str}】Top{args.top}")
            print(f"  {'代码':>12s} {'融合分':>8s} {'F15_z':>8s} {'F7_z':>8s} {'收盘':>8s}")
            for s in stocks[:10]:
                print(f"  {s['stock_code']:>12s} {s['fusion_score']:>8.4f} {s['F15_z']:>8.3f} {s['F7_z']:>8.3f} {s['close']:>8.2f}")
            if len(stocks) > 10:
                print(f"  ... 还有{len(stocks)-10}只")
        print(f"\n  【近期收益跟踪】")
        for dt_str in sorted(picks.keys(), reverse=True)[:3]:
            sub = df[df["trade_date"]==pd.to_datetime(dt_str)]
            if len(sub) == 0: continue
            fwd5 = sub["fwd5"].dropna()
            print(f"  {dt_str}: 选股5日后平均{fwd5.mean()*100:.2f}% (中位数{fwd5.median()*100:.2f}%)")
    print(f"\n完成！输出保存在: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
