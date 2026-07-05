#!/usr/bin/env python3
"""
Fusion S1(40%) + S3(30%) + S4(30%) — 三策略融合回测+每日选股
================================================================
策略定义:
  S1: F15+REV5双高 (双重排序: F15 top20% ∩ REV5 top20% → score=1, else 0)
  S3: F15资金流    (F15 zscore → 标准分)
  S4: F7 52周新高   (F7 zscore  → 标准分)
  Fusion: 综合评分 = 0.4×zscore(S1) + 0.3×zscore(F15) + 0.3×zscore(F7)
  持仓: Top N 只等权, 非重叠5日持有

用法:
  .venv/bin/python strategies/fusion_s1s3s4.py --backtest    # 全历史回测
  .venv/bin/python strategies/fusion_s1s3s4.py --picks       # 今日选股
  .venv/bin/python strategies/fusion_s1s3s4.py --backtest --picks  # 同时做

输出:
  output/fusion_s1s3s4/ 目录下: metrics, NAV曲线, 每日选股
"""

import sys, os, warnings, json, time, argparse
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "output", "fusion_s1s3s4")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 因子表达式 ──
F7_EXPR  = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"
REV5_EXPR = "zscore(negate(ts_mean(returns, 5)))"

# ── 融合权重 ──
W_S1 = 0.40  # F15+REV5双高
W_S3 = 0.30  # F15资金流
W_S4 = 0.30  # F7 52周新高

# ── 回测参数 ──
HOLDING = 5        # 持有期(交易日)
TOP_N = 15         # 选股数量
COST = 0.0015      # 单边交易成本


def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def cs_zscore(series):
    """截面zscore (cross-sectional)"""
    s = pd.Series(series)
    mu, sd = s.mean(), s.std()
    if sd == 0 or pd.isna(sd):
        return s * 0.0
    return (s - mu) / sd


def rank_norm(series):
    """Rank归一化到[0,1]"""
    s = pd.Series(series).rank(pct=True)
    return s.fillna(0.5)


def load_data(pool="csi500", start="2023-10-01", end="2026-06-22"):
    """加载OHLCV + MoneyFlow数据"""
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    
    print(f"[数据] 加载 {pool}: {start}~{end}", flush=True)
    t0 = time.time()
    
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        print("数据加载失败!")
        return None
    
    # 确保时间戳格式统一
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    codes = df["stock_code"].unique().tolist()
    print(f"  OHLCV: {len(df):,}行, {len(codes)}股 [{time.time()-t0:.1f}s]", flush=True)
    
    # 加载资金流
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
    """计算F7, F15, REV5因子, 及三个子策略评分"""
    t0 = time.time()
    
    # 基础因子zscore
    df["F7_z"] = np.asarray(cf(df, F7_EXPR), dtype=float)
    df["F15_z"] = np.asarray(cf(df, F15_EXPR), dtype=float)
    df["REV5_z"] = np.asarray(cf(df, REV5_EXPR), dtype=float)
    
    # S1: F15+REV5双高 (双重排序)
    # 每交易日: F15_z > 0 AND REV5_z > 0 → score=1 else 0
    # 更严格: F15_z在当天前20% AND REV5_z在当天前20%
    dates = sorted(df["trade_date"].unique())
    s1_scores = {}
    for d in dates:
        mask = df["trade_date"] == d
        sub = df.loc[mask]
        if len(sub) < 20:
            s1_scores[d] = pd.Series(0.0, index=sub.index)
            continue
        
        # 当天截面排名
        f15_pct = sub["F15_z"].rank(pct=True)
        rev5_pct = sub["REV5_z"].rank(pct=True)
        
        # 双高: F15前20% AND REV5前20%
        is_high = (f15_pct >= 0.80) & (rev5_pct >= 0.80)
        scores = is_high.astype(float)
        s1_scores[d] = pd.Series(scores.values, index=sub.index)
    
    df["S1_score"] = np.nan
    for d in dates:
        df.loc[s1_scores[d].index, "S1_score"] = s1_scores[d].values
    
    # Fusion综合评分 (每日截面归一化后加权)
    dates = sorted(df["trade_date"].unique())
    fusion_scores = {}
    for d in dates:
        mask = df["trade_date"] == d
        sub = df.loc[mask].copy()
        if len(sub) < 20:
            fusion_scores[d] = pd.Series(0.0, index=sub.index)
            continue
        
        # 每个子策略评分归一化到[0,1]
        s1_norm = rank_norm(sub["S1_score"])
        f15_norm = rank_norm(sub["F15_z"])
        f7_norm = rank_norm(sub["F7_z"])
        
        # 加权融合
        combined = W_S1 * s1_norm + W_S3 * f15_norm + W_S4 * f7_norm
        fusion_scores[d] = pd.Series(combined.values, index=sub.index)
    
    df["fusion_score"] = np.nan
    for d in dates:
        df.loc[fusion_scores[d].index, "fusion_score"] = fusion_scores[d].values
    
    # 也计算各子策略的单独评分(用于相关性分析)
    # S3_score = rank_norm(F15_z)
    # S4_score = rank_norm(F7_z) 
    s3_scores, s4_scores = {}, {}
    for d in dates:
        mask = df["trade_date"] == d
        sub = df.loc[mask]
        if len(sub) < 20:
            s3_scores[d] = pd.Series(0.0, index=sub.index)
            s4_scores[d] = pd.Series(0.0, index=sub.index)
            continue
        s3_scores[d] = pd.Series(rank_norm(sub["F15_z"]).values, index=sub.index)
        s4_scores[d] = pd.Series(rank_norm(sub["F7_z"]).values, index=sub.index)
    
    df["S3_score"] = np.nan
    df["S4_score"] = np.nan
    for d in dates:
        df.loc[s3_scores[d].index, "S3_score"] = s3_scores[d].values
        df.loc[s4_scores[d].index, "S4_score"] = s4_scores[d].values
    
    # 计算前向收益
    for fwd in [1, 5, 10]:
        df[f"fwd{fwd}"] = df.groupby("stock_code")["close"].transform(
            lambda x, f=fwd: x.shift(-f) / x - 1)
    
    print(f"  因子计算: {time.time()-t0:.1f}s", flush=True)
    print(f"  时间范围: {dates[0]} ~ {dates[-1]}, {len(dates)}交易日", flush=True)
    print(f"  F7有效: {df['F7_z'].notna().sum()}, F15有效: {df['F15_z'].notna().sum()}", flush=True)
    print(f"  S1双高命中率: {df['S1_score'].mean():.2%}", flush=True)
    
    return df


def backtest_fusion(df, dates, holding=HOLDING, top_n=TOP_N, cost=COST):
    """非重叠持有期回测"""
    rb_dates = dates[::holding]  # 每5天调仓一次
    
    daily_returns = []       # 策略每日收益
    benchmark_returns = []   # 基准每日收益
    trade_records = []       # 交易记录
    
    all_dates_data = {}  # 缓存每交易日数据
    for d in dates:
        sub = df[df["trade_date"] == d].dropna(subset=["fusion_score"])
        all_dates_data[d] = sub
    
    for i in range(len(rb_dates) - 1):
        rb_date = rb_dates[i]
        next_date = rb_dates[i + 1]
        
        # 当日数据
        day_data = all_dates_data.get(rb_date)
        if day_data is None or len(day_data) < top_n:
            continue
        
        # 按fusion_score选Top N
        day_data = day_data.sort_values("fusion_score", ascending=False)
        selected = day_data.head(top_n)
        selected_codes = selected["stock_code"].tolist()
        
        # 持有期内的逐日收益
        hold_dates = [d for d in dates if rb_date < d <= next_date]
        
        for hd in hold_dates:
            hd_data = all_dates_data.get(hd)
            if hd_data is None:
                continue
            
            # 持仓股在当日的收益
            rets = []
            for sc in selected_codes:
                row = hd_data[hd_data["stock_code"] == sc]
                if len(row) == 0:
                    continue
                r = row["pct_change"].iloc[0] / 100.0
                if np.isfinite(r):
                    rets.append(r)
            
            if rets:
                daily_returns.append(np.mean(rets) - cost / holding)
            else:
                daily_returns.append(0.0)
            
            # 等权基准
            bm_rets = hd_data["pct_change"] / 100.0
            bm_rets = bm_rets[np.isfinite(bm_rets)]
            benchmark_returns.append(bm_rets.mean() if len(bm_rets) > 0 else 0.0)
        
        # 整段持有期收益率
        period_returns = []
        for sc in selected_codes:
            row = day_data[day_data["stock_code"] == sc]
            if len(row) == 0:
                continue
            entry_close = row["close"].iloc[0]
            if np.isnan(entry_close) or entry_close == 0:
                continue
            
            exit_data = df[(df["stock_code"] == sc) & 
                           (df["trade_date"] == next_date)]
            if len(exit_data) == 0:
                continue
            exit_close = exit_data["close"].iloc[0]
            ret = exit_close / entry_close - 1
            if np.isfinite(ret):
                period_returns.append(ret - cost * 2)
        
        if period_returns:
            trade_records.append({
                "entry_date": str(rb_date)[:10],
                "exit_date": str(next_date)[:10],
                "n_stocks": len(selected_codes),
                "avg_return": round(float(np.mean(period_returns)), 4),
                "codes": selected_codes[:5],
            })
    
    return daily_returns, benchmark_returns, trade_records


def compute_metrics(daily_returns, benchmark_returns, name="Fusion S1+S3+S4"):
    """计算绩效指标"""
    dr = np.array(daily_returns)
    br = np.array(benchmark_returns)
    
    if len(dr) == 0:
        return {"error": "无交易记录"}
    
    # 年化收益
    ann_ret = float(np.mean(dr) * 252)
    bm_ann_ret = float(np.mean(br) * 252) if len(br) > 0 else 0
    
    # Sharpe
    sharpe = float(np.mean(dr) / np.std(dr) * np.sqrt(252)) if np.std(dr) > 0 else 0
    bm_sharpe = float(np.mean(br) / np.std(br) * np.sqrt(252)) if len(br) > 0 and np.std(br) > 0 else 0
    
    # 最大回撤
    cum = np.cumprod(1 + dr)
    running_max = np.maximum.accumulate(cum)
    drawdown = cum / running_max - 1
    mdd = float(np.min(drawdown))
    
    # Calmar
    calmar = ann_ret / abs(mdd) if mdd < 0 else 0
    
    # 胜率
    win_rate = float(np.mean(dr > 0))
    
    # 逐年收益
    dates_idx = pd.date_range(start="2023-10-01", periods=len(dr), freq="B")[:len(dr)]
    dr_series = pd.Series(dr, index=dates_idx)
    yearly = {}
    for yr in sorted(set(dr_series.index.year)):
        yr_dr = dr_series[dr_series.index.year == yr]
        if len(yr_dr) > 0:
            yr_ann = float(yr_dr.mean() * 252)
            yr_sharpe = float(yr_dr.mean() / yr_dr.std() * np.sqrt(252)) if yr_dr.std() > 0 else 0
            yearly[str(yr)] = {"ann_ret": round(yr_ann * 100, 2), "sharpe": round(yr_sharpe, 3)}
    
    # 超额
    excess = dr - br if len(br) == len(dr) else dr
    excess_ann = float(np.mean(excess) * 252)
    
    metrics = {
        "strategy": name,
        "period": f"{len(dr)}个交易日",
        "ann_return_pct": round(ann_ret * 100, 2),
        "benchmark_ann_return_pct": round(bm_ann_ret * 100, 2),
        "excess_ann_return_pct": round(excess_ann * 100, 2),
        "sharpe": round(sharpe, 3),
        "benchmark_sharpe": round(bm_sharpe, 3),
        "max_drawdown_pct": round(mdd * 100, 2),
        "calmar": round(calmar, 3),
        "win_rate_pct": round(win_rate * 100, 2),
        "volatility_pct": round(float(np.std(dr) * np.sqrt(252) * 100), 2),
        "yearly": yearly,
    }
    return metrics


def compute_correlation(df, dates):
    """计算三个子策略评分的截面相关性"""
    cors = []
    for d in dates:
        sub = df[df["trade_date"] == d].dropna(subset=["S1_score", "S3_score", "S4_score"])
        if len(sub) < 30:
            continue
        c_s1_s3 = sub["S1_score"].corr(sub["S3_score"])
        c_s1_s4 = sub["S1_score"].corr(sub["S4_score"])
        c_s3_s4 = sub["S3_score"].corr(sub["S4_score"])
        if np.isfinite(c_s1_s3):
            cors.append({"s1_s3": c_s1_s3, "s1_s4": c_s1_s4, "s3_s4": c_s3_s4})
    
    if cors:
        cor_df = pd.DataFrame(cors)
        return {
            "S1_F15REV5_vs_S3_F15": round(float(cor_df["s1_s3"].mean()), 4),
            "S1_F15REV5_vs_S4_F7": round(float(cor_df["s1_s4"].mean()), 4),
            "S3_F15_vs_S4_F7": round(float(cor_df["s3_s4"].mean()), 4),
        }
    return {}


def get_recent_picks(df, dates, n_days=10, top_n=TOP_N, save=True):
    """最近N天的选股"""
    recent_dates = sorted(set(dates))[-n_days:]
    picks = {}
    
    for d in recent_dates:
        sub = df[df["trade_date"] == d].dropna(subset=["fusion_score"]).copy()
        if len(sub) == 0:
            continue
        
        # 按融合评分选股
        sub = sub.sort_values("fusion_score", ascending=False)
        top = sub.head(top_n)
        
        picks[str(d)[:10]] = []
        for _, row in top.iterrows():
            picks[str(d)[:10]].append({
                "stock_code": row["stock_code"],
                "fusion_score": round(float(row["fusion_score"]), 4),
                "S1_score": round(float(row["S1_score"]), 3),
                "F15_z": round(float(row["F15_z"]), 3),
                "F7_z": round(float(row["F7_z"]), 3),
                "close": round(float(row["close"]), 2),
                "pct_change": round(float(row.get("pct_change", 0)), 2),
            })
    
    if save and picks:
        path = os.path.join(OUTPUT_DIR, "recent_picks.json")
        with open(path, "w") as f:
            json.dump(picks, f, indent=2, ensure_ascii=False)
        print(f"  选股已保存: {path}", flush=True)
    
    return picks


def main():
    parser = argparse.ArgumentParser(description="融合策略 S1+S3+S4")
    parser.add_argument("--pool", default="csi500", help="股票池")
    parser.add_argument("--start", default="2023-10-01", help="开始日期")
    parser.add_argument("--end", default="2026-06-22", help="结束日期")
    parser.add_argument("--backtest", action="store_true", help="执行回测")
    parser.add_argument("--picks", action="store_true", help="输出选股")
    parser.add_argument("--top", type=int, default=TOP_N, help="选股数量")
    parser.add_argument("--holding", type=int, default=HOLDING, help="持有期(日)")
    args = parser.parse_args()
    
    if not args.backtest and not args.picks:
        args.backtest = True
        args.picks = True
    
    print("=" * 70)
    print("  融合策略: S1(F15+REV5双高)×40% + S3(F15资金流)×30% + S4(F7新高)×30%")
    print(f"  股票池: {args.pool} | 持有期: {args.holding}日 | 选股: Top{args.top}")
    print(f"  回测期: {args.start} ~ {args.end}")
    print("=" * 70)
    
    # 1. 加载数据
    df = load_data(args.pool, args.start, args.end)
    if df is None:
        print("数据加载失败, 退出")
        return
    
    # 2. 计算因子
    df = compute_factors(df)
    dates = sorted(df["trade_date"].unique())
    
    # 3. 相关性分析
    corr = compute_correlation(df, dates)
    if corr:
        print(f"\n[相关性] 子策略评分截面相关性(日均):")
        for k, v in corr.items():
            print(f"  {k}: {v}")
        with open(os.path.join(OUTPUT_DIR, "correlation.json"), "w") as f:
            json.dump(corr, f, indent=2)
    
    # 4. 回测
    if args.backtest:
        print(f"\n[回测] 运行中...", flush=True)
        t0 = time.time()
        daily_rets, bm_rets, trades = backtest_fusion(
            df, dates, holding=args.holding, top_n=args.top)
        print(f"  回测完成: {time.time()-t0:.1f}s, {len(daily_rets)}个交易日", flush=True)
        
        metrics = compute_metrics(daily_rets, bm_rets)
        print(f"\n{'='*50}")
        print(f"  融合策略绩效")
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
        
        # 保存结果
        result = {"metrics": metrics, "correlation": corr, 
                  "n_trades": len(trades),
                  "config": {"weights": {"S1": W_S1, "S3": W_S3, "S4": W_S4},
                             "pool": args.pool, "holding": args.holding, "top_n": args.top}}
        path = os.path.join(OUTPUT_DIR, "backtest_result.json")
        with open(path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n  结果已保存: {path}", flush=True)
    
    # 5. 每日选股
    if args.picks:
        print(f"\n[选股] 最近交易日选股...", flush=True)
        picks = get_recent_picks(df, dates, n_days=15, top_n=args.top)
        
        print(f"\n{'='*50}")
        print(f"  融合策略 | 最近选股")
        print(f"{'='*50}")
        for dt_str in sorted(picks.keys(), reverse=True)[:5]:
            stocks = picks[dt_str]
            print(f"\n  【{dt_str}】Top{args.top} 融合选股:")
            print(f"  {'代码':>12s} {'融合分':>8s} {'S1':>6s} {'F15_z':>8s} {'F7_z':>8s} {'收盘价':>8s}")
            for s in stocks[:10]:
                print(f"  {s['stock_code']:>12s} {s['fusion_score']:>8.4f} "
                      f"{s['S1_score']:>6.2f} {s['F15_z']:>8.3f} "
                      f"{s['F7_z']:>8.3f} {s['close']:>8.2f}")
            if len(stocks) > 10:
                print(f"  ... 还有{len(stocks)-10}只")
        
        # 最近收益
        print(f"\n  【近期收益跟踪】")
        recent_dates = sorted(picks.keys(), reverse=True)[:3]
        for dt_str in recent_dates:
            sub = df[df["trade_date"] == pd.to_datetime(dt_str)]
            if len(sub) == 0:
                continue
            fwd_5 = sub["fwd5"].dropna()
            print(f"  {dt_str}: 选股次日~5日后平均收益 "
                  f"{fwd_5.mean()*100:.2f}% (中位数{fwd_5.median()*100:.2f}%)")
    
    print(f"\n完成！所有输出保存在: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
