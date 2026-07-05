#!/usr/bin/env python3
"""
极端信号择时+集中持仓共振策略 — F7+F15 双确认 + 百分位阈值 + 现金管理
===================================================================
核心逻辑:
  1. 计算 F7(52周新高比率)和 F15(大单买入占比)的zscore
  2. 双条件确认: F7>0 AND F15>0
  3. 综合评分 = F7 + F15 (zscore之和)
  4. 百分位阈值: 只选评分在全市场前 X% 的股票 (X=100%,20%,10%,5%,2%)
  5. 集中持仓: Top3, Top5, Top10
  6. 现金管理: 当合格股票数 < 目标持仓数时, 空仓

测试所有配置组合, 一次性输出排名结果。

用法:
  .venv/bin/python strategies/extreme_resonance_concentrated.py
  输出: output/high_winrate/extreme_resonance_results.json

重点回答的问题:
  - "如果只在信号最强的前 2% 时开仓, 其余时间空仓, 胜率能到多少?"
  - "集中持仓 Top3 相比 Top10, 胜率是否有提升?"
"""

import sys, os, warnings, json, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "output", "high_winrate")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 因子表达式
F7_EXPR = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"


def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def load_data(pool="csi1000", start="2021-01-01", end="2025-12-31"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        return None
    codes = df["stock_code"].unique().tolist()
    try:
        mf = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf is not None and len(mf) > 0:
            avail = [c for c in ["buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount"]
                     if c in mf.columns]
            df = df.merge(mf[["stock_code","trade_date"]+avail],
                         on=["stock_code","trade_date"], how="left")
            print(f"  MoneyFlow: {len(mf)}行, +{len(avail)}列", flush=True)
    except Exception as e:
        print(f"  MF加载: {e}", flush=True)
    return df


def compute_signals(df):
    """计算F7和F15因子zscores"""
    t0 = time.time()
    F7 = np.asarray(cf(df, F7_EXPR), dtype=float)
    F15 = np.asarray(cf(df, F15_EXPR), dtype=float)
    df["F7"] = F7
    df["F15"] = F15
    df["FULL_SCORE"] = F7 + F15  # 综合评分(可正可负, 所有股票)
    print(f"  信号计算: {time.time()-t0:.1f}s", flush=True)
    return df


def run_backtest(df, dates, config):
    """
    运行单次回测, 返回结果dict.
    config = {pct_threshold, top_n, holding, label}
    """
    holding = config["holding"]
    top_n = config["top_n"]
    pct = config["pct_threshold"]      # e.g. 0.10 = top 10%
    label = config.get("label", f"p{pct}_n{top_n}_h{holding}")
    
    rb_dates = dates[::holding]
    trades = []
    daily_rets = []
    daily_nav = [1.0]
    daily_bm = [1.0]
    daily_dates_list = [dates[0]]
    total_days = 0
    days_in_market = 0
    
    for i in range(len(rb_dates) - 1):
        rb = rb_dates[i]
        nxt = rb_dates[i + 1]
        hold_dates = [d for d in dates if rb < d <= nxt]
        
        # ─── 当日截面选股 ───
        rb_slice = df[df["trade_date"] == rb].dropna(subset=["F7", "F15"]).copy()
        n_stocks = len(rb_slice)
        
        if n_stocks < 3:
            # 没有足够股票数据, 空仓
            for hd in hold_dates:
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
                daily_dates_list.append(hd)
                bm_ret = _benchmark_ret(df, hd)
                daily_bm.append(daily_bm[-1] * (1 + bm_ret))
            total_days += len(hold_dates)
            continue
        
        # 所有股票都有综合评分, 计算百分位阈值
        full_scores = rb_slice["FULL_SCORE"].values
        threshold_pct = np.percentile(full_scores, (1 - pct) * 100) if pct < 1.0 else -1e10
        
        # 条件: F7>0 AND F15>0 AND FULL_SCORE > threshold
        mask = (rb_slice["F7"] > 0) & (rb_slice["F15"] > 0) & (rb_slice["FULL_SCORE"] > threshold_pct)
        qualified = rb_slice[mask].sort_values("FULL_SCORE", ascending=False)
        
        if len(qualified) < top_n:
            # 合格股票不够, 空仓
            for hd in hold_dates:
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
                daily_dates_list.append(hd)
                bm_ret = _benchmark_ret(df, hd)
                daily_bm.append(daily_bm[-1] * (1 + bm_ret))
            total_days += len(hold_dates)
            continue
        
        # ─── 选Top N ───
        selected = qualified.head(top_n)
        codes_sel = selected["stock_code"].unique().tolist()
        entry_map = selected.set_index("stock_code")["close"].to_dict()
        score_vals = selected["FULL_SCORE"].tolist()
        
        # ─── 每日追踪 ───
        for hd in hold_dates:
            hd_slice = df[df["trade_date"] == hd]
            day_rets = []
            for sc in codes_sel:
                row = hd_slice[hd_slice["stock_code"] == sc]
                if len(row) == 0:
                    continue
                pct_chg = row.iloc[0].get("pct_change", 0)
                if pct_chg is None or pd.isna(pct_chg):
                    continue
                day_rets.append(float(pct_chg) / 100)
            
            port_ret = np.mean(day_rets) if day_rets else 0.0
            daily_rets.append(port_ret)
            daily_nav.append(daily_nav[-1] * (1 + port_ret))
            daily_dates_list.append(hd)
            
            bm_ret = _benchmark_ret(df, hd)
            daily_bm.append(daily_bm[-1] * (1 + bm_ret))
            total_days += 1
            if day_rets:
                days_in_market += 1
        
        # ─── 整段持有期收益(用于胜率统计) ───
        period_rets = []
        for sc in codes_sel:
            entry_c = entry_map.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0:
                continue
            ex_rows = df[(df["stock_code"] == sc) &
                         (df["trade_date"] > rb) &
                         (df["trade_date"] <= nxt)]
            if len(ex_rows) == 0:
                continue
            exit_c = ex_rows["close"].values[-1]
            if np.isnan(exit_c):
                continue
            period_rets.append(exit_c / entry_c - 1 - 0.0015 * 2)
        
        if period_rets:
            avg_ret = float(np.mean(period_rets))
            trades.append({
                "entry_date": str(rb.date()) if hasattr(rb, "date") else str(rb),
                "exit_date": str(nxt.date()) if hasattr(nxt, "date") else str(nxt),
                "n_stocks": len(period_rets),
                "avg_ret": round(avg_ret, 6),
                "score_avg": round(float(np.mean(score_vals)), 4) if score_vals else 0,
                "codes": codes_sel[:5],
            })
    
    # ─── 指标计算 ───
    trade_rets = np.array([t["avg_ret"] for t in trades])
    daily_arr = np.array(daily_rets)
    nav_arr = np.array(daily_nav)
    bm_arr = np.array(daily_bm)
    
    wins = trade_rets > 0
    
    # 日度sharp(年化)
    daily_sharpe = (daily_arr.mean() / max(daily_arr.std(), 1e-10)) * np.sqrt(252)
    ann_ret = (1 + daily_arr.mean()) ** 252 - 1
    
    # 最大回撤
    peak = np.maximum.accumulate(nav_arr)
    dd = (nav_arr / peak) - 1
    mdd = float(dd.min())
    
    # 在市的比率
    mkt_pct = days_in_market / max(total_days, 1)
    
    metrics = {
        "label": label,
        "pct_threshold": pct,
        "top_n": top_n,
        "holding": holding,
        "n_trades": len(trades),
        "n_wins": int(wins.sum()),
        "n_losses": int((~wins).sum()),
        "win_rate": round(float(wins.mean()), 4) if len(trades) > 0 else 0,
        "avg_trade_ret": round(float(trade_rets.mean()), 6) if len(trades) > 0 else 0,
        "avg_win": round(float(trade_rets[wins].mean()), 6) if wins.sum() > 0 else 0,
        "avg_loss": round(float(trade_rets[~wins].mean()), 6) if (~wins).sum() > 0 else 0,
        "profit_ratio": round(abs(trade_rets[wins].mean() / max(trade_rets[~wins].mean(), 1e-10)), 4)
            if wins.sum() > 0 and (~wins).sum() > 0 else 999,
        "total_nav": round(float(nav_arr[-1]), 4),
        "total_return": round(float(nav_arr[-1] - 1), 4),
        "ann_return": round(float(ann_ret), 4),
        "daily_sharpe": round(float(daily_sharpe), 4),
        "max_dd": round(float(mdd), 6),
        "benchmark_nav": round(float(bm_arr[-1]), 4),
        "bm_total_return": round(float(bm_arr[-1] - 1), 4),
        "excess_return": round(float(nav_arr[-1] - bm_arr[-1]), 4),
        "outperformance_rate": round(float(((daily_arr - (np.diff(bm_arr) / bm_arr[:-1])) > 0).mean()), 4)
            if len(daily_arr) == len(bm_arr) - 1 else 0,
        "days_in_market_pct": round(mkt_pct, 4),
        "total_days": total_days,
        "days_in_market": days_in_market,
    }
    
    # 找出连续亏损的最大次数
    if len(trades) > 0:
        signs = (trade_rets > 0).astype(int)
        max_cw, max_cl = 0, 0
        cur = 0
        for s in signs:
            if s: cur += 1; max_cw = max(max_cw, cur)
            else: cur = 0
        cur = 0
        for s in (signs == 0).astype(int):
            if s: cur += 1; max_cl = max(max_cl, cur)
            else: cur = 0
        metrics["max_consecutive_wins"] = int(max_cw)
        metrics["max_consecutive_losses"] = int(max_cl)
    
    return {"metrics": metrics, "trades": trades}


def _benchmark_ret(df, hd):
    """等权基准收益"""
    hd_slice = df[df["trade_date"] == hd]
    bm_pct = pd.to_numeric(hd_slice["pct_change"], errors="coerce")
    bm_ret = bm_pct.mean() / 100 if len(bm_pct) > 0 else 0.0
    return bm_ret if pd.notna(bm_ret) else 0.0


def main():
    import argparse
    parser = argparse.ArgumentParser(description="极端共振择时策略回测")
    parser.add_argument("--pool", default="csi1000", choices=["csi500", "csi1000"])
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    args = parser.parse_args()
    
    print(f"加载数据: {args.pool} {args.start}~{args.end}...", flush=True)
    df = load_data(args.pool, args.start, args.end)
    if df is None:
        print("数据加载失败!")
        return
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股, "
          f"{df['trade_date'].nunique()}天", flush=True)
    
    has_mf = any(c in df.columns for c in ["buy_lg_vol", "buy_lg_amount"])
    if not has_mf:
        print("错误: 需要资金流数据")
        return
    
    df = compute_signals(df)
    dates = sorted(df["trade_date"].unique())
    n_dates = len(dates)
    print(f"  可用交易日: {n_dates}天", flush=True)
    
    # ─── 测试配置网格 ───
    configs = [
        # (pct, top_n, holding, label)
        # 基线: 原始共振策略的双条件+Top10 (pct=1.0 即不限制)
        (1.0,  10, 5,  "baseline_top10"),
        (1.0,  5,  5,  "baseline_top5"),
        (1.0,  3,  5,  "baseline_top3"),
        
        # 百分位+集中持仓: 5日持有
        (0.20, 10, 5,  "p20_top10"),
        (0.20, 5,  5,  "p20_top5"),
        (0.20, 3,  5,  "p20_top3"),
        (0.10, 10, 5,  "p10_top10"),
        (0.10, 5,  5,  "p10_top5"),
        (0.10, 3,  5,  "p10_top3"),
        (0.05, 10, 5,  "p05_top10"),
        (0.05, 5,  5,  "p05_top5"),
        (0.05, 3,  5,  "p05_top3"),
        (0.02, 10, 5,  "p02_top10"),
        (0.02, 5,  5,  "p02_top5"),
        (0.02, 3,  5,  "p02_top3"),
        (0.01, 5,  5,  "p01_top5"),
        (0.01, 3,  5,  "p01_top3"),
        
        # 延长持有期
        (0.10, 5,  10, "p10_top5_h10"),
        (0.10, 3,  10, "p10_top3_h10"),
        (0.05, 5,  10, "p05_top5_h10"),
        (0.05, 3,  10, "p05_top3_h10"),
        (0.02, 3,  10, "p02_top3_h10"),
        (0.01, 3,  10, "p01_top3_h10"),
    ]
    
    results = []
    total = len(configs)
    print(f"\n共 {total} 个配置测试...", flush=True)
    
    for idx, (pct, top_n, holding, label) in enumerate(configs, 1):
        config = {
            "pct_threshold": pct,
            "top_n": top_n,
            "holding": holding,
            "label": label,
        }
        t0 = time.time()
        result = run_backtest(df, dates, config)
        elapsed = time.time() - t0
        m = result["metrics"]
        wr = m.get("win_rate", 0)
        nt = m.get("n_trades", 0)
        ar = m.get("avg_trade_ret", 0)
        mk = m.get("days_in_market_pct", 1)
        ds = m.get("daily_sharpe", 0)
        mdd = m.get("max_dd", 0)
        
        print(f"  [{idx:2d}/{total}] {label:18s} "
              f"wr={wr:.1%} n={nt:3d} avg_r={ar:+.4f} "
              f"mkt%={mk:.0%} ds={ds:.2f} mdd={mdd:.1%} "
              f"({elapsed:.1f}s)", flush=True)
        results.append({"config": config, "result": result})
    
    # ─── 按胜率排序 ───
    results_sorted = sorted(results, key=lambda r: -r["result"]["metrics"]["win_rate"])
    
    print("\n" + "=" * 80)
    print("  排名: 极端信号共振策略 — 所有配置")
    print("=" * 80)
    print(f"  {'排名':>4} {'配置':<18} {'胜率':>6} {'交易数':>6} {'日均Sharpe':>10} {'最大回撤':>8} {'平均收益':>8} {'在市%':>6}")
    print(f"  {'-'*4} {'-'*18} {'-'*6} {'-'*6} {'-'*10} {'-'*8} {'-'*8} {'-'*6}")
    
    for rank, r in enumerate(results_sorted, 1):
        m = r["result"]["metrics"]
        print(f"  {rank:>4} {m['label']:<18s} {m['win_rate']:>5.1%} {m['n_trades']:>6d} "
              f"{m['daily_sharpe']:>9.2f} {m['max_dd']:>7.1%} "
              f"{m['avg_trade_ret']:>7.2%} {m['days_in_market_pct']:>5.0%}")
    
    # 关键问题回答
    print("\n" + "=" * 80)
    print("  关键问题分析")
    print("=" * 80)
    
    # 问题1: 百分位阈值对胜率的影响
    print("\n  Q1: 提高百分位阈值能提升胜率吗?")
    print(f"  {'阈值':>8} {'Top3 wr':>8} {'Top5 wr':>8} {'Top10 wr':>8}")
    for pct in [1.0, 0.20, 0.10, 0.05, 0.02, 0.01]:
        wrs = {}
        for n in [3, 5, 10]:
            for r in results:
                rs_m = r["result"]["metrics"]
                if (abs(rs_m["pct_threshold"] - pct) < 1e-5 and 
                    rs_m["top_n"] == n and 
                    rs_m["holding"] == 5):
                    wrs[n] = rs_m["win_rate"]
        print(f"  {pct:>7.0%} {wrs.get(3,0):>7.1%} {wrs.get(5,0):>7.1%} {wrs.get(10,0):>7.1%}")
    
    # 问题2: 现金管理效果
    print("\n  Q2: 现金管理: 在市% vs 胜率")
    for rank, r in enumerate(results_sorted[:5], 1):
        m = r["result"]["metrics"]
        print(f"    #{rank}: {m['label']:18s} 在市{m['days_in_market_pct']:.0%} "
              f"==> 胜率{m['win_rate']:.1%} NAV={m['total_nav']:.2f}x")
    
    # 保存
    output = {
        "config": {"pool": args.pool, "start": args.start, "end": args.end},
        "ranking": [
            {"rank": i+1, **r["result"]["metrics"]}
            for i, r in enumerate(results_sorted)
        ],
        "details": {
            r["result"]["metrics"]["label"]: {
                "metrics": r["result"]["metrics"],
                "trades": r["result"]["trades"][:20],  # 只保存前20笔
            }
            for r in results
        }
    }
    out_path = os.path.join(OUTPUT_DIR, "extreme_resonance_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果保存: {out_path}", flush=True)
    
    # 打印最佳配置详情
    best = results_sorted[0]["result"]["metrics"]
    print("\n" + "=" * 80)
    print(f"  最佳配置详情: {best['label']}")
    print("=" * 80)
    print(f"  胜率: {best['win_rate']:.1%}  ({best['n_wins']}胜/{best['n_losses']}负)")
    print(f"  总交易: {best['n_trades']}笔")
    print(f"  平均每笔收益: {best['avg_trade_ret']:.4%}")
    print(f"  年化收益: {best['ann_return']:.2%}")
    print(f"  日均Sharpe: {best['daily_sharpe']:.2f}")
    print(f"  最大回撤: {best['max_dd']:.1%}")
    print(f"  总收益: {best['total_return']:.1%} (NAV: {best['total_nav']:.2f}x)")
    print(f"  在市天数: {best['days_in_market_pct']:.0%}")
    print(f"  基准总收益: {best['bm_total_return']:.1%}")
    print(f"  超额: {best['excess_return']:.1%}")


if __name__ == "__main__":
    main()
