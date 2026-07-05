#!/usr/bin/env python3
"""
zscore阈值共振策略 — 多因子 + 多阈值 + 集中持仓
================================================
核心思想: 不是用百分位筛选, 而是直接提高zscore阈值的门槛。
  F7>0 AND F15>0  →  ~36%股票通过
  F7>1.0 AND F15>1.0  →  ~16%股票通过 (更极端)
  F7>1.5 AND F15>1.5  →  ~7%股票通过 (非常极端)

测试所有组合: 因子对 × zscore阈值 × 集中度 × 持有期
生成排名表和关键问题答案。

用法:
  .venv/bin/python strategies/zscore_threshold_resonance.py --pool csi1000

输出: output/high_winrate/zscore_threshold_results.json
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
    except Exception as e:
        print(f"  MF: {e}", flush=True)
    return df


def compute_factors(df):
    """Compute all factor zscores we need."""
    from qsearch.lib.expression import parse_expression
    t0 = time.time()
    factors = {
        "F1": parse_expression("zscore(close / ts_mean(close, 5) - 1)")(df),
        "F2": parse_expression("zscore(close / ts_mean(close, 10) - 1)")(df),
        "F7": parse_expression("zscore(close / ts_max(high, 252))")(df),
        "F10": parse_expression("zscore(close / ts_mean(close, 252) - 1)")(df),
    }
    factors["F15"] = parse_expression(
        "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))")(df)
    factors["F15B"] = parse_expression(
        "zscore(buy_lg_amount / (buy_lg_amount + sell_lg_amount + 1))")(df)
    
    for k, v in factors.items():
        df[k] = np.asarray(v, dtype=float)
    print(f"  因子计算: {time.time()-t0:.1f}s", flush=True)
    return df


def run_one_backtest(df, dates, factor_pair, z_threshold, top_n, holding):
    """Run backtest for one configuration."""
    f_a, f_b = factor_pair
    rb_dates = dates[::holding]
    trades = []
    daily_rets = []
    daily_nav = [1.0]
    daily_bm = [1.0]
    daily_dates_list = [dates[0]]
    days_in_mkt = 0
    total_days = 0
    
    for i in range(len(rb_dates) - 1):
        rb = rb_dates[i]
        nxt = rb_dates[i + 1]
        hold_dates = [d for d in dates if rb < d <= nxt]
        
        # Daily slice
        s = df[df["trade_date"] == rb].dropna(subset=[f_a, f_b])
        if len(s) < 3:
            for hd in hold_dates:
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
                daily_dates_list.append(hd)
                bm_ret = _bm(df, hd)
                daily_bm.append(daily_bm[-1] * (1 + bm_ret))
            total_days += len(hold_dates)
            continue
        
        # Filter by zscore threshold
        mask = (s[f_a] > z_threshold) & (s[f_b] > z_threshold)
        qualified = s[mask].copy()
        qualified["SCORE"] = qualified[f_a] + qualified[f_b]
        qualified = qualified.sort_values("SCORE", ascending=False)
        
        if len(qualified) < top_n:
            # Cash management: not enough qualified stocks
            for hd in hold_dates:
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
                daily_dates_list.append(hd)
                bm_ret = _bm(df, hd)
                daily_bm.append(daily_bm[-1] * (1 + bm_ret))
            total_days += len(hold_dates)
            continue
        
        selected = qualified.head(top_n)
        codes_sel = selected["stock_code"].tolist()
        entry_map = selected.set_index("stock_code")["close"].to_dict()
        scores = selected["SCORE"].tolist()
        
        # Track each day
        for hd in hold_dates:
            hd_slice = df[df["trade_date"] == hd]
            day_rets = []
            for sc in codes_sel:
                row = hd_slice[hd_slice["stock_code"] == sc]
                if len(row) == 0:
                    continue
                pct = row.iloc[0].get("pct_change", 0)
                if pct is None or pd.isna(pct):
                    continue
                day_rets.append(float(pct) / 100)
            port_ret = np.mean(day_rets) if day_rets else 0.0
            daily_rets.append(port_ret)
            daily_nav.append(daily_nav[-1] * (1 + port_ret))
            daily_dates_list.append(hd)
            bm_ret = _bm(df, hd)
            daily_bm.append(daily_bm[-1] * (1 + bm_ret))
            total_days += 1
            if day_rets:
                days_in_mkt += 1
        
        # Compute period return for trade record
        period_rets = []
        for sc in codes_sel:
            entry_c = entry_map.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0:
                continue
            ex = df[(df["stock_code"] == sc) & (df["trade_date"] > rb) & (df["trade_date"] <= nxt)]
            if len(ex) == 0:
                continue
            exit_c = ex["close"].values[-1]
            if np.isnan(exit_c):
                continue
            period_rets.append(exit_c / entry_c - 1 - 0.0015 * 2)
        
        if period_rets:
            trades.append({
                "entry": str(rb.date()) if hasattr(rb, "date") else str(rb),
                "exit": str(nxt.date()) if hasattr(nxt, "date") else str(nxt),
                "n": len(period_rets),
                "ret": round(float(np.mean(period_rets)), 6),
                "score": round(float(np.mean(scores)), 4),
            })
    
    # Metrics
    trade_rets = np.array([t["ret"] for t in trades])
    daily_arr = np.array(daily_rets)
    nav_arr = np.array(daily_nav)
    bm_arr = np.array(daily_bm)
    wins = trade_rets > 0
    
    daily_sharpe = (daily_arr.mean() / max(daily_arr.std(), 1e-10)) * np.sqrt(252)
    ann_ret = (1 + daily_arr.mean()) ** 252 - 1
    peak = np.maximum.accumulate(nav_arr)
    mdd = float(((nav_arr / peak) - 1).min())
    
    # Max consecutive losses
    max_cl = 0
    if len(trade_rets) > 0:
        cur = 0
        for s in (trade_rets > 0).astype(int):
            if s == 0: cur += 1; max_cl = max(max_cl, cur)
            else: cur = 0
    
    return {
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
        "excess_return": round(float(nav_arr[-1] - bm_arr[-1]), 4),
        "market_pct": round(days_in_mkt / max(total_days, 1), 4),
        "max_consec_losses": max_cl,
        "trades": trades,
    }


def _bm(df, hd):
    s = df[df["trade_date"] == hd]
    bm_pct = pd.to_numeric(s["pct_change"], errors="coerce")
    return bm_pct.mean() / 100 if len(bm_pct) > 0 else 0.0


def make_label(fp, zt, tn, h):
    fn = f"{fp[0]}+{fp[1]}"
    return f"{fn}_z{zt}_n{tn}_h{h}"


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    args = parser.parse_args()
    
    print(f"加载 {args.pool} {args.start}~{args.end}...", flush=True)
    df = load_data(args.pool, args.start, args.end)
    if df is None:
        print("失败!")
        return
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股, {df['trade_date'].nunique()}天", flush=True)
    
    has_mf = any(c in df.columns for c in ["buy_lg_vol","buy_lg_amount"])
    if not has_mf:
        print("需要资金流!")
        return
    
    df = compute_factors(df)
    dates = sorted(df["trade_date"].unique())
    print(f"  {len(dates)}交易日", flush=True)
    
    # ─── 测试配置 ───
    factor_pairs = [
        ("F7", "F15"),    # 52周新高 + 资金流 (原始共振)
        ("F1", "F15"),    # 5日动量 + 资金流 (短线)
        ("F7", "F15B"),   # 52周新高 + 大单金额占比
        ("F2", "F15"),    # 10日动量 + 资金流
        ("F10", "F15"),   # 年化动量 + 资金流
        ("F1", "F7"),     # 5日动量 + 52周新高
    ]
    
    z_thresholds = [0.0, 0.5, 1.0, 1.5, 2.0]
    top_ns = [3, 5, 10]
    holdings = [5]
    
    total_tests = len(factor_pairs) * len(z_thresholds) * len(top_ns) * len(holdings)
    print(f"\n共 {total_tests} 个配置", flush=True)
    
    all_results = []
    tested = 0
    
    for fp in factor_pairs:
        for zt in z_thresholds:
            for tn in top_ns:
                for h in holdings:
                    tested += 1
                    label = make_label(fp, zt, tn, h)
                    t0 = time.time()
                    res = run_one_backtest(df, dates, fp, zt, tn, h)
                    dt = time.time() - t0
                    
                    wr = res["win_rate"]
                    nt = res["n_trades"]
                    ar = res["avg_trade_ret"]
                    ds = res["daily_sharpe"]
                    mdd = res["max_dd"]
                    
                    print(f"  [{tested:3d}/{total_tests}] {label:28s} "
                          f"wr={wr:.1%} n={nt:3d} ar={ar:+.4f} "
                          f"ds={ds:.2f} mdd={mdd:.1%} ({dt:.1f}s)", flush=True)
                    
                    all_results.append({
                        "factor_pair": fp,
                        "z_threshold": zt,
                        "top_n": tn,
                        "holding": h,
                        "label": label,
                        **res
                    })
    
    # ─── 按胜率排序 ───
    ranked = sorted(all_results, key=lambda r: -r["win_rate"])
    
    print("\n" + "=" * 100)
    print("  zscore阈值共振策略 — 所有配置排名 (按胜率)")
    print("=" * 100)
    print(f"  {'排名':>4} {'配置':<30} {'胜率':>6} {'交易数':>6} {'日均S':>7} {'年化':>8} "
          f"{'回撤':>7} {'平均':>6} {'在市':>5}")
    print()
    
    for rank, r in enumerate(ranked, 1):
        print(f"  {rank:>4} {r['label']:<30s} {r['win_rate']:>5.1%} {r['n_trades']:>5d} "
              f"{r['daily_sharpe']:>6.2f} {r['ann_return']:>7.2%} "
              f"{r['max_dd']:>6.1%} {r['avg_trade_ret']:>5.2%} {r['market_pct']:>4.0%}")
    
    # ─── 关键发现 ───
    print("\n" + "=" * 100)
    print("  关键发现")
    print("=" * 100)
    
    # 发现1: 最优阈值
    print("\n  [发现1] F7+F15: 不同zscore阈值对比 (Top10, H5)")
    print(f"  {'阈值':>8} {'胜率':>6} {'交易数':>6} {'N@Top3':>6} {'N@Top5':>6}")
    for zt in z_thresholds:
        wrs = {}
        for tn in [3, 5, 10]:
            for r in all_results:
                if (r["factor_pair"] == ("F7","F15") and r["z_threshold"] == zt 
                    and r["top_n"] == tn and r["holding"] == 5):
                    wrs[tn] = (r["win_rate"], r["n_trades"])
        print(f"  F7,F15>{zt:3.1f}: "
              f"wr={wrs.get(10,(0,0))[0]:.1%} n={wrs.get(10,(0,0))[1]:3d} "
              f"wr3={wrs.get(5,(0,0))[0]:.1%}({wrs.get(5,(0,0))[1]:2d}) "
              f"wr5={wrs.get(3,(0,0))[0]:.1%}({wrs.get(3,(0,0))[1]:2d})")
    
    # 发现2: 不同因子对
    print("\n  [发现2] 不同因子对对比 (z>0, Top10, H5)")
    for fp in factor_pairs:
        fn = f"{fp[0]}+{fp[1]}"
        for r in all_results:
            if r["factor_pair"] == fp and r["z_threshold"] == 0.0 and r["top_n"] == 10 and r["holding"] == 5:
                print(f"  {fn:20s} wr={r['win_rate']:.1%} n={r['n_trades']:3d} "
                      f"nav={r['total_nav']:.2f}x ds={r['daily_sharpe']:.2f}")
    
    # 发现3: 最高胜率配置
    print("\n  [发现3] 最高胜率Top10配置 (排除<10笔交易的)")
    valid = [r for r in ranked if r["n_trades"] >= 10]
    for rank, r in enumerate(valid[:10], 1):
        print(f"  #{rank:2d}: {r['label']:<28s} wr={r['win_rate']:.1%} "
              f"n={r['n_trades']:3d} nav={r['total_nav']:.2f}x "
              f"mdd={r['max_dd']:.1%} in_mkt={r['market_pct']:.0%}")
    
    # 保存
    output = {
        "config": {"pool": args.pool, "start": args.start, "end": args.end},
        "ranking": [{
            "rank": i+1,
            "label": r["label"],
            "factor_pair": r["factor_pair"],
            "z_threshold": r["z_threshold"],
            "top_n": r["top_n"],
            "holding": r["holding"],
            "win_rate": r["win_rate"],
            "n_trades": r["n_trades"],
            "avg_trade_ret": r["avg_trade_ret"],
            "total_nav": r["total_nav"],
            "daily_sharpe": r["daily_sharpe"],
            "max_dd": r["max_dd"],
            "market_pct": r["market_pct"],
            "max_consec_losses": r["max_consec_losses"],
        } for i, r in enumerate(ranked)],
    }
    
    out_path = os.path.join(OUTPUT_DIR, "zscore_threshold_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n保存: {out_path}", flush=True)


if __name__ == "__main__":
    main()
