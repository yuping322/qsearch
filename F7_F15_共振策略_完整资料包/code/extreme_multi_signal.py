#!/usr/bin/env python3
"""
多因子极端信号策略 — LHB + F7(52周新高) + F15(资金流) 三重确认
===================================================================
核心逻辑:
  1. 只在大盘上同时出现多个独立信号时才开仓
  2. 信号来源:
     - F7 (52周新高比率, zscore>0)
     - F15 (大单买入占比, zscore>0)
     - LHB事件 (机构买入+净买额>0)
  3. 三重确认 = F7>0 AND F15>0 AND LHB事件
  4. 双信号 = F7>0 AND LHB事件 (或 F15>0 AND LHB事件)

这个策略的目标是: 牺牲交易频率, 换取更高胜率 (>55%)

用法:
  python strategies/extreme_multi_signal.py --pool csi1000 --mode triple --top_n 10
  python strategies/extreme_multi_signal.py --pool csi1000 --mode dual_lhb_f15 --top_n 5

输出: output/high_winrate/extreme_multi_signal_results.json
"""

import sys, os, warnings, json, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd
from collections import defaultdict

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "output", "high_winrate")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─── 因子表达式 ──────────────────────────────────────────────
F7_EXPR = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"


def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def load_data(pool="csi1000", start="2020-01-01", end="2025-12-31"):
    """加载价格+资金流数据"""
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
        print(f"  MF加载: {e}", flush=True)
    return df


def load_lhb_events(lhb_file="data/tushare/lhb_detail/*.parquet", start="2020-01-01", end="2025-12-31"):
    """加载龙虎榜事件, 按stock_code+上榜日组织"""
    import glob
    files = sorted(glob.glob(lhb_file))
    if not files:
        print("LHB文件未找到")
        return None
    
    dfs = [pd.read_parquet(f) for f in files]
    lhb = pd.concat(dfs, ignore_index=True)
    lhb["上榜日"] = pd.to_datetime(lhb["上榜日"])
    lhb = lhb[(lhb["上榜日"] >= start) & (lhb["上榜日"] <= end)].copy()
    
    # 过滤: 机构买入+净买>0
    inst_buy = lhb[(lhb["解读"].str.contains("机构买入", na=False)) & 
                   (lhb["龙虎榜净买额"] > 0)].copy()
    
    # 转换为 stock_code + trade_date 格式
    def to_stock_code(code):
        code = str(code).strip()
        if code.startswith("6"):
            return f"sh.{code}"
        elif code.startswith("0") or code.startswith("3"):
            return f"sz.{code}"
        return f"sz.{code}"
    
    inst_buy["stock_code"] = inst_buy["代码"].apply(to_stock_code)
    inst_buy["trade_date"] = inst_buy["上榜日"]
    
    return inst_buy[["stock_code", "trade_date", "代码", "名称", "龙虎榜净买额", "上榜后5日", "上榜后10日"]]


def compute_signals(df):
    """计算F7和F15因子信号"""
    t0 = time.time()
    F7 = cf(df, F7_EXPR)
    F15 = cf(df, F15_EXPR)
    df["F7"] = np.asarray(F7, dtype=float)
    df["F15"] = np.asarray(F15, dtype=float)
    
    # F7>0 且 F15>0 的共振信号
    df["resonance"] = (df["F7"] > 0) & (df["F15"] > 0)
    
    print(f"  信号计算: {time.time()-t0:.1f}s", flush=True)
    print(f"  F7>0&F15>0: {df['resonance'].sum():,} / {len(df)} rows", flush=True)
    return df


def merge_lhb_signal(df, lhb_data):
    t0 = time.time()
    if lhb_data is not None and len(lhb_data) > 0:
        lhb_lookup = lhb_data[["stock_code", "trade_date", "龙虎榜净买额", "上榜后5日"]].copy()
        lhb_lookup.columns = ["stock_code", "trade_date", "lhb_net_buy", "lhb_fwd_5d"]
        lhb_lookup["lhb_event"] = True

        df_merged = df.merge(lhb_lookup, on=["stock_code", "trade_date"], how="left", suffixes=("", "_lhb"))

        # Fix: determine suffix dynamically based on whether df had pre-existing lhb_* columns
        src_suffix = "_lhb" if "lhb_event_lhb" in df_merged.columns else ""
        df_merged["lhb_event"] = df_merged[f"lhb_event{src_suffix}"].fillna(False) if f"lhb_event{src_suffix}" in df_merged.columns else False
        df_merged["lhb_net_buy"] = df_merged[f"lhb_net_buy{src_suffix}"].fillna(0).astype(float) if f"lhb_net_buy{src_suffix}" in df_merged.columns else 0.0
        df_merged["lhb_fwd_5d"] = df_merged[f"lhb_fwd_5d{src_suffix}"].fillna(np.nan).astype(float) if f"lhb_fwd_5d{src_suffix}" in df_merged.columns else np.nan

        # Drop _lhb suffixed columns
        for col in ["lhb_event_lhb", "lhb_net_buy_lhb", "lhb_fwd_5d_lhb"]:
            if col in df_merged.columns:
                df_merged.drop(columns=[col], inplace=True)

    else:
        df_merged = df.copy()
        df_merged["lhb_event"] = False
        df_merged["lhb_net_buy"] = 0.0
        df_merged["lhb_fwd_5d"] = np.nan

    print(f"  LHB合并: {df_merged["lhb_event"].sum():,}个事件, 耗时{time.time()-t0:.1f}s", flush=True)
    return df_merged
def get_combined_scores(df, mode="triple"):
    """
    根据模式计算综合评分。
    
    mode:
    - "triple": F7>0 AND F15>0 AND LHB事件
    - "dual_f7_lhb": F7>0 AND LHB事件
    - "dual_f15_lhb": F15>0 AND LHB事件
    - "dual_resonance": F7>0 AND F15>0 (不包含LHB)
    - "triple_window": F7>0 AND F15>0 AND (LHB事件在最近5天内)
    - "lhb_pure": 纯LHB事件 (无因子确认)
    - "f7_only_lhb": F7>0 OR LHB事件 (宽松)
    - "f15_only_lhb": F15>0 OR LHB事件
    """
    if mode == "triple":
        mask = (df["F7"] > 0) & (df["F15"] > 0) & (df["lhb_event"])
    elif mode == "dual_f7_lhb":
        mask = (df["F7"] > 0) & (df["lhb_event"])
    elif mode == "dual_f15_lhb":
        mask = (df["F15"] > 0) & (df["lhb_event"])
    elif mode == "dual_resonance":
        mask = (df["F7"] > 0) & (df["F15"] > 0)
    elif mode == "f7_only_lhb":
        mask = ((df["F7"] > 0) | (df["lhb_event"])) & ~((df["F7"] > 0) & (df["F15"] < 0))
    elif mode == "f15_only_lhb":
        mask = ((df["F15"] > 0) | (df["lhb_event"])) & ~((df["F15"] > 0) & (df["F7"] < 0))
    elif mode == "triple_window":
        # LHB event within last 5 trading days + F7>0 AND F15>0
        df["lhb_window_5"] = df.groupby("stock_code")["lhb_event"].transform(
            lambda x: x.rolling(5, min_periods=1).max().fillna(False).astype(bool)
        )
        mask = (df["F7"] > 0) & (df["F15"] > 0) & df["lhb_window_5"]
    elif mode == "lhb_pure":
        # Pure LHB event (no factor confirmation)
        mask = df["lhb_event"] & (df["lhb_net_buy"] > 0)
    else:
        # Default: triple
        mask = (df["F7"] > 0) & (df["F15"] > 0) & (df["lhb_event"])
    
    # Score: sum of F7 + F15 + (100 if LHB else 0)
    df["SCORE"] = np.where(mask, df["F7"] + df["F15"] + np.where(df["lhb_event"], 2.0, 0.0), -999.0)
    
    n_signals = mask.sum()
    print(f"  模式[{mode}]: 信号数={n_signals:,} / {len(df)} ({(n_signals/len(df))*100:.2f}%)", flush=True)
    
    return df


def backtest(df, dates, mode="triple", holding=5, top_n=10, cost=0.0015):
    """
    完整回测, 输出每笔交易细节和NAV曲线。
    使用非重叠持有期 + 滚动事件驱动。
    """
    trades = []
    daily_rets = []
    daily_nav_vals = [1.0]
    daily_dates_list = [dates[0]]
    
    for i in range(0, len(dates) - holding, holding):
        rb = dates[i]
        nxt = dates[min(i + holding, len(dates) - 1)]
        
        rb_slice = df[df["trade_date"] == rb].dropna(subset=["SCORE"]).copy()
        if len(rb_slice) < top_n:
            _fill_cash(daily_rets, daily_nav_vals, daily_dates_list, df, dates, rb, nxt)
            continue

        # Only count real signals (SCORE > -998)
        valid_signal = rb_slice["SCORE"].values > -998.0
        n_signal = int(valid_signal.sum())
        if n_signal < top_n:
            _fill_cash(daily_rets, daily_nav_vals, daily_dates_list, df, dates, rb, nxt)
            continue

        vals = rb_slice["SCORE"].values
        idx = np.argsort(-vals)[:top_n]
        selected = rb_slice.iloc[idx].dropna(subset=["close"])
        codes_sel = selected["stock_code"].unique().tolist()
        entry_map = selected.set_index("stock_code")["close"].to_dict()
        
        if len(codes_sel) < min(top_n, 3):
            _fill_cash(daily_rets, daily_nav_vals, daily_dates_list, df, dates, rb, nxt)
            continue
        
        score_vals = selected.set_index("stock_code")["SCORE"].to_dict()
        
        # 每日追踪
        hold_dates = [d for d in dates if rb < d <= nxt]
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
            daily_nav_vals.append(daily_nav_vals[-1] * (1 + port_ret))
            daily_dates_list.append(hd)
        
        # 整段持有期收益
        period_rets = []
        for sc in codes_sel:
            entry_c = entry_map.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0:
                continue
            ex_rows = df[(df["stock_code"]==sc) &
                         (df["trade_date"] > rb) &
                         (df["trade_date"] <= nxt)]
            if len(ex_rows) == 0:
                continue
            exit_c = ex_rows["close"].values[-1]
            if np.isnan(exit_c):
                continue
            period_rets.append(exit_c/entry_c - 1 - cost*2)
        
        if period_rets:
            avg_ret = float(np.mean(period_rets))
            trades.append({
                "entry_date": str(rb.date()) if hasattr(rb, "date") else str(rb),
                "exit_date": str(nxt.date()) if hasattr(nxt, "date") else str(nxt),
                "n_stocks": len(period_rets),
                "avg_ret": round(avg_ret, 6),
                "codes": codes_sel[:5],
                "score_avg": round(float(np.mean(list(score_vals.values()))) if score_vals else 0, 4),
            })
    
    # 指标
    trade_rets = np.array([t["avg_ret"] for t in trades])
    daily_arr = np.array(daily_rets)
    nav_arr = np.array(daily_nav_vals)
    
    wins = trade_rets > 0
    
    metrics = {
        "n_trades": int(len(trade_rets)),
        "n_wins": int(wins.sum()),
        "n_losses": int((~wins).sum()),
        "win_rate": round(float(wins.mean()), 4),
        "avg_trade_ret": round(float(trade_rets.mean()), 6),
        "avg_win": round(float(trade_rets[wins].mean()), 6) if wins.sum() > 0 else 0,
        "avg_loss": round(float(trade_rets[~wins].mean()), 6) if (~wins).sum() > 0 else 0,
        "profit_ratio": round(abs(trade_rets[wins].mean()/trade_rets[~wins].mean()), 4)
            if wins.sum() > 0 and (~wins).sum() > 0 else 999,
        "total_nav": round(float(nav_arr[-1]), 4),
        "total_return": round(float(nav_arr[-1] - 1), 4),
        "ann_return": round(float((1 + daily_arr.mean())**252 - 1), 4),
        "daily_sharpe": round(daily_arr.mean() / max(daily_arr.std(), 1e-10) * np.sqrt(252), 4),
        "max_dd": round(float(((nav_arr / np.maximum.accumulate(nav_arr)) - 1).min()), 6),
    }
    
    # 计算基准
    bm_rets = []
    for i in range(len(daily_dates_list)-1):
        day_slice = df[df["trade_date"] == daily_dates_list[i+1]]
        if len(day_slice) > 0:
            bm_rets.append(day_slice["pct_change"].mean() / 100)
        else:
            bm_rets.append(0)
    bm_arr = np.cumprod(1 + np.array(bm_rets))
    bm_arr = np.concatenate([[1.0], bm_arr])
    
    metrics["benchmark_nav"] = round(float(bm_arr[-1]), 4)
    metrics["bm_total_return"] = round(float(bm_arr[-1] - 1), 4)
    metrics["excess_return"] = round(float(nav_arr[-1] - bm_arr[-1]), 4)
    metrics["outperformance_rate"] = round(float((daily_arr > bm_rets[:len(daily_arr)]).mean()), 4)
    
    return {
        "metrics": metrics,
        "trades": trades,
        "nav": {"dates": [str(d.date()) if hasattr(d,"date") else str(d) for d in daily_dates_list],
                "nav": [round(float(x),6) for x in nav_arr],
                "benchmark": [round(float(x),6) for x in bm_arr]},
        "top_trades": sorted(trades, key=lambda t: -t["avg_ret"])[:10],
        "worst_trades": sorted(trades, key=lambda t: t["avg_ret"])[:10],
    }


def _fill_cash(daily_rets, nav_vals, dates_list, df, dates, rb, nxt):
    hold_dates = [d for d in dates if rb < d <= nxt]
    for hd in hold_dates:
        daily_rets.append(0.0)
        nav_vals.append(nav_vals[-1])
        dates_list.append(hd)


def run_variants(pool="csi1000", start="2021-01-01", end="2025-12-31"):
    """运行多个策略变种并比较"""
    print(f"\n{'='*60}")
    print(f"加载数据: {pool} {start}~{end}...")
    df = load_data(pool, start, end)
    if df is None:
        print("数据加载失败!")
        return
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股, {df['trade_date'].nunique()}天")
    
    has_mf = any(c in df.columns for c in ["buy_lg_vol","buy_lg_amount"])
    if not has_mf:
        print("错误: 需要资金流数据")
        return
    
    # 计算F7和F15信号
    df = compute_signals(df)
    
    # 加载LHB事件
    print("加载LHB事件...")
    lhb = load_lhb_events(start=start, end=end)
    if lhb is not None:
        print(f"  LHB机构买入事件: {len(lhb)}条")
    df = merge_lhb_signal(df, lhb)
    
    dates = sorted(df["trade_date"].unique())
    
    # 测试的策略变种
    variants = [
        # (mode, holding, top_n, desc)
        ("triple", 5, 10, "三重确认: F7>0+F15>0+LHB"),
        ("triple", 5, 5, "三重确认 + 集中5只"),
        ("triple", 10, 10, "三重确认 + 持10日"),
        ("dual_f7_lhb", 5, 10, "F7>0+LHB"),
        ("dual_f15_lhb", 5, 10, "F15>0+LHB"),
        ("dual_resonance", 5, 10, "F7>0+F15>0 (原共振)"),
        ("triple_window", 5, 10, "三重+5日窗口: LHB+F7>0+F15>0"),
        ("triple_window", 5, 5, "三重+5日窗口 + 集中5只"),
        ("lhb_pure", 5, 10, "纯LHB事件: 机构买入+净买>0"),
        ("lhb_pure", 5, 5, "纯LHB事件 + 集中5只"),
    ]
    
    all_results = {}
    
    for mode, holding, top_n, desc in variants:
        print(f"\n{'─'*50}")
        print(f"回测: {desc} | 持{holding}d Top{top_n}")
        t0 = time.time()
        
        df = get_combined_scores(df, mode)
        result = backtest(df, dates, mode=mode, holding=holding, top_n=top_n)
        
        elapsed = time.time() - t0
        m = result["metrics"]
        print(f"  胜率: {m['win_rate']:.1%} | 交易: {m['n_trades']}笔 | "
              f"收益: {m['total_return']*100:.1f}% | Sharpe: {m['daily_sharpe']:.3f} | "
              f"MDD: {m['max_dd']*100:.1f}% | 耗时{elapsed:.1f}s")
        
        key = f"{mode}_h{holding}_t{top_n}"
        all_results[key] = {
            "description": desc,
            "config": {"mode": mode, "holding": holding, "top_n": top_n, "pool": pool, "start": start, "end": end},
            "metrics": m,
            "trades": result["trades"],
            "nav": result["nav"],
            "top_trades": result["top_trades"],
            "worst_trades": result["worst_trades"],
        }
    
    return all_results, df


def print_summary(all_results):
    print("\n" + "=" * 70)
    print("  多因子极端信号策略 — 综合回测报告")
    print("=" * 70)
    
    print("\n── 策略对比 ──")
    print(f"  {'策略':<30} {'胜率':>8} {'年均':>10} {'Sharpe':>8} {'MDD':>8} {'交易':>8} {'盈亏比':>8}")
    print("  " + "-" * 82)
    
    for key, r in sorted(all_results.items()):
        m = r["metrics"]
        desc = r["description"]
        print(f"  {desc:<30} {m['win_rate']*100:>7.1f}% {m['ann_return']*100:>9.1f}% "
              f"{m['daily_sharpe']:>7.3f} {m['max_dd']*100:>7.1f}% {m['n_trades']:>7} "
              f"{m['profit_ratio']:>7.2f}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="多因子极端信号策略回测")
    parser.add_argument("--pool", default="csi1000", choices=["csi500","csi1000"])
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    args = parser.parse_args()
    
    print(f"策略: 多因子极端信号组合 | 池子: {args.pool}")
    
    all_results, df = run_variants(args.pool, args.start, args.end)
    
    if all_results:
        print_summary(all_results)
        
        out_path = os.path.join(OUTPUT_DIR, "extreme_multi_signal_results.json")
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str, ensure_ascii=False)
        print(f"\n结果保存: {out_path}")


if __name__ == "__main__":
    main()
