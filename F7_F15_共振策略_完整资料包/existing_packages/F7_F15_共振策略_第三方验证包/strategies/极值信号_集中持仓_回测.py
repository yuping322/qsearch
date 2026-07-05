#!/usr/bin/env python3
"""
极值信号 + 集中持仓 + 现金管理 — 完整回测
============================================
核心目标: 测试"只在最强信号出现时开仓, 平时空仓"
到底能不能提高胜率, 到底有多"强"才算强。

策略逻辑:
  1. 选股: 使用因子zscore (F1/F7/F15) 或组合评分
  2. 过滤: 只有信号达到极端阈值时才开仓
     - 双因子共振: F1>z AND F7>z
     - 单因子极值: F1>z 单独
     - 百分位法: 综合评分在全市场top p%
  3. 评分: 符合条件后用综合评分选前N只
  4. 持仓: 非重叠持有期 (5/10日)
  5. 现金管理: 符合条件的股票不足N只时空仓
  6. 基准: 等权所有股票

测试的配置空间:
  - 因子对: (F1,F7), (F7,F15), 单因子F1, 单因子F7, 单因子F15
  - zscore阈值: 0, 0.5, 1.0, 1.5, 2.0, 2.33, 2.5, 3.0
  - 百分位阈值: top 0.5%, 1%, 2%, 5%
  - 集中度: Top 1, 3, 5, 10
  - 持有期: 5, 10日

用法:
  .venv/bin/python strategies/极值信号_集中持仓_回测.py --pool csi1000 --fast

输出:
  output/high_winrate/extreme_signal_results.json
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


# ═══════════════════════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════════════════════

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
        print(f"  MF加载: {e}", flush=True)
    return df


def compute_all_factors(df):
    """Compute all factors and combined scores."""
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
    
    for k, v in factors.items():
        df[k] = np.asarray(v, dtype=float)
    
    # Combined scores
    df["F1F7"] = df["F1"] + df["F7"]
    df["F7F15"] = df["F7"] + df["F15"]
    df["F1F15"] = df["F1"] + df["F15"]
    
    print(f"  因子计算: {time.time()-t0:.1f}s", flush=True)
    
    # Show distribution
    for k in ["F1", "F7", "F15", "F1F7"]:
        vals = df[k].dropna()
        print(f"  {k}: mean={vals.mean():.3f}, std={vals.std():.3f}, "
              f"p99={vals.quantile(0.99):.3f}, p99.5={vals.quantile(0.995):.3f}, "
              f"p99.9={vals.quantile(0.999):.3f}", flush=True)
    
    return df


# ═══════════════════════════════════════════════════════════════
# 回测引擎
# ═══════════════════════════════════════════════════════════════

def _bm_ret(df, hd):
    s = df[df["trade_date"] == hd]
    bm_pct = pd.to_numeric(s["pct_change"], errors="coerce")
    return bm_pct.mean() / 100 if len(bm_pct) > 0 else 0.0


def backtest_resonance(df, dates, factor_a, factor_b, z_threshold, top_n, holding):
    """
    双因子共振回测: factor_a > z AND factor_b > z.
    
    Returns dict with metrics, trades, etc.
    """
    trades = []
    daily_rets, daily_nav, daily_bm, daily_dates_list = [], [1.0], [1.0], [dates[0]]
    days_in_mkt = 0
    total_days = 0
    
    rb_dates = dates[::holding]
    
    for i in range(len(rb_dates) - 1):
        rb = rb_dates[i]
        nxt = rb_dates[i + 1]
        hold_dates = [d for d in dates if rb < d <= nxt]
        
        # Day slice
        s = df[df["trade_date"] == rb].dropna(subset=[factor_a, factor_b])
        
        if len(s) < top_n:
            for hd in hold_dates:
                daily_rets.append(0.0); daily_nav.append(daily_nav[-1])
                daily_bm.append(daily_bm[-1] * (1 + _bm_ret(df, hd)))
                daily_dates_list.append(hd); total_days += 1
            continue
        
        # Filter
        mask = (s[factor_a] > z_threshold) & (s[factor_b] > z_threshold)
        qualified = s[mask].copy()
        qualified["SCORE"] = qualified[factor_a] + qualified[factor_b]
        qualified = qualified.sort_values("SCORE", ascending=False)
        
        if len(qualified) < top_n:
            for hd in hold_dates:
                daily_rets.append(0.0); daily_nav.append(daily_nav[-1])
                daily_bm.append(daily_bm[-1] * (1 + _bm_ret(df, hd)))
                daily_dates_list.append(hd); total_days += 1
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
                if len(row) == 0: continue
                pct = row.iloc[0].get("pct_change", 0)
                if pct is None or pd.isna(pct): continue
                day_rets.append(float(pct) / 100)
            port_ret = np.mean(day_rets) if day_rets else 0.0
            daily_rets.append(port_ret)
            daily_nav.append(daily_nav[-1] * (1 + port_ret))
            daily_bm.append(daily_bm[-1] * (1 + _bm_ret(df, hd)))
            daily_dates_list.append(hd)
            total_days += 1
            if day_rets: days_in_mkt += 1
        
        # Period return
        period_rets = []
        for sc in codes_sel:
            entry_c = entry_map.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0: continue
            ex = df[(df["stock_code"] == sc) & (df["trade_date"] > rb) & (df["trade_date"] <= nxt)]
            if len(ex) == 0: continue
            exit_c = ex["close"].values[-1]
            if np.isnan(exit_c): continue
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


def backtest_single_factor(df, dates, factor, z_threshold, top_n, holding):
    """
    单因子极值回测: factor > z.
    """
    trades = []
    daily_rets, daily_nav, daily_bm, daily_dates_list = [], [1.0], [1.0], [dates[0]]
    days_in_mkt = 0
    total_days = 0
    
    rb_dates = dates[::holding]
    
    for i in range(len(rb_dates) - 1):
        rb = rb_dates[i]
        nxt = rb_dates[i + 1]
        hold_dates = [d for d in dates if rb < d <= nxt]
        
        s = df[df["trade_date"] == rb].dropna(subset=[factor])
        if len(s) < top_n:
            for hd in hold_dates:
                daily_rets.append(0.0); daily_nav.append(daily_nav[-1])
                daily_bm.append(daily_bm[-1] * (1 + _bm_ret(df, hd)))
                daily_dates_list.append(hd); total_days += 1
            continue
        
        mask = s[factor] > z_threshold
        qualified = s[mask].copy()
        qualified = qualified.sort_values(factor, ascending=False)
        
        if len(qualified) < top_n:
            for hd in hold_dates:
                daily_rets.append(0.0); daily_nav.append(daily_nav[-1])
                daily_bm.append(daily_bm[-1] * (1 + _bm_ret(df, hd)))
                daily_dates_list.append(hd); total_days += 1
            continue
        
        selected = qualified.head(top_n)
        codes_sel = selected["stock_code"].tolist()
        entry_map = selected.set_index("stock_code")["close"].to_dict()
        scores = selected[factor].tolist()
        
        for hd in hold_dates:
            hd_slice = df[df["trade_date"] == hd]
            day_rets = []
            for sc in codes_sel:
                row = hd_slice[hd_slice["stock_code"] == sc]
                if len(row) == 0: continue
                pct = row.iloc[0].get("pct_change", 0)
                if pct is None or pd.isna(pct): continue
                day_rets.append(float(pct) / 100)
            port_ret = np.mean(day_rets) if day_rets else 0.0
            daily_rets.append(port_ret)
            daily_nav.append(daily_nav[-1] * (1 + port_ret))
            daily_bm.append(daily_bm[-1] * (1 + _bm_ret(df, hd)))
            daily_dates_list.append(hd)
            total_days += 1
            if day_rets: days_in_mkt += 1
        
        period_rets = []
        for sc in codes_sel:
            entry_c = entry_map.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0: continue
            ex = df[(df["stock_code"] == sc) & (df["trade_date"] > rb) & (df["trade_date"] <= nxt)]
            if len(ex) == 0: continue
            exit_c = ex["close"].values[-1]
            if np.isnan(exit_c): continue
            period_rets.append(exit_c / entry_c - 1 - 0.0015 * 2)
        
        if period_rets:
            trades.append({
                "entry": str(rb.date()) if hasattr(rb, "date") else str(rb),
                "exit": str(nxt.date()) if hasattr(nxt, "date") else str(nxt),
                "n": len(period_rets),
                "ret": round(float(np.mean(period_rets)), 6),
                "score": round(float(np.mean(scores)), 4),
            })
    
    trade_rets = np.array([t["ret"] for t in trades])
    daily_arr = np.array(daily_rets)
    nav_arr = np.array(daily_nav)
    bm_arr = np.array(daily_bm)
    wins = trade_rets > 0
    
    daily_sharpe = (daily_arr.mean() / max(daily_arr.std(), 1e-10)) * np.sqrt(252)
    ann_ret = (1 + daily_arr.mean()) ** 252 - 1
    peak = np.maximum.accumulate(nav_arr)
    mdd = float(((nav_arr / peak) - 1).min())
    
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


def backtest_percentile(df, dates, combined_factor, percentile_threshold, top_n, holding):
    """
    百分位法: 综合评分在全市场top p% 才开仓.
    """
    trades = []
    daily_rets, daily_nav, daily_bm, daily_dates_list = [], [1.0], [1.0], [dates[0]]
    days_in_mkt = 0
    total_days = 0
    
    rb_dates = dates[::holding]
    
    for i in range(len(rb_dates) - 1):
        rb = rb_dates[i]
        nxt = rb_dates[i + 1]
        hold_dates = [d for d in dates if rb < d <= nxt]
        
        s = df[df["trade_date"] == rb].dropna(subset=[combined_factor])
        if len(s) < top_n:
            for hd in hold_dates:
                daily_rets.append(0.0); daily_nav.append(daily_nav[-1])
                daily_bm.append(daily_bm[-1] * (1 + _bm_ret(df, hd)))
                daily_dates_list.append(hd); total_days += 1
            continue
        
        # Percentile threshold
        threshold_val = s[combined_factor].quantile(1.0 - percentile_threshold)
        mask = s[combined_factor] >= threshold_val
        qualified = s[mask].copy()
        qualified = qualified.sort_values(combined_factor, ascending=False)
        
        if len(qualified) < top_n:
            for hd in hold_dates:
                daily_rets.append(0.0); daily_nav.append(daily_nav[-1])
                daily_bm.append(daily_bm[-1] * (1 + _bm_ret(df, hd)))
                daily_dates_list.append(hd); total_days += 1
            continue
        
        selected = qualified.head(top_n)
        codes_sel = selected["stock_code"].tolist()
        entry_map = selected.set_index("stock_code")["close"].to_dict()
        scores = selected[combined_factor].tolist()
        
        for hd in hold_dates:
            hd_slice = df[df["trade_date"] == hd]
            day_rets = []
            for sc in codes_sel:
                row = hd_slice[hd_slice["stock_code"] == sc]
                if len(row) == 0: continue
                pct = row.iloc[0].get("pct_change", 0)
                if pct is None or pd.isna(pct): continue
                day_rets.append(float(pct) / 100)
            port_ret = np.mean(day_rets) if day_rets else 0.0
            daily_rets.append(port_ret)
            daily_nav.append(daily_nav[-1] * (1 + port_ret))
            daily_bm.append(daily_bm[-1] * (1 + _bm_ret(df, hd)))
            daily_dates_list.append(hd)
            total_days += 1
            if day_rets: days_in_mkt += 1
        
        period_rets = []
        for sc in codes_sel:
            entry_c = entry_map.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0: continue
            ex = df[(df["stock_code"] == sc) & (df["trade_date"] > rb) & (df["trade_date"] <= nxt)]
            if len(ex) == 0: continue
            exit_c = ex["close"].values[-1]
            if np.isnan(exit_c): continue
            period_rets.append(exit_c / entry_c - 1 - 0.0015 * 2)
        
        if period_rets:
            trades.append({
                "entry": str(rb.date()) if hasattr(rb, "date") else str(rb),
                "exit": str(nxt.date()) if hasattr(nxt, "date") else str(nxt),
                "n": len(period_rets),
                "ret": round(float(np.mean(period_rets)), 6),
                "score": round(float(np.mean(scores)), 4),
            })
    
    trade_rets = np.array([t["ret"] for t in trades])
    daily_arr = np.array(daily_rets)
    nav_arr = np.array(daily_nav)
    bm_arr = np.array(daily_bm)
    wins = trade_rets > 0
    
    daily_sharpe = (daily_arr.mean() / max(daily_arr.std(), 1e-10)) * np.sqrt(252)
    ann_ret = (1 + daily_arr.mean()) ** 252 - 1
    peak = np.maximum.accumulate(nav_arr)
    mdd = float(((nav_arr / peak) - 1).min())
    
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


# ═══════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--fast", action="store_true", help="只跑关键配置")
    args = parser.parse_args()
    
    print(f"加载 {args.pool} {args.start}~{args.end}...", flush=True)
    df = load_data(args.pool, args.start, args.end)
    if df is None:
        print("数据加载失败!")
        return
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股, {df['trade_date'].nunique()}天", flush=True)
    
    has_mf = any(c in df.columns for c in ["buy_lg_vol","buy_lg_amount"])
    if not has_mf:
        print("错误: 需要资金流数据!")
        return
    
    df = compute_all_factors(df)
    dates = sorted(df["trade_date"].unique())
    print(f"  {len(dates)}交易日", flush=True)
    
    # ─── 配置定义 ──────────────────────────────────────────
    
    # 双因子共振
    resonance_configs = [
        # (label, factor_a, factor_b)
        ("F1+F7", "F1", "F7"),
        ("F7+F15", "F7", "F15"),
        ("F1+F15", "F1", "F15"),
    ]
    
    # 单因子极值
    single_configs = [
        ("F1", "F1"),
        ("F7", "F7"),
        ("F15", "F15"),
    ]
    
    if args.fast:
        z_thresholds = [0.0, 1.0, 2.0, 2.33, 2.5]
        percentile_thresholds = [0.005, 0.01, 0.02]  # top 0.5%, 1%, 2%
        top_ns = [3, 5, 10]
        holdings = [5]
    else:
        z_thresholds = [0.0, 0.5, 1.0, 1.5, 2.0, 2.33, 2.5, 3.0]
        percentile_thresholds = [0.005, 0.01, 0.02, 0.05]
        top_ns = [1, 3, 5, 10]
        holdings = [5, 10]
    
    total_configs = (len(resonance_configs) * len(z_thresholds) * 2 * 1  # z=0 only Top3/10
                     + len(single_configs) * len(z_thresholds) * 2 * 1
                     + 1 * len(percentile_thresholds) * 2 * 1)  # F1F7 percentile only
    
    all_results = {}
    tested = 0
    
    print(f"\n{'='*70}")
    print(f"开始回测: 共约{total_configs}+个配置")
    print(f"{'='*70}\n", flush=True)
    
    # ─── 双因子共振 ────────────────────────────────────────
    print("── 双因子共振 ──")
    for fn, fa, fb in resonance_configs:
        for zt in z_thresholds:
            for tn in top_ns:
                for h in holdings:
                    tested += 1
                    label = f"{fn}_z{zt}_n{tn}_h{h}"
                    t0 = time.time()
                    res = backtest_resonance(df, dates, fa, fb, zt, tn, h)
                    dt = time.time() - t0
                    
                    all_results[label] = {
                        "type": "resonance",
                        "factors": [fa, fb],
                        "z": zt, "top_n": tn, "holding": h,
                        **res
                    }
                    
                    _log_result(tested, label, res, dt)
                    
                    # Skip redundant long runs for extreme z with 0 trades
                    if res["n_trades"] == 0 and zt >= 2.0:
                        # Skip higher z for this pair
                        break
    
    # ─── 单因子极值 ────────────────────────────────────────
    print("\n── 单因子极值 ──")
    for fn, f in single_configs:
        for zt in z_thresholds:
            for tn in top_ns:
                for h in holdings:
                    tested += 1
                    label = f"{fn}_z{zt}_n{tn}_h{h}"
                    t0 = time.time()
                    res = backtest_single_factor(df, dates, f, zt, tn, h)
                    dt = time.time() - t0
                    
                    all_results[label] = {
                        "type": "single",
                        "factor": f,
                        "z": zt, "top_n": tn, "holding": h,
                        **res
                    }
                    
                    _log_result(tested, label, res, dt)
    
    # ─── 百分位法 ────────────────────────────────────────
    print("\n── 百分位法 (F1+F7综合评分) ──")
    for pt in percentile_thresholds:
        pct_label = f"{pt*100:.1f}%"
        for tn in top_ns:
            for h in holdings:
                tested += 1
                label = f"F1F7_top{pct_label}_n{tn}_h{h}"
                t0 = time.time()
                res = backtest_percentile(df, dates, "F1F7", pt, tn, h)
                dt = time.time() - t0
                
                all_results[label] = {
                    "type": "percentile",
                    "combined_factor": "F1F7",
                    "percentile": pt, "top_n": tn, "holding": h,
                    **res
                }
                
                _log_result(tested, label, res, dt)
    
    # ═══ 结果分析 ═══════════════════════════════════════════
    
    ranked = sorted(
        [v for v in all_results.values() if v["n_trades"] >= 30],
        key=lambda r: -r["win_rate"]
    )
    
    print("\n" + "=" * 120)
    print("  极值信号 + 集中持仓 — 所有配置排名 (胜率≥30笔交易)")
    print("=" * 120)
    print(f"  {'排名':>4} {'配置':<32} {'类型':>6} {'胜率':>6} {'交易':>5} {'日均S':>7} "
          f"{'年化':>9} {'MDD':>8} {'平均':>7} {'在市':>5}")
    print()
    
    for rank, r in enumerate(ranked, 1):
        if rank <= 40:
            label = f"{r.get('factors',[r.get('factor','')])[0]}+{r.get('factors',[r.get('factor','')])[-1]}" if r["type"] == "resonance" else f"{r.get('factor','')}" if r["type"] == "single" else f"pct"
            z_or_pct = f"z{r['z']}" if r["type"] in ("resonance", "single") else f"top{r.get('percentile',0)*100:.1f}%"
            full_label = f"{label}_{z_or_pct}_n{r['top_n']}_h{r['holding']}"
            print(f"  {rank:>4} {full_label:<32s} {r['type']:>6s} "
                  f"{r['win_rate']:>5.1%} {r['n_trades']:>5d} "
                  f"{r['daily_sharpe']:>6.2f} {r['ann_return']:>7.2%} "
                  f"{r['max_dd']:>7.1%} {r['avg_trade_ret']:>6.2%} {r['market_pct']:>4.0%}")
    
    # ═══ 关键发现 ═══════════════════════════════════════════
    _print_key_findings(all_results, resonance_configs, single_configs, z_thresholds)
    
    # ═══ 保存 ═══════════════════════════════════════════════
    output_path = os.path.join(OUTPUT_DIR, "extreme_signal_results.json")
    
    # Strip trades (too large)
    save_data = {}
    for k, v in all_results.items():
        save_data[k] = {kk: vv for kk, vv in v.items() if kk != "trades"}
    
    with open(output_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\n结果已保存: {output_path}", flush=True)
    
    # ═══ 每日信号生成 ═══════════════════════════════════════
    print("\n" + "=" * 70)
    print("  每日实盘信号生成 (最近交易日)")
    print("=" * 70)
    generate_live_signal(df, dates)
    
    print("\n完成!", flush=True)


def _log_result(tested, label, res, dt):
    wr = res["win_rate"]
    nt = res["n_trades"]
    ar = res["avg_trade_ret"]
    ds = res["daily_sharpe"]
    mdd = res["max_dd"]
    mkt = res["market_pct"]
    mc = res["max_consec_losses"]
    print(f"  [{tested:3d}] {label:32s} wr={wr:.1%} n={nt:3d} ar={ar:+.4f} "
          f"ds={ds:.2f} mdd={mdd:.1%} mkt={mkt:.0%} mc={mc} ({dt:.1f}s)", flush=True)


def _print_key_findings(all_results, resonance_configs, single_configs, z_thresholds):
    print("\n" + "=" * 120)
    print("  关键发现")
    print("=" * 120)
    
    # 1. 极值阈值 vs 胜率 (F1+F7)
    print("\n  [发现1] F1+F7共振: zscore阈值越高, 胜率如何变化? (Top5, H5)")
    print(f"  {'阈值':>8} {'胜率':>8} {'交易数':>8} {'在市%':>8} {'MDD':>10} {'平均':>8}")
    for zt in z_thresholds:
        for r in sorted(all_results.values(), key=lambda x: -x["win_rate"]):
            if (r.get("type") == "resonance" and r.get("factors") == ["F1", "F7"]
                and r.get("z") == zt and r.get("top_n") == 5 and r.get("holding") == 5):
                print(f"  z>{zt:<4.2f}  {r['win_rate']:>7.1%} {r['n_trades']:>7d} "
                      f"{r['market_pct']:>7.0%} {r['max_dd']:>9.1%} {r['avg_trade_ret']:>7.2%}")
                break
    
    # 2. 单因子 vs 双因子共振
    print("\n  [发现2] 单因子极值 vs 双因子共振 (z=2.0, H5, Top5)")
    print(f"  {'配置':<24} {'胜率':>8} {'交易数':>6} {'年化':>9} {'MDD':>9} {'在市':>6}")
    for fn in ["F1", "F7", "F15"]:
        for r in sorted(all_results.values(), key=lambda x: -x["win_rate"]):
            if (r.get("type") == "single" and r.get("factor") == fn
                and r.get("z") == 2.0 and r.get("top_n") == 5 and r.get("holding") == 5):
                print(f"  {fn} (单因子):            {r['win_rate']:>7.1%} {r['n_trades']:>5d} "
                      f"{r['ann_return']:>7.2%} {r['max_dd']:>8.1%} {r['market_pct']:>5.0%}")
                break
    for fn, fa, fb in [("F1+F7", "F1", "F7"), ("F7+F15", "F7","F15"), ("F1+F15", "F1","F15")]:
        for r in sorted(all_results.values(), key=lambda x: -x["win_rate"]):
            if (r.get("type") == "resonance" and r.get("factors") == [fa, fb]
                and r.get("z") == 2.0 and r.get("top_n") == 5 and r.get("holding") == 5):
                print(f"  {fn} (共振):            {r['win_rate']:>7.1%} {r['n_trades']:>5d} "
                      f"{r['ann_return']:>7.2%} {r['max_dd']:>8.1%} {r['market_pct']:>5.0%}")
                break
    
    # 3. 百分位法 vs zscore法
    print("\n  [发现3] 百分位法 vs zscore法 (F1+F7, H5, Top5)")
    print(f"  {'方法':<24} {'胜率':>8} {'交易数':>6} {'年化':>9} {'MDD':>9} {'在市':>6}")
    for r in sorted(all_results.values(), key=lambda x: -x["win_rate"]):
        if (r.get("type") == "percentile" and r.get("combined_factor") == "F1F7"
            and r.get("top_n") == 5 and r.get("holding") == 5):
            pct = r.get("percentile", 0) * 100
            print(f"  top {pct:.1f}% 百分位:         {r['win_rate']:>7.1%} {r['n_trades']:>5d} "
                  f"{r['ann_return']:>7.2%} {r['max_dd']:>8.1%} {r['market_pct']:>5.0%}")
    for r in sorted(all_results.values(), key=lambda x: -x["win_rate"]):
        if (r.get("type") == "resonance" and r.get("factors") == ["F1", "F7"]
            and r.get("top_n") == 5 and r.get("holding") == 5):
            print(f"  z>{r['z']} 共振:           {r['win_rate']:>7.1%} {r['n_trades']:>5d} "
                  f"{r['ann_return']:>7.2%} {r['max_dd']:>8.1%} {r['market_pct']:>5.0%}")
    
    # 4. 集中度 vs 胜率
    print("\n  [发现4] 集中度 vs 胜率 (F1+F7, z=2.0, H5)")
    print(f"  {'集中度':>8} {'胜率':>8} {'交易数':>6} {'年化':>9} {'MDD':>9} {'在市':>6}")
    for r in sorted(all_results.values(), key=lambda x: x["top_n"]):
        if (r.get("type") == "resonance" and r.get("factors") == ["F1", "F7"]
            and r.get("z") == 2.0 and r.get("holding") == 5):
            print(f"  Top {r['top_n']:<3d}         {r['win_rate']:>7.1%} {r['n_trades']:>5d} "
                  f"{r['ann_return']:>7.2%} {r['max_dd']:>8.1%} {r['market_pct']:>5.0%}")
    
    # 5. 最佳策略推荐
    print("\n  [推荐] 最佳策略排名 (综合考虑胜率、交易数、回撤)")
    print(f"  {'排名':>4} {'配置':<36} {'胜率':>8} {'交易数':>6} {'年化':>9} {'MDD':>9} {'在市':>6}")
    
    # Score: 胜率 * 0.4 + 交易数/242 * 0.2 + (1-MDD) * 0.2 + 在市率 * 0.2
    def score(r):
        return (r["win_rate"] * 0.4 + 
                min(r["n_trades"] / 242, 1.0) * 0.2 +
                (1.0 - abs(r["max_dd"])) * 0.2 +
                r["market_pct"] * 0.2)
    
    best = sorted([v for v in all_results.values() if v["n_trades"] >= 30],
                  key=lambda r: -score(r))
    
    for rank, r in enumerate(best[:15], 1):
        if r["type"] == "resonance":
            label = f"{r['factors'][0]}+{r['factors'][1]}_z{r['z']}_n{r['top_n']}_h{r['holding']}"
        elif r["type"] == "single":
            label = f"{r['factor']}_z{r['z']}_n{r['top_n']}_h{r['holding']}"
        else:
            label = f"F1F7_top{r['percentile']*100:.1f}%_n{r['top_n']}_h{r['holding']}"
        print(f"  {rank:>4} {label:<36s} {r['win_rate']:>7.1%} {r['n_trades']:>5d} "
              f"{r['ann_return']:>7.2%} {r['max_dd']:>8.1%} {r['market_pct']:>5.0%}")


def generate_live_signal(df, dates):
    """Generate live signals for the most recent trading day."""
    # Filter to last trading day
    recent_date = dates[-1]
    prev_date = dates[-5] if len(dates) >= 5 else dates[0]
    
    print(f"\n  最近交易日: {recent_date}", flush=True)
    
    # Best configs to show
    configs = [
        ("F7+F15 共振(z>0)", "resonance", "F7", "F15", 0.0),
        ("F1+F7 共振(z>2.0)", "resonance", "F1", "F7", 2.0),
        ("F1+F7 共振(z>2.33)", "resonance", "F1", "F7", 2.33),
        ("F1 极值(z>2.0)", "single", "F1", None, 2.0),
        ("F7 极值(z>2.0)", "single", "F7", None, 2.0),
        ("F15 极值(z>2.0)", "single", "F15", None, 2.0),
    ]
    
    for name, ctype, fa, fb, zt in configs:
        s = df[df["trade_date"] == recent_date].dropna(subset=[fa])
        has_fb = fb and fb in s.columns
        if has_fb:
            mask = (s[fa] > zt) & (s[fb] > zt)
            s = s[mask].copy()
            s["SCORE"] = s[fa] + s[fb]
        else:
            mask = s[fa] > zt
            s = s[mask].copy()
            s["SCORE"] = s[fa]
        
        s = s.sort_values("SCORE", ascending=False)
        top5 = s.head(5)
        
        print(f"\n  [{name}] 信号数={len(s)}, 选Top5:")
        for _, row in top5.iterrows():
            print(f"    {row['stock_code']:<12s} {row.get('名称', '?'):>8s} "
                  f"{fa}={row[fa]:+.2f} "
                  + (f"{fb}={row[fb]:+.2f} " if has_fb else "")
                  + f"SCORE={row['SCORE']:+.2f}")
    
    # Percentile method
    print(f"\n  [F1+F7 Top 1%]")
    s = df[df["trade_date"] == recent_date].dropna(subset=["F1F7"])
    thresh = s["F1F7"].quantile(0.99)
    top1pct = s[s["F1F7"] >= thresh].sort_values("F1F7", ascending=False)
    print(f"    阈值={thresh:.3f}, 信号数={len(top1pct)}")
    for _, row in top1pct.head(5).iterrows():
        print(f"    {row['stock_code']:<12s} F1={row['F1']:+.2f} F7={row['F7']:+.2f} F1F7={row['F1F7']:+.2f}")


if __name__ == "__main__":
    main()
