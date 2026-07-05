#!/usr/bin/env python3
"""
F7+F15共振策略增强版 v2
=======================

在原始F7+F15共振策略基础上添加4层增强保护：
  1. 低Beta筛选 — 个股60日滚动Beta vs CSI1000，排除高Beta股票
  2. 市场择时 — CSI1000均线系统（20MA/50MA），下破减仓
  3. 波动率仓位 — QVIX_500百分位，高波动减仓
  4. 动态仓位 — 根据平均z-score水平自动调整

用法:
  # 回测基线 + 所有增强组合 (IS 2021-2025)
  python strategies/f7_f15_enhanced_v2.py --pool csi1000 --start 2021-01-01 --end 2025-12-31
  # OOS 2026
  python strategies/f7_f15_enhanced_v2.py --pool csi1000 --start 2026-01-01 --end 2026-06-12

输出: output/high_winrate/enhanced_v2_results.json
"""

import sys, os, warnings, json, time, argparse
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUTPUT_DIR = os.path.join(ROOT, "output", "high_winrate")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Global factor expressions ───
F7_EXPR = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"

def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


# ════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ════════════════════════════════════════════════════════════

def load_data(pool="csi1000", start="2021-01-01", end="2025-12-31"):
    """Load stock price + moneyflow data via DataProvider."""
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        return None
    codes = df["stock_code"].unique().tolist()
    try:
        mf = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf is not None and len(mf) > 0:
            cols = [c for c in ["buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount"]
                    if c in mf.columns]
            df = df.merge(mf[["stock_code","trade_date"]+cols],
                         on=["stock_code","trade_date"], how="left")
    except Exception as e:
        print(f"  MF warning: {e}", flush=True)
    return df


def load_benchmark(pool="csi1000"):
    """Load benchmark data and compute MAs and timing signals."""
    bm_path = os.path.join(ROOT, f"data/benchmark/benchmark_{pool}.parquet")
    if not os.path.exists(bm_path):
        bm_path = os.path.join(ROOT, "data/benchmark/benchmark_csi1000.parquet")
    bm = pq.read_table(bm_path).to_pandas()
    bm["trade_date"] = pd.to_datetime(bm["trade_date"])
    bm = bm.sort_values("trade_date").reset_index(drop=True)
    
    # MAs
    for m in [5, 10, 20, 50, 200]:
        bm[f"ma{m}"] = bm["close"].rolling(m).mean()
    
    # ROC
    for d in [5, 10, 20]:
        bm[f"roc{d}"] = bm["close"].pct_change(d)
    
    # Binary signals
    for m in [20, 50, 200]:
        bm[f"above_ma{m}"] = (bm["close"] >= bm[f"ma{m}"]).astype(int)
    
    # Volatility
    bm["vol_20d"] = bm["daily_return"].rolling(20).std() * np.sqrt(252)
    
    return bm


def load_cross_asset():
    """Load cross-asset data and compute percentile signals."""
    ca_path = os.path.join(ROOT, "data/cross_asset/cross_asset.parquet")
    ca = pq.read_table(ca_path).to_pandas()
    ca["trade_date"] = pd.to_datetime(ca["trade_date"])
    ca = ca.sort_values("trade_date").reset_index(drop=True)
    
    for col in ["qvix_500", "rv_300_20d"]:
        if col in ca.columns:
            ser = ca[col].dropna()
            ca[f"{col}_pct"] = ser.rank(pct=True)
            ca[f"{col}_p75"] = (ser > ser.quantile(0.75)).astype(int)
            ca[f"{col}_p90"] = (ser > ser.quantile(0.90)).astype(int)
    
    return ca


# ════════════════════════════════════════════════════════════
# 2. FACTOR & BETA COMPUTATION
# ════════════════════════════════════════════════════════════

def compute_factors(df):
    """Compute F7 (52-week high) and F15 (large-trade moneyflow ratio)."""
    t0 = time.time()
    df["F7"] = np.asarray(cf(df, F7_EXPR), dtype=float)
    df["F15"] = np.asarray(cf(df, F15_EXPR), dtype=float)
    print(f"  因子计算: {time.time()-t0:.1f}s", flush=True)
    return df


def add_beta(df, bm):
    """
    Merge benchmark returns and compute 60d rolling beta per stock.
    beta_i = cov(r_i, r_bm) / var(r_bm)
    Uses vectorized rolling sums.
    """
    t0 = time.time()
    bm_ret = bm[["trade_date", "daily_return"]].rename(
        columns={"daily_return": "bm_ret"})
    df = df.merge(bm_ret, on="trade_date", how="left")
    df["bm_ret"] = df["bm_ret"].fillna(0.0)
    
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    df["ret"] = df["pct_change"].astype(float) / 100.0
    
    W, MP = 60, 30
    
    def _beta(group):
        n  = group["ret"].rolling(W, min_periods=MP).count()
        sx = group["ret"].rolling(W, min_periods=MP).sum()
        sy = group["bm_ret"].rolling(W, min_periods=MP).sum()
        sxy = (group["ret"] * group["bm_ret"]).rolling(W, min_periods=MP).sum()
        syy = (group["bm_ret"] ** 2).rolling(W, min_periods=MP).sum()
        b = (n * sxy - sx * sy) / ((n * syy - sy * sy) + 1e-10)
        return b.fillna(0.0)
    
    bar = df.groupby("stock_code", sort=False)
    df["beta_60d"] = bar.apply(_beta).reset_index(level=0, drop=True)
    df["beta_60d"] = df["beta_60d"].clip(-2.0, 5.0)
    
    print(f"  Beta计算: {time.time()-t0:.1f}s | "
          f"mean={df['beta_60d'].mean():.3f} std={df['beta_60d'].std():.3f}", flush=True)
    return df


def add_market_state(df, bm, ca):
    """Merge market timing signals into the stock dataframe."""
    keep = ["trade_date", "ma20", "ma50", "ma200",
            "roc10", "roc20", "above_ma20", "above_ma50", "above_ma200", "vol_20d"]
    df = df.merge(bm[keep], on="trade_date", how="left")
    
    ca_keep = ["trade_date", "qvix_500", "qvix_500_pct", "qvix_500_p75",
               "rv_300_20d", "rv_300_20d_pct", "rv_300_20d_p75"]
    df = df.merge(ca[ca_keep], on="trade_date", how="left")
    return df


# ════════════════════════════════════════════════════════════
# 3. CONFIGURATIONS
# ════════════════════════════════════════════════════════════

CONFIGS = [
    {
        "id": "BASELINE",
        "name": "基线(F7+F15共振)",
        "desc": "F7>0 && F15>0 => Top10等权持有5天",
        "market_timing": None,
        "beta_max": None,
        "vol_scale": None,
    },
    {
        "id": "MT_MA20",
        "name": "择时20MA",
        "desc": "CSI1000<20MA时仓位减半",
        "market_timing": ("ma20", 0.5),
        "beta_max": None,
        "vol_scale": None,
    },
    {
        "id": "MT_MA50",
        "name": "择时50MA",
        "desc": "CSI1000<50MA时仓位减半",
        "market_timing": ("ma50", 0.5),
        "beta_max": None,
        "vol_scale": None,
    },
    {
        "id": "LP_BETA15",
        "name": "低Beta<1.5",
        "desc": "剔除滚动Beta>1.5的股票",
        "market_timing": None,
        "beta_max": 1.5,
        "vol_scale": None,
    },
    {
        "id": "LP_BETA12",
        "name": "低Beta<1.2",
        "desc": "剔除滚动Beta>1.2的股票",
        "market_timing": None,
        "beta_max": 1.2,
        "vol_scale": None,
    },
    {
        "id": "VOL_QVIX75",
        "name": "波动率减仓",
        "desc": "QVIX_500>75%ile时仓位减半",
        "market_timing": None,
        "beta_max": None,
        "vol_scale": ("qvix_500_p75", 0.5),
    },
    {
        "id": "COMBINED",
        "name": "全部增强",
        "desc": "20MA择时+Beta<1.5+QVIX75",
        "market_timing": ("ma20", 0.5),
        "beta_max": 1.5,
        "vol_scale": ("qvix_500_p75", 0.5),
    },
    {
        "id": "AGGRESSIVE",
        "name": "激进增强",
        "desc": "Beta<1.2+20MA+QVIX75",
        "market_timing": ("ma20", 0.5),
        "beta_max": 1.2,
        "vol_scale": ("qvix_500_p75", 0.5),
    },
]


# ════════════════════════════════════════════════════════════
# 4. BACKTEST ENGINE
# ════════════════════════════════════════════════════════════

def _bm_ret(bm, date):
    row = bm[bm["trade_date"] == date]
    if len(row) == 0:
        return 0.0
    r = row.iloc[0].get("daily_return", 0)
    return r if not pd.isna(r) else 0.0


def run_one(df, dates, cfg, bm, ca, top_n=10, holding=5,
            z_threshold=0.0, cost_bps=15):
    cost = cost_bps / 10000.0
    rb_dates = dates[::holding]
    trades = []
    daily_rets = []
    daily_nav = [1.0]
    daily_bm_nav = [1.0]
    days_in_mkt = 0
    total_days = 0
    
    for i in range(len(rb_dates) - 1):
        rb = rb_dates[i]
        nxt = rb_dates[i + 1]
        hold_dates = [d for d in dates if rb < d <= nxt]
        if not hold_dates:
            continue
        
        # Position scaling
        pos_scale = 1.0
        
        mt = cfg.get("market_timing")
        if mt is not None:
            ma_col, scale = mt
            row = bm[bm["trade_date"] == rb]
            if len(row) > 0:
                above = row.iloc[0].get(f"above_{ma_col}", 1)
                if not above:
                    pos_scale *= scale
        
        vs = cfg.get("vol_scale")
        if vs is not None:
            col, scale = vs
            row = ca[ca["trade_date"] == rb]
            if len(row) > 0:
                val = row.iloc[0].get(col, 0)
                if val:
                    pos_scale *= scale
        
        # Stock selection
        s = df[df["trade_date"] == rb].dropna(subset=["F7", "F15"]).copy()
        if len(s) < 3:
            for hd in hold_dates:
                r = _bm_ret(bm, hd)
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
                daily_bm_nav.append(daily_bm_nav[-1] * (1 + r))
            total_days += len(hold_dates)
            continue
        
        mask = (s["F7"] > z_threshold) & (s["F15"] > z_threshold)
        qualified = s[mask].copy()
        
        bm_max = cfg.get("beta_max")
        if bm_max is not None and "beta_60d" in qualified.columns:
            qualified = qualified[qualified["beta_60d"] <= bm_max]
        
        if len(qualified) < 3:
            for hd in hold_dates:
                r = _bm_ret(bm, hd)
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
                daily_bm_nav.append(daily_bm_nav[-1] * (1 + r))
            total_days += len(hold_dates)
            continue
        
        qualified["SCORE"] = qualified["F7"] + qualified["F15"]
        qualified = qualified.sort_values("SCORE", ascending=False)
        
        effective_n = max(1, int(round(top_n * pos_scale)))
        selected = qualified.head(effective_n)
        codes_sel = selected["stock_code"].tolist()
        entry_map = selected.set_index("stock_code")["close"].to_dict()
        scores = selected["SCORE"].tolist()
        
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
            bm_r = _bm_ret(bm, hd)
            daily_bm_nav.append(daily_bm_nav[-1] * (1 + bm_r))
            total_days += 1
            if day_rets:
                days_in_mkt += 1
        
        # Period return
        period_rets = []
        for sc in codes_sel:
            entry_c = entry_map.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0:
                continue
            ex = df[(df["stock_code"] == sc) & 
                    (df["trade_date"] > rb) & (df["trade_date"] <= nxt)]
            if len(ex) == 0:
                continue
            exit_c = ex["close"].values[-1]
            if np.isnan(exit_c):
                continue
            period_rets.append(exit_c / entry_c - 1 - cost)
        
        if period_rets:
            trades.append({
                "entry": str(rb.date()),
                "exit": str(nxt.date()),
                "n": len(period_rets),
                "ret": round(float(np.mean(period_rets)), 6),
                "score": round(float(np.mean(scores)), 4),
                "pos_scale": pos_scale,
            })
    
    # Metrics
    trade_rets = np.array([t["ret"] for t in trades])
    daily_arr = np.array(daily_rets)
    nav_arr = np.array(daily_nav)
    bm_arr = np.array(daily_bm_nav)
    wins = trade_rets > 0
    n_trades = len(trades)
    
    daily_mean = daily_arr.mean()
    daily_std = max(daily_arr.std(), 1e-10)
    daily_sharpe = (daily_mean / daily_std) * np.sqrt(252)
    ann_ret = (1 + daily_mean) ** 252 - 1
    ann_vol = daily_std * np.sqrt(252)
    peak = np.maximum.accumulate(nav_arr)
    mdd = float(((nav_arr / peak) - 1).min())
    
    max_cl = 0
    if n_trades > 0:
        cur = 0
        for s in (trade_rets > 0).astype(int):
            if s == 0:
                cur += 1
                max_cl = max(max_cl, cur)
            else:
                cur = 0
    
    bm_total = float(np.prod(1 + np.array([_bm_ret(bm, d) 
                                            for d in dates[1:]])) - 1)
    
    return {
        "cfg_id": cfg["id"],
        "name": cfg["name"],
        "desc": cfg["desc"],
        "n_trades": n_trades,
        "n_wins": int(wins.sum()),
        "n_losses": int((~wins).sum()),
        "win_rate": round(float(wins.mean()), 4) if n_trades > 0 else 0,
        "avg_trade_ret": round(float(trade_rets.mean()), 6) if n_trades > 0 else 0,
        "avg_win": round(float(trade_rets[wins].mean()), 6) if wins.sum() > 0 else 0,
        "avg_loss": round(float(trade_rets[~wins].mean()), 6) if (~wins).sum() > 0 else 0,
        "profit_ratio": round(abs(trade_rets[wins].mean() / 
                           max(trade_rets[~wins].mean(), 1e-10)), 4)
            if wins.sum() > 0 and (~wins).sum() > 0 else 999,
        "total_nav": round(float(nav_arr[-1]), 4),
        "total_return": round(float(nav_arr[-1] - 1), 4),
        "ann_return": round(float(ann_ret), 4),
        "ann_vol": round(float(ann_vol), 4),
        "daily_sharpe": round(float(daily_sharpe), 4),
        "max_dd": round(float(mdd), 6),
        "benchmark_return": round(float(bm_total), 4),
        "excess_return": round(float(nav_arr[-1] - bm_arr[-1]), 4),
        "market_pct": round(days_in_mkt / max(total_days, 1), 4),
        "max_consec_losses": max_cl,
    }


# ════════════════════════════════════════════════════════════
# 5. MAIN
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="F7+F15共振增强版 v2")
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    
    print(f"F7+F15共振策略增强版 v2")
    print(f"池子: {args.pool}")
    print(f"期间: {args.start} ~ {args.end}")
    print()
    
    print("[1] 加载股票数据...", flush=True)
    df = load_data(args.pool, args.start, args.end)
    if df is None:
        print("失败!"); sys.exit(1)
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股, {df['trade_date'].nunique()}天", flush=True)
    
    if not any(c in df.columns for c in ["buy_lg_vol","buy_lg_amount"]):
        print("无资金流数据!"); sys.exit(1)
    
    print("[2] 加载基准 & 跨资产...", flush=True)
    bm = load_benchmark(args.pool)
    ca = load_cross_asset()
    print(f"  基准: {len(bm)}天", flush=True)
    
    print("[3] 计算因子...", flush=True)
    df = compute_factors(df)
    
    print("[4] 计算Beta (60d)...", flush=True)
    df = add_beta(df, bm)
    
    print("[5] 添加市场状态...", flush=True)
    df = add_market_state(df, bm, ca)
    
    dates = sorted(df["trade_date"].unique())
    print(f"  交易日: {len(dates)}", flush=True)
    
    configs = [c for c in CONFIGS if args.config is None or c["id"] == args.config]
    print(f"[6] 回测 {len(configs)} 个配置...\n", flush=True)
    
    results = []
    for cfg in configs:
        t0 = time.time()
        res = run_one(df, dates, cfg, bm, ca)
        dt = time.time() - t0
        print(f"  [{cfg['id']:14s}] {cfg['name']:<16s} "
              f"wr={res['win_rate']:.1%} n={res['n_trades']:3d} "
              f"ar={res['avg_trade_ret']:+.4f} ds={res['daily_sharpe']:<6.2f} "
              f"ann={res['ann_return']:<6.2%} mdd={res['max_dd']:<6.1%} "
              f"({dt:.1f}s)", flush=True)
        results.append(res)
    
    # Ranking
    ranked = sorted(results, key=lambda r: -r["daily_sharpe"])
    
    print(f"\n{'='*100}")
    print(f"  {'配置':<28s} {'胜率':>6s} {'交易数':>5s} {'平均':>7s} "
          f"{'Sharpe':>7s} {'年化':>8s} {'波动':>6s} {'回撤':>7s}")
    print(f"  {'-'*95}")
    for r in ranked:
        print(f"  {r['name']:<22s} {r['cfg_id']:>5s} "
              f"{r['win_rate']:>5.1%} {r['n_trades']:>5d} "
              f"{r['avg_trade_ret']:>6.2%} {r['daily_sharpe']:>6.2f} "
              f"{r['ann_return']:>7.2%} {r['ann_vol']:>5.2%} "
              f"{r['max_dd']:>6.1%}")
    
    # Compare baseline vs others
    baseline = next((r for r in results if r["cfg_id"] == "BASELINE"), None)
    if baseline:
        print(f"\n{'='*100}")
        print(f"  增强效果 vs 基线:")
        print(f"{'='*100}")
        for r in sorted(results, key=lambda x: -x["daily_sharpe"]):
            if r["cfg_id"] == "BASELINE":
                continue
            dw = r["win_rate"] - baseline["win_rate"]
            ds = r["daily_sharpe"] - baseline["daily_sharpe"]
            dm = r["max_dd"] - baseline["max_dd"]
            da = r["ann_return"] - baseline["ann_return"]
            print(f"  {r['name']:<22s}: "
                  f"胜率{dw:+.1%} Sharpe{ds:+.2f} "
                  f"年化{da:+.2%} MDD{dm:+.1%}")
    
    # Save
    output = {
        "config": {"pool": args.pool, "start": args.start, "end": args.end},
        "results": [{
            "cfg_id": r["cfg_id"], "name": r["name"],
            "win_rate": r["win_rate"], "n_trades": r["n_trades"],
            "avg_trade_ret": r["avg_trade_ret"],
            "daily_sharpe": r["daily_sharpe"],
            "ann_return": r["ann_return"], "ann_vol": r["ann_vol"],
            "max_dd": r["max_dd"], "benchmark_return": r["benchmark_return"],
            "market_pct": r["market_pct"],
            "max_consec_losses": r["max_consec_losses"],
            "profit_ratio": r["profit_ratio"],
        } for r in ranked],
    }
    
    out_path = os.path.join(OUTPUT_DIR, "enhanced_v2_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n保存: {out_path}", flush=True)


if __name__ == "__main__":
    main()
