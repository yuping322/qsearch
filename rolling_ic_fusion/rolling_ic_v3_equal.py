#!/usr/bin/env python3
"""Rolling IC Fusion v3 - 等权F7+VREV (2因子互补)

F7: 趋势因子 (52周新高)
VREV: 低换手因子 (与F7 IC相关 -0.17, 正交)
等权, 无IC滚动

此外测试: v3b = 纯F7(无风控带摩擦) vs 纯F7(带风控)
"""

import sys, os, warnings, json, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "rolling_ic_fusion", "backtest_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)
START_DATE = "2020-01-01"; END_DATE = "2026-06-22"
HOLDING = 5; COST = 0.0015
VOL_WINDOW, VOL_PCT, VOL_REDUCE = 20, 0.80, 0.50
NAV_MA_WINDOW = 60; NAV_REDUCE = 0.50

def cf(df, e):
    from qsearch.lib.expression import parse_expression
    return parse_expression(e)(df)

def load(pool="csi500"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=START_DATE, end_date=END_DATE)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    df["returns"] = df.groupby("stock_code")["pct_change"].transform(lambda x: x/100.0)
    return df

def bt(df, top_n=50, cost=COST, factors_config=None):
    """
    factors_config: dict of {name: expression, weight: float}
    """
    fnames = list(factors_config.keys())
    for name in fnames:
        expr = factors_config[name]["expr"]
        wt = factors_config[name].get("weight", 1.0)
        raw = np.asarray(cf(df, expr), dtype=float)
        df[f"f_{name}_raw"] = raw
    
    dates = sorted(df["trade_date"].unique())
    df["fwd1"] = df.groupby("stock_code")["close"].transform(lambda x: x.shift(-1)/x-1)
    
    # 每日IC
    ic_data = {}
    for name in fnames:
        ic_vals = []
        for d in dates:
            sub = df[df["trade_date"]==d].dropna(subset=["fwd1", f"f_{name}_raw"])
            if len(sub)<30: continue
            from scipy.stats import spearmanr
            ic, _ = spearmanr(sub[f"f_{name}_raw"].values, sub["fwd1"].values)
            if not np.isnan(ic): ic_vals.append(ic)
        ic_data[name] = {"mean": float(np.mean(ic_vals)), "std": float(np.std(ic_vals)),
                         "ir": float(np.mean(ic_vals)/np.std(ic_vals)) if np.std(ic_vals)>0 else 0}
    
    # 波动率风控
    dr = []
    for d in dates:
        sub = df[df["trade_date"]==d]
        if len(sub)>0: dr.append(sub["pct_change"].dropna().mean()/100.0)
        else: dr.append(0.0)
    rs = pd.Series(dr, index=dates)
    vp = rs.rolling(VOL_WINDOW).std().mul(np.sqrt(252)).expanding().rank(pct=True)
    vf = {d: VOL_REDUCE if (x:=vp.get(pd.Timestamp(d))) is not None and not pd.isna(x) and x>VOL_PCT else 1.0 for d in dates}
    
    # 回测
    rb = dates[::HOLDING]
    all_d = {d: df[df["trade_date"]==d].dropna(subset=[f"f_{n}_raw" for n in fnames]) for d in dates}
    
    dr_list, bm_list, nav_s, trades, hist_r = [], [], [], [], []
    cs, cb = 1.0, 1.0
    nav_s.append((rb[0], cs, cb, 1.0))
    
    for i in range(len(rb)-1):
        rd, nd = rb[i], rb[i+1]
        dd = all_d.get(rd)
        if dd is None or len(dd) < top_n: continue
        
        pm = vf.get(rd, 1.0)
        if len(hist_r) >= NAV_MA_WINDOW:
            hn = np.cumprod(1 + np.array(hist_r[-NAV_MA_WINDOW:]))
            if hn[-1] < np.mean(hn): pm *= NAV_REDUCE
        
        dd = dd.copy()
        dd["score"] = 0.0
        for name in fnames:
            wt = factors_config[name]["weight"]
            z = dd[f"f_{name}_raw"]
            z = (z - z.mean()) / (z.std() + 1e-10)
            dd["score"] += wt * z * (-1 if factors_config[name].get("sign", 1) < 0 else 1)
        
        n_pick = max(3, int(top_n * pm))
        sel = dd.sort_values("score", ascending=False).head(n_pick)
        codes = sel["stock_code"].tolist()
        
        hdays = [d for d in dates if rd < d <= nd]
        for hd in hdays:
            hdd = all_d.get(hd)
            if hdd is None: continue
            rets = [hdd[hdd["stock_code"]==sc]["pct_change"].iloc[0]/100.0
                    for sc in codes if len(hdd[hdd["stock_code"]==sc])>0 and np.isfinite(hdd[hdd["stock_code"]==sc]["pct_change"].iloc[0])]
            if rets:
                r_ = np.mean(rets) - cost/HOLDING
                dr_list.append(r_); hist_r.append(r_); cs *= (1+r_)
            else:
                dr_list.append(0.0); hist_r.append(0.0)
            bm_ = hdd["pct_change"].dropna()/100.0
            bm_ = bm_[np.isfinite(bm_)].mean() if len(bm_)>0 else 0.0
            bm_list.append(bm_); cb *= (1+bm_)
            nav_s.append((hd, cs, cb, pm))
        
        pr = [df[(df["stock_code"]==sc)&(df["trade_date"]==nd)]["close"].iloc[0]/dd[dd["stock_code"]==sc]["close"].iloc[0]-1-cost*2
              for sc in codes if len(dd[dd["stock_code"]==sc])>0 and
              len(df[(df["stock_code"]==sc)&(df["trade_date"]==nd)])>0 and
              np.isfinite(dd[dd["stock_code"]==sc]["close"].iloc[0]) and
              dd[dd["stock_code"]==sc]["close"].iloc[0]>0]
        if pr: trades.append({"entry":str(rd)[:10],"exit":str(nd)[:10],"n":len(codes),
                              "pos_pct":round(pm,2),"avg_ret":round(float(np.mean(pr)),4)})
    
    # Metrics
    dr_arr = np.array(dr_list)
    cum = np.cumprod(1+dr_arr)
    dd = cum/np.maximum.accumulate(cum)-1
    ar = float(np.mean(dr_arr)*252)
    sp = float(np.mean(dr_arr)/np.std(dr_arr)*np.sqrt(252)) if np.std(dr_arr)>0 else 0
    mdd = float(np.min(dd))
    
    return {"ann_return_pct": round(ar*100, 2), "sharpe": round(sp, 3),
            "max_drawdown_pct": round(mdd*100, 2), "calmar": round(ar/abs(mdd), 3) if mdd<0 else 0,
            "win_rate_pct": round(float(np.mean(dr_arr>0))*100, 2),
            "volatility_pct": round(float(np.std(dr_arr)*np.sqrt(252))*100, 2),
            "total_return_pct": round((cum[-1]-1)*100, 2), "ic": ic_data,
            "n_trades": len(trades)}, dr_list, bm_list, trades

def main():
    print("="*70)
    print("  V3 对比测试: F7 vs F7+VREV等权 vs F7+VREV+F3等权")
    print("="*70)
    
    df = load()
    print(f"  Data: {len(df)} rows, {len(df['stock_code'].unique())} stocks")
    
    results = {}
    
    # Test 1: Pure F7
    print(f"\n--- Test 1: 纯F7 ---")
    m, dr, bm, tr = bt(df, factors_config={
        "F7": {"expr": "zscore(close / ts_max(high, 252))", "weight": 1.0}
    })
    results["Pure F7"] = m
    print(f"  {m['ann_return_pct']}% Sharpe={m['sharpe']} MDD={m['max_drawdown_pct']}%")
    
    # Test 2: F7 + VREV equal weight
    print(f"\n--- Test 2: F7+VREV等权 ---")
    m2, dr2, bm2, tr2 = bt(df, factors_config={
        "F7":   {"expr": "zscore(close / ts_max(high, 252))", "weight": 0.5},
        "VREV": {"expr": "zscore(-1 * volume / ts_mean(volume, 20))", "weight": 0.5}
    })
    results["F7+VREV"] = m2
    print(f"  {m2['ann_return_pct']}% Sharpe={m2['sharpe']} MDD={m2['max_drawdown_pct']}%")
    
    # Test 3: F7 + VREV + F3 equal weight
    print(f"\n--- Test 3: F7+VREV+F3等权 ---")
    m3, dr3, bm3, tr3 = bt(df, factors_config={
        "F7":   {"expr": "zscore(close / ts_max(high, 252))", "weight": 1/3},
        "VREV": {"expr": "zscore(-1 * volume / ts_mean(volume, 20))", "weight": 1/3},
        "F3":   {"expr": "zscore(-1 * ts_std(returns, 20))", "weight": 1/3}
    })
    results["F7+VREV+F3"] = m3
    print(f"  {m3['ann_return_pct']}% Sharpe={m3['sharpe']} MDD={m3['max_drawdown_pct']}%")
    
    # Test 4: Pure F7 no risk control
    print(f"\n--- Test 4: 纯F7(无风控) ---")
    # Manually set vol_filter to all 1.0
    from importlib import reload
    m4, dr4, bm4, tr4 = bt_norc(df)
    results["Pure F7 (无风控)"] = m4
    print(f"  {m4['ann_return_pct']}% Sharpe={m4['sharpe']} MDD={m4['max_drawdown_pct']}%")
    
    # Summary table
    print(f"\n{'='*60}")
    print(f"  对比汇总")
    print(f"{'='*60}")
    print(f"  {'策略':<20s} {'年化':>8s} {'Sharpe':>8s} {'回撤':>8s} {'Calmar':>8s} {'胜率':>6s}")
    for name, m in results.items():
        print(f"  {name:<20s} {m['ann_return_pct']:>6.2f}% {m['sharpe']:>8.3f} {m['max_drawdown_pct']:>7.2f}% {m['calmar']:>8.3f} {m['win_rate_pct']:>5.1f}%")
    
    json.dump(results, open(os.path.join(OUTPUT_DIR, "metrics_v3.json"), "w"), indent=2, ensure_ascii=False)
    print(f"\n  [保存] {OUTPUT_DIR}/metrics_v3.json")

def bt_norc(df, top_n=50, cost=COST):
    """Pure F7 without risk controls"""
    fname = "F7"
    expr = "zscore(close / ts_max(high, 252))"
    raw = np.asarray(cf(df, expr), dtype=float)
    df[f"f_{fname}_raw"] = raw
    dates = sorted(df["trade_date"].unique())
    df["fwd1"] = df.groupby("stock_code")["close"].transform(lambda x: x.shift(-1)/x-1)
    
    rb = dates[::HOLDING]
    all_d = {d: df[df["trade_date"]==d].dropna(subset=[f"f_{fname}_raw"]) for d in dates}
    dr_list, bm_list, nav_s, trades, hist_r = [], [], [], [], []
    cs, cb = 1.0, 1.0
    
    for i in range(len(rb)-1):
        rd, nd = rb[i], rb[i+1]
        dd = all_d.get(rd)
        if dd is None or len(dd) < top_n: continue
        dd = dd.copy()
        z = dd[f"f_{fname}_raw"]
        dd["score"] = (z - z.mean()) / (z.std() + 1e-10)
        sel = dd.sort_values("score", ascending=False).head(top_n)
        codes = sel["stock_code"].tolist()
        hdays = [d for d in dates if rd < d <= nd]
        for hd in hdays:
            hdd = all_d.get(hd)
            if hdd is None: continue
            rets = [hdd[hdd["stock_code"]==sc]["pct_change"].iloc[0]/100.0
                    for sc in codes if len(hdd[hdd["stock_code"]==sc])>0 and np.isfinite(hdd[hdd["stock_code"]==sc]["pct_change"].iloc[0])]
            if rets:
                r_ = np.mean(rets) - cost/HOLDING
                dr_list.append(r_); cs *= (1+r_)
            else:
                dr_list.append(0.0)
            bm_ = hdd["pct_change"].dropna()/100.0
            bm_ = bm_[np.isfinite(bm_)].mean() if len(bm_)>0 else 0.0
            bm_list.append(bm_); cb *= (1+bm_)
            nav_s.append((hd, cs, cb, 1.0))
    dr_arr = np.array(dr_list)
    cum = np.cumprod(1+dr_arr)
    dd_arr = cum/np.maximum.accumulate(cum)-1
    ar = float(np.mean(dr_arr)*252)
    sp = float(np.mean(dr_arr)/np.std(dr_arr)*np.sqrt(252)) if np.std(dr_arr)>0 else 0
    mdd = float(np.min(dd_arr))
    return {"ann_return_pct": round(ar*100,2), "sharpe": round(sp,3),
            "max_drawdown_pct": round(mdd*100,2), "calmar": round(ar/abs(mdd),3) if mdd<0 else 0,
            "win_rate_pct": round(float(np.mean(dr_arr>0))*100,2),
            "volatility_pct": round(float(np.std(dr_arr)*np.sqrt(252))*100,2),
            "total_return_pct": round((cum[-1]-1)*100,2)}, dr_list, bm_list, trades

if __name__ == "__main__":
    main()
