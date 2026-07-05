#!/usr/bin/env python3
"""横向对比: 纯F7 vs F7+VREV vs F7+VREV+F3 vs Rolling IC
预计算因子, 共享数据, 只跑一遍"""

import sys, os, warnings, json, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "rolling_ic_fusion", "backtest_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)
START_DATE = "2020-01-01"; END_DATE = "2026-06-22"
HOLDING = 5; COST = 0.0015; TOP_N = 50

def cf(df, e):
    from qsearch.lib.expression import parse_expression
    return parse_expression(e)(df)

def cs_zscore(s):
    x = pd.Series(s)
    return (x - x.mean()) / (x.std() + 1e-10)

# Load data
print("[数据] 加载...", flush=True)
from qsearch.data.provider import DataProvider
dp = DataProvider()
df = dp.load_price_data(universe="csi500", start_date=START_DATE, end_date=END_DATE)
df["trade_date"] = pd.to_datetime(df["trade_date"])
df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
df["returns"] = df.groupby("stock_code")["pct_change"].transform(lambda x: x/100.0)
print(f"  {len(df):,}行 {len(df['stock_code'].unique())}股", flush=True)

# Compute factors
print("[因子] 计算...", flush=True)
FACTORS = {
    "F7":   "zscore(close / ts_max(high, 252))",
    "VREV": "zscore(-1 * volume / ts_mean(volume, 20))",
    "F3":   "zscore(-1 * ts_std(returns, 20))",
}
for name, expr in FACTORS.items():
    raw = np.asarray(cf(df, expr), dtype=float)
    df[f"{name}_raw"] = raw

dates = sorted(df["trade_date"].unique())
df["fwd1"] = df.groupby("stock_code")["close"].transform(lambda x: x.shift(-1)/x-1)

# Vol filter
print("[风控] 波动率...", flush=True)
dr = [df[df["trade_date"]==d]["pct_change"].dropna().mean()/100.0 if len(df[df["trade_date"]==d])>0 else 0.0 for d in dates]
rs = pd.Series(dr, index=dates)
vp = rs.rolling(20).std().mul(np.sqrt(252)).expanding().rank(pct=True)
vf = {d: 0.50 if (x:=vp.get(pd.Timestamp(d))) is not None and not pd.isna(x) and x>0.80 else 1.0 for d in dates}
nr = sum(1 for v in vf.values() if v<1.0)
print(f"  {nr}/{len(vf)}日减仓", flush=True)

# All date subsets
all_d = {d: df[df["trade_date"]==d].dropna(subset=[f"{n}_raw" for n in FACTORS]) for d in dates}

def compute_metrics(dr_list):
    dr_arr = np.array(dr_list)
    cum = np.cumprod(1+dr_arr)
    dd = cum/np.maximum.accumulate(cum)-1
    ar = float(np.mean(dr_arr)*252)
    sp = float(np.mean(dr_arr)/np.std(dr_arr)*np.sqrt(252)) if np.std(dr_arr)>0 else 0
    mdd = float(np.min(dd))
    return {"ann_return_pct": round(ar*100,2), "sharpe": round(sp,3),
            "max_drawdown_pct": round(mdd*100,2), "calmar": round(ar/abs(mdd),3) if mdd<0 else 0,
            "win_rate_pct": round(float(np.mean(dr_arr>0))*100,2),
            "volatility_pct": round(float(np.std(dr_arr)*np.sqrt(252))*100,2),
            "total_return_pct": round((cum[-1]-1)*100,2)}

def run_backtest(weights_dict, use_risk=True, label="test"):
    """weights_dict: {factor_name: weight}"""
    fnames = list(weights_dict.keys())
    rb = dates[::HOLDING]
    dr_list, hist_r = [], []
    cs = 1.0
    t0 = time.time()
    
    for i in range(len(rb)-1):
        rd, nd = rb[i], rb[i+1]
        dd = all_d.get(rd)
        if dd is None or len(dd) < TOP_N: continue
        
        if use_risk:
            pm = vf.get(rd, 1.0)
            if len(hist_r) >= 60:
                hn = np.cumprod(1+np.array(hist_r[-60:]))
                if hn[-1] < np.mean(hn): pm *= 0.5
        else:
            pm = 1.0
        
        dd = dd.copy()
        dd["score"] = 0.0
        for name, wt in weights_dict.items():
            if name not in FACTORS: continue
            z = cs_zscore(dd[f"{name}_raw"].values)
            dd["score"] += wt * z
        
        n_pick = max(3, int(TOP_N * pm))
        sel = dd.sort_values("score", ascending=False).head(n_pick)
        codes = sel["stock_code"].tolist()
        
        hdays = [d for d in dates if rd < d <= nd]
        for hd in hdays:
            hdd = all_d.get(hd)
            if hdd is None: continue
            rets = [hdd[hdd["stock_code"]==sc]["pct_change"].iloc[0]/100.0
                    for sc in codes if len(hdd[hdd["stock_code"]==sc])>0 and np.isfinite(hdd[hdd["stock_code"]==sc]["pct_change"].iloc[0])]
            if rets:
                r_ = np.mean(rets) - COST/HOLDING
                dr_list.append(r_); hist_r.append(r_); cs *= (1+r_)
            else:
                dr_list.append(0.0); hist_r.append(0.0)
    
    print(f"  {label:<16s} {len(dr_list):5d}日 {time.time()-t0:.1f}s", flush=True)
    return compute_metrics(dr_list)

# === Run comparisons ===
print("\n[回测对比]", flush=True)
results = {}

results["纯F7"] = run_backtest({"F7": 1.0}, label="纯F7")
results["F7+VREV"] = run_backtest({"F7": 0.5, "VREV": 0.5}, label="F7+VREV")
results["F7+VREV+F3"] = run_backtest({"F7": 1/3, "VREV": 1/3, "F3": 1/3}, label="F7+VREV+F3")
results["F7(无风控)"] = run_backtest({"F7": 1.0}, use_risk=False, label="F7(无风控)")
results["VREV(纯)"] = run_backtest({"VREV": 1.0}, label="VREV(纯)")
results["F3(纯)"] = run_backtest({"F3": 1.0}, label="F3(纯)")

# Print summary
print(f"\n{'='*65}")
print(f"  {'策略':<20s} {'年化':>8s} {'Sharpe':>8s} {'回撤':>8s} {'Calmar':>8s} {'胜率':>6s} {'波动率':>8s}")
print(f"  {'-'*65}")
for name in ["纯F7", "F7+VREV", "F7+VREV+F3", "F7(无风控)", "VREV(纯)", "F3(纯)"]:
    m = results[name]
    print(f"  {name:<20s} {m['ann_return_pct']:>6.2f}% {m['sharpe']:>8.3f} {m['max_drawdown_pct']:>7.2f}% {m['calmar']:>8.3f} {m['win_rate_pct']:>5.1f}% {m['volatility_pct']:>7.2f}%")

json.dump(results, open(os.path.join(OUTPUT_DIR, "comparison_results.json"), "w"), indent=2)
print(f"\n[保存] {OUTPUT_DIR}/comparison_results.json")
