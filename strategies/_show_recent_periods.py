#!/usr/bin/env python3
"""显示最近5个持有期的选股和收益详情"""
import sys, os, warnings, json, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

from qsearch.lib.expression import parse_expression

F7_EXPR = "zscore(close / ts_max(high, 252))"
COST = 0.0015; TOP_N = 50; HOLDING = 5

def cf(df, expr_str):
    return parse_expression(expr_str)(df)

from qsearch.data.provider import DataProvider
dp = DataProvider()
df = dp.load_price_data(universe="csi500", start_date="2023-10-01", end_date="2026-06-22")
df["trade_date"] = pd.to_datetime(df["trade_date"])
df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)

print("[因子] 计算F7...", flush=True)
df["F7_z"] = np.asarray(cf(df, F7_EXPR), dtype=float)
df["score"] = df.groupby("trade_date")["F7_z"].transform(lambda x: x.rank(pct=True).fillna(0.5))
for fwd in [1,5,10]:
    df[f"fwd{fwd}"] = df.groupby("stock_code")["close"].transform(lambda x,f=fwd: x.shift(-f)/x-1)
dates = sorted(df["trade_date"].unique())
rb_dates = dates[::5]

print("[风控] 波动率计算...", flush=True)
daily_rets = []
for d in dates:
    sub = df[df["trade_date"] == d]
    rets = sub["pct_change"].dropna() / 100.0
    daily_rets.append(rets.mean() if len(rets) > 0 else 0.0)
rs = pd.Series(daily_rets, index=dates)
vol = rs.rolling(20).std() * np.sqrt(252)
vol_pct = vol.expanding().rank(pct=True)
vol_filter = {}
for d in dates:
    v = vol_pct.get(pd.Timestamp(d))
    vol_filter[d] = 0.50 if (v is not None and not pd.isna(v) and v > 0.80) else 1.0

hist_r = []
all_d = {d: df[df["trade_date"]==d].dropna(subset=["score"]) for d in dates}

detailed_periods = []

n_total = len(rb_dates) - 1
for i in range(n_total):
    rd, nd = rb_dates[i], rb_dates[i+1]
    dd = all_d.get(rd)
    if dd is None or len(dd) < TOP_N:
        continue
    
    pm = vol_filter.get(rd, 1.0)
    nm = 1.0
    if len(hist_r) >= 60:
        hn = np.cumprod(1 + np.array(hist_r[-60:]))
        if hn[-1] < np.mean(hn):
            nm = 0.50
    pm *= nm
    
    sel = dd.sort_values("score", ascending=False).head(max(3, int(TOP_N*pm)))
    codes = sel["stock_code"].tolist()
    
    period_dates = []
    for hd in [d for d in dates if rd < d <= nd]:
        hdd = all_d.get(hd)
        if hdd is None: continue
        rets = []
        for sc in codes:
            r = hdd[hdd["stock_code"] == sc]["pct_change"]
            if len(r) > 0 and np.isfinite(r.iloc[0]):
                rets.append(r.iloc[0] / 100.0)
        if rets:
            dr = np.mean(rets) - COST/HOLDING
            hist_r.append(dr)
        else:
            dr = 0.0
            hist_r.append(0.0)
        bmr = hdd["pct_change"].dropna() / 100.0
        bmr = bmr[np.isfinite(bmr)]
        period_dates.append({
            "date": str(hd)[:10],
            "strat_ret": round(dr*100, 2),
            "benchmark_ret": round(bmr.mean()*100, 2) if len(bmr) > 0 else 0.0,
            "n_stocks_held": len(rets),
        })
    
    # 整段持有期
    period_returns = []
    period_details = []
    for sc in codes:
        row = dd[dd["stock_code"] == sc]
        if len(row) == 0: continue
        ec = row["close"].iloc[0]
        f7 = row["F7_z"].iloc[0]
        sc_name = row["stock_name"].iloc[0] if "stock_name" in row.columns else sc
        if np.isnan(ec) or ec == 0: continue
        ex = df[(df["stock_code"] == sc) & (df["trade_date"] == nd)]
        if len(ex) == 0: continue
        r = ex["close"].iloc[0]/ec - 1
        if np.isfinite(r):
            net_r = r - COST*2
            period_returns.append(net_r)
            period_details.append({"code": sc, "name": sc_name, "ret": round(float(net_r)*100, 2), "f7": round(float(f7), 3)})
    
    if period_returns:
        avg = float(np.mean(period_returns))
        wins = [x for x in period_returns if x > 0]
        detailed_periods.append({
            "entry": str(rd)[:10], "exit": str(nd)[:10],
            "n_stocks": len(codes), "pos_pct": round(pm, 2),
            "period_return_pct": round(avg*100, 2),
            "win_rate_pct": round(len(wins)/len(period_returns)*100, 1) if period_returns else 0,
            "best": round(float(max(period_returns))*100, 2),
            "worst": round(float(min(period_returns))*100, 2),
            "median": round(float(np.median(period_returns))*100, 2),
            "stocks": sorted(period_details, key=lambda x: x["ret"], reverse=True),
            "daily_detail": period_dates,
        })

# ===== 输出 =====
recent5 = detailed_periods[-5:]

print("\n" + "=" * 90)
print("  Fusion v4 纯F7 | 最近5个持有期回测详情")
print("=" * 90)

for pi, p in enumerate(recent5):
    print(f"\n{'─'*90}")
    print(f"  周期 #{len(detailed_periods)-4+pi} | {p['entry']} → {p['exit']}")
    print(f"  持仓{p['n_stocks']}只(仓位{p['pos_pct']*100:.0f}%)")
    print(f"  整段收益: {p['period_return_pct']:+.2f}%")
    print(f"  个股: 胜率{p['win_rate_pct']}% | 最优{p['best']:+.2f}% | 最差{p['worst']:+.2f}% | 中位数{p['median']:+.2f}%")
    print(f"{'─*10} 个股收益排名 {'─'*10}")
    for si, s in enumerate(p['stocks'][:10]):
        print(f"    {si+1:>2d}. {s['name']:<12s} {s['code']:>12s} | F7={s['f7']:+.3f} | 收益{s['ret']:+.2f}%")
    if len(p['stocks']) > 10:
        print(f"    ... 共{len(p['stocks'])}只")
    print(f"  逐日明细:")
    for d in p['daily_detail']:
        print(f"    {d['date']}: 策略{d['strat_ret']:+.2f}%  基准{d['benchmark_ret']:+.2f}%  (持仓{d['n_stocks_held']}只)")

print(f"\n{'='*90}")
print(f"  [{len(detailed_periods)}个持有期] 全期平均周期收益: {np.mean([x['period_return_pct'] for x in detailed_periods]):+.2f}%")
print(f"  全期周期胜率: {np.mean([1 for x in detailed_periods if x['period_return_pct'] > 0])*100:.1f}%")
print(f"  最近5期平均: {np.mean([x['period_return_pct'] for x in recent5]):+.2f}%")
print(f"  最近5期胜率: {np.mean([1 for x in recent5 if x['period_return_pct'] > 0])*100:.0f}%")
rets_str = " | ".join([f"{x['period_return_pct']:+.2f}%" for x in recent5])
print(f"  最近5期序列: {rets_str}")
print(f"{'='*90}")
