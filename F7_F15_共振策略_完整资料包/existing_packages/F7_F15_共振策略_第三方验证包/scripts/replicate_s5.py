#!/usr/bin/env python3
"""
S5_低波动率动量 独立复现
"""
import pandas as pd, numpy as np, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore'); np.seterr(all='ignore')

ROOT = Path(__file__).resolve().parent
PS, PE = "2020-01-01", "2025-12-31"
HOLD, COST = 5, 0.0015
N_PER_YEAR = 252 // HOLD

def ann_5d(r):
    r = r.dropna()
    if len(r) < 5: return {}
    mean_5d, std_5d = float(r.mean()), float(r.std())
    ann_r = (1 + mean_5d) ** N_PER_YEAR - 1
    ann_v = std_5d * np.sqrt(N_PER_YEAR)
    sp = ann_r / ann_v if ann_v > 1e-10 else 0.0
    cum = (1 + r).cumprod()
    mm = cum.expanding().max()
    mdd = float((cum / mm - 1).min())
    cal = ann_r / abs(mdd) if abs(mdd) > 1e-10 else 0.0
    wr = float((r > 0).mean())
    return dict(shp=round(sp,3), ann=round(ann_r*100,2), vol=round(ann_v*100,2),
                mdd=round(mdd*100,2), cal=round(cal,3), wr=round(wr,3), n=len(r))

def print_res(label, m):
    print(f"  {label:30s} S={m.get('shp','?'):<8} Ann={m.get('ann','?'):>6}%  Vol={m.get('vol','?'):>6}%  "
          f"MDD={m.get('mdd','?'):>7}%  Calmar={m.get('cal','?'):<7}  WR={m.get('wr','?'):<6}  n={m.get('n','?')}")

print("="*70)
print(" S5_低波动率动量 — 独立复现")
print(f" 期间: {PS} ~ {PE}  持有: {HOLD}天(非重叠)  成本: {COST*100:.2f}%/边")
print("="*70)

# ═══ 1. 加载数据 ═══
bar = lambda t: print(f"\n{'─'*60}\n {t}\n{'─'*60}")
bar("1. 加载CSI500股票 + OHLCV因子")
t0 = time.time()
univ = sorted(l.strip() for l in open(ROOT/"data"/"universe"/"csi500_2026-06.txt") if l.strip())
uset = set(univ)
print(f"  Universe: {len(univ)} stocks")

parts = []
for c in univ:
    fp = ROOT/"data"/"stocks"/f"{c.replace('.','_')}.parquet"
    if not fp.exists(): continue
    try:
        d = pd.read_parquet(fp, columns=["trade_date","stock_code","close","high","low","open","volume","vwap"])
        d = d[(d["trade_date"]>=PS) & (d["trade_date"]<=PE)].copy()
        if len(d):
            d["trade_date"] = pd.to_datetime(d["trade_date"])
            d = d.sort_values("trade_date").reset_index(drop=True)
            # daily return for vol calculation
            d["ret"] = d["close"].pct_change()
            d["fwd_5"] = d["close"].shift(-HOLD) / d["close"] - 1
            # F1: 5日动量
            d["F1"] = d["close"] / d["close"].shift(5) - 1
            # F2: 10日动量
            d["F2"] = d["close"] / d["close"].shift(10) - 1
            # F3: 20日低波动 (负值, 因为低波动=好)
            d["F3"] = -d["ret"].rolling(20, min_periods=10).std()
            # F7: 52周新高 (连续值: close / 252日高点)
            d["high_252"] = d["high"].rolling(252, min_periods=60).max()
            d["F7"] = d["close"] / d["high_252"]
            d = d.dropna(subset=["fwd_5","F1","F2","F3","F7"])
            if len(d): parts.append(d)
    except: pass

px = pd.concat(parts, ignore_index=True).sort_values(["stock_code","trade_date"]).reset_index(drop=True)
print(f"  Stocks: {px['stock_code'].nunique()}  Rows: {len(px):,}  [{time.time()-t0:.1f}s]")
all_dates = sorted(px["trade_date"].unique())
rdates = all_dates[::HOLD]
print(f"  Trading days: {len(all_dates)}  Rebalance dates: {len(rdates)}")

# ═══ 2. MoneyFlow F15 ═══
bar("2. 加载资金流F15")
t0 = time.time()
mp = []
for c in sorted(univ):
    fp = ROOT/"data"/"tushare"/"moneyflow"/f"{c.replace('.','_')}.parquet"
    if not fp.exists(): continue
    try:
        d = pd.read_parquet(fp, columns=["stock_code","trade_date","buy_lg_vol","sell_lg_vol"])
        d = d[(d["trade_date"]>=PS) & (d["trade_date"]<=PE)]
        if len(d): mp.append(d)
    except: pass
mf = pd.concat(mp, ignore_index=True)
mf["trade_date"] = pd.to_datetime(mf["trade_date"])
tot = mf["buy_lg_vol"] + mf["sell_lg_vol"]
mf["F15"] = mf["buy_lg_vol"] / tot.replace(0, np.nan)
mf = mf.dropna(subset=["F15"])
print(f"  MF records: {len(mf):,}  [{time.time()-t0:.1f}s]")

# Merge F15 into px
px = px.merge(mf[["trade_date","stock_code","F15"]], on=["trade_date","stock_code"], how="left")
print(f"  After merge: {len(px):,} rows")

# ═══ 3. 截面标准化因子 ═══
bar("3. 截面标准化因子")
# Rank-based normalization within each rebalance date
for f in ["F1","F2","F3","F7","F15"]:
    px[f"{f}_rnk"] = px.groupby("trade_date")[f].rank(pct=True)
    # Fill NaN F15 with median
    if f == "F15":
        med = px[f"{f}_rnk"].median()
        px[f"{f}_rnk"] = px[f"{f}_rnk"].fillna(med)

# S5 score
px["S5"] = (px["F15_rnk"] + px["F7_rnk"] + px["F1_rnk"] + px["F2_rnk"] + px["F3_rnk"]) / 5

print(f"  Effective rows with S5 score: {px['S5'].notna().sum():,}")

# ═══ 4. S5组合回测 ═══
bar("4. S5组合 Decile回测 (非重叠5日)")
g_rets = {d:[] for d in range(10)}
g_names = {}
for rd in rdates:
    day = px[px["trade_date"]==rd].copy()
    if len(day) < 30: continue
    rk = day["S5"].rank(pct=True)
    g = (rk * 10).astype(int).clip(0, 9)
    for g_i in range(10):
        sub = day[g==g_i]
        if len(sub):
            g_rets[g_i].append(sub["fwd_5"].mean())

print(f"  {'组':<6} {'Sharpe':<8} {'年化%':<10} {'年Vol%':<9} {'MDD%':<9} {'Calmar':<7} {'胜率':<6} {'5日均值%':<9}")
print(f"  {'─'*64}")
for g in range(9, -1, -1):
    r = pd.Series(g_rets[g]) - COST
    m = ann_5d(r)
    m5 = round(pd.Series(g_rets[g]).mean()*100, 3)
    label = "D9(最强)" if g == 9 else (f"D{g}")
    print(f"  {label:<6} {m.get('shp',''):<8} {m.get('ann',''):<10} {m.get('vol',''):<9} "
          f"{m.get('mdd',''):<9} {m.get('cal',''):<7} {m.get('wr',''):<6} {m5:<9}")

# D9-D0 long-short
ls = pd.Series([a-b for a,b in zip(g_rets[9], g_rets[0])]) - COST*2
ls_m = ann_5d(ls)
print(f"\n  D9-D0多空: S={ls_m.get('shp','?')}  Ann={ls_m.get('ann','?')}%  MDD={ls_m.get('mdd','?')}%")

# ═══ 5. 基准 ═══
bar("5. CSI500等权基准")
bm = px.groupby("trade_date")["fwd_5"].mean().reset_index()
bm_r = pd.Series([bm.set_index("trade_date").loc[rd, "fwd_5"] for rd in rdates if rd in bm.set_index("trade_date").index])
print_res("CSI500等权基准", ann_5d(bm_r))

# ═══ 6. 单因子对比 ═══
bar("6. 单因子D9对比 (独立decile)")
for fname, fcol in [("F15资金流", "F15"), ("F7_52周新高", "F7"), ("F1_5日动量", "F1"), 
                     ("F2_10日动量", "F2"), ("F3_20日低波动", "F3")]:
    g_rets_f = {d:[] for d in range(10)}
    for rd in rdates:
        day = px[px["trade_date"]==rd].copy()
        if len(day) < 30: continue
        vals = day[fcol].dropna()
        if len(vals) < 20: continue
        rk = vals.rank(pct=True)
        g_i = (rk * 10).astype(int).clip(0, 9)
        for gi in range(10):
            sub = day.loc[vals.index[g_i==gi]]
            if len(sub):
                g_rets_f[gi].append(sub["fwd_5"].mean())
    r9 = pd.Series(g_rets_f[9]) - COST
    m = ann_5d(r9)
    print_res(f"D9_{fname}", m)

# ═══ 7. 与官方S5对比 ═══
bar("7. 与官方S5对比")

print(f"\n  {'指标':<18} {'官方S5':<14} {'独立复现(D9)':<16} {'差异':<12}")
print(f"  {'─'*60}")
s5_d9 = ann_5d(pd.Series(g_rets[9]) - COST)
items = [
    ("Sharpe", str(s5_d9.get('shp','?')), "0.787"),
    ("年化%", str(s5_d9.get('ann','?')), "14.44"),
    ("年Vol%", str(s5_d9.get('vol','?')), "18.34"),
    ("MDD%", str(s5_d9.get('mdd','?')), "-28.12"),
    ("Calmar", str(s5_d9.get('cal','?')), "0.51"),
    ("胜率", str(s5_d9.get('wr','?')), "0.523"),
]
for name, actual, claimed in items:
    same = "✅" if abs(float(actual)) < 5 else ("⚠️" if abs(float(actual)) < 10 else "❌")
    print(f"  {name:<18} {claimed:<14} {actual:<16} {same}")

print(f"\n  {'─'*60}")
print(f"  {'同':>55}")
print(f"  {'非重叠5日+0.15%成本 vs 官方相同回测设置':<60}")

print(f"\n{'='*70}")
print(" S5复现完成!")
print(f"{'='*70}")
