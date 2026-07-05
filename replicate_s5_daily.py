#!/usr/bin/env python3
"""
S5复现 — 使用日频排名+滚动持仓 (重叠持有期)
验证: 官方S5的Sharpe 0.787是否来自重叠方法
"""
import pandas as pd, numpy as np, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore'); np.seterr(all='ignore')
ROOT = Path(__file__).resolve().parent
PS, PE = "2020-01-01", "2025-12-31"
HOLD, COST = 5, 0.0015

print("="*70)
print(" S5复现v2 — 日频排名+滚动持仓(重叠持有期)")
print(f" {PS} ~ {PE}  持有{HOLD}天(滚动)  成本{COST*100:.2f}%/边")
print("="*70)

# 1. Load data (same as before)
t0 = time.time()
univ = sorted(l.strip() for l in open(ROOT/"data"/"universe"/"csi500_2026-06.txt") if l.strip())
parts = []
for c in sorted(univ):
    fp = ROOT/"data"/"stocks"/f"{c.replace('.','_')}.parquet"
    if not fp.exists(): continue
    try:
        d = pd.read_parquet(fp, columns=["trade_date","stock_code","close","high","low"])
        d = d[(d["trade_date"]>=PS) & (d["trade_date"]<=PE)].copy()
        if len(d):
            d["trade_date"] = pd.to_datetime(d["trade_date"])
            d = d.sort_values("trade_date")
            d["ret"] = d["close"].pct_change()
            d["F1"] = d["close"] / d["close"].shift(5) - 1
            d["F2"] = d["close"] / d["close"].shift(10) - 1
            d["F3"] = -d["ret"].rolling(20, min_periods=10).std()
            d["high_252"] = d["high"].rolling(252, min_periods=60).max()
            d["F7"] = d["close"] / d["high_252"]
            d = d.dropna(subset=["F1","F2","F3","F7"])
            if len(d): parts.append(d)
    except: pass
px = pd.concat(parts, ignore_index=True).sort_values(["stock_code","trade_date"]).reset_index(drop=True)
print(f"  {px['stock_code'].nunique()} stocks, {len(px):,} rows [{time.time()-t0:.1f}s]")

# 2. MoneyFlow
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

px = px.merge(mf[["trade_date","stock_code","F15"]], on=["trade_date","stock_code"], how="left")
print(f"  {len(px):,} rows after MF merge [{time.time()-t0:.1f}s]")

# 3. Daily rank + S5 score
for f in ["F1","F2","F3","F7","F15"]:
    px[f"{f}_rnk"] = px.groupby("trade_date")[f].rank(pct=True)
    if f == "F15":
        px[f"{f}_rnk"] = px[f"{f}_rnk"].fillna(px[f"{f}_rnk"].median())

px["S5"] = (px["F15_rnk"] + px["F7_rnk"] + px["F1_rnk"] + px["F2_rnk"] + px["F3_rnk"]) / 5

# 4. Daily ranking → rolling portfolio
# Each day, pick top 10% by S5 score
# Portfolio return = equal-weight return of stocks in top decile
# (This creates overlapping 5-day exposures, same as official engine)
all_dates = sorted(px["trade_date"].unique())
print(f"  {len(all_dates)} trading days")

# For each day, rank and pick top decile
port_rets = []
for i, d in enumerate(all_dates):
    day = px[px["trade_date"]==d].copy()
    if len(day) < 30: continue
    # Top 10%
    thresh = day["S5"].quantile(0.9)
    picks = day[day["S5"] >= thresh]
    # Average 5-day forward return
    fr = picks["close"].shift(-HOLD) / picks["close"] - 1
    port_ret = fr.mean() if len(fr) else np.nan
    port_rets.append(port_ret)

pr = pd.Series(port_rets).dropna()
n = len(pr)
mean_5d = pr.mean()
std_5d = pr.std()
ann_r = (1 + mean_5d) ** (252/HOLD) - 1
ann_v = std_5d * np.sqrt(252/HOLD)
sp = ann_r / ann_v if ann_v > 1e-10 else 0
cum = (1 + pr).cumprod()
mdd = (cum / cum.expanding().max() - 1).min()
wr = (pr > 0).mean()

print(f"\n  S5 (日频排名+滚动持仓, n={n}日)")
print(f"  Sharpe {sp:.3f}  年化 {ann_r*100:.2f}%  Vol {ann_v*100:.2f}%")
print(f"  MDD {mdd*100:.2f}%  胜率 {wr:.3f}")

# Also compute the "corrected" Sharpe using Newey-West standard error
from statsmodels.stats.sandwich_covariance import cov_hac
try:
    X = np.ones((n,1))
    res = pr.values - mean_5d
    nw_se = np.sqrt(cov_hac(pd.DataFrame(pr), nlags=HOLD-1, weights_func=lambda x: 1-x/HOLD)[0,0])
    sp_nw = ann_r / (nw_se * np.sqrt(252/HOLD)) if nw_se > 0 else 0
    print(f"  Newey-West adj Sharpe: {sp_nw:.3f} (lag={HOLD-1})")
except:
    print(f"  Newey-West adj: skipped (statsmodels not available)")

print(f"\n  与官方对比:")
print(f"  官方S5:    Sharpe 0.787  年化 14.44%  MDD -28.12%")
print(f"  本复现:    Sharpe {sp:.3f}  年化 {ann_r*100:.2f}%  MDD {mdd*100:.2f}%")
print(f"  差异:     {'✅ 接近' if abs(sp-0.787)<0.15 else '⚠️ 偏差较大'}")

print(f"\n{'='*70}")
