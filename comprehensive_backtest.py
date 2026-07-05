#!/usr/bin/env python3
"""
综合真实回测 — 用本地Tushare数据验证所有可测因子
"""
import pandas as pd, numpy as np, time, warnings, json
from pathlib import Path
warnings.filterwarnings('ignore'); np.seterr(all='ignore')

ROOT = Path(__file__).resolve().parent
PS, PE = "2020-01-01", "2025-12-31"
HOLD = 5
COST = 0.0015
N_G = 10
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

def bar(t=""):
    print(f"\n{'='*70}")
    if t: print(f" {t}"); print(f"{'='*70}")

def lhb2sc(code):
    n = int(code)
    if (600000<=n<=609999) or (601000<=n<=605999) or (688000<=n<=689999) or (603000<=n<=603999):
        return f"sh.{code}"
    return f"sz.{code}"

print("="*70)
print(" QSearch 综合真实回测 v1.0")
print(" 数据源: Tushare 本地缓存")
print(f" 期间: {PS} ~ {PE}")
print(f" 持有期: {HOLD}天 (非重叠)")
print(f" 成本: {COST*100:.2f}%/边")
print("="*70)

# ═══ 1. 加载所有CSI500股票价格 ═══
bar("1. 加载数据")
print("Reading CSI500 universe...")
univ = sorted(l.strip() for l in open(ROOT/"data"/"universe"/"csi500_2026-06.txt") if l.strip())
uset = set(univ)
print(f"  Universe: {len(univ)} stocks")

t0 = time.time()
px_parts, all_px_parts = [], []
for c in univ:
    fp = ROOT/"data"/"stocks"/f"{c.replace('.','_')}.parquet"
    if not fp.exists(): continue
    try:
        d = pd.read_parquet(fp, columns=["trade_date","stock_code","close","open","high","low","volume","vwap"])
        d = d[(d["trade_date"]>=PS) & (d["trade_date"]<=PE)].copy()
        if len(d):
            d["trade_date"] = pd.to_datetime(d["trade_date"])
            d = d.sort_values("trade_date").reset_index(drop=True)
            d["fwd_5"] = d["close"].shift(-HOLD) / d["close"] - 1
            
            # OHLCV factors
            d["ret_5d"] = d["close"] / d["close"].shift(5) - 1  # F1: 5日动量
            d["ret_10d"] = d["close"] / d["close"].shift(10) - 1  # F2: 10日动量
            d["vol_20"] = d["ret_5d"].rolling(4, min_periods=3).std()  # F3: 20日波动率(近似)
            d["high_252"] = d["high"].rolling(252, min_periods=60).max()  # F7: 52周高点
            d["is_high_52w"] = d["close"] / d["high_252"] >= 0.95  # 接近52周新高
            d["anti_beta"] = -d["ret_5d"].rolling(60, min_periods=20).cov(d["ret_5d"])  # F10: low beta proxy
            
            d = d.dropna(subset=["fwd_5"])
            if len(d):
                px_parts.append(d)
            all_px_parts.append(d)
    except Exception as e:
        pass

px = pd.concat(px_parts, ignore_index=True).sort_values(["stock_code","trade_date"]).reset_index(drop=True)
print(f"  CSI500 stocks loaded: {px['stock_code'].nunique()}/{len(univ)}")
print(f"  Total rows: {len(px):,} [{time.time()-t0:.1f}s]")
all_dates = sorted(px["trade_date"].unique())
rebal_dates = all_dates[::HOLD]
print(f"  Trading days: {len(all_dates)}, Rebalance dates: {len(rebal_dates)}")

# CSI500等权基准
bm = px.groupby("trade_date")["fwd_5"].mean().reset_index()
bm.columns = ["trade_date","fwd_5"]

# ═══ 2. MoneyFlow F15 (资金流强度) ═══
bar("2. MoneyFlow F15 (大单买入占比)")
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
print(f"  MF records: {len(mf):,} [{time.time()-t0:.1f}s]")

px_mf = px[["stock_code","trade_date","fwd_5"]].merge(
    mf[["trade_date","stock_code","F15"]], on=["trade_date","stock_code"], how="inner")
print(f"  Merged with prices: {len(px_mf):,}")

g_rets_f15 = {d:[] for d in range(N_G)}
for rd in rebal_dates:
    day = px_mf[px_mf["trade_date"]==rd].copy()
    if len(day) < 30: continue
    rk = day["F15"].rank(pct=True)
    g = (rk * N_G).astype(int).clip(0, N_G-1)
    for g_i in range(N_G):
        sub = day[g==g_i]
        if len(sub):
            g_rets_f15[g_i].append(sub["fwd_5"].mean())

print(f"\n  F15 截面{N_G}分组 (非重叠5日持有, 2020-2025)")
print(f"  {'组':<6} {'Sharpe':<8} {'年化%':<10} {'年Vol%':<9} {'MDD%':<9} {'Calmar':<7} {'胜率':<6} {'5日均值%':<9}")
print(f"  {'-'*64}")
for g in range(N_G-1, -1, -1):
    r = pd.Series(g_rets_f15[g]) - COST
    m = ann_5d(r)
    m5 = round(pd.Series(g_rets_f15[g]).mean()*100, 3)
    print(f"  D{g:<5} {m.get('shp',''):<8} {m.get('ann',''):<10} {m.get('vol',''):<9} "
          f"{m.get('mdd',''):<9} {m.get('cal',''):<7} {m.get('wr',''):<6} {m5:<9}")

ls_r = pd.Series([a-b for a,b in zip(g_rets_f15[N_G-1], g_rets_f15[0])]) - COST*2
ls = ann_5d(ls_r)
print(f"\n  D9-D0 多空: Sharpe={ls.get('shp','?')}  年化={ls.get('ann','?')}%")

# ═══ 3. 动量因子 (F7 52周新高) ═══
bar("3. F7 52周新高")

# Use a simple 252-day rolling max approach
px_f7 = px.copy()
px_f7["F7"] = px_f7.groupby("stock_code")["close"].transform(
    lambda s: (s / s.rolling(252, min_periods=60).max()) >= 0.95
).astype(float)

# Decile backtest
g_rets_f7 = {d:[] for d in range(N_G)}
for rd in rebal_dates:
    day = px_f7[px_f7["trade_date"]==rd].copy()
    if len(day) < 30: continue
    rk = day["F7"].rank(pct=True)
    g = (rk * N_G).astype(int).clip(0, N_G-1)
    for g_i in range(N_G):
        sub = day[g==g_i]
        if len(sub):
            g_rets_f7[g_i].append(sub["fwd_5"].mean())

print(f"  F7 Decile (0=near_high, 9=far_from_high)")
print(f"  {'组':<6} {'Sharpe':<8} {'年化%':<10} {'MDD%':<9} {'5日均值%':<9} {'胜率':<6}")
print(f"  {'-'*52}")
for g in range(N_G-1, -1, -1):
    r = pd.Series(g_rets_f7[g]) - COST
    m = ann_5d(r)
    m5 = round(pd.Series(g_rets_f7[g]).mean()*100, 3)
    label = "近52周新高" if g == N_G-1 else (f"D{g}")
    print(f"  {label:<10} {m.get('shp',''):<8} {m.get('ann',''):<10} {m.get('mdd',''):<9} {m5:<9} {m.get('wr',''):<6}")

# The F7 signal is binary (near high or not), so the top decile is all "near high"
# Let's do a simple long/short: near 52w high vs not
f7_high = px_f7[px_f7["F7"] > 0.5]["fwd_5"]
f7_low = px_f7[px_f7["F7"] < 0.5]["fwd_5"]
print(f"\n  52周新高附近: {len(f7_high):,} 次  5日均值={f7_high.mean()*100:.2f}%  胜率={(f7_high>0).mean()*100:.1f}%")
print(f"  非52周新高:   {len(f7_low):,} 次  5日均值={f7_low.mean()*100:.2f}%  胜率={(f7_low>0).mean()*100:.1f}%")

# ═══ 4. LHB 龙虎榜 — 全量回测 (ALL stocks) ═══
bar("4. LHB 龙虎榜 — 全量事件分析")

lhb = pd.read_parquet(ROOT/"data"/"tushare"/"lhb_detail"/"lhb_detail_full.parquet")
lhb["上榜日"] = pd.to_datetime(lhb["上榜日"])
lhb = lhb[(lhb["上榜日"]>=PS) & (lhb["上榜日"]<=PE)].copy()
lhb["sc"] = lhb["代码"].apply(lhb2sc)

# Match with CSI500
lhb_in_u = lhb[lhb["sc"].isin(uset)].copy()
lhb_out_u = lhb[~lhb["sc"].isin(uset)].copy()
print(f"\n  LHB总事件: {len(lhb)}")
print(f"  其中 CSI500: {len(lhb_in_u)}  非CSI500: {len(lhb_out_u)}")

# Tushare的 上榜后5日 字段
for label, df in [("全部股票", lhb), ("CSI500", lhb_in_u), ("非CSI500", lhb_out_u)]:
    s = df["上榜后5日"].dropna() / 100
    if len(s) < 5: continue
    buy = df[df["龙虎榜净买额"] > 0]["上榜后5日"].dropna() / 100
    sell = df[df["龙虎榜净买额"] < 0]["上榜后5日"].dropna() / 100
    print(f"\n  {label}:")
    print(f"    全部: 均值={s.mean()*100:.2f}% 中位={s.median()*100:.2f}% 胜率={(s>0).mean()*100:.1f}% n={len(s)}")
    if len(buy) > 5:
        print(f"    买入: 均值={buy.mean()*100:.2f}% 中位={buy.median()*100:.2f}% 胜率={(buy>0).mean()*100:.1f}% n={len(buy)}")
    if len(sell) > 5:
        print(f"    卖出: 均值={sell.mean()*100:.2f}% 中位={sell.median()*100:.2f}% 胜率={(sell>0).mean()*100:.1f}% n={len(sell)}")

# ═══ 5. CSI500 基准 ═══
bar("5. CSI500 等权基准")
bm_r = pd.Series([bm.set_index("trade_date").loc[rd, "fwd_5"] for rd in rebal_dates if rd in bm.set_index("trade_date").index])
m = ann_5d(bm_r)
print(f"  Sharpe={m['shp']}  年化={m['ann']}%  Vol={m['vol']}%  MDD={m['mdd']}%  Calmar={m['cal']}  胜率={m['wr']}")

# ═══ 6. 融资融券 (Margin) ═══
bar("6. 融资融券余量因子")
t0 = time.time()
margin_files = sorted(Path(ROOT/"data"/"tushare"/"margin_detail").glob("*.parquet"))
margin_parts = []
for fp in margin_files:
    try:
        d = pd.read_parquet(fp, columns=["stock_code","trade_date","rzye","rzmre"])
        d["trade_date"] = pd.to_datetime(d["trade_date"])
        d = d[(d["trade_date"]>=PS) & (d["trade_date"]<=PE)]
        if len(d): margin_parts.append(d)
    except: pass

margin = pd.concat(margin_parts, ignore_index=True)
margin["rz_change"] = margin.groupby("stock_code")["rzye"].pct_change(5)
margin = margin.replace([np.inf, -np.inf], np.nan).dropna(subset=["rz_change"])
print(f"  Margin records: {len(margin):,} [{time.time()-t0:.1f}s]")

px_margin = px[["stock_code","trade_date","fwd_5"]].merge(
    margin[["trade_date","stock_code","rz_change"]], on=["trade_date","stock_code"], how="inner")
print(f"  Merged: {len(px_margin):,}")

g_rets_margin = {d:[] for d in range(N_G)}
for rd in rebal_dates:
    day = px_margin[px_margin["trade_date"]==rd].copy()
    if len(day) < 30: continue
    rk = day["rz_change"].rank(pct=True)
    g = (rk * N_G).astype(int).clip(0, N_G-1)
    for g_i in range(N_G):
        sub = day[g==g_i]
        if len(sub):
            g_rets_margin[g_i].append(sub["fwd_5"].mean())

print(f"\n  融资余量变化率 截面{N_G}分组")
print(f"  {'组':<6} {'Sharpe':<8} {'年化%':<10} {'5日均值%':<9} {'胜率':<6} {'说明':<15}")
for g in range(N_G-1, -1, -1):
    r = pd.Series(g_rets_margin[g]) - COST
    m = ann_5d(r)
    m5 = round(pd.Series(g_rets_margin[g]).mean()*100, 3)
    note = "融资增加最多" if g == N_G-1 else ("融资减少最多" if g == 0 else "")
    print(f"  D{g:<5} {m.get('shp',''):<8} {m.get('ann',''):<10} {m5:<9} {m.get('wr',''):<6} {note:<15}")

ls_m = pd.Series([a-b for a,b in zip(g_rets_margin[N_G-1], g_rets_margin[0])]) - COST*2
ls2 = ann_5d(ls_m)
print(f"  D9-D0多空: Sharpe={ls2.get('shp','?')}  年化={ls2.get('ann','?')}%")

# ═══ 7. 综合对比 ═══
bar("7. 综合对比汇总")
print(f"{'因子':20s}  {'Sharpe':<8} {'年化%':<9} {'Vol%':<8} {'MDD%':<9} {'胜率':<6} {'Calmar':<7}")
print("-"*68)
for label, r_series in [
    ("CSI500等权基准", bm_r),
    ("F15 D9(做多)", pd.Series(g_rets_f15[N_G-1]) - COST),
    ("F15 D9-D0多空", ls_r),
    ("F7 52周新高多", f7_high - COST),
    ("F7 非新高", f7_low - COST),
    ("Margin D9(做多)", pd.Series(g_rets_margin[N_G-1]) - COST),
    ("Margin D9-D0多空", ls_m),
]:
    m = ann_5d(r_series)
    print(f"{label:20s}  {m.get('shp','N/A'):<8} {m.get('ann','N/A'):<9} {m.get('vol','N/A'):<8} "
          f"{m.get('mdd','N/A'):<9} {m.get('wr','N/A'):<6} {m.get('cal','N/A'):<7}")

bar("LHB 胜率宝箱")
lhb_all = lhb["上榜后5日"].dropna() / 100
pcts = [10, 25, 50, 75, 90]
for p in pcts:
    print(f"  P{p}: {lhb_all.quantile(p/100)*100:+.2f}%")
print(f"  极端赢家(>20%): {(lhb_all>0.20).sum()} 次 / {(lhb_all>0.20).mean()*100:.1f}%")
print(f"  极端输家(<-20%): {(lhb_all<-0.20).sum()} 次 / {(lhb_all<-0.20).mean()*100:.1f}%")

print(f"\n{'='*70}")
print(" 完成! 综合回测结束")
print(f"{'='*70}")
