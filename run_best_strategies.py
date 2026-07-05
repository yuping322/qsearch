#!/usr/bin/env python3
"""
四大赚钱逻辑完整回测 + 近期选股分析
"""
import pandas as pd, numpy as np, warnings, os, json, time
from pathlib import Path
warnings.filterwarnings('ignore'); np.seterr(all='ignore')

ROOT = Path(__file__).resolve().parent
PS, PE = "2020-01-01", "2026-06-24"
HOLD, COST, N_PER_YEAR = 5, 0.0015, 252 // 5

# === Helpers ===
def ann(r):
    """Annualize using N_PER_YEAR (non-overlapping 5d periods)"""
    r = r.dropna()
    if len(r) < 5: return {}
    m, s = float(r.mean()), float(r.std())
    ann_r = (1+m)**N_PER_YEAR - 1
    ann_v = s * np.sqrt(N_PER_YEAR)
    sp = ann_r/ann_v if ann_v>1e-10 else 0
    cum = (1+r).cumprod()
    mm = cum.expanding().max()
    mdd = float((cum/mm-1).min())
    return dict(Sharpe=round(sp,3), 年化=round(ann_r*100,2), 年化波动=round(ann_v*100,2),
                MDD=round(mdd*100,2), 胜率=round(float((r>0).mean()),3), 总期数=len(r))

def lhb2sc(c):
    n=int(c)
    if (600000<=n<=609999) or (601000<=n<=605999) or (688000<=n<=689999) or (603000<=n<=603999):
        return f"sh.{c}"
    return f"sz.{c}"

print("="*80)
print("加载数据...")
t0=time.time()

univ = sorted(l.strip() for l in open(ROOT/"data"/"universe"/"csi500_2026-06.txt") if l.strip())
uset = set(univ)

# --- OHLCV ---
parts = []
for c in univ:
    fp = ROOT/"data"/"stocks"/f"{c.replace('.','_')}.parquet"
    if not fp.exists(): continue
    try:
        d = pd.read_parquet(fp, columns=["trade_date","stock_code","close","open","high","low","volume"])
        d = d[(d["trade_date"]>=PS) & (d["trade_date"]<=PE)]
        if len(d):
            d["trade_date"] = pd.to_datetime(d["trade_date"])
            d = d.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
            d["fwd_5"] = d.groupby("stock_code")["close"].shift(-HOLD) / d["close"] - 1
            d["fwd_10"] = d.groupby("stock_code")["close"].shift(-10) / d["close"] - 1
            d["fwd_20"] = d.groupby("stock_code")["close"].shift(-20) / d["close"] - 1
            d = d.dropna(subset=["fwd_5"])
            if len(d): parts.append(d)
    except: pass

px = pd.concat(parts, ignore_index=True).sort_values(["stock_code","trade_date"]).reset_index(drop=True)
all_dates = sorted(px["trade_date"].unique())
rebal_dates = all_dates[::HOLD]
print(f"  {len(parts)} stocks, {len(px):,} rows, {len(all_dates)} days, {len(rebal_dates)} rebalances [{time.time()-t0:.1f}s]")

# --- MoneyFlow ---
mp=[]
for c in sorted(univ):
    fp=ROOT/"data"/"tushare"/"moneyflow"/f"{c.replace('.','_')}.parquet"
    if not fp.exists(): continue
    try:
        d=pd.read_parquet(fp, columns=["stock_code","trade_date","buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount","net_mf_amount"])
        d=d[(d["trade_date"]>=PS) & (d["trade_date"]<=PE)]
        if len(d): mp.append(d)
    except: pass
mf=pd.concat(mp, ignore_index=True)
mf["trade_date"]=pd.to_datetime(mf["trade_date"])
tot=mf["buy_lg_vol"]+mf["sell_lg_vol"]
mf["f15"]=mf["buy_lg_vol"]/tot.replace(0,np.nan)

# --- LHB ---
lhb=pd.read_parquet(ROOT/"data"/"tushare"/"lhb_detail"/"lhb_detail_full.parquet")
lhb["上榜日"]=pd.to_datetime(lhb["上榜日"])
lhb=lhb[(lhb["上榜日"]>=PS) & (lhb["上榜日"]<=PE)].copy()
lhb["sc"]=lhb["代码"].apply(lhb2sc)

# --- Industry ---
with open(ROOT/"data"/"industry_map_v9.json") as f:
    ind_map = json.load(f)
stock_ind = {k: v.get("industry","Unknown") for k,v in ind_map.items()}
stock_name = {k: v.get("name","") for k,v in ind_map.items()}

# === Compute factors ===
print("计算因子...")
px["ret"]=px.groupby("stock_code")["close"].pct_change()
px["mom5"]=px.groupby("stock_code")["close"].transform(lambda x: x.pct_change(5))
px["rev5"]=-px["mom5"]
px["vol20"]=px.groupby("stock_code")["ret"].transform(lambda x: x.rolling(20, min_periods=10).std())
px["anti_beta"]=-px["vol20"]
px["lv60"]=-px.groupby("stock_code")["ret"].transform(lambda x: x.rolling(60, min_periods=30).std())
px["dollar_vol"]=px["close"]*px["volume"]
px=px.merge(mf[["trade_date","stock_code","f15"]], on=["trade_date","stock_code"], how="left")

# === Strategy 1: F15 D9 ===
print("\n"+"="*80)
print("【策略1】F15 D9 资金流 (逻辑①主力资金追踪)")

def group_rets(df, fac, ng=10):
    gr={d:[] for d in range(ng)}
    for rd in rebal_dates:
        day=df[df["trade_date"]==rd].copy()
        if len(day)<30: continue
        day=day.dropna(subset=[fac])
        if len(day)<30: continue
        day["rk"]=day[fac].rank(pct=True)
        day["g"]=(day["rk"]*ng).astype(int).clip(0,ng-1)
        for g in range(ng):
            sub=day[day["g"]==g]
            if len(sub):
                gr[g].append(sub["fwd_5"].mean())
    return gr

gr1=group_rets(px,"f15")
d9_1=pd.Series([r-COST for r in gr1[9]])
d0_1=pd.Series([r-COST for r in gr1[0]])
m1=ann(d9_1); m1_d0=ann(d0_1)
print(f"  F15 D9 (做多Top10%): Sharpe={m1['Sharpe']}, 年化={m1['年化']}%, MDD={m1['MDD']}%, 胜率={m1['胜率']}")
print(f"  F15 D0 (做空Bottom): Sharpe={m1_d0['Sharpe']}, 年化={m1_d0['年化']}%")

# === Strategy 2: F15+REV5 double sort ===
print("\n"+"="*80)
print("【策略2】F15+REV5双高组合 (逻辑①增强版)")

def dual_sort(df, f1, f2, ng=5, fwd_col="fwd_5", cost=COST):
    top_ret,bot_ret=[],[]
    for rd in rebal_dates:
        day=df[df["trade_date"]==rd].copy()
        if len(day)<50: continue
        day=day.dropna(subset=[f1,f2,fwd_col])
        if len(day)<50: continue
        day["rk1"]=day[f1].rank(pct=True)
        day["g1"]=(day["rk1"]*ng).astype(int).clip(0,ng-1)
        tp=day[day["g1"]>=ng-1]; bp=day[day["g1"]<=0]
        if len(tp)<5 or len(bp)<5: continue
        tp["rk2"]=tp[f2].rank(pct=True); tp["g2"]=(tp["rk2"]*ng).astype(int).clip(0,ng-1)
        bp["rk2"]=bp[f2].rank(pct=True); bp["g2"]=(bp["rk2"]*ng).astype(int).clip(0,ng-1)
        tc=tp[tp["g2"]>=ng-1]; bc=bp[bp["g2"]<=0]
        if len(tc) and len(bc):
            top_ret.append(tc[fwd_col].mean())
            bot_ret.append(bc[fwd_col].mean())
    return pd.Series(top_ret)-cost, pd.Series(bot_ret)-cost

for hold,fwd in [(5,"fwd_5"),(10,"fwd_10")]:
    tr,br = dual_sort(px,"f15","rev5",5,fwd,COST*hold/5)
    m=ann(tr); mb=ann(br)
    print(f"  {hold}日持有: Top(双高) Sharpe={m['Sharpe']}, 年化={m['年化']}%, MDD={m['MDD']}%, 胜率={m['胜率']}")

# === Strategy 3: F15+AntiBeta ===
print("\n"+"="*80)
print("【策略3】F15+AntiBeta双高 (逻辑③低波动防御变体)")

tr3,br3=dual_sort(px,"f15","anti_beta",5,"fwd_5")
m3=ann(tr3)
print(f"  5日持有: Sharpe={m3['Sharpe']}, 年化={m3['年化']}%, MDD={m3['MDD']}%")

# === Strategy 4: F7 52-week high ===
print("\n"+"="*80)
print("【策略4】F7 52周新高 (逻辑②动量趋势跟随)")

px["f7"]=px.groupby("stock_code")["close"].transform(lambda x: x/x.rolling(252, min_periods=60).max())
gr4=group_rets(px,"f7")
d9_4=pd.Series([r-COST for r in gr4[9]])
m4=ann(d9_4)
print(f"  F7 D9: Sharpe={m4['Sharpe']}, 年化={m4['年化']}%, MDD={m4['MDD']}%")

# === Strategy 5: LHB event ===
print("\n"+"="*80)
print("【策略5】LHB龙虎榜事件 (逻辑④特殊事件驱动)")

lhb_px=px.merge(lhb.rename(columns={"上榜日":"trade_date","sc":"stock_code"}), on=["trade_date","stock_code"], how="inner")
lhb_px=lhb_px.drop_duplicates(subset=["trade_date","stock_code"])
lhb_buy=lhb_px[lhb_px["龙虎榜净买额"]>0]["fwd_5"].dropna()
lhb_sell=lhb_px[lhb_px["龙虎榜净买额"]<=0]["fwd_5"].dropna()
print(f"  买入事件: {len(lhb_buy)}次, 均值={lhb_buy.mean()*100:+.2f}%, 中位={lhb_buy.median()*100:+.2f}%")
print(f"  卖出事件: {len(lhb_sell)}次, 均值={lhb_sell.mean()*100:+.2f}%, 中位={lhb_sell.median()*100:+.2f}%")
print(f"  买入胜率: {(lhb_buy>0).mean()*100:.1f}%")

# === Year-by-year for best 5d dual sort ===
print("\n"+"="*80)
print("【逐年分解 — F15+REV5双高(5日)】")

for yr in range(2020,2027):
    yr_dates=[d for d in all_dates if str(yr) in str(d)]
    yr_rebal=yr_dates[::5]
    tr_yr,br_yr=[],[]
    for rd in yr_rebal:
        day=px[px["trade_date"]==rd].copy()
        if len(day)<50: continue
        day=day.dropna(subset=["f15","rev5","fwd_5"])
        if len(day)<50: continue
        day["rk1"]=day["f15"].rank(pct=True); day["g1"]=(day["rk1"]*5).astype(int).clip(0,4)
        tp=day[day["g1"]>=4]; bp=day[day["g1"]<=0]
        if len(tp)<5 or len(bp)<5: continue
        tp["rk2"]=tp["rev5"].rank(pct=True); tp["g2"]=(tp["rk2"]*5).astype(int).clip(0,4)
        bp["rk2"]=bp["rev5"].rank(pct=True); bp["g2"]=(bp["rk2"]*5).astype(int).clip(0,4)
        tc=tp[tp["g2"]>=4]; bc=bp[bp["g2"]<=0]
        if len(tc) and len(bc):
            tr_yr.append(tc["fwd_5"].mean())
            br_yr.append(bc["fwd_5"].mean())
    if tr_yr:
        my=ann(pd.Series(tr_yr)-COST); myb=ann(pd.Series(br_yr)-COST)
        print(f"  {yr}: 双高 Sharpe={my['Sharpe']}, 年化={my['年化']}%, MDD={my['MDD']}% | "
              f"双底 Sharpe={myb['Sharpe']}, 年化={myb['年化']}%")

# === Recent stock picks ===
print("\n"+"="*80)
print("【近期选股分析 — F15+REV5双高(5日)】")

# Latest 3 rebalance dates for practical picks
latest_rebal = [d for d in rebal_dates if d >= pd.Timestamp("2026-06-01")]
print(f"  最近的调仓日: {[str(d)[:10] for d in latest_rebal]}")

# For the most recent 5 trading days, show the double-sort top picks
recent_dates = [d for d in all_dates if d >= pd.Timestamp("2026-06-15")]
print(f"  最近的交易日: {[str(d)[:10] for d in recent_dates]}")

# Get picks on last several rebal dates
px_wind = px.copy()
px_wind["industry"] = px_wind["stock_code"].map(stock_ind)
px_wind["name"] = px_wind["stock_code"].map(stock_name)

pick_dates = [d for d in rebal_dates if d >= pd.Timestamp("2026-06-08")]

for rd in pick_dates:
    day = px_wind[px_wind["trade_date"]==rd].copy()
    day = day.dropna(subset=["f15","rev5","fwd_5"])
    if len(day) < 50: continue
    day["rk1"] = day["f15"].rank(pct=True)
    day["g1"] = (day["rk1"]*5).astype(int).clip(0,4)
    tp = day[day["g1"]>=4].copy()
    tp["rk2"] = tp["rev5"].rank(pct=True)
    tp["g2"] = (tp["rk2"]*5).astype(int).clip(0,4)
    picks = tp[tp["g2"]>=4].sort_values("f15", ascending=False)
    
    print(f"\n  【{str(rd)[:10]} 调仓日: F15+REV5双高选股 ({len(picks)}只)】")
    print(f"  {'代码':<12} {'名称':<10} {'F15资金流':<10} {'REV5(5日跌幅%)':<15} {'行业':<12} {'预期5日收益%':<12}")
    print(f"  {'-'*70}")
    for _, r in picks.head(15).iterrows():
        nm = r.get("name","") or r["stock_code"][3:]
        print(f"  {r['stock_code']:<12} {nm:<10} {r['f15']:<10.4f} {r['rev5']*100:<+14.2f}% "
              f"{r.get('industry','')[:10]:<12} {r['fwd_5']*100:<+11.2f}%")
    # Average stats
    picks["close"] = day.loc[picks.index,"close"]
    picks["dollar_vol"] = day.loc[picks.index,"dollar_vol"]
    print(f"\n  平均F15={picks['f15'].mean():.4f}, 平均REV5={picks['rev5'].mean()*100:+.2f}%")
    print(f"  平均预期收益={picks['fwd_5'].mean()*100:+.2f}%")
    print(f"  平均流通市值(亿元)={picks['close'].mean()*picks['volume'].mean()/1e8:.0f}")

# Also show non-dual-sort F15 top picks for comparison
print("\n"+"="*80)
print("【对比: F15 D9资金流Top选股(同一调仓日)】")

for rd in pick_dates:
    day = px_wind[px_wind["trade_date"]==rd].copy()
    day = day.dropna(subset=["f15"])
    day["rk"] = day["f15"].rank(pct=True)
    picks = day[day["rk"]>=0.9].sort_values("f15", ascending=False).head(15)
    if len(picks)==0: continue
    print(f"\n  【{str(rd)[:10]} F15 D9 Top选股】")
    print(f"  {'代码':<12} {'名称':<10} {'F15':<10} {'REV5%':<10} {'行业':<12} {'预期5日%':<10}")
    print(f"  {'-'*65}")
    for _, r in picks.iterrows():
        nm = r.get("name","") or r["stock_code"][3:]
        print(f"  {r['stock_code']:<12} {nm:<10} {r['f15']:<10.4f} {r['rev5']*100:<+9.2f}% "
              f"{r.get('industry','')[:10]:<12} {r['fwd_5']*100:<+9.2f}%")

print("\n"+"="*80)
print("完成!")
print(f"总耗时: {time.time()-t0:.1f}s")
