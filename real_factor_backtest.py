#!/usr/bin/env python3
"""
真实因子回测 — 本地数据全链路验证 v3.0

修复: 正确年度化方法, 非重叠持有期, LHB事件法改进。

测试: LHB龙虎榜 / MoneyFlow资金流(F15) / 组合
"""

import pandas as pd, numpy as np, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore'); np.seterr(all='ignore')

ROOT = Path(__file__).resolve().parent
PS, PE = "2020-01-01", "2025-12-31"
HOLD, COST, N_G = 5, 0.0015, 10
N_PER_YEAR = 252 // HOLD  # ~50 non-overlapping periods/year

def lhb2sc(code):
    n = int(code)
    if (600000<=n<=609999) or (601000<=n<=605999) or (688000<=n<=689999) or (603000<=n<=603999):
        return f"sh.{code}"
    return f"sz.{code}"

def ann_5d(r):
    """Annualize 5-day holding period returns."""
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

def print_line(d):
    print(f"  {d.get('shp','?'):>6}  {d.get('ann','?'):>8}%  {d.get('vol','?'):>7}%  "
          f"{d.get('mdd','?'):>7}%  {d.get('cal','?'):>6}  {d.get('wr','?'):>5}  [{d.get('n','?'):>4}期]")

def bar(t=""):
    print(f"\n{'='*70}")
    if t: print(f" {t}"); print(f"{'='*70}")

# ═══ Step 1: Load CSI500 price data ═══
print("Loading CSI500 stock prices...")
t0 = time.time()
univ = sorted(l.strip() for l in open(ROOT/"data"/"universe"/"csi500_2026-06.txt") if l.strip())
uset = set(univ)
parts = []
for c in univ:
    fp = ROOT/"data"/"stocks"/f"{c.replace('.','_')}.parquet"
    if not fp.exists(): continue
    try:
        d = pd.read_parquet(fp, columns=["trade_date","stock_code","close"])
        d = d[(d["trade_date"]>=PS) & (d["trade_date"]<=PE)]
        if len(d):
            d["trade_date"] = pd.to_datetime(d["trade_date"])
            d = d.sort_values("trade_date").reset_index(drop=True)
            d["fwd_5"] = d["close"].shift(-HOLD) / d["close"] - 1
            d = d.dropna(subset=["fwd_5"])
            if len(d): parts.append(d)
    except: pass

px = pd.concat(parts, ignore_index=True).sort_values(["stock_code","trade_date"]).reset_index(drop=True)
print(f"  {len(parts)}/500 stocks, {len(px):,} rows [{time.time()-t0:.1f}s]")
all_dates = sorted(px["trade_date"].unique())
rebal_dates = all_dates[::HOLD]
print(f"  {len(all_dates)} trading days, {len(rebal_dates)} rebalance dates (every {HOLD}d)")

# Benchmark: equal-weight CSI500, 5-day returns
bm = px.groupby("trade_date")["fwd_5"].mean().reset_index()
bm.columns = ["trade_date","fwd_5"]

# ═══ Step 2: MoneyFlow F15 ═══
bar("MoneyFlow F15 (大单买入占比)")

print("Loading MoneyFlow...")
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
mf["score"] = mf["buy_lg_vol"] / tot.replace(0, np.nan)
mf = mf.dropna(subset=["score"])
print(f"  {len(mf):,} records [{time.time()-t0:.1f}s]")

# Non-overlapping rebalance: every 5 days, rank stocks → decile → hold 5 days
px_mf = px.merge(mf[["trade_date","stock_code","score"]], on=["trade_date","stock_code"], how="inner")
print(f"  Merged: {len(px_mf):,} rows")

g_rets = {d:[] for d in range(N_G)}
for rd in rebal_dates:
    day = px_mf[px_mf["trade_date"]==rd].copy()
    if len(day) < 30: continue
    day["rk"] = day["score"].rank(pct=True)
    day["g"] = (day["rk"] * N_G).astype(int).clip(0, N_G-1)
    for g in range(N_G):
        sub = day[day["g"]==g]
        if len(sub):
            g_rets[g].append(sub["fwd_5"].mean())

print(f"\n  —— F15 截面{N_G}分组 (非重叠5日持有) ——")
print(f"  {'组':<6} {'Sharpe':<8} {'年化%':<10} {'年Vol%':<9} {'MDD%':<9} {'Calmar':<7} {'胜率':<6} {'5日均值%':<9}")
print(f"  {'-'*64}")
for g in range(N_G-1, -1, -1):
    r = pd.Series(g_rets[g]) - COST
    m = ann_5d(r)
    m5 = round(pd.Series(g_rets[g]).mean()*100, 3)
    print(f"  {'D'+str(g):<6} {m.get('shp',''):<8} {m.get('ann',''):<10} {m.get('vol',''):<9} "
          f"{m.get('mdd',''):<9} {m.get('cal',''):<7} {m.get('wr',''):<6} {str(m5):<9}")

ls_r = pd.Series([a-b for a,b in zip(g_rets[N_G-1], g_rets[0])]) - COST*2
print(f"\n  D{N_G-1}-D0 多空:  Sharpe={ann_5d(ls_r).get('shp','?')}  "
      f"年化={ann_5d(ls_r).get('ann','?')}%  5日均值={round(ls_r.mean()*100,3)}%")

# ═══ Step 3: LHB 龙虎榜 (事件法) ═══
bar("LHB 龙虎榜 (事件信号)")

lhb = pd.read_parquet(ROOT/"data"/"tushare"/"lhb_detail"/"lhb_detail_full.parquet")
lhb["上榜日"] = pd.to_datetime(lhb["上榜日"])
lhb = lhb[(lhb["上榜日"]>=PS) & (lhb["上榜日"]<=PE)].copy()
lhb["sc"] = lhb["代码"].apply(lhb2sc)

# Merge LHB with price data for forward returns
lhb_px = px.merge(lhb.rename(columns={"上榜日":"trade_date","sc":"stock_code"}), 
                   on=["trade_date","stock_code"], how="inner")
lhb_px = lhb_px.drop_duplicates(subset=["trade_date","stock_code"])
print(f"  CSI500 LHB events: {len(lhb_px)}, stocks={lhb_px['stock_code'].nunique()}")

# Group by sign of LHB net buy
lhb_px["buy_sig"] = lhb_px["龙虎榜净买额"] > 0
buy_5d = lhb_px[lhb_px["buy_sig"]]["fwd_5"]
sell_5d = lhb_px[~lhb_px["buy_sig"]]["fwd_5"]

# Also get Tushare's own post-5d return (上榜后5日 in %)
buy_t5 = lhb_px[lhb_px["buy_sig"]]["上榜后5日"] / 100  # convert from % to decimal
sell_t5 = lhb_px[~lhb_px["buy_sig"]]["上榜后5日"] / 100

print(f"\n  买入组(净买>0): {len(buy_5d)} 个事件  卖出组(净买<0): {len(sell_5d)} 个事件")
print(f"\n  —— LHB事件5日收益对比 (使用price数据计算的fwd_5) ——")
print(f"  {'组':<12} {'Sharpe':<8} {'年化%':<10} {'年Vol%':<9} {'MDD%':<9} {'Calmar':<7} {'胜率':<6} {'5日均值%':<9}")
print(f"  {'-'*64}")
# For event-based returns, annualization uses sqrt(N_events)
# But actually, events are not evenly spaced. A simpler approach:
# report raw 5-day return statistics without annualization for LHB
for label, series in [("买入组", buy_5d), ("卖出组", sell_5d), ("买入-卖出", buy_5d - sell_5d)]:
    s = series.dropna()
    if len(s) < 5: continue
    mn = s.mean()
    print(f"  {label:<12} {'':<8} {'':<10} {'':<9} {'':<9} {'':<7} {'':<6} {round(mn*100,3):<9}")

print(f"\n  —— LHB事件5日收益对比 (使用Tushare的上榜后5日) ——")
for label, series in [("买入组", buy_t5), ("卖出组", sell_t5)]:
    s = series.dropna()
    if len(s) < 5: continue
    mn = s.mean()
    med = s.median()
    pos = (s > 0).mean()
    print(f"  {label:<12} 平均={round(mn*100,2):>6}%  中位={round(med*100,2):>6}%  胜率={round(pos*100,1):>4}%")

# LHB Top Decile (in LHB-only events, not full universe)
lhb_px["lhb_decile"] = lhb_px.groupby("trade_date")["龙虎榜净买额"].rank(pct=True) * 10
lhb_px["lhb_decile"] = lhb_px["lhb_decile"].astype(int).clip(0, 9)
lhb_t10 = lhb_px[lhb_px["lhb_decile"] >= 9]  # top 10% of LHB events
lhb_b10 = lhb_px[lhb_px["lhb_decile"] <= 0]   # bottom 10%
print(f"\n  LHB事件内Top Decile(净买最高10%): {len(lhb_t10)} 事件, "
      f"5日均值={lhb_t10['上榜后5日'].mean():+.2f}%")
print(f"  LHB事件内Bottom Decile(净买最低10%): {len(lhb_b10)} 事件, "
      f"5日均值={lhb_b10['上榜后5日'].mean():+.2f}%")

# ═══ Step 4: CSI500 基准 ═══
bar("CSI500 等权基准 (非重叠5日持有)")
bm_r = pd.Series([bm.set_index("trade_date").loc[rd, "fwd_5"] for rd in rebal_dates if rd in bm.set_index("trade_date").index])
m = ann_5d(bm_r)
print_line(m)

# ═══ Summary ═══
bar("汇总")
mf_t9 = pd.Series([r - COST for r in g_rets[N_G-1]])
mf_m = ann_5d(mf_t9)
print(f"  MoneyFlow F15 D9(做多): ", end=""); print_line(mf_m)
print(f"  CSI500等权(基准):      ", end=""); print_line(ann_5d(bm_r))
print(f"  LHB买入组(事件均值):     {buy_5d.mean()*100:+.2f}% (5日)")
print(f"  LHB卖出组(事件均值):     {sell_5d.mean()*100:+.2f}% (5日)")
print(f"  LHB买入-卖出 spread:    {(buy_5d.mean()-sell_5d.mean())*100:+.2f}% (5日)")
print(f"\n  注: MF F15的年化基于{len(g_rets[N_G-1])}个非重叠5日持有期")
print(f"  LHB为事件研究, 5日收益为事件平均, 非时间序列")

SEP = "=" * 70
print(f"\n{SEP}")
print(f" 完成! v3.0")
print(f"{SEP}")
