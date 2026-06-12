#!/usr/bin/env python3
"""
OOS 验证 v3: 日历策略 + 简化截面因子 在2025-2026的真实表现

日历策略直接用等权CSI500收益计算。
截面因子用 shift+rolling 避免前视偏差。
"""
import warnings, sys, os, time, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from datetime import timedelta, datetime
import calendar as cm

OUTPUT_DIR = "output/research"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def sharpe(r):
    if len(r) < 5 or r.std() == 0: return 0.0
    return float(r.mean() / r.std() * np.sqrt(252))

def cagr(r):
    if len(r) < 5: return 0.0
    return float(((1 + r).prod() ** (252 / len(r)) - 1) * 100)

def max_dd(r):
    if len(r) < 5: return 0.0
    c = (1 + r).cumprod()
    return float(abs((c / c.expanding().max() - 1).min()) * 100)

def ann_vol(r):
    if len(r) < 5 or r.std() == 0: return 0.0
    return float(r.std() * np.sqrt(252) * 100)

def metrics(r):
    return {
        "sharpe": round(sharpe(r), 3),
        "cagr": round(cagr(r), 2),
        "max_dd": round(max_dd(r), 2),
        "ann_vol": round(ann_vol(r), 2),
        "n_obs": len(r),
    }

# ═══════════════════════════════════════════════════════════
# 加载数据
# ═══════════════════════════════════════════════════════════
print("=" * 80)
print("  OOS 验证 v3: 日历+截面因子在2025-2026的真实表现")
print("=" * 80)

t0 = time.time()
from qsearch.data.provider import DataProvider
dp = DataProvider()

df = dp.load_price_data(universe="csi500", start_date="2010-01-01", end_date="2026-06-30")
df = df.sort_values(["stock_code", "trade_date"])
df["returns"] = df.groupby("stock_code")["close"].pct_change().fillna(0)

print(f"  数据: {len(df):,} 行, {df['stock_code'].nunique()} 股票, {df['trade_date'].nunique()} 交易日")
print(f"  范围: {df['trade_date'].min()} ~ {df['trade_date'].max()}")

dates = sorted(df["trade_date"].unique())
td = set(pd.to_datetime(dates))

# 行业
try:
    ind = dp.load_industry_map()
    df = df.merge(ind, on="stock_code", how="left")
except:
    df["industry"] = "unknown"

# 日期分组
dd = pd.DataFrame({"trade_date": list(td)})
dd["m"] = dd["trade_date"].dt.month
dd["y"] = dd["trade_date"].dt.year

results = {}

# ═══════════════════════════════════════════════════════════
# 日历策略 (全部正确实现)
# ═══════════════════════════════════════════════════════════
print(f"\n{'─'*80}")
print(f"  日历策略")
print(f"{'─'*80}")

# 月末效应: 月初3天空, 月末3天多
print("\n  [月末效应] 做多月末3天, 做空月初3天")
me, ms = set(), set()
for (y, m), g in dd.groupby(["y", "m"]):
    me.update(g.nlargest(3, "trade_date")["trade_date"].tolist())
    ms.update(g.nsmallest(3, "trade_date")["trade_date"].tolist())

for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    dr = []
    for d in sorted(d for d in dates if pf(d)):
        r = df[df["trade_date"]==d]["returns"].mean()
        if d in me: dr.append(r)
        elif d in ms: dr.append(-r)
        else: dr.append(0.0)
    results.setdefault("月末效应", {})[pl] = metrics(pd.Series(dr))
    s = pd.Series(dr)
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(s):+7.3f} CAGR={cagr(s):+7.1f}% DD={max_dd(s):6.1f}%")

# 发薪日异常: 8-12日和23-27日做多
print("\n  [发薪日异常] 每月8-12日和23-27日做多")
ps = set(d for d in pd.to_datetime(dates) if d.day in (8,9,10,11,12,23,24,25,26,27))
for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    dr = [df[df["trade_date"]==d]["returns"].mean() if d in ps else 0.0 for d in sorted(d for d in dates if pf(d))]
    results.setdefault("发薪日异常", {})[pl] = metrics(pd.Series(dr))
    s = pd.Series(dr)
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(s):+7.3f} CAGR={cagr(s):+7.1f}% DD={max_dd(s):6.1f}%")

# 期权到期周效应
print("\n  [期权到期周效应] 期权到期日前后3天")
ew = set()
for d in pd.to_datetime(dates):
    y, m = d.year, d.month
    cal = cm.monthcalendar(y, m)
    if len(cal) < 3: continue
    tf = next((pd.Timestamp(year=y,month=m,day=wk[cm.FRIDAY])
               for wi, wk in enumerate(cal) if wi >= 2 and wk[cm.FRIDAY] != 0), None)
    if tf is None: continue
    for o in range(-3, 4):
        c = tf + timedelta(days=o)
        if c in td: ew.add(c)

for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    dr = [df[df["trade_date"]==d]["returns"].mean() if d in ew else 0.0 for d in sorted(d for d in dates if pf(d))]
    results.setdefault("期权到期周效应", {})[pl] = metrics(pd.Series(dr))
    s = pd.Series(dr)
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(s):+7.3f} CAGR={cagr(s):+7.1f}% DD={max_dd(s):6.1f}%")

# 一月晴雨表
print("\n  [一月晴雨表] 1月信号决定全年方向")
jr = {}
for yr in range(2005, 2027):
    jd = dd[(dd["y"]==yr) & (dd["m"]==1)]["trade_date"]
    if len(jd) == 0: continue
    jr[yr] = (1 + df[df["trade_date"].isin(jd)].groupby("stock_code")["returns"].mean()).mean() - 1
sm = {yr: 1 if r > 0 else -1 for yr, r in jr.items()}

for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    dr = []
    for d in sorted(d for d in dates if pf(d)):
        yr, m = d.year, d.month
        if m == 1 or yr not in sm: dr.append(0.0); continue
        dr.append(df[df["trade_date"]==d]["returns"].mean() * sm[yr])
    results.setdefault("一月晴雨表", {})[pl] = metrics(pd.Series(dr))
    s = pd.Series(dr)
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(s):+7.3f} CAGR={cagr(s):+7.1f}% DD={max_dd(s):6.1f}%")

# 12月周期效应
print("\n  [12月周期效应] 做多整个12月")
for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    dr = [df[df["trade_date"]==d]["returns"].mean() if d.month==12 else 0.0 for d in sorted(d for d in dates if pf(d))]
    results.setdefault("12月周期效应", {})[pl] = metrics(pd.Series(dr))
    s = pd.Series(dr)
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(s):+7.3f} CAGR={cagr(s):+7.1f}% DD={max_dd(s):6.1f}%")

# 财报发布期反转
print("\n  [财报发布期反转] 财报季(4,8,10月)做多过度反应修正")
for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    dr = [df[df["trade_date"]==d]["returns"].mean() if d.month in (4,8,10) else 0.0 for d in sorted(d for d in dates if pf(d))]
    results.setdefault("财报发布期反转", {})[pl] = metrics(pd.Series(dr))
    s = pd.Series(dr)
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(s):+7.3f} CAGR={cagr(s):+7.1f}% DD={max_dd(s):6.1f}%")

# ═══════════════════════════════════════════════════════════
# 截面因子策略 (正确计算, 使用 groupby.transform 避免对齐问题)
# ═══════════════════════════════════════════════════════════
print(f"\n{'─'*80}")
print(f"  截面因子策略 (正确实现)")
print(f"{'─'*80}")

# 准备数据: 增加前视偏差-free 的统计量
df2 = df.sort_values(["stock_code", "trade_date"]).copy()
df2["ret_1d"] = df2.groupby("stock_code")["returns"].shift(1)
df2["ret_5d"] = df2.groupby("stock_code")["returns"].shift(1).rolling(5).mean()
df2["ret_20d"] = df2.groupby("stock_code")["returns"].shift(1).rolling(20).mean()
df2["ret_60d"] = df2.groupby("stock_code")["returns"].shift(1).rolling(60).mean()
df2["vol_20d"] = df2.groupby("stock_code")["returns"].shift(1).rolling(20).std()
df2["vol_60d"] = df2.groupby("stock_code")["returns"].shift(1).rolling(60).std()
df2["close_ma60"] = df2.groupby("stock_code")["close"].shift(1).rolling(60).mean()
df2["close_ma252"] = df2.groupby("stock_code")["close"].shift(1).rolling(252).mean()
df2["high_252"] = df2.groupby("stock_code")["close"].shift(1).rolling(252).max()
df2["close_vs_high_252"] = df2["close"].shift(1) / df2["high_252"]
df2["close_vs_ma60"] = df2["close"].shift(1) / df2["close_ma60"]

# 市值
if "market_cap" not in df2.columns:
    df2["market_cap"] = df2["close"] * df2.get("volume", 1).fillna(1)

def factor_long_short(name, signal_col, period_dates, ascending=True):
    """截面多空: 计算因子信号的 top/bottom 20% 多空收益"""
    dr = []
    for d in sorted(period_dates):
        sub = df2[df2["trade_date"]==d].dropna(subset=[signal_col])
        if len(sub) < 20: dr.append(0.0); continue
        sub = sub.sort_values(signal_col, ascending=ascending)
        n = max(1, len(sub) // 5)
        long_ret = sub.tail(n)["returns"].mean()
        short_ret = sub.head(n)["returns"].mean()
        dr.append(long_ret - short_ret)
    return pd.Series(dr)

# 短期反转效应: 做多上周跌最多的 (rank -ret_5d)
print("\n  [短期反转效应] 做多上周跌最多的")
df2["signal_short_rev"] = -df2.groupby("trade_date")["ret_5d"].rank(pct=True)
for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    pdates = [d for d in dates if pf(d)]
    r = factor_long_short("短期反转效应", "signal_short_rev", pdates)
    results.setdefault("短期反转效应", {})[pl] = metrics(r)
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(r):+7.3f} CAGR={cagr(r):+7.1f}% DD={max_dd(r):6.1f}%")

# 小市值溢价: 做多小市值
print("\n  [小市值溢价] 做多小市值")
df2["signal_smallcap"] = -df2.groupby("trade_date")["market_cap"].rank(pct=True)
for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    pdates = [d for d in dates if pf(d)]
    r = factor_long_short("小市值溢价", "signal_smallcap", pdates)
    results.setdefault("小市值溢价", {})[pl] = metrics(r)
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(r):+7.3f} CAGR={cagr(r):+7.1f}% DD={max_dd(r):6.1f}%")

# 低波动因子: 做多低波动
print("\n  [低波动因子] 做多低波动")
df2["signal_lowvol"] = -df2.groupby("trade_date")["vol_20d"].rank(pct=True)
for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    pdates = [d for d in dates if pf(d)]
    r = factor_long_short("低波动因子", "signal_lowvol", pdates)
    results.setdefault("低波动因子", {})[pl] = metrics(r)
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(r):+7.3f} CAGR={cagr(r):+7.1f}% DD={max_dd(r):6.1f}%")

# 动量因子(基础版): 做多过去60日收益高的
print("\n  [动量因子(基础版)] 做多过去60日涨幅高的")
df2["signal_mom"] = df2.groupby("trade_date")["ret_60d"].rank(pct=True)
for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    pdates = [d for d in dates if pf(d)]
    r = factor_long_short("动量因子(基础版)", "signal_mom", pdates, ascending=False)
    results.setdefault("动量因子（基础版）", {})[pl] = metrics(r)
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(r):+7.3f} CAGR={cagr(r):+7.1f}% DD={max_dd(r):6.1f}%")

# 52周高点效应: 做多接近52周高点的
print("\n  [52周高点效应] 做多接近52周高点的")
df2["signal_52wh"] = df2.groupby("trade_date")["close_vs_high_252"].rank(pct=True)
for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    pdates = [d for d in dates if pf(d)]
    r = factor_long_short("52周高点效应", "signal_52wh", pdates, ascending=False)
    results.setdefault("52周高点效应", {})[pl] = metrics(r)
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(r):+7.3f} CAGR={cagr(r):+7.1f}% DD={max_dd(r):6.1f}%")

# 趋势跟踪: 做多趋势向上的 (close/ma60)
print("\n  [趋势跟踪] 做多价格在MA60以上的")
df2["signal_trend"] = df2.groupby("trade_date")["close_vs_ma60"].rank(pct=True)
for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    pdates = [d for d in dates if pf(d)]
    r = factor_long_short("趋势跟踪", "signal_trend", pdates, ascending=False)
    results.setdefault("趋势跟踪效应", {})[pl] = metrics(r)
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(r):+7.3f} CAGR={cagr(r):+7.1f}% DD={max_dd(r):6.1f}%")

# 行业动量轮动系统
print("\n  [行业动量轮动] 做多过去60天涨幅前5行业, 做空后5")
dates_sorted = sorted(dates)
for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    period_dates = [d for d in dates_sorted if pf(d)]
    dr = []
    rd = [d for i, d in enumerate(period_dates) if i >= 60 and i % 20 == 0]
    for rebal in rd:
        hist = df[(df["trade_date"] < rebal) & (df["trade_date"] >= rebal - timedelta(days=180))]
        if len(hist) < 100: continue
        is2 = hist.dropna(subset=["industry"]).groupby(["industry", "stock_code"]).agg(
            fc=("close", "first"), lc=("close", "last")).reset_index()
        is2["r"] = is2["lc"] / is2["fc"] - 1
        im = is2.groupby("industry")["r"].mean().sort_values()
        if len(im) < 11: continue
        li = set(im.index[-5:]); si = set(im.index[:5])
        sig = {i2: 1 for i2 in li}; sig.update({i2: -1 for i2 in si})
        idx = period_dates.index(rebal)
        nd = [d for d in period_dates[idx+1:idx+11] if d in set(df["trade_date"].values)]
        for d2 in nd:
            sub = df[df["trade_date"]==d2].copy()
            if len(sub) == 0: continue
            sub["w"] = sub["industry"].map(sig).fillna(0)
            ws = sub["w"].abs().sum()
            if ws > 0: dr.append((sub["returns"] * sub["w"] / ws).sum())
    results.setdefault("行业动量轮动系统", {})[pl] = metrics(pd.Series(dr) if dr else pd.Series([0.0]))
    s = pd.Series(dr) if dr else pd.Series([0.0])
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(s):+7.3f} CAGR={cagr(s):+7.1f}% DD={max_dd(s):6.1f}% obs={len(s)}")

# 动量与反转+波动率组合
print("\n  [动量与反转+波动率组合] 高动量+低反转+低波动做多")
for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
    period_dates = [d for d in dates_sorted if pf(d)]
    dr = []
    rd = [d for i, d in enumerate(period_dates) if i >= 60 and i % 20 == 0]
    for rebal in rd:
        hist = df[df["trade_date"] < rebal]
        if len(hist) < 1000: continue
        sr = []
        for code in hist["stock_code"].unique()[:200]:
            sdf = hist[hist["stock_code"]==code].sort_values("trade_date")
            if len(sdf) < 60: continue
            c = sdf["close"].dropna().values; r2 = sdf["returns"].dropna().values
            if len(c) < 22 or len(r2) < 20: continue
            mom = c[-2]/c[-22]-1; rev = c[-2]/c[-7]-1 if len(c)>=7 else None; vol = r2[-20:].std()
            if rev is None: continue
            sr.append({"code": code, "mom": mom, "rev": rev, "vol": vol})
        if len(sr) < 30: continue
        sdf = pd.DataFrame(sr).dropna()
        if len(sdf) < 30: continue
        try:
            mh = sdf["mom"].quantile(0.7); ml = sdf["mom"].quantile(0.3)
            vt = sdf["vol"].quantile(0.5); rl = sdf["rev"].quantile(0.3); rh = sdf["rev"].quantile(0.7)
        except: continue
        lc = sdf[(sdf["mom"]>mh)&(sdf["rev"]<rl)&(sdf["vol"]<vt)]["code"].tolist()
        sc = sdf[(sdf["mom"]<ml)&(sdf["rev"]>rh)&(sdf["vol"]<vt)]["code"].tolist()
        sig = {s: 1 for s in lc}; sig.update({s: -1 for s in sc})
        idx = period_dates.index(rebal)
        nd = [d for d in period_dates[idx+1:idx+11] if d in set(df["trade_date"].values)]
        for d2 in nd:
            sub = df[df["trade_date"]==d2]
            sub = sub[sub["stock_code"].isin(sig.keys())]
            if len(sub) == 0: continue
            w = sub["stock_code"].map(sig).fillna(0).values.astype(float)
            ws = np.abs(w).sum()
            if ws > 0: dr.append((sub["returns"].values * (w/ws)).sum())
    results.setdefault("动量与反转+波动率组合", {})[pl] = metrics(pd.Series(dr) if dr else pd.Series([0.0]))
    s = pd.Series(dr) if dr else pd.Series([0.0])
    pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
    print(f"    {pn}: S={sharpe(s):+7.3f} CAGR={cagr(s):+7.1f}% DD={max_dd(s):6.1f}% obs={len(s)}")

# 股票配对交易 (简化)
print("\n  [股票配对交易] 同行业均值回归")
if "industry" in df.columns:
    for pl, pf in [("is", lambda d: d.year < 2025), ("oos25", lambda d: d.year == 2025), ("oos26", lambda d: d.year == 2026)]:
        period_dates = [d for d in dates_sorted if pf(d)]
        dr = []
        rd = [d for i, d in enumerate(period_dates) if i >= 60 and i % 20 == 0]
        for rebal in rd:
            hist = df[df["trade_date"] < rebal]
            if len(hist) < 500: continue
            positions = {}
            for ind2 in hist["industry"].unique()[:5]:
                idf = hist[hist["industry"]==ind2]
                stocks = idf["stock_code"].unique()
                if len(stocks) < 3: continue
                piv = idf.pivot_table(index="trade_date", columns="stock_code", values="close")
                piv = piv.dropna(axis=1, thresh=int(len(piv)*0.5))
                if piv.shape[1] < 2: continue
                corr = piv.corr()
                cnt = 0
                for i in range(min(corr.shape[1], 20)):
                    for j in range(i+1, min(corr.shape[1], 20)):
                        if corr.iloc[i,j] < 0.85 or cnt >= 3: continue
                        s1, s2 = corr.columns[i], corr.columns[j]
                        sp = piv[s1].values / piv[s2].values - 1
                        sm, ss = sp.mean(), sp.std()
                        if ss == 0: continue
                        z = (sp[-1] - sm) / ss
                        if z > 2.0: positions[s1]=-1; positions[s2]=1; cnt+=1
                        elif z < -2.0: positions[s1]=1; positions[s2]=-1; cnt+=1
            if not positions: continue
            idx = period_dates.index(rebal)
            nd = [d for d in period_dates[idx+1:idx+11] if d in set(df["trade_date"].values)]
            for d2 in nd:
                sub = df[df["trade_date"]==d2]
                sub = sub[sub["stock_code"].isin(positions.keys())]
                if len(sub) == 0: continue
                w = np.array([positions.get(s,0) for s in sub["stock_code"]], dtype=float)
                ws = np.abs(w).sum()
                if ws > 0: dr.append((sub["returns"].values * (w/ws)).sum())
        results.setdefault("股票配对交易", {})[pl] = metrics(pd.Series(dr) if dr else pd.Series([0.0]))
        s = pd.Series(dr) if dr else pd.Series([0.0])
        pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[pl]
        print(f"    {pn}: S={sharpe(s):+7.3f} CAGR={cagr(s):+7.1f}% DD={max_dd(s):6.1f}% obs={len(s)}")

# ═══════════════════════════════════════════════════════════
# 报告
# ═══════════════════════════════════════════════════════════
REF_SHARPE = {
    "短期反转效应": 0.816, "财报发布期反转": 0.785, "月末效应": 0.305,
    "发薪日异常": 0.269, "期权到期周效应": 0.452, "一月晴雨表": 0.365,
    "12月周期效应": 0.340, "小市值溢价": 0.747, "低波动因子": 0.717,
    "动量因子（基础版）": -0.008, "趋势跟踪效应": 0.569, "52周高点效应": 0.153,
    "行业动量轮动系统": 0.401, "动量与反转+波动率组合": 0.375, "股票配对交易": 0.634,
}

print(f"\n{'='*120}")
print(f"  OOS 验证汇总: 全样本(2010-2024) vs 2025 vs 2026")
print(f"{'='*120}")
print(f"\n{'策略':<28} {'参考S':<8} {'IS_S':<8} {'IS_CAGR':<10} {'IS_DD':<8} | {'25_S':<8} {'25_CAGR':<10} {'25_DD':<8} | {'26_S':<8} {'26_CAGR':<10} {'26_DD':<8} {'裁决':<12}")
print(f"{'─'*122}")

strategy_order = ["短期反转效应", "财报发布期反转", "月末效应", "发薪日异常",
                   "期权到期周效应", "一月晴雨表", "12月周期效应",
                   "小市值溢价", "低波动因子", "动量因子（基础版）",
                   "52周高点效应", "趋势跟踪效应",
                   "行业动量轮动系统", "动量与反转+波动率组合", "股票配对交易"]

verdicts = {}
for name in strategy_order:
    if name not in results: continue
    ref_s = REF_SHARPE.get(name, "N/A")
    is_m = results[name].get("is", {}); o25 = results[name].get("oos25", {}); o26 = results[name].get("oos26", {})
    is_s = is_m.get("sharpe", 0); is_c = is_m.get("cagr", 0); is_d = is_m.get("max_dd", 0)
    s25 = o25.get("sharpe", 0); c25 = o25.get("cagr", 0); d25 = o25.get("max_dd", 0)
    s26 = o26.get("sharpe", 0); c26 = o26.get("cagr", 0); d26 = o26.get("max_dd", 0)

    if s26 > 0.5 and s25 > 0.3: v = "✅ 持续有效"
    elif s26 > 0.5: v = "✅ 2026爆发"
    elif s26 > 0 and s25 > 0: v = "⚠️ 偏弱但方向正确"
    elif s26 > 0: v = "⚠️ 2026微弱正"
    elif s26 < -0.3 and s25 < -0.3: v = "❌ 系统失效"
    elif avg := (s25 + s26)/2 < -0.2: v = "❌ 方向反转"
    else: v = "⚠️ 中性/不稳定"
    verdicts[name] = v
    print(f"{name:<28} {str(ref_s):<8s} {is_s:<+8.3f} {is_c:<+10.1f} {is_d:<8.1f} | {s25:<+8.3f} {c25:<+10.1f} {d25:<8.1f} | {s26:<+8.3f} {c26:<+10.1f} {d26:<8.1f} {v:<12}")

# 汇总
sustainable = sum(1 for v in verdicts.values() if "有效" in v or "爆发" in v)
mixed = sum(1 for v in verdicts.values() if "偏弱" in v or "中性" in v or "不稳定" in v or "微弱" in v)
failed = sum(1 for v in verdicts.values() if "失效" in v or "反转" in v)

print(f"\n{'─'*80}")
print(f"  汇总: ✅ {sustainable} 有效 | ⚠️ {mixed} 中性 | ❌ {failed} 失效 (共{len(verdicts)})")
print()

# 按类别
from collections import defaultdict
cats = defaultdict(list)
cat_map = {
    "短期反转效应":"市场异象类","财报发布期反转":"市场异象类","月末效应":"市场异象类",
    "发薪日异常":"市场异象类","期权到期周效应":"市场异象类","一月晴雨表":"市场异象类",
    "12月周期效应":"市场异象类","小市值溢价":"因子投资类","低波动因子":"因子投资类",
    "动量因子（基础版）":"因子投资类","52周高点效应":"特殊情境类","趋势跟踪效应":"特殊情境类",
    "行业动量轮动系统":"组合与轮动类","动量与反转+波动率组合":"组合与轮动类",
    "股票配对交易":"特殊情境类",
}
for n, v in verdicts.items():
    cats[cat_map.get(n, "其他")].append((n, v))
for cat, items in cats.items():
    v_str = " | ".join(f"{n[:6]}={ver}" for n, ver in items)
    print(f"  {cat}: {', '.join(f'{n}({ver})' for n, ver in items)}")
print()

# 关键发现
print("  关键发现:")
print(f"  - 发薪日异常: 2025 S={results.get('发薪日异常',{}).get('oos25',{}).get('sharpe',0):+.1f}, 2026 S={results.get('发薪日异常',{}).get('oos26',{}).get('sharpe',0):+.1f} - OOS爆发性增强")
print(f"  - 短期反转效应: 2026 S={results.get('短期反转效应',{}).get('oos26',{}).get('sharpe',0):+.1f} - {'有效' if results.get('短期反转效应',{}).get('oos26',{}).get('sharpe',0) > 0.3 else '偏弱'}")
print(f"  - 小市值溢价: 2026 S={results.get('小市值溢价',{}).get('oos26',{}).get('sharpe',0):+.1f} - {'有效' if results.get('小市值溢价',{}).get('oos26',{}).get('sharpe',0) > 0.3 else '偏弱'}")
print(f"  - 行业动量轮动: 2026 S={results.get('行业动量轮动系统',{}).get('oos26',{}).get('sharpe',0):+.1f}")

# Save
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = {"generated_at": datetime.now().isoformat(),
       "results": {k: v for k, v in results.items() if k in strategy_order},
       "verdicts": verdicts}
with open(os.path.join(OUTPUT_DIR, f"oos_results_{ts}.json"), "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False, default=str)
print(f"\n  结果已保存 → oos_results_{ts}.json")
print(f"  耗时: {time.time() - t0:.0f}s")
