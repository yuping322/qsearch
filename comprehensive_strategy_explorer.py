#!/usr/bin/env python3
"""
综合策略探索 v1.0 — 扩展四大赚钱逻辑，探索新策略方向

测试内容:
  1. F15 资金流 D9 (基准最佳单因子)
  2. REV5 短期反转 (动量互补)
  3. LHB龙虎榜事件策略
  4. F15 + REV5 双重排序组合
  5. F15 + AntiBeta 组合
  6. 行业资金流轮动
  7. 多信号复合策略
  8. 隔夜/日内切割 (新方向)

数据: 本地Tushare (CSI500, 2020-2025)
方法: 非重叠5日持有期, 0.15%成本, 正确年化
"""

import pandas as pd, numpy as np, time, warnings, os, json, math
from pathlib import Path
warnings.filterwarnings('ignore'); np.seterr(all='ignore')

ROOT = Path(__file__).resolve().parent
PS, PE = "2020-01-01", "2025-12-31"
HOLD, COST, N_G = 5, 0.0015, 10
N_PER_YEAR = 252 // HOLD  # 50 non-overlapping periods

# ─── Helpers ───

def lhb2sc(code):
    n = int(code)
    if (600000<=n<=609999) or (601000<=n<=605999) or (688000<=n<=689999) or (603000<=n<=603999):
        return f"sh.{code}"
    return f"sz.{code}"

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

def print_line(d, label=""):
    print(f"  {label:<28} {d.get('shp','?'):>7}  {d.get('ann','?'):>8}%  "
          f"{d.get('vol','?'):>7}%  {d.get('mdd','?'):>7}%  {d.get('cal','?'):>6}  "
          f"{d.get('wr','?'):>5}  [{d.get('n','?'):>4}期]")

def bar(t=""):
    print(f"\n{'='*70}")
    if t: print(f" {t}"); print(f"{'='*70}")

# ─── Step 1: Load Data ───
bar("Step 1: 加载数据")

print("Loading CSI500 universe...")
univ = sorted(l.strip() for l in open(ROOT/"data"/"universe"/"csi500_2026-06.txt") if l.strip())
uset = set(univ)
print(f"  Universe: {len(univ)} stocks")

print("Loading OHLCV prices...")
t0 = time.time()
parts = []
for c in univ:
    fp = ROOT/"data"/"stocks"/f"{c.replace('.','_')}.parquet"
    if not fp.exists(): continue
    try:
        d = pd.read_parquet(fp, columns=["trade_date","stock_code","close","open","high","low","volume"])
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
print(f"  {len(all_dates)} trading days, {len(rebal_dates)} rebalance dates")

# Benchmark
bm = px.groupby("trade_date")["fwd_5"].mean().reset_index()
bm.columns = ["trade_date","fwd_5"]

# ─── Step 2: Load MoneyFlow ───
bar("Step 2: 加载资金流数据")
t0 = time.time()
mp = []
for c in sorted(univ):
    fp = ROOT/"data"/"tushare"/"moneyflow"/f"{c.replace('.','_')}.parquet"
    if not fp.exists(): continue
    try:
        d = pd.read_parquet(fp, columns=["stock_code","trade_date","buy_lg_vol","sell_lg_vol",
                                          "buy_lg_amount","sell_lg_amount","net_mf_amount"])
        d = d[(d["trade_date"]>=PS) & (d["trade_date"]<=PE)]
        if len(d): mp.append(d)
    except: pass
mf = pd.concat(mp, ignore_index=True)
mf["trade_date"] = pd.to_datetime(mf["trade_date"])
tot = mf["buy_lg_vol"] + mf["sell_lg_vol"]
mf["f15"] = mf["buy_lg_vol"] / tot.replace(0, np.nan)
mf["buy_lg_ratio_amount"] = mf["buy_lg_amount"] / (mf["buy_lg_amount"] + mf["sell_lg_amount"]).replace(0, np.nan)
print(f"  {len(mf):,} records [{time.time()-t0:.1f}s]")

# ─── Step 3: Load LHB ───
bar("Step 3: 加载龙虎榜数据")
lhbf = ROOT/"data"/"tushare"/"lhb_detail"/"lhb_detail_full.parquet"
lhb = pd.read_parquet(lhbf)
lhb["上榜日"] = pd.to_datetime(lhb["上榜日"])
lhb = lhb[(lhb["上榜日"]>=PS) & (lhb["上榜日"]<=PE)].copy()
lhb["sc"] = lhb["代码"].apply(lhb2sc)
print(f"  LHB events: {len(lhb):,}")

# ─── Step 4: Load industry mapping ───
bar("Step 4: 加载行业映射")
with open(ROOT/"data"/"industry_map_v9.json") as f:
    ind_map = json.load(f)
# Map stock -> industry
stock_industry = {}
for code, info in ind_map.items():
    stock_industry[code] = info.get("industry", "Unknown")
print(f"  Industries mapped: {len(stock_industry)} stocks")

# ─── Step 5: Compute all factor signals on rebalance dates ───
bar("Step 5: 计算因子信号")

# For each stock, compute rolling factors
print("Computing daily returns and momentum factors...")
px_all = px.copy()
px_all = px_all.sort_values(["stock_code","trade_date"])
px_all["ret"] = px_all.groupby("stock_code")["close"].pct_change()

# Compute factors for all stocks/dates
# F1: 5-day momentum (past 5d return excluding today)
px_all["mom5"] = px_all.groupby("stock_code")["close"].transform(lambda x: x.pct_change(5))

# REV5: 5-day reversal = -mom5 (buy recent losers)
px_all["rev5"] = -px_all["mom5"]

# F10 AntiBeta: using volatility-based risk
px_all["vol20"] = px_all.groupby("stock_code")["ret"].transform(lambda x: x.rolling(20, min_periods=10).std())
# AntiBeta = low beta = high vol means high beta. We use -vol20 as proxy for low beta
# Actually better: AntiBeta = correlation with market * volatility. Use vol20 as proxy.
# Low volatility stocks tend to have low beta
px_all["anti_beta"] = -px_all["vol20"]

# F4 60-day low volatility
px_all["vol60"] = px_all.groupby("stock_code")["ret"].transform(lambda x: x.rolling(60, min_periods=30).std())
px_all["lv60"] = -px_all["vol60"]

# Daily dollar volume for liquidity filter
px_all["dollar_vol"] = px_all["close"] * px_all["volume"]

# Merge money flow
px_all = px_all.merge(mf[["trade_date","stock_code","f15","buy_lg_ratio_amount","net_mf_amount"]], 
                       on=["trade_date","stock_code"], how="left")

print(f"  Factor data: {len(px_all):,} rows")

# ─── Step 6: Run Strategy Backtests ───
bar("Step 6: 策略回测")

def group_rets(df, factor_col, n_g=N_G, ascending=False):
    """Non-overlapping group backtest. Returns dict of group->list of 5d returns."""
    g_rets = {d:[] for d in range(n_g)}
    for rd in rebal_dates:
        day = df[df["trade_date"]==rd].copy()
        if len(day) < 30: continue
        day = day.dropna(subset=[factor_col])
        if len(day) < 30: continue
        day["rk"] = day[factor_col].rank(pct=True)
        day["g"] = (day["rk"] * n_g).astype(int).clip(0, n_g-1)
        for g in range(n_g):
            sub = day[day["g"]==g]
            if len(sub):
                g_rets[g].append(sub["fwd_5"].mean())
    return g_rets

def dual_sort_rets(df, factor1, factor2, n_g=5):
    """
    Double-sort: first sort by factor1 into n_g groups,
    then within each group sort by factor2 into n_g groups.
    Returns the top-combo (top factor1 AND top factor2) - bottom-combo.
    """
    top_ret, bot_ret = [], []
    for rd in rebal_dates:
        day = df[df["trade_date"]==rd].copy()
        if len(day) < 50: continue
        day = day.dropna(subset=[factor1, factor2])
        if len(day) < 50: continue
        
        # Sort by factor1
        day["rk1"] = day[factor1].rank(pct=True)
        day["g1"] = (day["rk1"] * n_g).astype(int).clip(0, n_g-1)
        
        top_pool = day[day["g1"] >= n_g-1].copy()
        bot_pool = day[day["g1"] <= 0].copy()
        
        if len(top_pool) < 5 or len(bot_pool) < 5: continue
        
        # Within top pool, sort by factor2
        top_pool["rk2"] = top_pool[factor2].rank(pct=True)
        top_pool["g2"] = (top_pool["rk2"] * n_g).astype(int).clip(0, n_g-1)
        top_comb = top_pool[top_pool["g2"] >= n_g-1]
        
        bot_pool["rk2"] = bot_pool[factor2].rank(pct=True)
        bot_pool["g2"] = (bot_pool["rk2"] * n_g).astype(int).clip(0, n_g-1)
        bot_comb = bot_pool[bot_pool["g2"] <= 0]
        
        if len(top_comb) and len(bot_comb):
            top_ret.append(top_comb["fwd_5"].mean())
            bot_ret.append(bot_comb["fwd_5"].mean())
    
    if not top_ret: return {}, {}
    top_s = pd.Series(top_ret) - COST
    bot_s = pd.Series(bot_ret) - COST
    return ann_5d(top_s), ann_5d(bot_s)

# ─── 6.1 F15 资金流 D9 ───
bar("6.1 F15 资金流 (大单买入占比) D9")
px_mf = px_all.dropna(subset=["f15"]).copy()
f15_gr = group_rets(px_mf, "f15")
f15_d9 = pd.Series([r - COST for r in f15_gr[N_G-1]])
f15_d0 = pd.Series([r - COST for r in f15_gr[0]])
f15_ls = pd.Series([a-b-COST*2 for a,b in zip(f15_gr[N_G-1], f15_gr[0])])
print(f"  {'策略':<28} {'Sharpe':<7} {'年化%':<8} {'年Vol%':<7} {'MDD%':<7} {'Calmar':<6} {'胜率':<5} {'期数':<5}")
print(f"  {'-'*64}")
print_line(ann_5d(f15_d9), "F15 D9 (做多Top10%)")
print_line(ann_5d(f15_d0), "F15 D0 (做空Bottom10%)")
print_line(ann_5d(f15_ls), "F15 D9-D0 多空")

# ─── 6.2 REV5 短期反转 ───
bar("6.2 REV5 短期反转 (做多近5日跌幅最大)")

# Method 1: Pure REV5 on whole universe
px_rev = px_all.dropna(subset=["rev5"]).copy()
rev5_gr = group_rets(px_rev, "rev5")
rev5_d9 = pd.Series([r - COST for r in rev5_gr[N_G-1]])
rev5_d0 = pd.Series([r - COST for r in rev5_gr[0]])
print_line(ann_5d(rev5_d9), "REV5 D9 (做多跌幅最大)")
print_line(ann_5d(rev5_d0), "REV5 D0 (做多涨幅最大)")

# Method 2: REV5 + liquidity filter (only liquid stocks)
px_liq = px_all.dropna(subset=["rev5","dollar_vol"]).copy()
liq_thresh = px_liq.groupby("trade_date")["dollar_vol"].transform(lambda x: x.quantile(0.3))
px_liq = px_liq[px_liq["dollar_vol"] >= liq_thresh]
rev5_liq_gr = group_rets(px_liq, "rev5")
rev5_liq_d9 = pd.Series([r - COST for r in rev5_liq_gr[N_G-1]])
print_line(ann_5d(rev5_liq_d9), "REV5 D9 (流动性过滤)")

# ─── 6.3 LHB 龙虎榜事件 ───
bar("6.3 LHB 龙虎榜事件策略")

# Merge LHB events with price forward returns
lhb_px = px_all.merge(lhb.rename(columns={"上榜日":"trade_date","sc":"stock_code"}), 
                       on=["trade_date","stock_code"], how="inner")
lhb_px = lhb_px.drop_duplicates(subset=["trade_date","stock_code"])
print(f"  CSI500 LHB events: {len(lhb_px)}, unique stocks={lhb_px['stock_code'].nunique()}")

# LHB buy signal: net buy > 0
lhb_px["is_buy"] = lhb_px["龙虎榜净买额"] > 0
buy_ev = lhb_px[lhb_px["is_buy"]]["fwd_5"].dropna()
sell_ev = lhb_px[~lhb_px["is_buy"]]["fwd_5"].dropna()
print(f"  买入事件: {len(buy_ev)}, 卖出事件: {len(sell_ev)}")
print(f"  买入组5日均值: {buy_ev.mean()*100:+.2f}%")
print(f"  卖出组5日均值: {sell_ev.mean()*100:+.2f}%")

# Since LHB events are not equally spaced, we compute event-time metrics
# For comparison, also compute per-period average
# Group LHB events by rebalance date
lhb_px["rebal_group"] = lhb_px["trade_date"].apply(lambda x: all_dates[::HOLD])
# Actually just use trade_date directly
# Compute the average return for LHB buy events on each trade date
lhb_daily = lhb_px[lhb_px["is_buy"]].groupby("trade_date")["fwd_5"].mean()
print(f"  买入事件跨期数: {len(lhb_daily)}, 跨期均值: {lhb_daily.mean()*100:+.2f}%")

# LHB Top decile within events
lhb_px["lhb_decile"] = lhb_px.groupby("trade_date")["龙虎榜净买额"].rank(pct=True)
lhb_top = lhb_px[lhb_px["lhb_decile"] >= 0.9].copy()
lhb_bot = lhb_px[lhb_px["lhb_decile"] <= 0.1].copy()
print(f"  LHB Top 10%净买额事件: {len(lhb_top)}, 5日均值: {lhb_top['fwd_5'].mean()*100:+.2f}%")
print(f"  LHB Bottom 10%净买额事件: {len(lhb_bot)}, 5日均值: {lhb_bot['fwd_5'].mean()*100:+.2f}%")

# ─── 6.4 F15 + REV5 双重排序 ───
bar("6.4 F15 + REV5 双重排序组合")
# Idea: buy stocks where big money is buying AND price recently dropped
# (smart money buying the dip)
combo_top, combo_bot = dual_sort_rets(px_all, "f15", "rev5", n_g=5)
if combo_top:
    print_line(combo_top, "F15高 + REV5高 (双高组合)")
    print_line(combo_bot, "F15低 + REV5低 (双低组合)")
    # Long-short
    combo_ls_shp = combo_top.get("shp", 0) - combo_bot.get("shp", 0)
    print(f"  双高-双低 spread: {combo_ls_shp:+.3f}")

# ─── 6.5 F15 + AntiBeta 双重排序 ───
bar("6.5 F15 + AntiBeta 双重排序")
# Idea: buy stocks with high money flow AND low volatility (defensive momentum)
ab_top, ab_bot = dual_sort_rets(px_all, "f15", "anti_beta", n_g=5)
if ab_top:
    print_line(ab_top, "F15高 + AntiBeta高")
    print_line(ab_bot, "F15低 + AntiBeta低")

# ─── 6.6 行业资金流轮动 ───
bar("6.6 行业资金流轮动")
# Map each CSI500 stock to an industry
ind_codes = {}
for code in univ:
    if code in stock_industry:
        ind_codes[code] = stock_industry[code]
# Assign industry to px data
px_ind = px_all.copy()
px_ind["industry"] = px_ind["stock_code"].map(ind_codes)
px_ind = px_ind.dropna(subset=["industry", "f15"])

# On each rebalance date, compute industry-average money flow
# Rank industries, go long top industries
ind_rets = {d:[] for d in range(N_G)}
for rd in rebal_dates:
    day = px_ind[px_ind["trade_date"]==rd].copy()
    if len(day) < 30: continue
    # Compute industry average F15
    ind_mf = day.groupby("industry")["f15"].mean().reset_index()
    ind_mf.columns = ["industry", "ind_f15"]
    day = day.merge(ind_mf, on="industry")
    day["rk"] = day["ind_f15"].rank(pct=True)
    day["g"] = (day["rk"] * N_G).astype(int).clip(0, N_G-1)
    for g in range(N_G):
        sub = day[day["g"]==g]
        if len(sub):
            ind_rets[g].append(sub["fwd_5"].mean())

ind_d9 = pd.Series([r - COST for r in ind_rets[N_G-1]])
ind_d0 = pd.Series([r - COST for r in ind_rets[0]])
print_line(ann_5d(ind_d9), "行业轮动 D9 (资金流Top行业)")
print_line(ann_5d(ind_d0), "行业轮动 D0 (资金流Bottom行业)")

# ─── 6.7 F1 + F15 + AntiBeta 三因子等权 ───
bar("6.7 三因子等权复合信号")
# Combine signals: z-score each factor, average them
px_comp = px_all.dropna(subset=["f15","anti_beta","mom5"]).copy()
comp_rets = {d:[] for d in range(N_G)}
for rd in rebal_dates:
    day = px_comp[px_comp["trade_date"]==rd].copy()
    if len(day) < 30: continue
    # Z-score each factor
    for fac in ["f15", "anti_beta", "mom5"]:
        m, s = day[fac].mean(), day[fac].std()
        if s > 1e-10:
            day[fac+"_z"] = (day[fac] - m) / s
        else:
            day[fac+"_z"] = 0
    day["composite"] = (day["f15_z"] + day["anti_beta_z"] + day["mom5_z"]) / 3
    day["rk"] = day["composite"].rank(pct=True)
    day["g"] = (day["rk"] * N_G).astype(int).clip(0, N_G-1)
    for g in range(N_G):
        sub = day[day["g"]==g]
        if len(sub):
            comp_rets[g].append(sub["fwd_5"].mean())

comp_d9 = pd.Series([r - COST for r in comp_rets[N_G-1]])
comp_d0 = pd.Series([r - COST for r in comp_rets[0]])
print_line(ann_5d(comp_d9), "F15+AntiBeta+Mom5 等权复合 D9")
print_line(ann_5d(comp_d0), "F15+AntiBeta+Mom5 等权复合 D0")

# ─── 6.8 隔夜/日内收益分解 ───
bar("6.8 隔夜/日内收益分解 (开盘后买入策略)")
# Strategy: Instead of buying at close and holding 5 days,
# buy at open and hold 5 days (avoids overnight gap risk)
# We need open prices for this

# For each rebalance date, compute return assuming we buy at next day's open
# and sell at the open 5 days later
px_oo = px_all.copy()
px_oo = px_oo.sort_values(["stock_code","trade_date"])
# Next day's open return
px_oo["open_t1"] = px_oo.groupby("stock_code")["open"].shift(-1)
px_oo["open_t6"] = px_oo.groupby("stock_code")["open"].shift(-HOLD)
px_oo["fwd_5_open"] = px_oo["open_t6"] / px_oo["open_t1"] - 1
px_oo = px_oo.dropna(subset=["fwd_5_open"])

# Now test F15 using open-to-open returns
px_mf_oo = px_oo.dropna(subset=["f15"]).copy()
f15_oo_gr = {}
for rd in rebal_dates:
    day = px_mf_oo[px_mf_oo["trade_date"]==rd].copy()
    if len(day) < 30: continue
    day = day.dropna(subset=["f15"])
    if len(day) < 30: continue
    day["rk"] = day["f15"].rank(pct=True)
    day["g"] = (day["rk"] * N_G).astype(int).clip(0, N_G-1)
    for g in range(N_G):
        sub = day[day["g"]==g]
        if len(sub):
            f15_oo_gr.setdefault(g, []).append(sub["fwd_5_open"].mean())

if N_G-1 in f15_oo_gr:
    f15_oo_d9 = pd.Series([r - COST for r in f15_oo_gr[N_G-1]])
    print_line(ann_5d(f15_oo_d9), "F15 D9 (开盘到开盘, 避免隔夜)")

# Compare close-close vs open-open for baseline
print(f"\n  F15 D9 收盘-收盘年化: {ann_5d(f15_d9).get('ann','?')}%")
if N_G-1 in f15_oo_gr:
    print(f"  F15 D9 开盘-开盘年化: {ann_5d(f15_oo_d9).get('ann','?')}%")

# ─── 6.9 LHB事件 + F15 增强 ───
bar("6.9 LHB + F15 事件增强")
# Only buy LHB events when F15 is also high
lhb_f15 = lhb_px.dropna(subset=["f15"]).copy()
lhb_f15["lhb_f15_combo"] = lhb_f15["龙虎榜净买额"] * lhb_f15["f15"]
# Top quintile of combo signal
lhb_f15["combo_rank"] = lhb_f15.groupby("trade_date")["lhb_f15_combo"].rank(pct=True)
lhb_enhanced = lhb_f15[lhb_f15["combo_rank"] >= 0.8]
lhb_pure = lhb_f15[lhb_f15["is_buy"]]
print(f"  LHB+F15增强事件: {len(lhb_enhanced)}, 纯LHB买入: {len(lhb_pure)}")
print(f"  LHB+F15增强5日均值: {lhb_enhanced['fwd_5'].mean()*100:+.2f}%")
print(f"  LHB纯买入5日均值: {lhb_pure['fwd_5'].mean()*100:+.2f}%")

# ─── Step 7: Summary ───
bar("== 综合对比 ==")
header = f"  {'策略':<28} {'Sharpe':<7} {'年化%':<8} {'年Vol%':<7} {'MDD%':<7} {'Calmar':<6} {'胜率':<5} {'期数':<5}"
print(header)
print(f"  {'-'*64}")

results = {
    "CSI500 等权基准": ann_5d(pd.Series([bm.set_index("trade_date").loc[rd, "fwd_5"] for rd in rebal_dates if rd in bm.set_index("trade_date").index])),
    "F15 资金流 D9": ann_5d(f15_d9),
    "REV5 反转 D9": ann_5d(rev5_d9),
    "REV5 反转(流动性过滤)": ann_5d(rev5_liq_d9),
    "行业资金流轮动 D9": ann_5d(ind_d9),
    "三因子复合 D9": ann_5d(comp_d9),
}

for label, m in results.items():
    print_line(m, label)

# Additional note on LHB
print(f"\n  LHB龙虎榜买入事件: 5日平均 {buy_ev.mean()*100:+.2f}%")
print(f"  LHB+F15增强事件: 5日平均 {lhb_enhanced['fwd_5'].mean()*100:+.2f}%")

# ─── Factor correlation analysis ───
bar("附录: 因子相关性分析")
corr_data = []
for rd in rebal_dates:
    day = px_all[px_all["trade_date"]==rd].copy()
    if len(day) < 30: continue
    for fac in ["f15", "mom5", "rev5", "anti_beta", "lv60"]:
        day = day.dropna(subset=[fac])
    if len(day) < 30: continue
    corr_data.append(day[["f15","mom5","rev5","anti_beta","lv60"]].corr().values.flatten())

if corr_data:
    corr_mean = np.mean(corr_data, axis=0).reshape(5,5)
    labels = ["F15资金流","F1动量","REV5反转","AntiBeta","LV60低波"]
    print(f"  {'':<14}", end="")
    for l in labels:
        print(f" {l:<10}", end="")
    print()
    for i, l in enumerate(labels):
        print(f"  {l:<14}", end="")
        for j in range(5):
            print(f" {corr_mean[i,j]:>+8.3f} ", end="")
        print()

print(f"\n{'='*70}")
print(f" 完成! 策略探索v1.0")
print(f"{'='*70}")
