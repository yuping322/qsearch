#!/usr/bin/env python3
"""
IC时序、回撤、收益深度分析
==========================
分析因子IC的时序稳定性、回撤分布、月度收益特征。
"""
import sys, os, json, time, warnings
from datetime import datetime
from collections import defaultdict
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

OUTPUT_DIR = "output/research"
os.makedirs(OUTPUT_DIR, exist_ok=True)
t0 = time.time()

PRERANKED = {"pe_inv","pb_inv","ps_inv","ac_value_pb","ac_fscore",
             "turnover_reverse","sell_reverse","neg_buy_lg_vol","market_cap"}
INVALID = {"ac_earnings_mom"}

print("="*72)
print("  IC时序 & 回撤 & 收益深度分析")
print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
print("="*72)

from qsearch.data.provider import DataProvider
dp = DataProvider()

# ═══ 1. 计算每日IC + 策略收益时序 ═══
analysis = {}

for uni in ["csi500","hs300","csi1000","csi2000"]:
    print(f"\n── {uni} ────────────────────────")
    
    # 加载因子 + 价格
    fdf = pd.read_parquet(f"output/research/factor_data/{uni}_factors_5y.parquet")
    fdf["trade_date"] = pd.to_datetime(fdf["trade_date"])
    
    p = dp.load_price_data(universe=uni, start_date="2020-07-01", end_date="2026-06-30")
    p["trade_date"] = pd.to_datetime(p["trade_date"])
    p = p.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    p["returns"] = p.groupby("stock_code")["close"].pct_change().fillna(0)
    p["fwd_1"] = p.groupby("stock_code")["returns"].shift(-1).fillna(0)
    p["fwd_5"] = p.groupby("stock_code")["close"].pct_change(5).shift(-5).fillna(0)
    p["fwd_20"] = p.groupby("stock_code")["close"].pct_change(20).shift(-20).fillna(0)
    
    merged = fdf.merge(p[["trade_date","stock_code","fwd_1","fwd_5","fwd_20"]],
                       on=["trade_date","stock_code"], how="inner")
    merged["year"] = merged["trade_date"].dt.year
    merged["month"] = merged["trade_date"].dt.to_period("M")
    
    factor_cols = [c for c in merged.columns if c not in ("trade_date","stock_code","universe",
                   "fwd_1","fwd_5","fwd_20","returns","year","month")]
    factor_cols = [c for c in factor_cols if c not in INVALID]
    
    d26 = merged[merged["trade_date"].dt.year == 2026].copy()
    dates = sorted(d26["trade_date"].unique())
    
    # ── 1a. 逐日IC时序 (所有因子 × fwd5) ──
    daily_ic = {}
    for fn in factor_cols:
        ics, ds = [], []
        for d in dates:
            day = d26[d26["trade_date"]==d]
            if len(day) < 20: continue
            vals = day[fn].fillna(day[fn].median() if day[fn].notna().sum()>0 else 0.5)
            signal = vals if fn in PRERANKED else vals.rank(pct=True)
            rets = day["fwd_5"]
            valid = signal.notna() & rets.notna()
            if valid.sum() < 20: continue
            sr = signal[valid].rank(); fr = rets[valid].rank()
            if sr.std()==0 or fr.std()==0: continue
            c = sr.corr(fr)
            if not np.isnan(c):
                ics.append(float(c)); ds.append(d)
        if len(ics) >= 20:
            daily_ic[fn] = {"dates": [str(dd.date()) for dd in ds], "ics": ics}
    
    # 策略构建（沿用v3策略定义）
    strategy_factors = None
    with open("output/research/factor_2026_fixed_v3_results.json") as f:
        v3 = json.load(f)
    s = v3["strategies"].get(uni)
    if s:
        strategy_factors = list(s["factors"].keys())
    
    # ── 1b. 回测逐日收益时序 (重新跑一遍) ──
    bt_dates, bt_rets_sel, bt_rets_ew = [], [], []
    prev_sel, prev_ew = set(), set()
    weights_sel, weights_ew = {}, {}
    rb_set = set(dates[::5])
    
    for d in dates:
        day = d26[d26["trade_date"]==d]
        if len(day) < 50:
            bt_dates.append(d); bt_rets_sel.append(0.0); bt_rets_ew.append(0.0)
            continue
        
        # 等权策略 (signals are the same)
        combo = pd.Series(0.0, index=day.index)
        n_ok = 0
        if strategy_factors:
            for fn in strategy_factors:
                if fn not in day.columns: continue
                v = day[fn].fillna(0.5)
                sig = v if fn in PRERANKED else v.rank(pct=True)
                combo += sig
                n_ok += 1
        if n_ok == 0:
            bt_dates.append(d); bt_rets_sel.append(0.0); bt_rets_ew.append(0.0)
            continue
        
        if d in rb_set:
            n_sel = max(1, int(len(day)*0.10))
            sel = set(day.loc[combo.nlargest(n_sel).index, "stock_code"])
            turnover_sel = len(sel-prev_sel)/max(n_sel,1)
            cost_sel = turnover_sel * 0.0015
            weights_sel = {c:1.0/n_sel for c in sel}
            prev_sel = sel
            
            # equal weight all (no selection)
            ew = set(day["stock_code"])
            turnover_ew = 0.0
            if prev_ew:
                turnover_ew = len(ew-prev_ew)/len(ew)
            cost_ew = turnover_ew * 0.0015
            weights_ew = {c:1.0/len(ew) for c in ew}
            prev_ew = ew
        else:
            cost_sel, cost_ew = 0.0, 0.0
        
        dr = day.set_index("stock_code")["fwd_1"]
        r_sel = sum(w*dr.get(c,0) for c,w in weights_sel.items()) - cost_sel if weights_sel else 0.0
        r_ew = sum(w*dr.get(c,0) for c,w in weights_ew.items()) - cost_ew if weights_ew else 0.0
        
        bt_dates.append(d); bt_rets_sel.append(r_sel); bt_rets_ew.append(r_ew)
    
    # ── 1c. 月度收益统计 ──
    bt_series = pd.Series(bt_rets_sel, index=pd.DatetimeIndex(bt_dates))
    monthly_rets = bt_series.groupby(bt_series.index.to_period("M")).apply(lambda x: (1+x).prod()-1)
    monthly_ew = pd.Series(bt_rets_ew, index=pd.DatetimeIndex(bt_dates))
    
    # 累计曲线
    cum_sel = (1+bt_series).cumprod()
    cum_ew = (1+pd.Series(bt_rets_ew, index=pd.DatetimeIndex(bt_dates))).cumprod()
    
    # 最大回撤
    rolling_max = cum_sel.expanding().max()
    drawdown = cum_sel / rolling_max - 1
    
    # ── 报告 ──
    print(f"  IC有效因子数: {len(daily_ic)}")
    
    # Top因子IC时序分析
    if strategy_factors:
        # 找最好的因子
        ic_means = [(fn, np.mean(daily_ic[fn]["ics"])) for fn in daily_ic if fn in strategy_factors]
        ic_means.sort(key=lambda x: -abs(x[1]))
        
        for fn, icm in ic_means[:3]:
            ics = daily_ic[fn]["ics"]
            ia = np.array(ics)
            cum_ic = np.cumsum(ia)
            # 滚动IC
            window = 20
            rolling = pd.Series(ia).rolling(window).mean()
            rolling_std = pd.Series(ia).rolling(window).std()
            rolling_ir = rolling / rolling_std.clip(lower=0.01)
            print(f"  {fn:<24}: mean_IC={icm:+.4f} cum_IC={cum_ic[-1]:+.2f} "
                  f"rolling_IR(20d)={rolling_ir.iloc[-1]:+.2f} "
                  f"min_IC={ia.min():+.4f} max_IC={ia.max():+.4f}")
        
        # 最佳因子IC月度胜率
        best_fn = ic_means[0][0]
        best_ics = daily_ic[best_fn]
        ic_series = pd.Series(best_ics["ics"], index=pd.DatetimeIndex([datetime.strptime(d,"%Y-%m-%d") for d in best_ics["dates"]]))
        ic_monthly = ic_series.groupby(ic_series.index.to_period("M")).mean()
        ic_monthly_pos = (ic_monthly > 0).mean()
        ic_monthly_neg = (ic_monthly < 0).mean()
        print(f"  [{best_fn}] 月度平均IC胜率: {ic_monthly_pos:.2%} | "
              f"最好月={ic_monthly.max():+.4f} 最差月={ic_monthly.min():+.4f}")
    
    # 回撤分析
    max_dd = drawdown.min()
    dd_duration = (drawdown < 0).astype(int).groupby((drawdown >= 0).cumsum()).cumsum()
    longest_dd = dd_duration.max() if len(dd_duration) > 0 else 0
    print(f"  回撤: max_dd={max_dd*100:.1f}% 最长回撤期={longest_dd}天 "
          f"当前回撤={drawdown.iloc[-1]*100:.1f}%")
    
    # 月度收益
    mpos = (monthly_rets > 0).sum()
    mneg = (monthly_rets < 0).sum()
    mbest = monthly_rets.max()
    mworst = monthly_rets.min()
    print(f"  月度收益: +{mpos}/{mpos+mneg}个月 最好={mbest*100:+.1f}% 最差={mworst*100:+.1f}%")
    
    # 逐月明细
    print(f"  2026年各月收益:")
    for m, r in monthly_rets.items():
        flag = " ✓" if r > 0 else " ✗"
        print(f"    {m}: {r*100:+7.2f}%{flag}")
    
    # 累计收益vs等权
    final_sel = cum_sel.iloc[-1] - 1
    final_ew = cum_ew.iloc[-1] - 1
    excess = final_sel - final_ew
    print(f"  因子策略累计: {final_sel*100:+6.2f}% | 等权基准: {final_ew*100:+6.2f}% | 超额: {excess*100:+6.2f}%")
    
    # 分阶段收益 (上半年分段)
    cum_series = cum_sel
    mid_idx = len(cum_series) // 2
    if mid_idx > 0:
        h1 = cum_series.iloc[:mid_idx].iloc[-1] - 1 if mid_idx > 0 else 0
        h2 = cum_series.iloc[mid_idx:].iloc[-1] / cum_series.iloc[mid_idx] - 1 if len(cum_series) > mid_idx else 0
        h1_ew = cum_ew.iloc[:mid_idx].iloc[-1] - 1 if mid_idx > 0 else 0
        h2_ew = cum_ew.iloc[mid_idx:].iloc[-1] / cum_ew.iloc[mid_idx] - 1 if len(cum_ew) > mid_idx else 0
        print(f"  上半年分段: Q1(1-3月)={h1*100:+.1f}%(基准={h1_ew*100:+.1f}%) Q2(4-6月)={h2*100:+.1f}%(基准={h2_ew*100:+.1f}%)")
    
    # 保存分析结果
    analysis[uni] = {
        "strategy_factors": strategy_factors,
        "n_effective_ic": len(daily_ic),
        "top_factors": [{"name": fn, "mean_ic": round(np.mean(daily_ic[fn]["ics"]),4),
                         "cum_ic": round(float(np.cumsum(daily_ic[fn]["ics"])[-1]),2),
                         "ic_std": round(float(np.std(daily_ic[fn]["ics"])),4)} for fn, _ in ic_means[:5]] if strategy_factors else [],
        "backtest": {
            "cum_ret": round(float(final_sel),4), "bench_ret": round(float(final_ew),4),
            "excess_ret": round(float(excess),4), "max_dd": round(float(max_dd),4),
            "longest_dd_days": int(longest_dd), "current_dd": round(float(drawdown.iloc[-1]),4),
            "monthly_win_rate": round(float(mpos/(mpos+mneg)),4) if (mpos+mneg)>0 else 0,
            "best_month": round(float(mbest),4), "worst_month": round(float(mworst),4),
        },
        "daily_returns": [round(float(r),6) for r in bt_rets_sel],
        "cum_returns": [round(float(c),6) for c in cum_sel.values.tolist()],
        "drawdowns": [round(float(d),6) for d in drawdown.values.tolist()],
    }

# ═══ 2. 跨宇宙横向对比 ═══
print(f"\n── 跨宇宙IC/收益/回撤对比 ──")
print(f"{'宇宙':<12} {'因子':<8} {'IC均值':<10} {'累计IC':<10} {'累计收益':<12} {'超额':<12} {'最大回撤':<12} {'月胜率':<10}")
print("-"*80)
for uni in ["csi500","hs300","csi1000","csi2000"]:
    a = analysis[uni]
    bt = a["backtest"]
    nf = a.get("n_effective_ic", 0)
    top = a.get("top_factors", [{}])[0]
    icm = top.get("mean_ic", 0)
    cumic = top.get("cum_ic", 0)
    print(f"{uni:<12} {nf:<8} {icm:<+10.4f} {cumic:<+10.2f} {bt['cum_ret']*100:<+8.2f}%  "
          f"{bt['excess_ret']*100:<+8.2f}%  {bt['max_dd']*100:<8.1f}%  {bt['monthly_win_rate']:<8.0%}")

# ═══ 3. 保存 ═══
output = {
    "generated_at": datetime.now().isoformat(),
    "total_time_s": round(time.time()-t0, 1),
    "universe_analysis": analysis,
}
with open(os.path.join(OUTPUT_DIR, "factor_2026_ic_backtest_deep.json"), "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False, default=str)

print(f"\n{'='*72}")
print(f"  完成! 耗时: {time.time()-t0:.0f}s")
print(f"  结果: {OUTPUT_DIR}/factor_2026_ic_backtest_deep.json")
print(f"{'='*72}")
