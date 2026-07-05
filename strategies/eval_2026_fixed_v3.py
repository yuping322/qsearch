#!/usr/bin/env python3
"""
2026年全面因子评测 (修正版 v3)
=============================
修复v2中的前向收益bug:
  - fwd_5 应该是5日累计收益, 不是第5天的单日收益
  - 回测使用fwd_1逐日跟踪, 不是fwd_5

修复:
  1. 双重排名 → 预排名因子直接用
  2. 前视偏差 → 纯横截面排名
  3. 前向收益 → 正确累计前向收益
  
输出:
  output/research/factor_2026_fixed_v3_results.json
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
np.random.seed(42)
t0 = time.time()

PRERANKED = {"pe_inv","pb_inv","ps_inv","ac_value_pb","ac_fscore","turnover_reverse","sell_reverse","neg_buy_lg_vol","market_cap"}
INVALID = {"ac_earnings_mom"}

FAMILY = {
    "mom_5":"动量","mom_10":"动量","mom_20":"动量","mom_60":"动量","high_pct_52w":"动量",
    "low_vol_20":"低波","low_vol_60":"低波",
    "vwap_ratio":"VWAP","zs_close_20":"技术","bollinger":"技术",
    "cov_ret_vol_5":"量价协方差","cov_vr_10":"量价协方差",
    "low_turnover_20":"换手率","turnover_reverse":"换手率",
    "buy_ratio":"资金流","sell_reverse":"资金流","net_inflow_5":"资金流","net_inflow_20":"资金流","neg_buy_lg_vol":"资金流",
    "rzye_delta_5":"两融","rzye_avdiff_10":"两融","rzye_mom_20":"两融",
    "pe_inv":"价值","pb_inv":"价值","ps_inv":"价值","market_cap":"市值","anti_beta":"抗Beta",
    "ac_mom_reversal":"学术","ac_low_vol":"学术","ac_mom_60":"学术","ac_trend":"学术","ac_52w_high":"学术",
    "ac_vol_mom":"学术","ac_industry_mom":"学术","ac_residual_mom":"学术","ac_value_pb":"学术",
    "ac_small_mv":"学术","ac_earnings_mom":"学术","ac_pair_trade":"学术","ac_fscore":"学术",
    "short_term_reversal":"反转","high_low_range":"振幅","close_position":"日内","volume_ratio_5":"量比","bias_ratio":"乖离率","amihud_illiq":"非流动性",
}

def sharp(s):
    if len(s) < 5 or s.std() == 0: return 0.0
    return float(s.mean()/s.std()*np.sqrt(252))

def maxd(s):
    if len(s) < 5: return 0.0
    c = (1+s).cumprod()
    return float(abs((c/c.expanding().max()-1).min()))

print("="*70)
print("  2026 全面因子评测 (修正版 v3)")
print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
print("="*70)

# ═══ 1. 加载数据 ═══
print("\n[1] 加载数据...")
from qsearch.data.provider import DataProvider
dp = DataProvider()

all_data = {}
factor_names = None

for uni in ["csi500","hs300","csi1000","csi2000"]:
    t1 = time.time()
    # 因子数据
    fdf = pd.read_parquet(f"output/research/factor_data/{uni}_factors_5y.parquet")
    fdf["trade_date"] = pd.to_datetime(fdf["trade_date"])
    
    # 价格数据
    p = dp.load_price_data(universe=uni, start_date="2020-07-01", end_date="2026-06-30")
    p["trade_date"] = pd.to_datetime(p["trade_date"])
    p = p.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    p["returns"] = p.groupby("stock_code")["close"].pct_change().fillna(0)
    
    # ── 修正: 正确的前向收益 ──
    # fwd_1 = next day return
    p["fwd_1"] = p.groupby("stock_code")["returns"].shift(-1).fillna(0)
    # fwd_5 = cumulative return from T+1 to T+5 = close[T+5]/close[T] - 1
    p["fwd_5"] = p.groupby("stock_code")["close"].pct_change(5).shift(-5).fillna(0)
    # fwd_20 = cumulative return from T+1 to T+20
    p["fwd_20"] = p.groupby("stock_code")["close"].pct_change(20).shift(-20).fillna(0)
    
    # 只保留有因子数据的日期
    merged = fdf.merge(p[["trade_date","stock_code","fwd_1","fwd_5","fwd_20"]], 
                       on=["trade_date","stock_code"], how="inner")
    
    all_data[uni] = merged
    fn = [c for c in merged.columns if c not in ("trade_date","stock_code","universe","fwd_1","fwd_5","fwd_20","returns")]
    fn = [c for c in fn if c not in INVALID]
    if factor_names is None: factor_names = fn
    n26 = (merged["trade_date"].dt.year == 2026).sum()
    print(f"  {uni:<10}: {merged['stock_code'].nunique():>5} stocks, {n26:>7,} (2026) rows, {len(fn):>2} factors [{time.time()-t1:.1f}s]")

print(f"  Total: {time.time()-t0:.1f}s")

# ═══ 2. 评测IC ═══
print(f"\n[2] 逐宇宙 IC 评测 (2026, 修正前向收益)...")

all_ic = {}

for uni in ["csi500","hs300","csi1000","csi2000"]:
    df = all_data[uni]
    df26 = df[df["trade_date"].dt.year == 2026].copy()
    dates = sorted(df26["trade_date"].unique())
    
    for fwd_h, fwd_label in [(5,"fwd5"),(20,"fwd20")]:
        fwd_col = f"fwd_{fwd_h}"
        results = {}
        
        for fn in factor_names:
            if fn not in df26.columns: continue
            ics = []
            
            for d in dates:
                day = df26[df26["trade_date"] == d].copy()
                if len(day) < 20: continue
                
                vals = day[fn].fillna(day[fn].median() if day[fn].notna().sum()>0 else 0.5)
                signal = vals if fn in PRERANKED else vals.rank(pct=True, method="average")
                rets = day[fwd_col]
                
                valid = signal.notna() & rets.notna()
                if valid.sum() < 20: continue
                
                sr = signal[valid].rank()
                fr = rets[valid].rank()
                if sr.std()==0 or fr.std()==0: continue
                corr = sr.corr(fr)
                if not np.isnan(corr): ics.append(float(corr))
            
            if len(ics) < 10: continue
            ia = np.array(ics)
            results[fn] = {"name":fn,"family":FAMILY.get(fn,"其他"),"ic_mean":float(ia.mean()),
                           "ic_std":float(ia.std()),"ic_sharpe":float(ia.mean()/ia.std()*np.sqrt(252)) if ia.std()>0 else 0,
                           "winrate":float((ia>0).sum()/len(ia)),"n_days":len(ics)}
        
        all_ic[(uni, fwd_label)] = results
        
        sr = sorted(results.items(), key=lambda x: -abs(x[1]["ic_mean"]))
        valid_cnt = sum(1 for _,s in sr if s["ic_mean"]>0.02 and s["winrate"]>0.52)
        print(f"  {uni} ({fwd_label}): {valid_cnt}/{len(sr)} effective (IC>0.02, WR>52%)")
        for i, (fn, s) in enumerate(sr[:8], 1):
            fg = " ✓" if s["ic_mean"]>0.02 and s["winrate"]>0.52 else ""
            print(f"    {i}. {fn:<24} IC={s['ic_mean']:+.4f} WR={s['winrate']:.2%}{fg}")

# ═══ 3. 构建策略 ═══
print(f"\n[3] 构建策略...")

def build_strat(uni, ic_dict, ic_key="fwd5", min_ic=0.02, min_wr=0.52, max_n=8):
    res = ic_dict.get((uni, ic_key), {})
    sc = [(fn, s) for fn, s in res.items() if s["ic_mean"]>min_ic and s["winrate"]>min_wr]
    sc.sort(key=lambda x: x[1]["ic_mean"]*x[1]["winrate"], reverse=True)
    sc = sc[:max_n]
    if len(sc) < 2:
        sc2 = [(fn, s) for fn, s in res.items() if s["ic_mean"]>0.01]
        sc2.sort(key=lambda x: abs(x[1]["ic_mean"]), reverse=True)
        sc = sc2[:min(3, len(sc2))]
    if not sc: return None
    tot = sum(abs(s["ic_mean"]) for _,s in sc) or 1
    facs = {fn: {"weight":round(abs(s["ic_mean"])/tot,4),"ic":s["ic_mean"],"family":s["family"]} for fn,s in sc}
    avg_ic = np.mean([s["ic_mean"] for _,s in sc])
    return {"universe":uni,"n_factors":len(sc),"avg_ic":round(float(avg_ic),4),"factors":facs,
            "data_sources":sorted(set(s["family"] for _,s in sc))}

strategies = {}
for uni in ["csi500","hs300","csi1000","csi2000"]:
    s = build_strat(uni, all_ic)
    strategies[uni] = s
    if s and s["n_factors"] >= 2:
        print(f"  {uni}: {s['n_factors']} factors, avg_IC={s['avg_ic']:.4f}")
        for fn, w in sorted(s["factors"].items(), key=lambda x: -x[1]["weight"])[:4]:
            print(f"    {fn:<24}: {w['weight']:.1%} (IC={w['ic']:+.4f})")
    else:
        print(f"  {uni}: 无有效因子 ⚠")

# ═══ 4. 严格回测 ═══
print(f"\n[4] 回测 (2026, top10%, cost=0.15%)...")

def run_bt(uni, strat, year=2026, top_pct=0.10, cost_rate=0.0015):
    if not strat or not strat.get("factors"): return None
    df = all_data[uni]
    df_yr = df[df["trade_date"].dt.year == year].copy()
    dates = sorted(df_yr["trade_date"].unique())
    rb = set(dates[::5])  # 5日重建
    
    facs = list(strat["factors"].items())
    daily_rets = []
    prev = set()
    weights = {}
    n_rebal = 0
    
    for d in dates:
        day = df_yr[df_yr["trade_date"]==d].copy()
        if len(day) < 50:
            daily_rets.append(0.0)
            continue
        
        # 信号
        combo = pd.Series(0.0, index=day.index)
        n_ok = 0
        for fn, fc in facs:
            if fn not in day.columns: continue
            v = day[fn].fillna(0.5)
            sig = v if fn in PRERANKED else v.rank(pct=True, method="average")
            combo += sig * fc["weight"]
            n_ok += 1
        if n_ok == 0: daily_rets.append(0.0); continue
        
        if d in rb:
            n_sel = max(1, int(len(day)*top_pct))
            sel = set(day.loc[combo.nlargest(n_sel).index, "stock_code"])
            turnover = len(sel-prev)/max(n_sel,1)
            cost = turnover * cost_rate
            n_rebal += 1
            weights = {c:1.0/n_sel for c in sel}
            prev = sel
        else:
            cost = 0.0
        
        if not weights: daily_rets.append(0.0); continue
        
        # ── 修正: 使用fwd_1 (每日收益) ──
        dr = day.set_index("stock_code")["fwd_1"]
        port_ret = sum(w*dr.get(c,0) for c,w in weights.items()) - cost
        daily_rets.append(port_ret)
    
    if len(daily_rets) < 20: return None
    rs = pd.Series(daily_rets)
    
    return {
        "universe": uni,
        "n_days": len(rs),
        "n_rebalances": n_rebal,
        "cum_ret": round(float((1+rs).prod()-1), 4),
        "ann_ret": round(float((1+rs.mean())**252-1), 4),
        "sharpe": round(sharp(rs), 4),
        "max_dd": round(maxd(rs), 4),
        "win_rate": round(float((rs>0).sum()/len(rs)), 4),
        "ann_vol": round(float(rs.std()*np.sqrt(252)), 4),
    }

bt_results = {}
for uni in ["csi500","hs300","csi1000","csi2000"]:
    bt = run_bt(uni, strategies.get(uni))
    bt_results[uni] = bt
    if bt:
        print(f"  {uni:10}: cum={bt['cum_ret']*100:+6.1f}% ann={bt['ann_ret']*100:+6.1f}% "
              f"sharpe={bt['sharpe']:+5.2f} dd={bt['max_dd']*100:.1f}% wr={bt['win_rate']:.2%} "
              f"vol={bt['ann_vol']*100:.1f}%")

# ═══ 5. 跨宇宙策略 + 回测 ═══
print(f"\n  联合策略回测 (csi500):")
# 收集所有宇宙的有效因子, 按出现次数加权
hybrid_scores = defaultdict(list)
for uni in ["csi500","hs300","csi1000","csi2000"]:
    s = strategies.get(uni)
    if s:
        for fn, w in s["factors"].items():
            hybrid_scores[fn].append((uni, w["ic"]))
if hybrid_scores:
    hybrid_f = {}
    for fn, scores in sorted(hybrid_scores.items(), key=lambda x: -len(x[1])):
        uni_cnt = len(scores)
        avg_ic = np.mean([s[1] for s in scores])
        w = uni_cnt/4.0 * (1+abs(avg_ic)/0.05)
        hybrid_f[fn] = {"weight": w, "ic": avg_ic, "family": FAMILY.get(fn,"其他")}
    
    tot = sum(abs(v["weight"]) for v in hybrid_f.values()) or 1
    for fn in hybrid_f:
        hybrid_f[fn]["weight"] = round(abs(hybrid_f[fn]["weight"])/tot, 4)
    
    hybrid_strat = {"universe":"hybrid","n_factors":len(hybrid_f),
                    "avg_ic":round(float(np.mean([v["ic"] for v in hybrid_f.values()])),4),
                    "factors":hybrid_f,"data_sources":[]}
    
    for uni in ["csi500","hs300","csi1000","csi2000"]:
        bt_hyb = run_bt(uni, hybrid_strat)
        bt_results[f"hybrid_on_{uni}"] = bt_hyb
        if bt_hyb:
            print(f"  hybrid on {uni:10}: cum={bt_hyb['cum_ret']*100:+6.1f}% "
                  f"ann={bt_hyb['ann_ret']*100:+6.1f}% sharpe={bt_hyb['sharpe']:+5.2f}")

# ═══ 6. 保存结果 ═══
print(f"\n[6] 保存结果...")

output = {
    "generated_at": datetime.now().isoformat(),
    "total_time_s": round(time.time()-t0, 1),
    "note": "修正版v3: 正确的5日累计前向收益(close.shift(-5)/close-1), 回测用fwd_1逐日跟踪",
    "n_factors": len(factor_names),
    "preranked_factors": list(PRERANKED),
    "universes": {},
}

for uni in ["csi500","hs300","csi1000","csi2000"]:
    for fwd_label in ["fwd5","fwd20"]:
        r = all_ic.get((uni, fwd_label), {})
        out_uni_key = f"{uni}_{fwd_label}"
        output["universes"][f"{uni}_{fwd_label}"] = {
            "n_factors": len(r),
            "n_effective": sum(1 for v in r.values() if v["ic_mean"]>0.02 and v["winrate"]>0.52),
            "ranking": sorted(r.values(), key=lambda x: -abs(x["ic_mean"])),
        }

output["strategies"] = {uni: s for uni, s in strategies.items() if s}
output["backtest"] = {k: v for k, v in bt_results.items() if v}

with open(os.path.join(OUTPUT_DIR, "factor_2026_fixed_v3_results.json"), "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False, default=str)

print(f"\n{'='*70}")
print(f"  完成! 耗时: {time.time()-t0:.0f}s")
print(f"  结果: output/research/factor_2026_fixed_v3_results.json")
print(f"{'='*70}")
