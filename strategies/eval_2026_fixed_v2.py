#!/usr/bin/env python3
"""
2026年全面因子评测 (修正版 v2)
=============================
修复:
  1. 双重排名 → 预排名因子直接用 (不再次CS Rank)
  2. 前视偏差 → 使用纯横截面排名 (无时间序列排名)
  3. 数据缺失 → 从预计算parquet直接读取 (已有46因子)
  
流程:
  1. 读取因子parquet (每宇宙)
  2. 读取价格parquet (计算forward returns)
  3. 每日横截面Rank IC
  4. 构建多宇宙策略
  5. 严格回测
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

# ─── 配置 ───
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

def day_rank_ic(x):
    """一行计算当天一个因子的横截面Rank IC"""
    x = x.dropna(subset=['signal','ret'])
    if len(x) < 20: return 0.0, 0
    # 预排名因子不需要再排名
    # 这里signal已经是正确处理过的值
    sr = x['signal'].rank()
    fr = x['ret'].rank()
    if sr.std()==0 or fr.std()==0: return 0.0, len(x)
    corr = sr.corr(fr)
    return float(corr) if not np.isnan(corr) else 0.0, len(x)

# ═══ 1. 加载数据 ═══
print("="*70)
print("  2026 全面因子评测 (修正版 v2)")
print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
print("="*70)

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
    
    # 价格数据 (只取必要的列)
    p = dp.load_price_data(universe=uni, start_date="2021-01-01", end_date="2026-06-30")
    p["trade_date"] = pd.to_datetime(p["trade_date"])
    p = p.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    p["returns"] = p.groupby("stock_code")["close"].pct_change().fillna(0)
    for h in [1,5,20]:
        p[f"fwd_{h}"] = p.groupby("stock_code")["returns"].shift(-h).fillna(0)
    
    # 合并
    merged = fdf.merge(p[["trade_date","stock_code","fwd_1","fwd_5","fwd_20"]], 
                       on=["trade_date","stock_code"], how="inner")
    
    all_data[uni] = merged
    fn = [c for c in merged.columns if c not in ("trade_date","stock_code","universe","fwd_1","fwd_5","fwd_20","returns")]
    fn = [c for c in fn if c not in INVALID]
    if factor_names is None:
        factor_names = fn
    dt = time.time()-t1
    n26 = (merged["trade_date"].dt.year == 2026).sum()
    print(f"  {uni:<10}: {merged['stock_code'].nunique():>5} stocks, {n26:>7,} (2026) rows, {len(fn):>2} factors [{dt:.1f}s]")

t1 = time.time()
print(f"  Total load: {t1-t0:.1f}s")

# ═══ 2. 评测因子IC ═══
print(f"\n[2] 逐宇宙评测 (2026, fwd=5)...")

all_ic = {}  # {(uni, fwd): {fn: ic_stats}}

for uni in ["csi500","hs300","csi1000","csi2000"]:
    df = all_data[uni]
    df26 = df[df["trade_date"].dt.year == 2026].copy()
    dates = sorted(df26["trade_date"].unique())
    
    for fwd_h, fwd_label in [(5,"fwd5"),(20,"fwd20")]:
        fwd_col = f"fwd_{fwd_h}"
        results = {}
        
        for fn in factor_names:
            if fn not in df26.columns:
                continue
            
            ics = []
            for d in dates:
                day = df26[df26["trade_date"] == d].copy()
                if len(day) < 20: continue
                
                # 处理因子值
                vals = day[fn].fillna(day[fn].median() if day[fn].notna().sum()>0 else 0.5)
                
                if fn not in PRERANKED:
                    # 原始因子: 横截面排名
                    signal = vals.rank(pct=True, method="average")
                else:
                    # 预排名因子: 直接用 (已经是0-1百分位)
                    signal = vals
                
                rets = day[fwd_col]
                valid = signal.notna() & rets.notna()
                if valid.sum() < 20: continue
                
                sr = signal[valid].rank()
                fr = rets[valid].rank()
                if sr.std()==0 or fr.std()==0: continue
                corr = sr.corr(fr)
                if not np.isnan(corr):
                    ics.append(float(corr))
            
            if len(ics) < 10: continue
            
            ic_a = np.array(ics)
            results[fn] = {
                "name": fn,
                "family": FAMILY.get(fn,"其他"),
                "ic_mean": float(ic_a.mean()),
                "ic_std": float(ic_a.std()),
                "ic_sharpe": float(ic_a.mean()/ic_a.std()*np.sqrt(252)) if ic_a.std()>0 else 0,
                "winrate": float((ic_a>0).sum()/len(ic_a)),
                "n_days": len(ics),
            }
        
        all_ic[(uni, fwd_label)] = results
        
        # 打印前10
        sorted_r = sorted(results.items(), key=lambda x: -abs(x[1]["ic_mean"]))
        print(f"\n  {uni} ({fwd_label}):")
        print(f"  {'#'*4} {'因子':<24} {'族':<8} {'IC_mean':>8} {'IC_Sharpe':>8} {'IR':>8} {'WinRate':>7} {'Days':>4}")
        print(f"  {'-'*75}")
        valid_cnt = 0
        for i, (fn, s) in enumerate(sorted_r[:12], 1):
            flag = " ✓" if s["ic_mean"]>0.02 and s["winrate"]>0.52 else ""
            print(f"  {i:<3} {fn:<24} {s['family']:<8} {s['ic_mean']:>+8.4f} {s['ic_sharpe']:>+8.2f} {s.get('icir',0):>+8.4f} {s['winrate']:>7.2%} {s['n_days']:>4}{flag}")
            if s["ic_mean"]>0.02 and s["winrate"]>0.52:
                valid_cnt += 1
        print(f"  → 有效因子: {valid_cnt}/{len(sorted_r)} (IC>0.02, WR>52%)")

# ═══ 3. 跨宇宙一致性分析 ═══
print("\n[3] 跨宇宙一致性分析...")

# 找在多个宇宙都有效的因子
factor_universe_scores = defaultdict(list)
for fn in factor_names:
    for uni in ["csi500","hs300","csi1000","csi2000"]:
        r = all_ic.get((uni,"fwd5"),{}).get(fn)
        if r and r["ic_mean"]>0.01:
            factor_universe_scores[fn].append((uni, r["ic_mean"], r["winrate"]))

print(f"  {'因子':<24} {'宇宙数':>5} {'平均IC':>8} {'一致性':>8}")
for fn, scores in sorted(factor_universe_scores.items(), key=lambda x: -len(x[1])):
    uni_cnt = len(scores)
    avg_ic = np.mean([s[1] for s in scores])
    # 一致性: 符号一致的比例
    pos_sign = sum(1 for s in scores if s[1] > 0)
    consistency = pos_sign / uni_cnt
    if uni_cnt >= 2 and avg_ic > 0.015:
        print(f"  {fn:<24} {uni_cnt:>5} {avg_ic:>+8.4f} {consistency:>8.0%}")

# ═══ 4. 构建策略 ═══
print(f"\n[4] 构建策略...")

def build_best_strategy(uni, ic_dict, min_ic=0.02, min_wr=0.52, max_factors=8):
    res = ic_dict.get((uni, "fwd5"), {})
    if not res: return None
    
    # 评分排序: IC * WinRate
    scored = [(fn, s) for fn, s in res.items() 
              if s["ic_mean"] > min_ic and s["winrate"] > min_wr]
    scored.sort(key=lambda x: x[1]["ic_mean"] * x[1]["winrate"], reverse=True)
    selected = scored[:max_factors]
    
    if not selected:
        # 放松条件
        scored = [(fn, s) for fn, s in res.items() if s["ic_mean"] > 0.01]
        scored.sort(key=lambda x: abs(x[1]["ic_mean"]), reverse=True)
        selected = scored[:min(3, len(scored))]
    
    if not selected: return None
    
    # IC加权
    total_ic = sum(abs(s["ic_mean"]) for _, s in selected) or 1
    factors = {fn: {"weight": round(abs(s["ic_mean"])/total_ic, 4), "ic": s["ic_mean"], "family": s["family"]}
               for fn, s in selected}
    
    avg_ic = np.mean([s["ic_mean"] for _, s in selected])
    return {
        "universe": uni,
        "n_factors": len(selected),
        "avg_ic": round(float(avg_ic), 4),
        "factors": factors,
        "data_sources": sorted(set(s["family"] for _, s in selected)),
    }

strategies = {}
for uni in ["csi500","hs300","csi1000","csi2000"]:
    s = build_best_strategy(uni, all_ic)
    strategies[uni] = s
    if s:
        print(f"\n  {uni}: {s['n_factors']} factors, avg_IC={s['avg_ic']:.4f}")
        for fn, w in sorted(s["factors"].items(), key=lambda x: -x[1]["weight"]):
            print(f"    {fn:<24}: {w['weight']:.1%} (IC={w['ic']:+.4f})")
    else:
        print(f"\n  {uni}: 无有效因子 ⚠")

# 多宇宙联合策略
print(f"\n  多宇宙联合策略:")
hybrid_factors = {}
for uni in ["csi500","hs300","csi1000","csi2000"]:
    s = strategies.get(uni)
    if s:
        for fn, w in s["factors"].items():
            if fn not in hybrid_factors:
                hybrid_factors[fn] = {"weight": 0, "ics": [], "families": set()}
            hybrid_factors[fn]["weight"] += w["weight"]
            hybrid_factors[fn]["ics"].append(w["ic"])
            hybrid_factors[fn]["families"].add(w["family"])

if hybrid_factors:
    total = sum(v["weight"] for v in hybrid_factors.values())
    for fn in hybrid_factors:
        hybrid_factors[fn]["weight"] = round(hybrid_factors[fn]["weight"]/total, 4)
        hybrid_factors[fn]["avg_ic"] = round(float(np.mean(hybrid_factors[fn]["ics"])), 4)
    
    sorted_h = sorted(hybrid_factors.items(), key=lambda x: -x[1]["weight"])
    print(f"  {'因子':<24} {'权重':>6} {'平均IC':>8} {'来源宇宙':>6}")
    for fn, v in sorted_h:
        print(f"  {fn:<24} {v['weight']:.1%} {v.get('avg_ic',0):>+8.4f} {len(v['ics'])}")
    
    strategies["hybrid"] = {
        "universe": "multi",
        "n_factors": len(hybrid_factors),
        "avg_ic": round(float(np.mean([v.get("avg_ic",0) for v in hybrid_factors.values()])), 4),
        "factors": {fn: {"weight": v["weight"], "ic": v.get("avg_ic",0), "family": list(v["families"])[0] if v["families"] else ""}
                    for fn, v in sorted_h},
        "data_sources": sorted(set(fn for fn in hybrid_factors)),
    }

# ═══ 5. 回测 ═══
print(f"\n[5] 严格回测 (2026, fwd=5, top10%, cost=0.15%)...")

def run_bt(uni, strategy_dict, year=2026, top_pct=0.10, cost_rate=0.0015):
    if not strategy_dict or not strategy_dict.get("factors"):
        return None
    
    df = all_data[uni]
    df_yr = df[df["trade_date"].dt.year == year].copy()
    dates = sorted(df_yr["trade_date"].unique())
    rb_dates = set(dates[::5])  # 5日重建
    
    factors_list = list(strategy_dict["factors"].items())
    daily_rets = []
    prev_codes = set()
    weights = {}
    
    for d in dates:
        day = df_yr[df_yr["trade_date"] == d].copy()
        if len(day) < 50: 
            daily_rets.append(0.0)
            continue
        
        # 计算组合信号
        combo = pd.Series(0.0, index=day.index)
        n_ok = 0
        for fn, fcfg in factors_list:
            if fn not in day.columns: continue
            vals = day[fn].fillna(0.5)
            if fn not in PRERANKED:
                sig = vals.rank(pct=True, method="average")
            else:
                sig = vals
            combo += sig * fcfg["weight"]
            n_ok += 1
        
        if n_ok == 0:
            daily_rets.append(0.0)
            continue
        
        # 重建日调仓
        if d in rb_dates:
            n_sel = max(1, int(len(day) * top_pct))
            sel_idx = combo.nlargest(n_sel).index
            sel_codes = set(day.loc[sel_idx, "stock_code"].values)
            turnover = len(sel_codes - prev_codes) / max(n_sel, 1)
            cost = turnover * cost_rate
            
            weights = {code: 1.0/n_sel for code in sel_codes}
            prev_codes = sel_codes
        else:
            cost = 0.0
        
        # 持仓收益
        if not weights:
            daily_rets.append(0.0)
            continue
        
        day_rets = day.set_index("stock_code")["fwd_5"]
        port_ret = sum(w * day_rets.get(code, 0) for code, w in weights.items())
        daily_rets.append(port_ret - cost)
    
    if len(daily_rets) < 20:
        return None
    
    rs = pd.Series(daily_rets)
    cum = float((1+rs).prod()-1)
    return {
        "universe": uni,
        "n_days": len(rs),
        "cum_ret": round(cum, 4),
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
        print(f"\n  {uni}: cum={bt['cum_ret']*100:.1f}%, ann={bt['ann_ret']*100:.1f}%, "
              f"sharpe={bt['sharpe']:.2f}, dd={bt['max_dd']*100:.1f}%, wr={bt['win_rate']:.2%}")

# 混合策略回测 (用CSI500数据跑混合因子)
hybrid_bt = run_bt("csi500", strategies.get("hybrid"))
bt_results["hybrid_csi500"] = hybrid_bt
if hybrid_bt:
    print(f"\n  hybrid(csi500): cum={hybrid_bt['cum_ret']*100:.1f}%, "
          f"ann={hybrid_bt['ann_ret']*100:.1f}%, sharpe={hybrid_bt['sharpe']:.2f}, "
          f"dd={hybrid_bt['max_dd']*100:.1f}%")
else:
    print(f"\n  hybrid: 无回测结果")

# ═══ 6. 保存结果 ═══
print(f"\n[6] 保存结果...")

output = {
    "generated_at": datetime.now().isoformat(),
    "total_time_s": round(time.time()-t0, 1),
    "n_factors": len(factor_names),
    "preranked_factors": list(PRERANKED),
    "universes": {},
}

for uni in ["csi500","hs300","csi1000","csi2000"]:
    res5 = all_ic.get((uni, "fwd5"), {})
    res20 = all_ic.get((uni, "fwd20"), {})
    valid5 = [v for v in res5.values() if v["ic_mean"]>0.02 and v["winrate"]>0.52]
    
    output["universes"][uni] = {
        "n_factors_total": len(res5),
        "n_effective_fwd5": len(valid5),
        "valid_factors_fwd5": sorted(valid5, key=lambda x: -x["ic_mean"]),
        "ranking_fwd5": sorted(res5.values(), key=lambda x: -abs(x["ic_mean"])),
        "strategy": strategies.get(uni),
        "backtest": bt_results.get(uni),
    }

output["hybrid_strategy"] = strategies.get("hybrid")
output["hybrid_backtest"] = bt_results.get("hybrid_csi500")

with open(os.path.join(OUTPUT_DIR, "factor_2026_fixed_results.json"), "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False, default=str)

print(f"\n{'='*70}")
print(f"  完成! 总耗时: {time.time()-t0:.0f}s")
print(f"  结果: output/research/factor_2026_fixed_results.json")
print(f"{'='*70}")
