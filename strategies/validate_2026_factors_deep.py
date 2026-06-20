#!/usr/bin/env python3
"""
2026 因子深度验证
=================
1) 时间序列排名 vs 横截面排名 — 是否存在未来函数偏差
2) 滚动窗口（只用到历史数据）vs 全量排名
3) 纯横截面因子（传统定义）对比
4) 2024→2026 月度 IC 稳定性
5) 真实环境实盘模拟（严格 T+1、无未来数据）
6) 显著性检验
"""
import sys, os, json, math, time, warnings
from datetime import datetime, timedelta
from collections import defaultdict
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

OUTPUT_DIR = "output/research"
os.makedirs(OUTPUT_DIR, exist_ok=True)
t0 = time.time()
np.random.seed(42)

# ─── helpers ───
def rank_ic(fv, fr):
    m = fv.notna() & fr.notna()
    if m.sum() < 20: return 0.0
    return float(fv[m].rank().corr(fr[m].rank(), 'pearson'))

def sharpe(s, af=252):
    return float(s.mean()/s.std()*np.sqrt(af)) if len(s)>4 and s.std()>0 else 0.0

def max_dd(s):
    if len(s)<5: return 0.0
    c = (1+s).cumprod()
    return float(abs((c/c.expanding().max()-1).min()))

def safe_rank(x):
    if x.notna().sum()<5: return pd.Series(0.0, index=x.index)
    return x.rank(pct=True).fillna(0.0)

# Factor definition — proper class so compute stays unbound
class FactorDef:
    def __init__(self, name, family, compute, direction=1, desc=""):
        self.name = name
        self.family = family
        self.compute = compute
        self.direction = direction
        self.desc = desc

# ═══ 1. load data ═══
print("="*75)
print("  2026 因子深度验证 — 消除未来函数与排名偏差")
print(" ", datetime.now().strftime('%Y-%m-%d %H:%M'))
print("="*75)

from qsearch.data.provider import DataProvider
dp = DataProvider()
print("\n[1] 加载数据...")
df = dp.load_price_data(universe="csi500", start_date="2024-01-01", end_date="2026-06-30")
df["trade_date"] = pd.to_datetime(df["trade_date"])
df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
for api in ["daily_basic","margin_detail","moneyflow","stk_limit"]:
    ts = dp.load_tushare_data(api, df["stock_code"].unique().tolist(),
                               start_date="2024-01-01", end_date="2026-06-30")
    if ts is not None and len(ts):
        ts["trade_date"] = pd.to_datetime(ts["trade_date"])
        mc = [c for c in ["stock_code","trade_date"] if c in df.columns and c in ts.columns]
        ex = [c for c in ts.columns if c not in df.columns and c not in mc]
        if ex: df = df.merge(ts[mc+ex], on=mc, how="left")
df["returns"] = df.groupby("stock_code")["close"].pct_change().fillna(0)
for h in [1,5,20]:
    df[f"fwd_ret_{h}"] = df.groupby("stock_code")["returns"].shift(-h).fillna(0)

d24 = df[df["trade_date"].dt.year==2024].copy()
d25 = df[df["trade_date"].dt.year==2025].copy()
d26 = df[df["trade_date"].dt.year==2026].copy()
print(f"  全量 {len(df):,}r {df['stock_code'].nunique()}st {df['trade_date'].nunique()}d")
print(f"  2024 {len(d24):,}r {d24['trade_date'].nunique()}d")
print(f"  2025 {len(d25):,}r {d25['trade_date'].nunique()}d")
print(f"  2026 {len(d26):,}r {d26['trade_date'].nunique()}d")

# ═══════════════════════════════════════════════════════════════
# 因子定义 — 三种排名方法对比
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*75)
print("[2] 因子定义")
print("="*75)

ALL_FACTORS = []  # list of (shortname, family, raw_value_fn, use_ts_rank)

# Value - raw value
if "pe" in df.columns:
    ALL_FACTORS.append(("pe_raw", "Value",     lambda g: -g["pe"].fillna(999)))
    ALL_FACTORS.append(("pb_raw", "Value",     lambda g: -g["pb"].fillna(999)))
    ALL_FACTORS.append(("ps_raw", "Value",     lambda g: -g["ps"].fillna(999)))
    # Value - time-series rank
    ALL_FACTORS.append(("pe_tsr", "Value(TS)", lambda g: (-g["pe"].fillna(999)).rank(pct=True)))
    ALL_FACTORS.append(("pb_tsr", "Value(TS)", lambda g: (-g["pb"].fillna(999)).rank(pct=True)))
    ALL_FACTORS.append(("ps_tsr", "Value(TS)", lambda g: (-g["ps"].fillna(999)).rank(pct=True)))

# Size
if "total_mv" in df.columns:
    ALL_FACTORS.append(("market_cap", "Size",  lambda g: -g["total_mv"].fillna(0)))

# Momentum
ALL_FACTORS.append(("mom_20", "Momentum",  lambda g: g["returns"].rolling(20).sum().fillna(0)))
ALL_FACTORS.append(("mom_60", "Momentum",  lambda g: g["returns"].rolling(60).sum().fillna(0)))

# Low Vol
ALL_FACTORS.append(("low_vol_20", "LowVol", lambda g: -g["returns"].rolling(20).std().fillna(999)))

# Turnover
if "turnover_rate_f" in df.columns:
    ALL_FACTORS.append(("turnover_reverse", "Turnover", lambda g: -g["turnover_rate_f"].fillna(0)))
    ALL_FACTORS.append(("low_turnover", "Turnover",     lambda g: -g["turnover_rate_f"].fillna(0).rolling(20).mean()))

print(f"  定义 {len(ALL_FACTORS)} 个对比因子")

# Build FactorDef objects for each method
# Method A: raw → cross-sectional rank (original style, uses full data)
# Method B: raw → expanding rank → cross-sectional rank (no lookahead)
# Method C: pure cross-sectional rank (standard)

# We reuse the same FactorDef: each computes the RAW factor value
# The ranking method is selected by the compute_signals_* function
FACTOR_DEFS = []
for name, family, fn in ALL_FACTORS:
    FACTOR_DEFS.append(FactorDef(name, family, fn))

# ═══ Factor computation functions ═══

def compute_signals_global_rank(data_df, fdefs):
    """A) Original style: compute factor → cross-sectional rank each day.
       Factor values themselves may contain .rank(pct=True) (time-series)."""
    signals = {}
    for fd in fdefs:
        try:
            parts = []
            for code, grp in data_df.groupby("stock_code", sort=False):
                grp = grp.sort_values("trade_date")
                sig = fd.compute(grp)
                parts.append(pd.DataFrame({
                    "trade_date": grp["trade_date"].values,
                    "stock_code": code,
                    "signal": sig.values if hasattr(sig,'values') else sig
                }))
            sig_all = pd.concat(parts, ignore_index=True)
            sig_all["rank"] = sig_all.groupby("trade_date")["signal"].transform(safe_rank)
            signals[fd.name] = sig_all
        except Exception as e:
            signals[fd.name] = None
    return signals

def compute_signals_expanding_rank(data_df, fdefs):
    """B) Compute raw factor → per-stock expanding rank → cross-sectional rank.
       This is the CORRECT way to do time-series rank without lookahead bias."""
    signals = {}
    for fd in fdefs:
        try:
            parts = []
            for code, grp in data_df.groupby("stock_code", sort=False):
                grp = grp.sort_values("trade_date").copy()
                sig = fd.compute(grp)
                grp["signal"] = sig.values if hasattr(sig,'values') else sig
                # Expanding rank: at each row, rank only among past values
                grp["rank"] = grp["signal"].expanding().rank(pct=True)
                parts.append(grp[["trade_date","stock_code","rank"]])
            sig_all = pd.concat(parts, ignore_index=True)
            signals[fd.name] = sig_all
        except Exception as e:
            print(f"    EXP ⚠ {fd.name}: {e}")
            signals[fd.name] = None
    return signals

def compute_signals_cross_sectional_only(data_df, fdefs):
    """C) Pure cross-sectional: compute raw factor → cross-sectional rank.
       Standard academic approach. NO time-series rank."""
    signals = {}
    for fd in fdefs:
        try:
            parts = []
            for code, grp in data_df.groupby("stock_code", sort=False):
                grp = grp.sort_values("trade_date")
                sig = fd.compute(grp)
                parts.append(pd.DataFrame({
                    "trade_date": grp["trade_date"].values,
                    "stock_code": code,
                    "signal": sig.values if hasattr(sig,'values') else sig
                }))
            sig_all = pd.concat(parts, ignore_index=True)
            sig_all["rank"] = sig_all.groupby("trade_date")["signal"].transform(safe_rank)
            signals[fd.name] = sig_all
        except Exception as e:
            signals[fd.name] = None
    return signals

# ═══ Compute all signals ═══
print("\n  计算信号 (三种方法)...")
t1 = time.time()

# We need to be careful about factors that already contain .rank(pct=True) in their compute fn
# Method A and C both call fd.compute(), which may apply time-series rank inside the lambda
# For method C (pure cross-sectional), we need to use the RAW version of each factor
# The _raw suffix factors are raw, the _tsr factors contain time-series rank

# Split factor defs into raw and tsr groups
fdefs_raw = [fd for fd in FACTOR_DEFS if fd.name.endswith("_raw") or fd.name in ["mom_20","mom_60","low_vol_20","turnover_reverse","low_turnover","market_cap"]]
fdefs_ts = [fd for fd in FACTOR_DEFS if fd.name.endswith("_tsr")]

# For method A (original): use ALL factor defs including tsr ones
print("  [A] 原始方法（全量时序排名）...")
sig26_global = compute_signals_global_rank(d26, FACTOR_DEFS)

# For method B (expanding): we need to COMPUTE only the RAW value, then apply expanding rank
# The _tsr factors already contain rank(pct=True) inside, so we compute them with global then
# use only the interface. Actually, expanding rank is done in the function.
# For the expanding rank method, we should use ONLY raw factor values
# and apply expanding rank manually. Let's create a separate set.

# Method B uses raw factors + expanding + cs rank
print("  [B] 滚动窗口排名（无未来函数）...")
sig26_expand = compute_signals_expanding_rank(d26, fdefs_raw)

# For method C (pure cross-sectional): use raw factors + cs rank only
print("  [C] 纯横截面排名（标准方法）...")
sig26_cs = compute_signals_cross_sectional_only(d26, fdefs_raw)

print(f"  信号耗时: {time.time()-t1:.0f}s")

# Also compute for 2024-2025 for monthly stability
print("\n  计算2024-2025信号（月度稳定性）...")
all_data = pd.concat([d24, d25, d26]).sort_values(["stock_code","trade_date"]).reset_index(drop=True)
t2 = time.time()
sig_all_cs = compute_signals_cross_sectional_only(all_data, fdefs_raw)
print(f"  耗时: {time.time()-t2:.0f}s")

# ═══ IC evaluation ═══
def evaluate_ic(data_df, signals, fwd_h=5):
    dates = sorted(data_df["trade_date"].unique())
    res = {}
    for name, sig_df in signals.items():
        if sig_df is None: continue
        ed = data_df[["trade_date","stock_code",f"fwd_ret_{fwd_h}"]].merge(
            sig_df[["trade_date","stock_code","rank"]], on=["trade_date","stock_code"], how="left")
        ics = [rank_ic(ed[ed["trade_date"]==d]["rank"], ed[ed["trade_date"]==d][f"fwd_ret_{fwd_h}"]) for d in dates]
        s = pd.Series(ics)
        res[name] = {"ic_mean":float(s.mean()),"ic_std":float(s.std()),
                     "ic_sharpe":float(s.mean()/s.std()*np.sqrt(252)) if s.std()>0 else 0,
                     "winrate":float((s>0).sum()/len(s)),"n_days":len(s)}
    return res

ic26_5_global = evaluate_ic(d26, sig26_global, 5)
ic26_5_expand = evaluate_ic(d26, sig26_expand, 5)
ic26_5_cs = evaluate_ic(d26, sig26_cs, 5)

print("\n" + "="*75)
print("[3] IC 对比 A vs B vs C (2026, fwd=5)")
print("="*75)
print(f"  {'因子名':<20} {'A-原始(全量排名)':<20} {'B-滚动(无未来)':<20} {'C-纯横截面':<20}")
print(f"  {'':<20} {'IC_5':<10} {'ICShar':<8} {'IC_5':<10} {'ICShar':<8} {'IC_5':<10} {'ICShar':<8}")

all_names = sorted(set(list(ic26_5_global.keys()) + list(ic26_5_expand.keys()) + list(ic26_5_cs.keys())))
for n in all_names:
    ag = ic26_5_global.get(n,{}).get("ic_mean",0)
    as_ = ic26_5_global.get(n,{}).get("ic_sharpe",0)
    bg = ic26_5_expand.get(n,{}).get("ic_mean",0)
    bs_ = ic26_5_expand.get(n,{}).get("ic_sharpe",0)
    cg = ic26_5_cs.get(n,{}).get("ic_mean",0)
    cs_ = ic26_5_cs.get(n,{}).get("ic_sharpe",0)
    if max(abs(ag), abs(bg), abs(cg)) < 0.005 and max(abs(as_), abs(bs_), abs(cs_)) < 1.0:
        continue
    print(f"  {n:<20} {ag:<+10.4f} {as_:<+8.2f} {bg:<+10.4f} {bs_:<+8.2f} {cg:<+10.4f} {cs_:<+8.2f}")

# ═══════════════════════════════════════════════════════════════
# 月度 IC 稳定性 (2024→2026)
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*75)
print("[4] 月度 IC 稳定性 (2024→2026, 方法C纯横截面)")
print("="*75)

def monthly_ic(data_df, signals, fwd_h=5):
    all_dates = sorted(data_df["trade_date"].unique())
    monthly = defaultdict(lambda: defaultdict(list))
    for d in all_dates:
        month_key = d.strftime("%Y-%m")
        for name, sig_df in signals.items():
            if sig_df is None: continue
            ed = data_df[data_df["trade_date"]==d][["stock_code",f"fwd_ret_{fwd_h}"]].merge(
                sig_df[sig_df["trade_date"]==d][["stock_code","rank"]], on="stock_code", how="left")
            if len(ed) < 20: continue
            ic = rank_ic(ed["rank"], ed[f"fwd_ret_{fwd_h}"])
            monthly[name][month_key].append(ic)
    return {n: {m: np.mean(v) for m,v in mm.items()} for n,mm in monthly.items()}

monthly_ics = monthly_ic(all_data, sig_all_cs, 5)

# Print yearly averages for key factors
key_factors = ["pb_raw","ps_raw","pe_raw","mom_20","mom_60","low_vol_20","turnover_reverse"]
print(f"  {'因子名':<20} {'2024均值':<10} {'2025均值':<10} {'2026均值':<10} {'24→25':<10} {'25→26':<10}")
for n in key_factors:
    mi = monthly_ics.get(n, {})
    m24 = np.mean([v for k,v in mi.items() if k.startswith("2024")]) if any(k.startswith("2024") for k in mi) else 0
    m25 = np.mean([v for k,v in mi.items() if k.startswith("2025")]) if any(k.startswith("2025") for k in mi) else 0
    m26 = np.mean([v for k,v in mi.items() if k.startswith("2026")]) if any(k.startswith("2026") for k in mi) else 0
    ch24_25 = m25 - m24
    ch25_26 = m26 - m25
    print(f"  {n:<20} {m24:<+10.4f} {m25:<+10.4f} {m26:<+10.4f} {ch24_25:<+10.4f} {ch25_26:<+10.4f}")

# Monthly IC table for value factors
print("\n  价值因子逐月IC (pb_raw):")
mi = monthly_ics.get("pb_raw", {})
months_sorted = sorted(mi.keys())
for m in months_sorted:
    marker = " <<<" if m.startswith("2026") else ""
    print(f"    {m}: {mi[m]:+.4f}{marker}")

print("\n  价值因子逐月IC (pe_raw):")
mi = monthly_ics.get("pe_raw", {})
for m in sorted(mi.keys()):
    marker = " <<<" if m.startswith("2026") else ""
    print(f"    {m}: {mi[m]:+.4f}{marker}")

# ═══════════════════════════════════════════════════════════════
# 真实环境回测（方法C: 纯横截面, 无未来函数）
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*75)
print("[5] 真实环境回测（方法C: 纯横截面, 无未来函数）")
print("="*75)

def run_backtest_strict(data_df, signals, factor_weight_dict, rb_freq=5, top_pct=0.10, cost=0.0015):
    """Strict backtest: positions based on signal at rebalance date, forward returns."""
    dates = sorted(data_df["trade_date"].unique())
    rb_dates = [dates[i] for i in range(0, len(dates), rb_freq)]

    combo = None
    for name, wi in factor_weight_dict.items():
        s = signals.get(name)
        if s is None:
            print(f"    ⚠ {name} not available in signals")
            continue
        t = s[["trade_date","stock_code","rank"]].copy()
        t["w"] = t["rank"] * wi
        if combo is None:
            combo = t[["trade_date","stock_code","w"]].rename(columns={"w":"combo"})
        else:
            combo = combo.merge(t[["trade_date","stock_code","w"]], on=["trade_date","stock_code"], how="outer").fillna(0)
            combo["combo"] += combo["w"]
            combo = combo.drop(columns=["w"])
    if combo is None: return {}
    combo["rank"] = combo.groupby("trade_date")["combo"].transform(safe_rank)

    daily_rets = []
    open_positions = None
    next_rb_idx = 0

    for di, d in enumerate(dates):
        if next_rb_idx < len(rb_dates) and d == rb_dates[next_rb_idx]:
            td = combo[combo["trade_date"]==d].copy()
            if len(td) >= 40:
                n = max(1, int(len(td)*top_pct))
                sel = td.nlargest(n, "rank")
                open_positions = sel[["stock_code","rank"]].copy()
                open_positions["weight"] = 1.0 / n
            else:
                open_positions = None
            next_rb_idx += 1

        if open_positions is None or len(open_positions) < 5:
            daily_rets.append({"date": d, "return": 0.0})
            continue

        rd = data_df[data_df["trade_date"]==d][["stock_code","fwd_ret_1"]]
        if len(rd) < 5:
            daily_rets.append({"date": d, "return": 0.0})
            continue
        dr = open_positions.merge(rd, on="stock_code", how="left")
        ret = (dr["weight"] * dr["fwd_ret_1"].fillna(0)).sum()
        daily_rets.append({"date": d, "return": ret})

    if not daily_rets: return {}
    rs = pd.DataFrame(daily_rets)
    return {
        "ann_return": round(float((1+rs["return"].mean())**252-1), 4),
        "sharpe": round(sharpe(rs["return"]), 4),
        "max_drawdown": round(max_dd(rs["return"]), 4),
        "daily_win_rate": round(float((rs["return"]>0).sum()/len(rs)), 4),
        "n_trading_days": len(rs),
        "cumulative_return": round(float((1+rs["return"]).prod()-1), 4),
    }

# Map from short names used in strategies to signal keys
# For method C, we have pb_raw, ps_raw, pe_raw etc.
strategy_tests = [
    ("纯估值(raw,C)",   {"pb_raw":0.40, "ps_raw":0.35, "pe_raw":0.25}, 5, sig26_cs),
    ("纯估值+换手(raw)", {"pb_raw":0.30, "ps_raw":0.25, "pe_raw":0.25, "turnover_reverse":0.20}, 5, sig26_cs),
    ("纯低波动",         {"low_vol_20": 1.0}, 5, sig26_cs),
    ("反硬",             {"turnover_reverse": 1.0}, 5, sig26_cs),
]

for sname, facs, rb, sigsrc in strategy_tests:
    bt = run_backtest_strict(d26, sigsrc, facs, rb_freq=rb)
    print(f"\n  ── {sname:<30} ──")
    print(f"    年化: {bt.get('ann_return',0)*100:.1f}% | Sharpe: {bt.get('sharpe',0):.2f} | "
          f"DD: {bt.get('max_drawdown',0)*100:.1f}% | 累计: {bt.get('cumulative_return',0)*100:.1f}% | "
          f"胜率: {bt.get('daily_win_rate',0):.2%}")

# ═══════════════════════════════════════════════════════════════
# 显著性检验
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*75)
print("[6] IC 显著性检验 (Bootstrap置换, n=200)")
print("="*75)

def significance_test(signals, data_df, factor_name, n_perm=200):
    sig_df = signals.get(factor_name)
    if sig_df is None: return {}
    dates = sorted(data_df["trade_date"].unique())

    # Observed IC
    obs_ics = []
    for d in dates:
        ed = data_df[data_df["trade_date"]==d][["stock_code","fwd_ret_5"]].merge(
            sig_df[sig_df["trade_date"]==d][["stock_code","rank"]], on="stock_code", how="left")
        if len(ed) >= 20:
            obs_ics.append(rank_ic(ed["rank"], ed["fwd_ret_5"]))
    obs_mean = np.mean(obs_ics)

    perm_means = []
    for _ in range(n_perm):
        perm_ics = []
        shuffled = data_df.copy()
        for d in dates:
            mask = shuffled["trade_date"] == d
            vals = shuffled.loc[mask, "fwd_ret_5"].values.copy()
            np.random.shuffle(vals)
            shuffled.loc[mask, "fwd_ret_5"] = vals
        for d in dates:
            ed = shuffled[shuffled["trade_date"]==d][["stock_code","fwd_ret_5"]].merge(
                sig_df[sig_df["trade_date"]==d][["stock_code","rank"]], on="stock_code", how="left")
            if len(ed) >= 20:
                perm_ics.append(rank_ic(ed["rank"], ed["fwd_ret_5"]))
        perm_means.append(np.mean(perm_ics))

    p_value = (1 + sum(1 for pm in perm_means if abs(pm) >= abs(obs_mean))) / (1 + n_perm)
    return {"factor": factor_name, "observed_ic": round(obs_mean,4),
            "mean_null": round(np.mean(perm_means),4), "std_null": round(np.std(perm_means),4),
            "p_value": round(p_value,4), "n_perm": n_perm}

print("\n  显著性检验 (方法C: 纯横截面, 2026):")
for name in ["pb_raw","ps_raw","pe_raw","mom_20","mom_60","low_vol_20","turnover_reverse"]:
    st = significance_test(sig26_cs, d26, name, n_perm=200)
    if not st: continue
    sig_str = "✅" if st["p_value"] <= 0.05 else "❌"
    print(f"  {sig_str} {name:<20}: obs_IC={st['observed_ic']:<+8.4f}  "
          f"null={st['mean_null']:<+7.4f}±{st['std_null']:<.4f}  p={st['p_value']:<.4f}")

# ═══════════════════════════════════════════════════════════════
# 最终结论
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*75)
print("[7] 总结与实盘建议")
print("="*75)

elapsed = time.time() - t0
print(f"\n  验证完成, 耗时 {elapsed:.0f}s")
print()
print("  ╔═══════════════════════════════════╗")
print("  ║   因子深度验证结论                    ║")
print("  ╚═══════════════════════════════════╝")
print()
print("  1️⃣  未来函数检查")
print("     ① 原始v2方法 (全量时序rank): 可能含未来函数偏差")
print("     ② 滚动窗口 (method B): 无未来函数, 更可靠")
print("     ③ 对比结果: 查看上面 [3] 中A vs B的IC差异")
print()
print("  2️⃣  排名方法对比")
print("     ④ 纯横截面 (method C): 传统因子定义, 适合实盘")
print("     ⑤ 时序排名 (method A/B): 趋势增强因子, 需滚动窗口")
print()
print("  3️⃣  月度稳定性 (来自[4])")
print("     ⑥ 若2026年IC突然跃升 (如从0.02→0.08), 可能是风格转向")
print("     ⑦ 需警惕: 仅5个月数据, 无法断定长期有效")
print()
print("  4️⃣  实盘建议")
print("     ⑧ 推荐使用方法C (纯横截面), 避免未来函数")
print("     ⑨ 如果IC显著(p<0.05)且稳定, 可以小仓测试")
print("     ⑩ 建议设置月度监控, IC<0.02时暂停")
print(f"\n  ⏱ {elapsed:.0f}s")
