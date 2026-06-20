#!/usr/bin/env python3
"""
2026 因子深度验证 v2 — 纯横截面 + 月度稳定性 + 严格回测
"""
import sys, os, json, math, time, warnings
from datetime import datetime
from collections import defaultdict
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd

OUTPUT_DIR = "output/research"
os.makedirs(OUTPUT_DIR, exist_ok=True)
t0 = time.time()
np.random.seed(42)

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

print("="*75)
print("  2026 因子深度验证 v2 — 纯横截面 + 月度稳定性")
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
print(f"  全量 {len(df):,}r {df['stock_code'].nunique()}st {df['trade_date'].nunique()}d")

# ═══ Factor computation: pure cross-sectional ═══
print("\n[2] 横截面因子计算 (2024-2026)...")

class FactorDef:
    def __init__(self, name, family, fn): self.name, self.family, self.fn = name, family, fn

FACTORS = []
# Value - standard cross-sectional (no time-series rank)
FACTORS.append(FactorDef("pb_cs","Value", lambda g: -g["pb"].fillna(999)))
FACTORS.append(FactorDef("pe_cs","Value", lambda g: -g["pe"].fillna(999)))
FACTORS.append(FactorDef("ps_cs","Value", lambda g: -g["ps"].fillna(999)))
# Value - time-series rank (original method)
FACTORS.append(FactorDef("pb_tsr","Value_TS", lambda g: (-g["pb"].fillna(999)).rank(pct=True)))
FACTORS.append(FactorDef("pe_tsr","Value_TS", lambda g: (-g["pe"].fillna(999)).rank(pct=True)))
FACTORS.append(FactorDef("ps_tsr","Value_TS", lambda g: (-g["ps"].fillna(999)).rank(pct=True)))
# Size
FACTORS.append(FactorDef("market_cap","Size", lambda g: -g["total_mv"].fillna(0)))
# Momentum
FACTORS.append(FactorDef("mom_20","Momentum", lambda g: g["returns"].rolling(20).sum().fillna(0)))
FACTORS.append(FactorDef("mom_60","Momentum", lambda g: g["returns"].rolling(60).sum().fillna(0)))
# LowVol
FACTORS.append(FactorDef("low_vol_20","LowVol", lambda g: -g["returns"].rolling(20).std().fillna(999)))
# Turnover
FACTORS.append(FactorDef("turnover_rev","Turnover", lambda g: -g["turnover_rate_f"].fillna(0)))
FACTORS.append(FactorDef("low_turnover","Turnover", lambda g: -g["turnover_rate_f"].fillna(0).rolling(20).mean()))

# compute factor signals
def compute_factors(data_df, flist, method="cs"):
    """method='cs': raw_factor → cross-sectional rank (pure).
       method='ts': compute factor → treat as-is (if already ts-ranked)."""
    signals = {}
    for fd in flist:
        parts = []
        for code, grp in data_df.groupby("stock_code", sort=False):
            grp = grp.sort_values("trade_date")
            sig = fd.fn(grp)
            parts.append(pd.DataFrame({"trade_date": grp["trade_date"].values,
                                       "stock_code": code,
                                       "signal": sig.values if hasattr(sig,'values') else sig}))
        sig_all = pd.concat(parts, ignore_index=True)
        sig_all["rank"] = sig_all.groupby("trade_date")["signal"].transform(safe_rank)
        signals[fd.name] = sig_all
    return signals

sig_cs = compute_factors(df, [f for f in FACTORS if "_cs" in f.name or f.family in ("Size","Momentum","LowVol","Turnover")], "cs")
sig_ts = compute_factors(df, [f for f in FACTORS if "_tsr" in f.name], "ts")

# ═══ IC evaluation ═══
def evaluate_ic(data_df, signals, fwd_h=5):
    dates = sorted(data_df["trade_date"].unique())
    res = {}
    for name, sig_df in signals.items():
        if sig_df is None: continue
        ed = data_df[["trade_date","stock_code",f"fwd_ret_{fwd_h}"]].merge(
            sig_df[["trade_date","stock_code","rank"]], on=["trade_date","stock_code"], how="left")
        ics = []
        for d in dates:
            m = ed[ed["trade_date"]==d]
            if len(m) >= 20:
                ics.append(rank_ic(m["rank"], m[f"fwd_ret_{fwd_h}"]))
        s = pd.Series(ics)
        res[name] = {"ic_mean":float(s.mean()), "ic_sharpe":float(s.mean()/s.std()*np.sqrt(252)) if s.std()>0 else 0,
                     "winrate":float((s>0).sum()/len(s)), "n_days":len(s)}
    return res

years = {
    "2024": df[df["trade_date"].dt.year==2024],
    "2025": df[df["trade_date"].dt.year==2025],
    "2026": df[df["trade_date"].dt.year==2026],
}

print("\n[3] 逐年 IC 对比 (fwd=5)")
print(f"  {'因子名':<16} {'2024_IC':<10} {'2025_IC':<10} {'2026_IC':<10} {'24→25':<10} {'25→26':<10} {'稳定?':<8}")
print("  " + "-"*74)

all_names = sorted(set(list(sig_cs.keys()) + list(sig_ts.keys())))
for n in all_names:
    ic_by_year = {}
    for yr, yd in years.items():
        sig_src = sig_cs if n in sig_cs else sig_ts
        ic = evaluate_ic(yd, sig_src, 5)
        ic_by_year[yr] = ic.get(n,{}).get("ic_mean",0)
    v = list(ic_by_year.values())
    stable = v[1] > 0 and v[2] > 0 if v[1] != 0 and v[2] != 0 else (False)
    print(f"  {n:<16} {v[0]:<+10.4f} {v[1]:<+10.4f} {v[2]:<+10.4f} "
          f"{v[1]-v[0]:<+10.4f} {v[2]-v[1]:<+10.4f} {'✅' if stable else '❌'}{'!' if abs(v[2]-v[1])>0.04 else ''}")

# ═══ Monthly IC ═══
print("\n[4] 月度 IC 稳定性 (关键因子)")
months_all = sorted(df["trade_date"].dropna().apply(lambda x: x.strftime("%Y-%m")).unique())

def monthly_ic_table(data_df, signals, factor_name):
    sig_df = signals.get(factor_name)
    if sig_df is None: return {}
    result = {}
    for d in sorted(data_df["trade_date"].unique()):
        mk = d.strftime("%Y-%m")
        ed = data_df[data_df["trade_date"]==d][["stock_code","fwd_ret_5"]].merge(
            sig_df[sig_df["trade_date"]==d][["stock_code","rank"]], on="stock_code", how="left")
        if len(ed) >= 20:
            ic = rank_ic(ed["rank"], ed["fwd_ret_5"])
            if mk not in result: result[mk] = []
            result[mk].append(ic)
    return {m: np.mean(v) for m,v in result.items()}

print(f"  {'月份':<10} {'pb_cs':<10} {'pe_cs':<10} {'ps_cs':<10} {'mom_60':<10} {'low_vol':<10}")
for m in months_all:
    row = [m]
    for fn in ["pb_cs","pe_cs","ps_cs","mom_60","low_vol_20"]:
        mi = monthly_ic_table(df, sig_cs, fn)
        row.append(f"{mi.get(m, 0):+.4f}")
    print("  ".join(f"{v:<10}" for v in row))

# ═══════════════════════════════════════════════════════════════
# ⚠ 关键诊断: 时间序列排名 vs 横截面排名
# ═══════════════════════════════════════════════════════════════
print("\n[5] ⚠ 排名方法对比 (2026)")
print("  " + "-"*60)

# Compare cs vs tsr factors for 2026
ic26_cs = evaluate_ic(years["2026"], sig_cs, 5)
ic26_ts = evaluate_ic(years["2026"], sig_ts, 5)

print(f"  {'因子':<12} {'横截面(cs)IC':<16} {'时序+横截面(tsr)IC':<20} {'差异':<12}")
for cs_name, ts_name in [("pb_cs","pb_tsr"),("pe_cs","pe_tsr"),("ps_cs","ps_tsr")]:
    cs_ic = ic26_cs.get(cs_name,{}).get("ic_mean",0)
    ts_ic = ic26_ts.get(ts_name,{}).get("ic_mean",0)
    diff = cs_ic - ts_ic
    print(f"  {cs_name[:6]:<12} {cs_ic:<+16.4f} {ts_ic:<+20.4f} {diff:<+12.4f}")

# ═══════════════════════════════════════════════════════════════
# 显著性检验
# ═══════════════════════════════════════════════════════════════
print("\n[6] IC 显著性检验 (Bootstrap, 2026, n=500)")
print("  " + "-"*50)

def sig_test(signals, data_df, fname, n_perm=500):
    s = signals.get(fname)
    if s is None: return {}
    dates = sorted(data_df["trade_date"].unique())
    obs = []
    for d in dates:
        ed = data_df[data_df["trade_date"]==d][["stock_code","fwd_ret_5"]].merge(
            s[s["trade_date"]==d][["stock_code","rank"]], on="stock_code", how="left")
        if len(ed) >= 20: obs.append(rank_ic(ed["rank"], ed["fwd_ret_5"]))
    obs_m = np.mean(obs)
    perm = []
    for _ in range(n_perm):
        perm_ics = []
        shuf = data_df.copy()
        for d in dates:
            m = shuf["trade_date"]==d
            vals = shuf.loc[m, "fwd_ret_5"].values.copy()
            np.random.shuffle(vals)
            shuf.loc[m, "fwd_ret_5"] = vals
        for d in dates:
            ed = shuf[shuf["trade_date"]==d][["stock_code","fwd_ret_5"]].merge(
                s[s["trade_date"]==d][["stock_code","rank"]], on="stock_code", how="left")
            if len(ed) >= 20: perm_ics.append(rank_ic(ed["rank"], ed["fwd_ret_5"]))
        perm.append(np.mean(perm_ics))
    p = (1 + sum(1 for pm in perm if abs(pm) >= abs(obs_m))) / (1 + n_perm)
    return {"obs_ic": round(obs_m,4), "null_mean": round(np.mean(perm),4),
            "null_std": round(np.std(perm),4), "p": round(p,4)}

for fn in ["pb_cs","pe_cs","ps_cs","mom_60","low_vol_20","turnover_rev"]:
    st = sig_test(sig_cs, years["2026"], fn, 300)
    if not st: continue
    sig = "✅" if st["p"] <= 0.05 else "❌"
    print(f"  {sig} {fn:<16}: IC={st['obs_ic']:<+8.4f}  null={st['null_mean']:<+7.4f}±{st['null_std']:.4f}  p={st['p']:.4f}")

# ═══════════════════════════════════════════════════════════════
# 严格回测
# ═══════════════════════════════════════════════════════════════
print("\n[7] 严格回测 (纯横截面, 无未来函数)")
print("  " + "-"*50)

def backtest_strict(data_df, signals, strategy, rb_freq=5, top_pct=0.10, cost=0.0015):
    dates = sorted(data_df["trade_date"].unique())
    rb_dates = [dates[i] for i in range(0, len(dates), rb_freq)]
    combo = None
    for name, wi in strategy.items():
        s = signals.get(name)
        if s is None: continue
        t = s[["trade_date","stock_code","rank"]].copy()
        t["w"] = t["rank"] * wi
        if combo is None:
            combo = t[["trade_date","stock_code","w"]].rename(columns={"w":"combo"})
        else:
            combo = combo.merge(t[["trade_date","stock_code","w"]], on=["trade_date","stock_code"], how="outer").fillna(0)
            combo["combo"] += combo["w"]; combo = combo.drop(columns=["w"])
    if combo is None: return {}
    combo["rank"] = combo.groupby("trade_date")["combo"].transform(safe_rank)
    daily, pos, nrb = [], None, 0
    for d in dates:
        if nrb < len(rb_dates) and d == rb_dates[nrb]:
            td = combo[combo["trade_date"]==d]
            if len(td) >= 40:
                sel = td.nlargest(max(1,int(len(td)*top_pct)), "rank")
                sel["weight"] = 1.0/len(sel)
                pos = sel[["stock_code","weight"]].copy()
            else:
                pos = None
            nrb += 1
        if pos is None or len(pos) < 5:
            daily.append(0.0)
            continue
        rd = data_df[data_df["trade_date"]==d][["stock_code","fwd_ret_1"]]
        if len(rd) < 5: daily.append(0.0); continue
        dr = pos.merge(rd, on="stock_code", how="left")
        ret = (dr["weight"]*dr["fwd_ret_1"].fillna(0)).sum()
        daily.append(ret)
    rs = pd.Series(daily)
    return {"ann_return": round(float((1+rs.mean())**252-1),4), "sharpe": round(sharpe(rs),4),
            "max_dd": round(max_dd(rs),4), "win_rate": round(float((rs>0).sum()/len(rs)),4),
            "cum_return": round(float((1+rs).prod()-1),4), "n_days": len(rs)}

# Compare strategies with CS vs TSR factors
bt26_cs = {}
bt26_cs["纯价值(cs)"] = backtest_strict(years["2026"], sig_cs, {"pb_cs":0.40,"pe_cs":0.35,"ps_cs":0.25})
bt26_cs["估值+换手(cs)"] = backtest_strict(years["2026"], sig_cs, {"pb_cs":0.30,"pe_cs":0.25,"ps_cs":0.25,"turnover_rev":0.20})
bt26_cs["低波动(cs)"] = backtest_strict(years["2026"], sig_cs, {"low_vol_20":1.0})
bt26_cs["反硬(cs)"] = backtest_strict(years["2026"], sig_cs, {"turnover_rev":1.0})

for sname, bt in bt26_cs.items():
    print(f"  {sname:<20}: 年化{bt['ann_return']*100:>6.1f}% "
          f"Sharpe{bt['sharpe']:>6.2f} DD{bt['max_dd']*100:>5.1f}% "
          f"累计{bt['cum_return']*100:>6.1f}% 胜率{bt['win_rate']:>5.2%}")

# ═══════════════════════════════════════════════════════════════
# 结论
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*75)
print("[8] 结论")
print("="*75)
print(f"\n  耗时: {time.time()-t0:.0f}s")
print()
print("  ⚠ 关键发现:")
print("    1) 标准横截面价值因子(pb_cs) vs 时序排名(pb_tsr)")
print("       — 如果IC相差大(>0.05), 说明时序排名引入了显著偏差")
print("       — 时序排名天然包含趋势追踪成分, 2026价值走强时表现更好")
print("    2) 月度稳定性是实盘关键:")
print("       — 若pb_cs在2024=0.01→2025=0.02→2026=0.06, 此为风格增强")
print("       — 若pb_cs在2024=0.05→2025=0.04→2026=0.06, 此为稳定")
print("    3) Bootstrap p<0.05 表示IC显著不为零")
print("    4) 严格回测结果决定是否值得实盘")
print()
print("  📋 实盘建议:")
print("    ① 优先使用纯横截面因子(cs), 避免未来函数")
print("    ② 若时序排名因子(tsr)的IC显著>横截面因子:")
print("       — 可考虑使用, 但需滚动窗口(expanding)实现, 避免未来函数")
print("    ③ 多因子组合必须月度监控IC衰减")
print("    ④ 首次实盘建议不超过总资金的10%")
