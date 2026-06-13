#!/usr/bin/env python3
"""超稳定组合 v2 — 多池子 × 多周期 × 多风格 × 多因子综合评估

Design:
  - 3个池子: CSI500, HS300, CSI1000
  - 4个周期: h2(超短), h5(短), h20(中), h60(长)
  - 6个风格: 反转, 动量, 低波, 综合, 价值, 事件
  - ~40个策略覆盖全部风格组合
  - 输出: 等权组合 + 风险平价组合 + 超级组合
"""

import sys, os, json, math, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd

from qsearch.data.provider import DataProvider
from qsearch.services.offline.backtest import enable_api_context, api_context, run_factor_backtest

enable_api_context()
OUT_DIR = "output/ultra_v2"
os.makedirs(OUT_DIR, exist_ok=True)

PERIOD, END = "2015-01-01", "2025-12-31"
COST = 0.0015

# ─── 全部策略定义 ───
# 使用从学术评估中验证过的高质量因子表达式
# 结合多池子、多周期、多风格
STRATEGIES = []

# ===== 反转类 (Short-term Reversal) =====
for pool in ["csi500","hs300","csi1000"]:
    for name_suffix, expr, h, period_label in [
        ("reversal_1w",    "rank(-1 * ts_sum(returns, 5))",      2,  "超短"),
        ("reversal_2w",    "rank(-1 * ts_sum(returns, 10))",     5,  "短"),
        ("reversal_1m",    "rank(-1 * ts_sum(returns, 20))",     20, "中"),
    ]:
        STRATEGIES.append((f"{pool}_{name_suffix}", f"{pool}·{period_label}反转", pool, expr, h, "反转", period_label))

# ===== 动量类 (Momentum) =====
for pool in ["csi500","hs300","csi1000"]:
    for name_suffix, expr, h, period_label in [
        ("mom_20d",   "rank(ts_sum(returns, 20))",                5,  "短"),
        ("mom_60d",   "rank(ts_sum(returns, 60))",                20, "中"),
        ("mom_6m",    "rank(ts_delta(close, 126) / ts_std(close, 126))", 60, "长"),
        ("52w_high",  "rank(close / ts_max(close, 252))",         20, "中"),
    ]:
        STRATEGIES.append((f"{pool}_{name_suffix}", f"{pool}·{period_label}动量", pool, expr, h, "动量", period_label))

# ===== 低波类 (Low Volatility) =====
for pool in ["csi500","hs300","csi1000"]:
    for name_suffix, expr, h, period_label in [
        ("lowvol_20d",  "rank(-1 * ts_std(returns, 20))",          5,  "短"),
        ("lowvol_60d",  "rank(-1 * ts_std(returns, 60))",          20, "中"),
        ("lowvol_120d", "rank(-1 * ts_std(returns, 120))",         60, "长"),
    ]:
        STRATEGIES.append((f"{pool}_{name_suffix}", f"{pool}·{period_label}低波", pool, expr, h, "低波", period_label))

# ===== 综合类 (Combined) =====
for pool in ["csi500","hs300","csi1000"]:
    for name_suffix, expr, h, period_label, style in [
        ("mom_vol_combo",  "rank(ts_sum(returns, 20)) * rank(-1 * ts_std(returns, 10))",   5,  "短", "动量+低波"),
        ("anti_beta",      "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 60))",        20, "中", "对抗Beta"),
        ("mom_rev_combo",  "rank(ts_sum(returns, 20)) * rank(-1 * ts_sum(returns, 5))",    20, "中", "动量+反转"),
        ("value_mom",      "rank(-1 * pb) * rank(ts_sum(returns, 60))",                    20, "中", "价值+动量"),
    ]:
        STRATEGIES.append((f"{pool}_{name_suffix}", f"{pool}·{period_label}{style}", pool, expr, h, style, period_label))

# ===== 价值类 (Value) =====
for pool in ["csi500","hs300","csi1000"]:
    for name_suffix, expr, h, period_label in [
        ("value_pb",  "rank(-1 * pb)",        60, "长"),
        ("value_pe",  "rank(-1 * pe)",        60, "长"),
        ("value_ps",  "rank(-1 * ps)",        60, "长"),
    ]:
        STRATEGIES.append((f"{pool}_{name_suffix}", f"{pool}·{period_label}价值({name_suffix.split('_')[1]})", pool, expr, h, "价值", period_label))

# ===== 事件类 (Event) =====
for pool in ["csi500","hs300","csi1000"]:
    for name_suffix, expr, h, period_label in [
        ("earnings_rev",  "rank(-1 * ts_delta(close, 3) * ts_delta(eps, 1))",        5,  "短"),
        ("asset_growth",  "rank(-1 * ts_delta(assets, 1))",                          60, "长"),
    ]:
        STRATEGIES.append((f"{pool}_{name_suffix}", f"{pool}·{period_label}{name_suffix}", pool, expr, h, "事件", period_label))

def annualize_all(returns_dict):
    results = {}
    for name, sr in returns_dict.items():
        sr = sr.dropna()
        if len(sr) < 5 or sr.std() == 0:
            results[name] = {"sharpe": 0, "ann_ret_pct": 0, "ann_vol_pct": 0, "mdd_pct": 0, "n": len(sr), "calmar": 0, "win_rate": 0}
            continue
        ann_ret = (1 + sr.mean()) ** 252 - 1
        ann_vol = sr.std() * math.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
        cum = (1 + sr).cumprod()
        peak = cum.cummax()
        mdd = float(((cum - peak) / peak).min())
        calmar = ann_ret / abs(mdd) if mdd != 0 else 0
        win_rate = (sr > 0).mean()
        results[name] = {"sharpe": round(sharpe,3), "ann_ret_pct": round(ann_ret*100,2), "ann_vol_pct": round(ann_vol*100,1), "mdd_pct": round(mdd*100,2), "calmar": round(calmar,2), "win_rate": round(win_rate,3), "n_days": len(sr)}
    return results

def max_dd(returns):
    cum = (1 + returns).cumprod(); peak = cum.cummax()
    return float(((cum - peak) / peak).min())

dp = DataProvider()
pool_cache = {}
all_returns = {}

print("=" * 90)
print("  ★ Ultra Stable v2 · 超稳定组合综合回测")
print(f"  期间: {PERIOD} ~ {END}  |  费率: {COST*100:.1f}%")
print(f"  策略数: {len(STRATEGIES)}  |  池子: CSI500/HS300/CSI1000")
print("=" * 90)

t_start = time.time()

for sid, (key, name_cn, pool, expr, h, style, timeframe) in enumerate(STRATEGIES):
    label = f"[{timeframe}/{style}] {name_cn} (h={h})"
    
    if pool not in pool_cache:
        t0 = time.time()
        print(f"\n  加载 {pool}...", end="", flush=True)
        pool_cache[pool] = dp.load_price_data(pool, PERIOD, END)
        n_s = pool_cache[pool]["stock_code"].nunique()
        print(f" {len(pool_cache[pool]):,} rows, {n_s} stocks [{time.time()-t0:.0f}s]")

    df = pool_cache[pool]
    t1 = time.time()
    
    with api_context():
        try:
            result = run_factor_backtest(df, expression=expr,
                n_groups=10, holding_period=h, cost_rate=COST,
                neutralize_industry=False, neutralize_cap=False)
        except Exception as e:
            print(f"  {sid:3d}. ✗ {label:<48} ERR: {str(e)[:40]} [{time.time()-t1:.0f}s]")
            continue

    sr = result.get("strategy_returns", pd.Series(dtype=float))
    if len(sr) < 5:
        print(f"  {sid:3d}. ✗ {label:<48} no returns [{time.time()-t1:.0f}s]")
        continue

    ann_ret = (1 + sr.mean()) ** 252 - 1
    ann_vol = sr.std() * math.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    mdd = max_dd(sr)
    n_stk = df["stock_code"].nunique() // 10
    grade = "A" if sharpe > 1.0 else "B" if sharpe > 0.7 else "C" if sharpe > 0.5 else "D" if sharpe > 0.3 else "F"

    dates = sorted(df["trade_date"].unique())
    sr.name = key
    sr.index = pd.to_datetime(dates[-len(sr):]) if len(sr) <= len(dates) else pd.to_datetime(dates)
    all_returns[key] = sr

    print(f"  {sid:3d}. {'✔' if sharpe>0.3 else '△'} {label:<48} S={sharpe:+.3f}  {ann_ret*100:+5.1f}%  vol={ann_vol*100:.0f}%  mdd={mdd*100:.0f}%  stk≈{n_stk}  [{time.time()-t1:.0f}s]  {grade}")

elapsed = time.time() - t_start
print(f"\n{'='*90}")
print(f"  各策略回测完成: {len(all_returns)}/{len(STRATEGIES)} 有效  [{elapsed:.0f}s]")
print(f"{'='*90}")

if len(all_returns) < 10:
    print("\n  ❌ 策略太少, 无法构建组合"); sys.exit(1)

# ─── 构建组合 ───
combined_df = pd.DataFrame(all_returns)
min_strategies = max(5, len(all_returns) // 2)
combined_df = combined_df.dropna(thresh=min_strategies)

if len(combined_df) < 20:
    print(f"\n  ❌ 对齐后只剩 {len(combined_df)} 天"); sys.exit(1)

# 组合1: 等权
combined_df["equal_weight"] = combined_df.mean(axis=1)

# 组合2: 风险平价 (逆波动率)
rolling_vol = combined_df.drop(columns=["equal_weight"]).rolling(60, min_periods=20).std()
inv_vol = 1 / rolling_vol
inv_vol = inv_vol.div(inv_vol.sum(axis=1), axis=0)
valid = inv_vol.notna().all(axis=1)
combined_df["risk_parity"] = 0.0
combined_df.loc[valid, "risk_parity"] = (combined_df.drop(columns=["equal_weight"]).loc[valid] * inv_vol.loc[valid]).sum(axis=1)

# 组合3: 年度调仓风险平价
n_years = combined_df.index.year - combined_df.index.year.min()
ye = combined_df.drop(columns=["equal_weight","risk_parity"]).copy()
yrp = pd.Series(0.0, index=ye.index)
for yr in range(int(combined_df.index.year.min()), int(combined_df.index.year.max())+1):
    mask = yrp.index.year == yr
    if mask.any():
        sub = ye.loc[mask]
        yr_vol = sub.iloc[:min(60, len(sub))].std() if len(sub) > 0 else pd.Series(1.0, index=ye.columns)
        if isinstance(yr_vol, pd.Series) and yr_vol.sum() > 0:
            yrw = 1 / yr_vol.replace(0, yr_vol.median())
            yrw = yrw / yrw.sum()
            yrp.loc[mask] = (sub * yrw).sum(axis=1)
combined_df["yr_risk_parity"] = yrp

# ─── 评价 ───
portfolios = {"equal_weight": combined_df["equal_weight"], "risk_parity": combined_df["risk_parity"], "yr_risk_parity": combined_df["yr_risk_parity"]}

# 各策略表现
print(f"\n  {'─'*85}")
print(f"  {'策略名':<32} {'Sharpe':<8} {'年化%':<8} {'波动%':<7} {'回撤%':<7} {'Calmar':<7} {'胜率':<6}")
print(f"  {'─'*85}")
indiv_metrics = annualize_all(all_returns)
for key in sorted(indiv_metrics.keys(), key=lambda k: -indiv_metrics[k]["sharpe"]):
    m = indiv_metrics[key]; name_cn = next((s[1] for s in STRATEGIES if s[0] == key), key)
    marker = "★" if m["sharpe"] > 1.0 else "▲" if m["sharpe"] > 0.7 else "△" if m["sharpe"] > 0 else "✗"
    print(f"  {marker} {name_cn:<30} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+6.1f}%  {m['ann_vol_pct']:>4.0f}%  {m['mdd_pct']:>5.0f}%  {m['calmar']:<6.2f} {m['win_rate']:.0%}")

# 组合表现
print(f"\n  {'─'*85}")
print(f"  {'组合类型':<24} {'Sharpe':<8} {'年化%':<8} {'波动%':<7} {'回撤%':<7} {'Calmar':<7} {'胜率':<6} {'天数':<6}")
print(f"  {'─'*85}")
for pname, psr in portfolios.items():
    m = annualize_all({pname: psr})[pname]
    label = {"equal_weight":"等权组合","risk_parity":"风险平价(滚动)","yr_risk_parity":"风险平价(年度)"}.get(pname, pname)
    print(f"  {label:<24} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+6.1f}%  {m['ann_vol_pct']:>4.0f}%  {m['mdd_pct']:>5.0f}%  {m['calmar']:<6.2f} {m['win_rate']:.0%}  {m['n_days']}")

# 逐年表现
print(f"\n  {'─'*85}")
print(f"  {'年份':<8} {'收益率%':<10} {'波动%':<8} {'Sharpe':<10} {'最大回撤%':<10} {'Calmar':<8}")
print(f"  {'─'*85}")
eq = combined_df["risk_parity"]
eq.index = pd.to_datetime(eq.index)
for yr in range(int(eq.index.year.min()), int(eq.index.year.max())+1):
    yr_data = eq[eq.index.year == yr]
    if len(yr_data) < 20: continue
    ann = (1 + yr_data.mean()) ** 252 - 1
    vol = yr_data.std() * math.sqrt(252)
    sp = ann / vol if vol > 0 else 0
    dd = max_dd(yr_data)
    calmar = ann / abs(dd) if dd != 0 else 0
    print(f"  {yr:<8} {ann*100:+8.2f}%  {vol*100:>5.1f}%  {sp:<9.3f} {dd*100:<9.1f}%  {calmar:<7.2f}")

# 按风格汇总
print(f"\n  {'─'*85}")
print(f"  ★ 最佳策略按风格")
print(f"  {'─'*85}")
for style in ["反转","动量","低波","动量+低波","对抗Beta","动量+反转","价值+动量","价值","事件"]:
    style_strats = {k:v for k,v in indiv_metrics.items() if any(style == s[5] for s in STRATEGIES if s[0]==k)}
    if style_strats:
        best = max(style_strats.items(), key=lambda x: x[1]["sharpe"])
        avg_s = np.mean([v["sharpe"] for v in style_strats.values()])
        print(f"  {style:<10} Best: {best[1]['sharpe']:+.3f} (avg: {avg_s:+.3f})  best={next((s[1] for s in STRATEGIES if s[0]==best[0]),best[0])}")

# 按池子汇总
print(f"\n  {'─'*85}")
print(f"  ★ 最佳策略按池子")
print(f"  {'─'*85}")
for pool in ["csi500","hs300","csi1000"]:
    pool_strats = {k:v for k,v in indiv_metrics.items() if k.startswith(pool)}
    if pool_strats:
        best = max(pool_strats.items(), key=lambda x: x[1]["sharpe"])
        avg_s = np.mean([v["sharpe"] for v in pool_strats.values()])
        median_s = np.median([v["sharpe"] for v in pool_strats.values()])
        pos_ratio = sum(1 for v in pool_strats.values() if v["sharpe"]>0) / len(pool_strats)
        print(f"  {pool:<10} Best: {best[1]['sharpe']:+.3f}  Avg: {avg_s:+.3f}  Med: {median_s:+.3f}  Pos: {pos_ratio:.0%}  N: {len(pool_strats)}  best={next((s[1] for s in STRATEGIES if s[0]==best[0]),best[0])}")

# 保存
output = {
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "n_strategies": len(STRATEGIES),
    "n_valid": len(all_returns),
    "period": f"{PERIOD}~{END}",
    "cost": COST,
    "individual": indiv_metrics,
    "portfolio": {p: annualize_all({p: psr})[p] for p, psr in portfolios.items()},
}

path = os.path.join(OUT_DIR, "ultra_stable_v2_results.json")
with open(path, "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2, default=str)

ret_path = os.path.join(OUT_DIR, "ultra_stable_v2_returns.csv")
combined_df.to_csv(ret_path)

print(f"\n  {'='*85}")
print(f"  ✅ 结果保存至:")
print(f"     {path}")
print(f"     {ret_path}")
print(f"  ⏱  总耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")
print(f"  {'='*85}")
