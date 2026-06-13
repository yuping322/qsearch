#!/usr/bin/env python3
"""
Ultra Stable v3 — 超级稳定组合完整回测
4池(CSI500/HS300/CSI1000/SZ50) × 3周期(h5短/h20中/h60长) × 6风格(反转/动量/低波/综合/价值/事件)

改进 vs v2:
- 使用 2018-2025 (与 mega_portfolio 一致，可直接对比)
- 增加 SZ50 池子
- 显式 flush 每个输出
- 保存完整 returns series 用于组合优化
- 逐年分析 + 风格/池子交叉分析
"""

import sys, os, json, math, time, warnings, traceback
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd

from qsearch.data.provider import DataProvider
from qsearch.services.offline.backtest import enable_api_context, api_context, run_factor_backtest

enable_api_context()

OUT_DIR = "output/ultra_v3"
os.makedirs(OUT_DIR, exist_ok=True)

PERIOD = "2018-01-01"
END = "2025-12-31"
COST = 0.0015

# ─── 完整策略定义 ───
# 使用 verified 最高质量因子表达式
STRATEGIES = []

# === 1. 反转类 (Short-term Reversal) ===
for pool in ["csi500","hs300","csi1000","sz50"]:
    STRATEGIES.append((f"{pool}_reversal_1w",   f"{pool}·短反转",  pool, "rank(-1 * ts_sum(returns, 5))",           5,  "反转", "短"))
    STRATEGIES.append((f"{pool}_reversal_2w",   f"{pool}·中反转",  pool, "rank(-1 * ts_sum(returns, 10))",          20, "反转", "中"))

# === 2. 动量类 (Momentum) ===
for pool in ["csi500","hs300","csi1000","sz50"]:
    STRATEGIES.append((f"{pool}_mom_20d",       f"{pool}·短动量",  pool, "rank(ts_sum(returns, 20))",                5,  "动量", "短"))
    STRATEGIES.append((f"{pool}_mom_60d",       f"{pool}·中动量",  pool, "rank(ts_sum(returns, 60))",                20, "动量", "中"))
    STRATEGIES.append((f"{pool}_mom_6m",        f"{pool}·长动量",  pool, "rank(ts_delta(close, 126) / ts_std(close, 126))", 60, "动量", "长"))
    STRATEGIES.append((f"{pool}_52w_high",      f"{pool}·52周高",  pool, "rank(close / ts_max(close, 252))",         20, "动量", "中"))

# === 3. 低波类 (Low Volatility) ===
for pool in ["csi500","hs300","csi1000","sz50"]:
    STRATEGIES.append((f"{pool}_lowvol_20d",    f"{pool}·短低波",  pool, "rank(-1 * ts_std(returns, 20))",           5,  "低波", "短"))
    STRATEGIES.append((f"{pool}_lowvol_60d",    f"{pool}·中低波",  pool, "rank(-1 * ts_std(returns, 60))",           20, "低波", "中"))
    STRATEGIES.append((f"{pool}_lowvol_120d",   f"{pool}·长低波",  pool, "rank(-1 * ts_std(returns, 120))",          60, "低波", "长"))

# === 4. 综合类 (Combined) ===
for pool in ["csi500","hs300","csi1000","sz50"]:
    STRATEGIES.append((f"{pool}_mom_vol_combo",  f"{pool}·动量+低波",  pool, "rank(ts_sum(returns, 20)) * rank(-1 * ts_std(returns, 10))",   5,  "综合", "短"))
    STRATEGIES.append((f"{pool}_anti_beta",      f"{pool}·对抗Beta",   pool, "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 60))",        20, "综合", "中"))
    STRATEGIES.append((f"{pool}_value_mom",      f"{pool}·价值+动量",  pool, "rank(-1 * pb) * rank(ts_sum(returns, 60))",                    20, "综合", "中"))

# === 5. 价值类 (Value) ===
for pool in ["csi500","hs300","csi1000","sz50"]:
    STRATEGIES.append((f"{pool}_value_pb",  f"{pool}·低PB",  pool, "rank(-1 * pb)",    60, "价值", "长"))
    STRATEGIES.append((f"{pool}_value_pe",  f"{pool}·低PE",  pool, "rank(-1 * pe)",    60, "价值", "长"))

# === 6. 事件类 (Event Driven) ===
for pool in ["csi500","hs300","csi1000","sz50"]:
    STRATEGIES.append((f"{pool}_earnings_rev",  f"{pool}·财报反转",  pool, "rank(-1 * ts_delta(close, 3) * ts_delta(eps, 1))",    5,  "事件", "短"))
    STRATEGIES.append((f"{pool}_asset_growth",  f"{pool}·资产增长",   pool, "rank(-1 * ts_delta(assets, 1))",                       60, "事件", "长"))

def calc_metrics(sr):
    sr = sr.dropna()
    if len(sr) < 10 or sr.std() == 0:
        return {"sharpe":0,"ann_ret_pct":0,"ann_vol_pct":0,"mdd_pct":0,"calmar":0,"win_rate":0,"n_days":len(sr)}
    ann_ret = (1 + sr.mean()) ** 252 - 1
    ann_vol = sr.std() * math.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + sr).cumprod()
    peak = cum.cummax()
    mdd = float(((cum - peak) / peak).min())
    calmar = ann_ret / abs(mdd) if mdd != 0 else 0
    return {"sharpe":round(sharpe,3), "ann_ret_pct":round(ann_ret*100,2), "ann_vol_pct":round(ann_vol*100,1),
            "mdd_pct":round(mdd*100,2), "calmar":round(calmar,2), "win_rate":round((sr>0).mean(),3), "n_days":len(sr)}

print("=" * 100, flush=True)
print("  ★ Ultra Stable v3 · 超稳定组合完整回测", flush=True)
print(f"  期间: {PERIOD} ~ {END}  |  费率: {COST*100:.1f}%  |  池子: CSI500/HS300/CSI1000/SZ50", flush=True)
print(f"  策略数: {len(STRATEGIES)}", flush=True)
print("=" * 100, flush=True)
print(flush=True)

dp = DataProvider()
pool_cache = {}
all_returns = {}
t_start = time.time()

for sid, (key, name_cn, pool, expr, h, style, timeframe) in enumerate(STRATEGIES):
    label = f"[{timeframe}/{style}] {name_cn} (h={h})"
    
    # Load pool data if not cached
    if pool not in pool_cache:
        t0 = time.time()
        print(f"  [{sid:3d}] 加载 {pool}...", end="", flush=True)
        try:
            pool_cache[pool] = dp.load_price_data(pool, PERIOD, END)
            n_s = pool_cache[pool]["stock_code"].nunique()
            n_r = len(pool_cache[pool])
            print(f" {n_r:,} rows, {n_s} stocks [{time.time()-t0:.0f}s]", flush=True)
        except Exception as e:
            print(f" ❌ 加载失败: {e}", flush=True)
            continue

    df = pool_cache[pool]
    t1 = time.time()
    
    with api_context():
        try:
            result = run_factor_backtest(df, expression=expr,
                n_groups=10, holding_period=h, cost_rate=COST,
                neutralize_industry=False, neutralize_cap=False)
        except Exception as e:
            print(f"  [{sid:3d}] ✗ {label:<50} ERR: {str(e)[:60]} [{time.time()-t1:.0f}s]", flush=True)
            traceback.print_exc()
            continue

    sr = result.get("strategy_returns", pd.Series(dtype=float))
    if len(sr) < 5:
        print(f"  [{sid:3d}] ✗ {label:<50} no returns [{time.time()-t1:.0f}s]", flush=True)
        continue

    ann_ret = (1 + sr.mean()) ** 252 - 1
    ann_vol = sr.std() * math.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + sr).cumprod()
    peak = cum.cummax()
    mdd = float(((cum - peak) / peak).min())
    n_stk = df["stock_code"].nunique() // 10
    grade = "A" if sharpe > 1.0 else "B" if sharpe > 0.7 else "C" if sharpe > 0.5 else "D" if sharpe > 0.3 else "F"

    # Align dates
    dates = sorted(df["trade_date"].unique())
    sr.name = key
    sr.index = pd.to_datetime(dates[-len(sr):]) if len(sr) <= len(dates) else pd.to_datetime(dates)
    all_returns[key] = sr

    marker = "✔" if sharpe > 0.3 else "△" if sharpe > 0 else "✗"
    print(f"  [{sid:3d}] {marker} {label:<50} S={sharpe:+.3f}  {ann_ret*100:+5.1f}%  vol={ann_vol*100:.0f}%  mdd={mdd*100:.0f}%  stk≈{n_stk}  [{time.time()-t1:.0f}s]  {grade}", flush=True)

elapsed = time.time() - t_start
print(flush=True)
print(f"{'='*100}", flush=True)
print(f"  回测完成: {len(all_returns)}/{len(STRATEGIES)} 有效  总耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)", flush=True)
print(f"{'='*100}", flush=True)

if len(all_returns) < 10:
    print("\n  ❌ 策略太少，无法构建组合", flush=True)
    sys.exit(1)

# ─── 构建组合 ───
combined_df = pd.DataFrame(all_returns)
min_strategies = max(5, len(all_returns) // 2)
combined_df = combined_df.dropna(thresh=min_strategies)

if len(combined_df) < 20:
    print(f"\n  ❌ 对齐后只剩 {len(combined_df)} 天", flush=True)
    sys.exit(1)

print(f"\n  对齐后: {len(combined_df)} 天 × {len(combined_df.columns)} 策略", flush=True)

# 组合1: 等权
combined_df["equal_weight"] = combined_df.mean(axis=1)

# 组合2: 风险平价 (滚动60d逆波动率)
rolling_vol = combined_df.drop(columns=["equal_weight"]).rolling(60, min_periods=20).std()
inv_vol = 1 / rolling_vol
inv_vol = inv_vol.div(inv_vol.sum(axis=1), axis=0)
valid = inv_vol.notna().all(axis=1)
combined_df["risk_parity"] = 0.0
combined_df.loc[valid, "risk_parity"] = (combined_df.drop(columns=["equal_weight"]).loc[valid] * inv_vol.loc[valid]).sum(axis=1)

# 组合3: 年度调仓风险平价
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

# ─── 单项策略评价 ───
print(f"\n  {'─'*95}", flush=True)
print(f"  {'#':<4}{'策略名':<36} {'Sharpe':<8} {'年化%':<8} {'波动%':<7} {'回撤%':<7} {'Calmar':<7} {'胜率':<6}", flush=True)
print(f"  {'─'*95}", flush=True)
all_metrics = {}
for key in sorted(all_returns.keys()):
    m = calc_metrics(all_returns[key])
    all_metrics[key] = m
    marker = "★" if m["sharpe"] > 1.0 else "▲" if m["sharpe"] > 0.7 else "△" if m["sharpe"] > 0 else "✗"
    # Find original name
    orig = next((s[1] for s in STRATEGIES if s[0] == key), key)
    print(f"  {marker} {orig:<36} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+6.1f}%  {m['ann_vol_pct']:>4.0f}%  {m['mdd_pct']:>5.0f}%  {m['calmar']:<6.2f} {m['win_rate']:.0%}", flush=True)

# ─── 组合表现 ───
portfolios = {"equal_weight": combined_df["equal_weight"], "risk_parity": combined_df["risk_parity"], "yr_risk_parity": combined_df["yr_risk_parity"]}
print(f"\n  {'─'*95}", flush=True)
print(f"  {'组合类型':<28} {'Sharpe':<8} {'年化%':<8} {'波动%':<7} {'回撤%':<7} {'Calmar':<7} {'胜率':<6} {'天数':<6}", flush=True)
print(f"  {'─'*95}", flush=True)
portfolio_metrics = {}
for pname, psr in portfolios.items():
    m = calc_metrics(psr)
    portfolio_metrics[pname] = m
    label = {"equal_weight":"等权组合","risk_parity":"风险平价(滚动60d)","yr_risk_parity":"风险平价(年度调仓)"}.get(pname, pname)
    print(f"  {label:<28} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+6.1f}%  {m['ann_vol_pct']:>4.0f}%  {m['mdd_pct']:>5.0f}%  {m['calmar']:<6.2f} {m['win_rate']:.0%}  {m['n_days']}", flush=True)

# ─── 逐年分析 ───
print(f"\n  {'─'*95}", flush=True)
print(f"  ★ 逐年表现 (风险平价组合)", flush=True)
print(f"  {'年份':<8} {'收益率%':<10} {'波动%':<8} {'Sharpe':<10} {'最大回撤%':<10} {'Calmar':<8} {'交易天数':<8}", flush=True)
print(f"  {'─'*95}", flush=True)
rp = combined_df["risk_parity"]
rp.index = pd.to_datetime(rp.index)
for yr in range(int(rp.index.year.min()), int(rp.index.year.max())+1):
    yr_data = rp[rp.index.year == yr]
    if len(yr_data) < 20: continue
    m = calc_metrics(yr_data)
    print(f"  {yr:<8} {m['ann_ret_pct']:+8.2f}%  {m['ann_vol_pct']:>5.1f}%  {m['sharpe']:<9.3f} {m['mdd_pct']:<9.1f}%  {m['calmar']:<7.2f} {m['n_days']:<8}", flush=True)

# ─── 按风格汇总 ───
print(f"\n  {'─'*95}", flush=True)
print(f"  ★ 按风格分析 (所有池子合并)", flush=True)
print(f"  {'─'*95}", flush=True)
for style in ["反转","动量","低波","综合","价值","事件"]:
    style_strats = {k:v for k,v in all_metrics.items() if any(style == s[5] for s in STRATEGIES if s[0]==k)}
    if not style_strats: continue
    best = max(style_strats.items(), key=lambda x: x[1]["sharpe"])
    avg_s = np.mean([v["sharpe"] for v in style_strats.values()])
    pos = sum(1 for v in style_strats.values() if v["sharpe"]>0)
    n = len(style_strats)
    best_name = next((s[1] for s in STRATEGIES if s[0]==best[0]), best[0])
    print(f"  {style:<8} Best: S={best[1]['sharpe']:+.3f}  Avg: S={avg_s:+.3f}  Pos: {pos}/{n}  Best={best_name}", flush=True)

# ─── 按池子汇总 ───
print(f"\n  {'─'*95}", flush=True)
print(f"  ★ 按池子分析", flush=True)
print(f"  {'─'*95}", flush=True)
for pool in ["csi500","hs300","csi1000","sz50"]:
    pool_strats = {k:v for k,v in all_metrics.items() if k.startswith(pool)}
    if not pool_strats: continue
    best = max(pool_strats.items(), key=lambda x: x[1]["sharpe"])
    avg_s = np.mean([v["sharpe"] for v in pool_strats.values()])
    med_s = np.median([v["sharpe"] for v in pool_strats.values()])
    pos = sum(1 for v in pool_strats.values() if v["sharpe"]>0)
    n = len(pool_strats)
    best_name = next((s[1] for s in STRATEGIES if s[0]==best[0]), best[0])
    best_ret = best[1]["ann_ret_pct"]
    print(f"  {pool:<10} Best: S={best[1]['sharpe']:+.3f}  Ret={best_ret:+.1f}%  Avg: {avg_s:+.3f}  Med: {med_s:+.3f}  Pos: {pos}/{n}  Best={best_name}", flush=True)

# ─── 按周期汇总 ───
print(f"\n  {'─'*95}", flush=True)
print(f"  ★ 按周期分析", flush=True)
print(f"  {'─'*95}", flush=True)
for h_label, h_val in [("短(h≤5)", 5), ("中(h=20)", 20), ("长(h≥60)", 60)]:
    h_strats = {k:v for k,v in all_metrics.items() if any(abs(h_val - s[4]) <= 5 if h_val < 60 else s[4] >= 60 for s in STRATEGIES if s[0]==k)}
    if not h_strats: continue
    avg_s = np.mean([v["sharpe"] for v in h_strats.values()])
    med_s = np.median([v["sharpe"] for v in h_strats.values()])
    pos = sum(1 for v in h_strats.values() if v["sharpe"]>0)
    n = len(h_strats)
    best = max(h_strats.items(), key=lambda x: x[1]["sharpe"])
    best_name = next((s[1] for s in STRATEGIES if s[0]==best[0]), best[0])
    print(f"  {h_label:<12} Best S={best[1]['sharpe']:+.3f}  Avg: {avg_s:+.3f}  Med: {med_s:+.3f}  Pos: {pos}/{n}  {best_name}", flush=True)

# ─── 最佳策略组合 ───
print(f"\n  {'─'*95}", flush=True)
print(f"  ★ Top-12 精选组合 (Sharpe最高且风格分散)", flush=True)
print(f"  {'─'*95}", flush=True)
# 取每个风格最佳1-2个 + 整体最高Sharpe补充
selected = []
styles_seen = set()
for key, m in sorted(all_metrics.items(), key=lambda x: -x[1]["sharpe"]):
    style_of_key = next((s[5] for s in STRATEGIES if s[0]==key), "")
    if style_of_key not in styles_seen and m["sharpe"] > 0.3:
        selected.append(key)
        styles_seen.add(style_of_key)
    if len(selected) >= 6: break

# 补充最高Sharpe
for key, m in sorted(all_metrics.items(), key=lambda x: -x[1]["sharpe"]):
    if key not in selected and m["sharpe"] > 0.3:
        selected.append(key)
    if len(selected) >= 12: break

if len(selected) >= 4:
    top_df = combined_df[selected].dropna()
    top_equal = top_df.mean(axis=1)
    # Risk parity for top
    top_vol = top_df.rolling(60, min_periods=20).std()
    top_inv = 1 / top_vol
    top_inv = top_inv.div(top_inv.sum(axis=1), axis=0)
    valid_top = top_inv.notna().all(axis=1)
    top_rp = pd.Series(0.0, index=top_df.index)
    top_rp.loc[valid_top] = (top_df.loc[valid_top] * top_inv.loc[valid_top]).sum(axis=1)
    
    for sel_name, sel_sr in [("精选等权", top_equal), ("精选风险平价", top_rp)]:
        m = calc_metrics(sel_sr)
        print(f"  {sel_name:<28} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+6.1f}%  {m['ann_vol_pct']:>4.0f}%  {m['mdd_pct']:>5.0f}%  {m['calmar']:<6.2f} {m['win_rate']:.0%}  {m['n_days']}", flush=True)
    
    print(f"  精选因子: {', '.join(selected[:12])}", flush=True)

# ─── 保存 ───
output = {
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "n_strategies": len(STRATEGIES),
    "n_valid": len(all_returns),
    "period": f"{PERIOD}~{END}",
    "cost": COST,
    "individual": all_metrics,
    "portfolio": portfolio_metrics,
    "by_style": {},
    "by_pool": {},
    "top12_selected": selected if 'selected' in dir() else []
}

# 按风格
for style in ["反转","动量","低波","综合","价值","事件"]:
    s = {k:v for k,v in all_metrics.items() if any(style == s2[5] for s2 in STRATEGIES if s2[0]==k)}
    if s: output["by_style"][style] = {"avg_sharpe": round(np.mean([v["sharpe"] for v in s.values()]),3), "n": len(s)}

# 按池子
for pool in ["csi500","hs300","csi1000","sz50"]:
    s = {k:v for k,v in all_metrics.items() if k.startswith(pool)}
    if s: output["by_pool"][pool] = {"avg_sharpe": round(np.mean([v["sharpe"] for v in s.values()]),3), "n": len(s)}

path = os.path.join(OUT_DIR, "ultra_stable_v3_results.json")
with open(path, "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2, default=str)

ret_path = os.path.join(OUT_DIR, "ultra_stable_v3_returns.csv")
combined_df.to_csv(ret_path)

print(flush=True)
print(f"{'='*100}", flush=True)
print(f"  ✅ 结果保存至:", flush=True)
print(f"     {path}", flush=True)
print(f"     {ret_path}", flush=True)
print(f"  ⏱  总耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)", flush=True)
print(f"{'='*100}", flush=True)
