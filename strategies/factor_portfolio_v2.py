#!/usr/bin/env python3
"""因子组合策略 v2 — OHLCV-only 因子 + A+ Mining 模式

基于 A+ Mining 2294 因子库的 OHLCV 兼容模式：
  核心层: Cov + Momentum + LowVol (A+ Mining 验证的最强纯量价模式)
  增强层: AntiBeta + 52wHigh + VWAP (正交因子)
  对冲层: TSM 时间序列动量衰减

Design: 8个因子 → 5个组合 (等权+风险平价)
"""
import sys, os, json, math, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from qsearch.data.provider import DataProvider
from qsearch.services.offline.backtest import enable_api_context, api_context, run_factor_backtest

enable_api_context()

OUT_DIR = "output/factor_v2"
os.makedirs(OUT_DIR, exist_ok=True)

PERIOD, END = "2020-01-01", "2025-12-31"
COST = 0.0015

# ─── 8个纯OHLCV因子定义 ───
# 全部只使用: open/high/low/close/volume/amount/vwap/pct_change(returns)/adv20
# 表达式逻辑源自 A+ Mining 验证模式 + 经典学术因子

FACTORS = [
    # ---- 核心层 (A+ Mining Cov模式) ----
    ("core_cov_vr5", "csi500",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(div(vwap, close)))",
     5, "Cov", "核心"),
    ("core_cov_vr10", "csi500",
     "rank(zscore(negate(ts_cov(volume, returns, 10))) + zscore(div(vwap, close)))",
     5, "Cov", "核心"),
    ("core_mom_lowvol", "csi500",
     "rank(zscore(ts_mean(returns, 20)) + zscore(negate(ts_std(returns, 10))))",
     5, "Mom+LowVol", "核心"),
    ("core_lowvol", "csi500",
     "rank(negate(ts_std(returns, 20)))",
     5, "LowVol", "核心"),

    # ---- 增强层 (正交因子) ----
    ("enh_anti_beta", "csi500",
     "rank(negate(ts_corr(returns, ts_mean(returns, 20), 60)))",
     5, "AntiBeta", "增强"),
    ("enh_52w_high", "csi500",
     "rank(close / ts_max(close, 252))",
     10, "52wHigh", "增强"),
    ("enh_vwap_ratio", "csi500",
     "rank(zscore(div(vwap, close)) + zscore(negate(volume / ts_mean(volume, 20))))",
     5, "VWAP+Vol", "增强"),

    # ---- 对冲层 (TSM 负IC) ----
    ("hdg_decay_mom", "csi500",
     "rank(negate(ts_mean(returns, 252)))",
     20, "TSM", "对冲"),
    ("hdg_up_decay", "csi500",
     "rank(negate(ts_mean(negate(ts_delta(close, 1)), 20)))",
     20, "TSM", "对冲"),
]

def annualize_all(returns_dict):
    results = {}
    for name, sr in returns_dict.items():
        sr = sr.dropna()
        if len(sr) < 10 or sr.std() == 0:
            results[name] = {"sharpe": 0, "ann_ret_pct": 0, "ann_vol_pct": 0, "mdd_pct": 0, "n_days": len(sr), "calmar": 0, "win_rate": 0}
            continue
        ann_ret = (1 + sr.mean()) ** 252 - 1
        ann_vol = sr.std() * math.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
        cum = (1 + sr).cumprod()
        peak = cum.cummax()
        mdd = float(((cum - peak) / peak).min())
        calmar = ann_ret / abs(mdd) if mdd != 0 else 0
        win_rate = (sr > 0).mean()
        results[name] = {
            "sharpe": round(sharpe, 3),
            "ann_ret_pct": round(ann_ret * 100, 2),
            "ann_vol_pct": round(ann_vol * 100, 1),
            "mdd_pct": round(mdd * 100, 2),
            "calmar": round(calmar, 2),
            "win_rate": round(win_rate, 3),
            "n_days": len(sr),
        }
    return results

def max_dd(returns):
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    return float(((cum - peak) / peak).min())

dp = DataProvider()
all_returns = {}

print("=" * 78)
print("  ★ 因子组合策略 v2 — OHLCV 兼容因子 + A+ Mining 模式")
print(f"  期间: {PERIOD} ~ {END}  |  费率: {COST*100:.1f}%  |  Top 10% long-only")
print(f"  因子: 9个(4核心+3增强+2对冲)  |  池: csi500")
print("=" * 78)

t_start = time.time()

# 加载数据
print("\n  加载数据...")
t0 = time.time()
df = dp.load_price_data("csi500", PERIOD, END)
print(f"  csi500: {len(df):,} rows, {df['stock_code'].nunique()} stocks [{time.time()-t0:.1f}s]")

# ─── 1. 运行单因子回测 ───
with api_context():
    for idx, (key, pool, expr, h, style, layer) in enumerate(FACTORS):
        label = f"[{layer}/{style}] {key}"
        t1 = time.time()
        try:
            result = run_factor_backtest(
                df, expression=expr,
                n_groups=10, holding_period=h,
                cost_rate=COST,
                neutralize_industry=False, neutralize_cap=False,
            )
            ret = result["strategy_returns"].dropna()
            if len(ret) > 10:
                ann_ret = (1 + ret.mean()) ** 252 - 1
                ann_vol = ret.std() * math.sqrt(252)
                sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
                mdd = max_dd(ret)
                all_returns[key] = result["strategy_returns"]
                print(f"  ✓ {label:<32} S={sharpe:.3f} α={ann_ret*100:+5.1f}% σ={ann_vol*100:.0f}% MDD={mdd*100:.0f}% n={len(ret)} [{time.time()-t1:.1f}s]")
            else:
                print(f"  ~ {label:<32} insufficient data: {len(ret)}d [{time.time()-t1:.1f}s]")
        except Exception as e:
            print(f"  ✗ {label:<32} ERROR: {str(e)[:60]} [{time.time()-t1:.1f}s]")

print(f"\n  运行完成: {len(all_returns)}/{len(FACTORS)} 因子 [{time.time()-t_start:.0f}s]")

if len(all_returns) < 4:
    print("\n  因子太少，退出")
    sys.exit(1)

# ─── 2. 构建组合 ───
combined_df = pd.DataFrame(all_returns)
combined_df = combined_df.dropna(thresh=max(3, len(all_returns)//2))
if len(combined_df) < 20:
    print(f"\n  对齐后只剩 {len(combined_df)} 天"); sys.exit(1)

# 各层因子名
core_keys = [k for k,_,_,_,_,ly in FACTORS if ly == "核心" and k in all_returns]
enh_keys = [k for k,_,_,_,_,ly in FACTORS if ly == "增强" and k in all_returns]
hdg_keys = [k for k,_,_,_,_,ly in FACTORS if ly == "对冲" and k in all_returns]

# 组合1: 核心层等权
if core_keys:
    combined_df["P1_Core"] = combined_df[core_keys].mean(axis=1)
# 组合2: 增强层等权
if enh_keys:
    combined_df["P2_Enhance"] = combined_df[enh_keys].mean(axis=1)
# 组合3: 全层等权 (不含对冲)
if core_keys and enh_keys:
    all_alpha = combined_df[core_keys + enh_keys].mean(axis=1)
    combined_df["P3_AlphaOnly"] = all_alpha
# 组合4: 全层+对冲 (Balanced 90% - Hedge 10%)
if core_keys and enh_keys and hdg_keys:
    balanced = combined_df[core_keys + enh_keys].mean(axis=1)
    hedge_s = combined_df[hdg_keys].mean(axis=1)
    combined_df["P4_Hedged"] = 0.90 * balanced - 0.10 * hedge_s
# 组合5: 风险平价 (逆波动率加权)
if core_keys and enh_keys:
    alpha_cols = core_keys + enh_keys
    rv = combined_df[alpha_cols].rolling(60, min_periods=20).std()
    w = 1.0 / rv.replace(0, np.nan)
    w = w.div(w.sum(axis=1), axis=0)
    valid = w.notna().all(axis=1)
    combined_df["P5_RiskParity"] = 0.0
    if valid.any():
        combined_df.loc[valid, "P5_RiskParity"] = (combined_df[alpha_cols].loc[valid] * w.loc[valid]).sum(axis=1)

portfolio_names = [k for k in combined_df.columns if k.startswith("P")]

# ─── 3. 单因子表现 ───
print(f"\n  {'─'*78}")
print(f"  {'单因子表现 (按Sharpe排序)':>78}")
print(f"  {'─'*78}")
factor_metrics = annualize_all(all_returns)
for key in sorted(factor_metrics.keys(), key=lambda k: -factor_metrics[k]["sharpe"]):
    m = factor_metrics[key]
    layer = "?"; style = "?"
    for k,_,_,_,s,l in FACTORS:
        if k == key: layer = l; style = s; break
    print(f"  [{layer:3s}/{style:<10s}] {key:<22s} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+6.1f}%  σ={m['ann_vol_pct']:>4.0f}%  D={m['mdd_pct']:>5.1f}%  C={m['calmar']:<5.2f}  W={m['win_rate']:.0%}")

# ─── 4. 组合表现 ───
print(f"\n  {'─'*78}")
print(f"  {'组合策略表现':>78}")
print(f"  {'─'*78}")
port_metrics = annualize_all({k: combined_df[k] for k in portfolio_names})
labels = {
    "P1_Core": "核心层(Cov+Mom+LowVol)",
    "P2_Enhance": "增强层(AntiBeta+52wHi+VWAP)",
    "P3_AlphaOnly": "全Alpha层(核心+增强)",
    "P4_Hedged": "全对冲(Alpha90-对冲10)",
    "P5_RiskParity": "风险平价(滚动60d)",
}
for pname in portfolio_names:
    m = port_metrics[pname]
    label = labels.get(pname, pname)
    print(f"  {label:<30s} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+6.1f}%  σ={m['ann_vol_pct']:>4.0f}%  D={m['mdd_pct']:>5.1f}%  C={m['calmar']:<5.2f}  W={m['win_rate']:.0%}  n={m['n_days']}")

# ─── 5. 逐年表现 (最佳组合) ───
best_pname = max(port_metrics.keys(), key=lambda k: port_metrics[k]["sharpe"])
best_psr = combined_df[best_pname]
best_psr.index = pd.to_datetime(best_psr.index)

print(f"\n  {'─'*78}")
print(f"  ★ 逐年表现 (最佳: {labels.get(best_pname, best_pname)})")
print(f"  {'─'*78}")
print(f"  {'年份':<8} {'收益率%':<10} {'波动%':<8} {'Sharpe':<10} {'回撤%':<10} {'Calmar':<8}")
for yr in range(int(best_psr.index.year.min()), int(best_psr.index.year.max())+1):
    yr_data = best_psr[best_psr.index.year == yr]
    if len(yr_data) < 20: continue
    ann = (1 + yr_data.mean()) ** 252 - 1
    vol = yr_data.std() * math.sqrt(252)
    sp = ann / vol if vol > 0 else 0
    dd = max_dd(yr_data)
    calmar = ann / abs(dd) if dd != 0 else 0
    print(f"  {yr:<8} {ann*100:+8.2f}%  {vol*100:>5.1f}%  {sp:<9.3f} {dd*100:<9.1f}%  {calmar:<7.2f}")

# ─── 6. 各层统计 ───
print(f"\n  {'─'*78}")
print(f"  ★ 层统计 (等权组合)")
print(f"  {'─'*78}")
for lname, keys in [("核心层(Cov+Mom+LowVol)", core_keys), ("增强层(AntiBeta+52w+VWAP)", enh_keys), ("对冲层(TSM衰减)", hdg_keys)]:
    if len(keys) >= 1:
        lm = annualize_all({k: all_returns[k] for k in keys})
        avg_s = sum(m["sharpe"] for n,m in lm.items())/len(lm)
        avg_r = sum(m["ann_ret_pct"] for n,m in lm.items())/len(lm)
        avg_v = sum(m["ann_vol_pct"] for n,m in lm.items())/len(lm)
        avg_d = sum(m["mdd_pct"] for n,m in lm.items())/len(lm)
        print(f"  {lname:<30s} {len(keys):2d}因子  Sharpe={avg_s:.3f}  α={avg_r:+.1f}%  σ={avg_v:.0f}%  MDD={avg_d:.1f}%")

# ─── 7. 层相关性 ───
if len(core_keys) >= 2 and len(enh_keys) >= 1:
    core_ret = combined_df[core_keys].mean(axis=1)
    enh_ret = combined_df[enh_keys].mean(axis=1)
    corr_ce = np.corrcoef(core_ret.dropna(), enh_ret.dropna())[0,1]
    print(f"\n  核心-增强相关性: {corr_ce:.4f} {'(低相关✓)' if abs(corr_ce) < 0.3 else '(相关较高)'}")
    if len(hdg_keys) >= 1:
        hdg_ret = combined_df[hdg_keys].mean(axis=1)
        corr_ch = np.corrcoef(core_ret.dropna(), hdg_ret.dropna())[0,1]
        corr_eh = np.corrcoef(enh_ret.dropna(), hdg_ret.dropna())[0,1]
        print(f"  核心-对冲相关性: {corr_ch:.4f}")
        print(f"  增强-对冲相关性: {corr_eh:.4f}")

# ─── 8. 保存结果 ───
full_metrics = {}
for k, m in factor_metrics.items():
    for _,k2,_,_,s,l in FACTORS:
        if k == k2: full_metrics[k] = {**m, "style": s, "layer": l}; break
    if k not in full_metrics:
        full_metrics[k] = {**m, "style": "?", "layer": "?"}

results_out = {
    "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "period": f"{PERIOD} ~ {END}",
    "cost_rate": COST,
    "factors": full_metrics,
    "portfolios": port_metrics,
    "best_portfolio": best_pname,
}
with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results_out, f, indent=2, ensure_ascii=False)

out_cols = [k for k in portfolio_names if k in combined_df]
combined_df[out_cols].to_csv(os.path.join(OUT_DIR, "returns.csv"))
print(f"\n  {'─'*78}")
print(f"  结果保存至: {OUT_DIR}/")
print(f"  总耗时: {time.time()-t_start:.0f}s")
print(f"  {'─'*78}")
