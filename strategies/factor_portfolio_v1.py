#!/usr/bin/env python3
"""因子组合策略 v1 — 基于A+ Mining 2294因子库的多层组合

Design:
  - Core层: Cov + GDHS + ESG (低换手高Sharpe锚点)
  - Alpha层: LHB + HSGT + Keyword (高Alpha引擎)
  - Hedge层: TSM时间序列动量 (对冲保护)
  - 5个组合变体测试不同配比

参考:
  - factor/factor/factors.json  (2294因子)
  - factor/因子明细附录.md
  - factor/因子验证目录.md
"""

import sys, os, json, math, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd

from qsearch.data.provider import DataProvider
from qsearch.services.offline.backtest import enable_api_context, api_context, run_factor_backtest

enable_api_context()

OUT_DIR = "output/factor_v1"
os.makedirs(OUT_DIR, exist_ok=True)

PERIOD, END = "2020-01-01", "2025-12-31"
COST = 0.0015
N_GROUPS = 10   # Top 10% long

# ─── 策略因子定义 ───
# 每个策略: (name, pool, expression, holding_period, layer)
# 因子选自 因子验证目录.md 的核心/增强/对冲层

# ===== CORE 层 (低换手高Sharpe) =====
CORE_FACTORS = [
    # Cov 协方差 (低TO ~10%)
    ("cov_vr_5_vwap_gdhs", "csi500",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(div(vwap, close)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
     5, "Cov"),
    ("ensemble_vwap_covamt_gdhs", "csi500",
     "rank(zscore(add(zscore(div(vwap, close)), zscore(negate(ts_cov(returns, amount, 5))))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
     5, "Cov"),
    # GDHS 股东户数 (极低TO 1-4%)
    ("gdhs_delta_mf", "csi500",
     "rank(zscore(negate(ts_delta(gdhs_change_pct, 5))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
     5, "GDHS"),
    ("gdhs_mf_tsmean3", "csi500",
     "rank(ts_mean(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)), 3))",
     10, "GDHS"),
    # ESG深度 (中低TO 8-10%)
    ("hsgt_msci_gdhs", "csi500",
     "rank(zscore(hsgt_daily_add_amount) + zscore(esg_msci_governance) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
     5, "ESG"),
    ("msci_score_profit_gdhs", "csi500",
     "rank(zscore(esg_msci_score) + zscore(yjbb_profit_yoy) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
     5, "ESG"),
]

# ===== ALPHA 层 (高Alpha) =====
ALPHA_FACTORS = [
    # LHB 龙虎榜 (高IC 0.25-0.31, 中高TO 15-17%)
    ("lhb_appear_buy_mf", "csi500",
     "rank(zscore(lhb_stat_appear_times) + zscore(lhb_stat_total_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
     5, "LHB"),
    ("lhb_stat_total_amount_mf", "csi500",
     "rank(zscore(lhb_stat_total_amount) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
     5, "LHB"),
    ("lhb_esg_gdhs_mf", "csi500",
     "rank(zscore(lhb_stat_appear_times) + zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
     5, "LHB"),
    # HSGT 沪深港通
    ("hsgt_accel_vwap_gdhs", "csi500",
     "rank(zscore(ts_delta(hsgt_daily_add_amount, 5)) + zscore(div(vwap, close)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
     5, "HSGT"),
    # 关键词热度+回购
    ("kw_repurchase_env", "csi500",
     "rank(zscore(keyword_total_heat) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
     5, "KW"),
]

# ===== HEDGE 层 (负IC, 极低TO) =====
# 注意: 这些因子在csi500池的h=20窗口表现最好
HEDGE_FACTORS = [
    ("decay_mom_252", "csi500",
     "rank(negate(ts_mean(returns, 252)))",
     20, "TSM"),
    ("up_decay", "csi500",
     "rank(negate(ts_mean(negate(ts_delta(close, 1)), 20)))",
     20, "TSM"),
]

def annualize_all(returns_dict):
    """Compute annualized metrics for each return series."""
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
pool_cache = {}
all_returns = {}  # name → daily return Series

print("=" * 78)
print("  ★ 因子组合策略 v1 — A+ Mining 因子库多层组合")
print(f"  期间: {PERIOD} ~ {END}  |  费率: {COST*100:.1f}%  |  Top 10% long-only")
print("=" * 78)

t_start = time.time()

# ─── 1. 运行所有单因子回测 ───
all_factor_defs = []
for factors, layer in [(CORE_FACTORS, "Core"), (ALPHA_FACTORS, "Alpha"), (HEDGE_FACTORS, "Hedge")]:
    for name, pool, expr, h, style in factors:
        all_factor_defs.append((name, pool, expr, h, style, layer))

for idx, (key, pool, expr, h, style, layer) in enumerate(all_factor_defs):
    label = f"[{layer}/{style}] {key} (h={h})"
    
    if pool not in pool_cache:
        t0 = time.time()
        pool_cache[pool] = dp.load_price_data(pool, PERIOD, END)
        n_s = pool_cache[pool]["stock_code"].nunique()
        print(f"\n  加载 {pool}: {len(pool_cache[pool]):,} rows, {n_s} stocks [{time.time()-t0:.1f}s]")
    
    df = pool_cache[pool]
    t1 = time.time()
    
    with api_context():
        try:
            result = run_factor_backtest(
                df, expression=expr,
                n_groups=N_GROUPS, holding_period=h,
                cost_rate=COST,
                neutralize_industry=False,
                neutralize_cap=False,
            )
            ret_series = result["strategy_returns"]
            n_dates = len(ret_series.dropna())
            ann_ret = (1 + ret_series.dropna().mean()) ** 252 - 1
            ann_vol = ret_series.dropna().std() * math.sqrt(252)
            sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
            all_returns[key] = ret_series
            print(f"  ✓ {label:<32} Sharpe={sharpe:>6.3f}  AnnRet={ann_ret*100:+5.1f}%  Vol={ann_vol*100:.0f}%  n={n_dates} [{time.time()-t1:.1f}s]")
        except Exception as e:
            print(f"  ✗ {label:<32} ERROR: {str(e)[:60]} [{time.time()-t1:.1f}s]")
            continue

print(f"\n  运行完成: {len(all_returns)}/{len(all_factor_defs)} 因子成功 [{time.time()-t_start:.0f}s]")

# ─── 2. 构建组合策略 ───
if len(all_returns) < 5:
    print("\n  因子太少，无法构建组合")
    sys.exit(1)

# 对齐日期
combined_df = pd.DataFrame(all_returns)
min_strats = max(5, len(all_returns) // 2)
combined_df = combined_df.dropna(thresh=min_strats)
if len(combined_df) < 20:
    print(f"\n  对齐后只剩 {len(combined_df)} 天"); sys.exit(1)

# 定义各层包含哪些因子
core_names = [f[0] for f in CORE_FACTORS if f[0] in all_returns]
alpha_names = [f[0] for f in ALPHA_FACTORS if f[0] in all_returns]
hedge_names = [f[0] for f in HEDGE_FACTORS if f[0] in all_returns]
lhb_names = [f[0] for f in ALPHA_FACTORS if f[0] in all_returns and f[4] == "LHB"]

# Strategy 1: Pure Core
if core_names:
    combined_df["1_Core"] = combined_df[core_names].mean(axis=1)

# Strategy 2: Pure Alpha
if alpha_names:
    combined_df["2_Alpha"] = combined_df[alpha_names].mean(axis=1)

# Strategy 3: Balanced (Core 60% + Alpha 40%)
if core_names and alpha_names:
    combined_df["3_Balanced"] = 0.60 * combined_df[core_names].mean(axis=1) + 0.40 * combined_df[alpha_names].mean(axis=1)

# Strategy 4: Full Hedge (Balanced 90% - Hedge 10%)
if core_names and alpha_names and hedge_names:
    balanced_series = 0.60 * combined_df[core_names].mean(axis=1) + 0.40 * combined_df[alpha_names].mean(axis=1)
    # Align hedge (h=20, daily) by forward-filling
    hedge_series = combined_df[hedge_names].mean(axis=1)
    combined_df["4_FullHedge"] = 0.90 * balanced_series - 0.10 * hedge_series

# Strategy 5: Pure LHB (对比)
if lhb_names:
    combined_df["5_PureLHB"] = combined_df[lhb_names].mean(axis=1)

# 策略组合
portfolio_names = [k for k in combined_df.columns if k not in all_returns]
portfolio_data = {k: combined_df[k] for k in portfolio_names}

# ─── 3. 单因子表现 ───
print(f"\n  {'─'*85}")
print(f"  {'单因子表现':>85}")
print(f"  {'─'*85}")
print(f"  {'因子名':<30} {'Sharpe':<8} {'年化%':<8} {'波动%':<7} {'回撤%':<7} {'Calmar':<7} {'胜率':<6}")
print(f"  {'─'*85}")
factor_results = annualize_all(all_returns)
for key in sorted(factor_results.keys(), key=lambda k: -factor_results[k]["sharpe"]):
    m = factor_results[key]
    print(f"  {key:<30} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+6.1f}%  {m['ann_vol_pct']:>4.0f}%  {m['mdd_pct']:>5.1f}%  {m['calmar']:<6.2f} {m['win_rate']:.0%}")

# ─── 4. 组合表现 ───
print(f"\n  {'─'*85}")
print(f"  {'组合策略表现':>85}")
print(f"  {'─'*85}")
print(f"  {'策略':<24} {'Sharpe':<8} {'年化%':<8} {'波动%':<7} {'回撤%':<7} {'Calmar':<7} {'胜率':<6} {'天数':<6}")
print(f"  {'─'*85}")
portfolio_metrics = annualize_all(portfolio_data)
for pname in [k for k in portfolio_names if k in portfolio_metrics]:
    m = portfolio_metrics[pname]
    label = {"1_Core":"核心层(Cov+GDHS+ESG)", "2_Alpha":"增强层(LHB+HSGT+KW)", "3_Balanced":"平衡组合(Core60+Alpha40)", "4_FullHedge":"全对冲(Balanced90-Hedge10)", "5_PureLHB":"纯LHB(对比)"}.get(pname, pname)
    print(f"  {label:<24} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+6.1f}%  {m['ann_vol_pct']:>4.0f}%  {m['mdd_pct']:>5.1f}%  {m['calmar']:<6.2f} {m['win_rate']:.0%}  {m['n_days']}")

# ─── 5. 逐年表现 (最佳组合) ───
best_portfolio_name = max(portfolio_metrics.keys(), key=lambda k: portfolio_metrics[k]["sharpe"])
best_portfolio = portfolio_data[best_portfolio_name]

print(f"\n  {'─'*85}")
print(f"  ★ 逐年表现 (最佳: {best_portfolio_name})")
print(f"  {'─'*85}")
print(f"  {'年份':<8} {'收益率%':<10} {'波动%':<8} {'Sharpe':<10} {'最大回撤%':<10} {'Calmar':<8}")
print(f"  {'─'*85}")
best_portfolio.index = pd.to_datetime(best_portfolio.index)
for yr in range(int(best_portfolio.index.year.min()), int(best_portfolio.index.year.max())+1):
    yr_data = best_portfolio[best_portfolio.index.year == yr]
    if len(yr_data) < 20: continue
    ann = (1 + yr_data.mean()) ** 252 - 1
    vol = yr_data.std() * math.sqrt(252)
    sp = ann / vol if vol > 0 else 0
    dd = max_dd(yr_data)
    calmar = ann / abs(dd) if dd != 0 else 0
    print(f"  {yr:<8} {ann*100:+8.2f}%  {vol*100:>5.1f}%  {sp:<9.3f} {dd*100:<9.1f}%  {calmar:<7.2f}")

# ─── 6. 各层统计 ───
print(f"\n  {'─'*85}")
print(f"  ★ 层统计 (等权组合)")
print(f"  {'─'*85}")
for layer_name, names in [("Core (稳定核心)", core_names), ("Alpha (增强Alpha)", alpha_names), ("Hedge (对冲)", hedge_names)]:
    if names and len(names) >= 1:
        layer_metrics = annualize_all({name: all_returns[name] for name in names})
        avg_sharpe = sum(m["sharpe"] for n, m in layer_metrics.items()) / len(layer_metrics)
        avg_ret = sum(m["ann_ret_pct"] for n, m in layer_metrics.items()) / len(layer_metrics)
        avg_vol = sum(m["ann_vol_pct"] for n, m in layer_metrics.items()) / len(layer_metrics)
        avg_mdd = sum(m["mdd_pct"] for n, m in layer_metrics.items()) / len(layer_metrics)
        print(f"  {layer_name:<25} {len(names):2d}个因子  Sharpe={avg_sharpe:.3f}  α={avg_ret:+.1f}%  σ={avg_vol:.0f}%  MDD={avg_mdd:.1f}%")

# ─── 7. 保存结果 ───
results_out = {
    "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "period": f"{PERIOD} ~ {END}",
    "cost_rate": COST,
    "n_groups": N_GROUPS,
    "factor_count": len(factor_results),
    "factor_metrics": {k: v for k, v in sorted(factor_results.items(), key=lambda x: -x[1]["sharpe"])},
    "portfolio_metrics": {k: v for k, v in sorted(portfolio_metrics.items(), key=lambda x: -x[1]["sharpe"])},
}
with open(os.path.join(OUT_DIR, "factor_portfolio_results.json"), "w") as f:
    json.dump(results_out, f, indent=2, ensure_ascii=False)

# 保存日收益率
combined_df_out = combined_df[[k for k in portfolio_names if k in combined_df]]
combined_df_out.to_csv(os.path.join(OUT_DIR, "factor_portfolio_returns.csv"))
print(f"\n  {'─'*85}")
print(f"  结果已保存到 {OUT_DIR}/")

t_end = time.time()
print(f"  总耗时: {t_end-t_start:.0f}s")
print(f"  {'─'*85}")
