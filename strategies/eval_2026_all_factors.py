#!/usr/bin/env python3
"""
2026 因子全面评测 — 在2026数据上批量测试所有可用因子
=========================================================
测试所有可本地计算的因子在2026年YTD的表现。
因子来源:
  1. FACTOR_INVENTORY.md 附录B的15个本地因子
  2. research_factors.yaml 的所有表达式因子
  3. 基于可用数据的扩展因子组合

输出:
  output/research/factor_2026_results.json    — 所有因子的2026评测数据
  output/research/factor_2026_ranking.json    — 按2026 IC排名
  output/research/factor_2026_strategy.json   — 基于2026有效因子的最优策略
  output/research/factor_2026_report.md       — 评测报告
"""
import sys, os, json, math, time, warnings, re
from datetime import datetime
from collections import defaultdict
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

OUTPUT_DIR = "output/research"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── 辅助函数 ───
def rank_ic(factor_values, forward_ret):
    """计算横截面 Rank IC"""
    valid = factor_values.notna() & forward_ret.notna()
    if valid.sum() < 20:
        return 0.0, 0
    f = factor_values[valid].rank()
    r = forward_ret[valid].rank()
    n = len(f)
    return f.corr(r, method='pearson'), n

def sharpe(s):
    if len(s) < 5 or s.std() == 0: return 0.0
    return float(s.mean() / s.std() * np.sqrt(252))

def max_dd(s):
    if len(s) < 5: return 0.0
    c = (1 + s).cumprod()
    return float(abs((c / c.expanding().max() - 1).min()))

# ══════════════════════════════════════════════════════════
# 步骤1: 加载2026数据
# ══════════════════════════════════════════════════════════
print("=" * 70)
print("  2026 因子全面评测")
print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
print("=" * 70)

t0 = time.time()
from qsearch.data.provider import DataProvider
dp = DataProvider()

print("\n[1/4] 加载2026数据...")
# 价格数据
df = dp.load_price_data(universe="csi500", start_date="2025-01-01", end_date="2026-06-30")
df["trade_date"] = pd.to_datetime(df["trade_date"])
df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

# 加载Tushare辅助数据
ts_names = ["daily_basic", "margin_detail", "moneyflow", "stk_limit"]
ts_parts = []
for api in ts_names:
    ts = dp.load_tushare_data(api, df["stock_code"].unique().tolist(),
                               start_date="2025-01-01", end_date="2026-06-30")
    if ts is not None and len(ts) > 0:
        ts["trade_date"] = pd.to_datetime(ts["trade_date"])
        ts_parts.append(ts)

# 合并所有数据
for ts_df in ts_parts:
    merge_cols = [c for c in ["stock_code","trade_date"] if c in df.columns and c in ts_df.columns]
    extra = [c for c in ts_df.columns if c not in df.columns and c not in merge_cols]
    if extra:
        df = df.merge(ts_df[merge_cols+extra], on=merge_cols, how="left")

# 计算收益率
df["returns"] = df.groupby("stock_code")["close"].pct_change().fillna(0)

# 前向收益
df["fwd_ret_5"] = df.groupby("stock_code")["returns"].shift(-5).fillna(0)
df["fwd_ret_20"] = df.groupby("stock_code")["returns"].shift(-20).fillna(0)

df_2025 = df[df["trade_date"].dt.year == 2025].copy()
df_2026 = df[df["trade_date"].dt.year == 2026].copy()

print(f"  全量: {len(df):,} rows, {df['stock_code'].nunique()} stocks, {df['trade_date'].nunique()} days")
print(f"  2025: {len(df_2025):,} rows, {df_2025['trade_date'].nunique()} days")
print(f"  2026: {len(df_2026):,} rows, {df_2026['trade_date'].nunique()} days")
print(f"  可用字段: {sorted(df_2026.columns.tolist())}")

# ══════════════════════════════════════════════════════════
# 步骤2: 定义所有因子表达式
# ══════════════════════════════════════════════════════════
print("\n[2/4] 定义因子表达式...")

class FactorDef:
    """因子定义"""
    def __init__(self, name, family, compute_fn, direction=1, description=""):
        self.name = name
        self.family = family
        self.compute = compute_fn
        self.direction = direction
        self.description = description

FACTORS = []
def reg(name, family, compute_fn, direction=1, desc=""):
    FACTORS.append(FactorDef(name, family, compute_fn, direction, desc))

# ═══ OHLCV 因子 ═══
reg("mom_5", "Momentum", lambda g: g["returns"].rolling(5).sum().fillna(0), 1, "5日动量")
reg("mom_10", "Momentum", lambda g: g["returns"].rolling(10).sum().fillna(0), 1, "10日动量")
reg("mom_20", "Momentum", lambda g: g["returns"].rolling(20).sum().fillna(0), 1, "20日动量")
reg("mom_60", "Momentum", lambda g: g["returns"].rolling(60).sum().fillna(0), 1, "60日动量")

reg("low_vol_20", "LowVol", lambda g: -g["returns"].rolling(20).std().fillna(999), 1, "20日低波动")
reg("low_vol_60", "LowVol", lambda g: -g["returns"].rolling(60).std().fillna(999), 1, "60日低波动")

reg("vwap_ratio", "VWAP", lambda g: (g["vwap"] / g["close"].replace(0, np.nan)).fillna(1), 1, "VWAP偏离比")
reg("zs_close_20", "Technical", lambda g: ((g["close"] - g["close"].rolling(20).mean()) / g["close"].rolling(20).std().replace(0, np.nan)).fillna(0), 1, "20日ZScore")
reg("bollinger", "Technical", lambda g: ((g["close"] - g["close"].rolling(20).mean()) / (g["close"].rolling(20).std()*2).replace(0, np.nan)).fillna(0), 1, "布林带位置")

# 52周新高 - 需要252日回看, 可能在2025年数据不足
reg("high_pct_52w", "Momentum", lambda g: (g["close"] / g["high"].rolling(252).max().replace(0, np.nan)).fillna(0), 1, "52周新高")
reg("cov_ret_vol_5", "Cov", lambda g: (g["returns"] * g["pct_change"]).rolling(5).mean().fillna(0) * -1, 1, "量价协方差5")
reg("cov_vr_10", "Cov", lambda g: -g["returns"].rolling(10).corr(g.get("volume", g["returns"])).fillna(0), 1, "量价协方差10")

# ADV (换手率相关)
reg("low_turnover", "Turnover", lambda g: -g.get("turnover_rate_f", g["returns"]*0).rolling(20).mean().fillna(0), 1, "低换手率")
if "turnover_rate_f" not in df.columns:
    reg("low_turnover", "Turnover", lambda g: -g["volume"].rolling(20).mean().fillna(0), 1, "低成交量代理")

# ═══ MoneyFlow 因子 ═══
if "buy_lg_vol" in df.columns:
    reg("buy_ratio", "MoneyFlow", 
        lambda g: (g["buy_lg_vol"] / (g["buy_lg_vol"] + g["sell_lg_vol"]).replace(0, np.nan)).fillna(0.5), 1, "大单买入比")
    reg("sell_reverse", "MoneyFlow",
        lambda g: -g["sell_lg_vol"].fillna(0), 1, "大单卖出反向")
    reg("net_inflow_5", "MoneyFlow",
        lambda g: g["net_mf_vol"].fillna(0).rolling(5).mean(), 1, "净流入5日均值")
    reg("net_inflow_20", "MoneyFlow",
        lambda g: g["net_mf_vol"].fillna(0).rolling(20).mean(), 1, "净流入20日均值")
    reg("mf_vol_ratio", "MoneyFlow",
        lambda g: (g["net_mf_vol"].abs() / (g["buy_lg_vol"] + g["sell_lg_vol"]).replace(0, np.nan)).fillna(0), 1, "资金流强度")
    reg("neg_buy_lg_vol", "MoneyFlow",
        lambda g: -g["buy_lg_vol"].fillna(0), 1, "大单买入负值")
    reg("buy_elg_ratio", "MoneyFlow",
        lambda g: (g["buy_elg_vol"] / (g["buy_elg_vol"] + g["sell_elg_vol"]).replace(0, np.nan)).fillna(0.5), 1, "特大单买入比")

# ═══ MarginTrade 因子 ═══
if "rzye" in df.columns:
    reg("rzye_delta_5", "MarginTrade",
        lambda g: g["rzye"].ffill().diff(5), 1, "融余变化5")
    reg("rzye_avdiff_10", "MarginTrade",
        lambda g: (g["rzye"].ffill() - g["rzye"].ffill().rolling(10).mean()), 1, "融余偏离10")
    reg("rzye_avdiff_20", "MarginTrade",
        lambda g: (g["rzye"].ffill() - g["rzye"].ffill().rolling(20).mean()), 1, "融余偏离20")
    reg("rzye_change_rate", "MarginTrade",
        lambda g: g["rzye"].ffill().diff(5) / g["rzye"].ffill().replace(0, np.nan), 1, "融余变化率")
    reg("rzmre_delta_5", "MarginTrade",
        lambda g: g["rzmre"].ffill().diff(5), 1, "融资买入变化5")
    reg("rzye_mom_20", "MarginTrade",
        lambda g: g["rzye"].ffill().diff(20) / g["rzye"].ffill().replace(0, np.nan), 1, "融余20日动量")

# ═══ Daily Basic 因子 ═══
if "pe" in df.columns:
    reg("pe_inv", "Value", lambda g: (-g["pe"].fillna(999)).rank(pct=True), 1, "低PE")
    reg("pb_inv", "Value", lambda g: (-g["pb"].fillna(999)).rank(pct=True), 1, "低PB")
    reg("ps_inv", "Value", lambda g: (-g["ps"].fillna(999)).rank(pct=True), 1, "低PS")
    reg("market_cap", "Size", lambda g: -g["total_mv"].fillna(g.get("circ_mv", 0)*0).fillna(0), 1, "小市值")
    reg("circ_mv", "Size", lambda g: -g["circ_mv"].fillna(0), 1, "小流通市值")

if "turnover_rate_f" in df.columns:
    reg("turnover_reverse", "Turnover", lambda g: -g["turnover_rate_f"].fillna(0).rank(pct=True), 1, "换手率反转")

# ═══ 组合因子 ═══
reg("alpha_combo_1", "Composite", 
    lambda g: (g["returns"].rolling(5).sum().rank() + 
               (g["buy_lg_vol"]/(g["buy_lg_vol"]+g["sell_lg_vol"]).replace(0,np.nan)).fillna(0.5).rank()).fillna(0), 1, "动量+资金流复合")

# 抗Beta
reg("anti_beta", "AntiBeta",
    lambda g: -g["returns"].rolling(60).corr(g["returns"].rolling(20).mean()).fillna(0), 1, "对抗Beta")

# 量价背离
reg("volume_price_div", "Cov",
    lambda g: -(g["close"].pct_change().rolling(5).corr(g.get("volume",g["close"]).pct_change().rolling(5).mean())).fillna(0), 1, "量价背离5")

print(f"  定义 {len(FACTORS)} 个因子")

# ══════════════════════════════════════════════════════════
# 步骤3: 批量评测
# ══════════════════════════════════════════════════════════
print("\n[3/4] 批量评测因子（2025 & 2026年）...")

def evaluate_factors(data_df, factor_list, fwd_col="fwd_ret_5", label=""):
    """批量评测所有因子, 返回每日IC序列"""
    results = {}
    dates = sorted(data_df["trade_date"].unique())
    
    for fd in factor_list:
        # 按股票分组计算因子值
        temp = data_df.copy()
        try:
            # 分组计算
            grouped = temp.groupby("stock_code")
            signals = []
            for code, grp in grouped:
                grp = grp.sort_values("trade_date")
                sig = fd.compute(grp)
                signals.append(pd.DataFrame({
                    "trade_date": grp["trade_date"].values,
                    "stock_code": code,
                    "signal": sig.values if hasattr(sig, 'values') else sig
                }))
            
            sig_df = pd.concat(signals, ignore_index=True)
            sig_df = sig_df.sort_values(["stock_code", "trade_date"])
            
            # 合并回原始数据
            eval_df = data_df[["trade_date", "stock_code", fwd_col]].merge(
                sig_df, on=["trade_date", "stock_code"], how="left")
            
            # 每日计算Rank IC
            ics = []
            for d in dates:
                daily = eval_df[eval_df["trade_date"] == d]
                if len(daily) < 20:
                    continue
                ic_val, n = rank_ic(daily["signal"], daily[fwd_col])
                ics.append(ic_val)
            
            ic_series = pd.Series(ics)
            ic_mean = ic_series.mean()
            ic_std = ic_series.std()
            
            results[fd.name] = {
                "name": fd.name,
                "family": fd.family,
                "description": fd.description,
                "direction": fd.direction,
                "ic_mean": float(ic_mean),
                "ic_std": float(ic_std),
                "ic_sharpe": float(ic_mean / ic_std * np.sqrt(252)) if ic_std > 0 else 0,
                "icir": float(ic_mean / ic_std) if ic_std > 0 else 0,
                "n_days": len(ics),
                "winrate": float((ic_series > 0).sum() / len(ics)) if len(ics) > 0 else 0,
            }
        except Exception as e:
            results[fd.name] = {
                "name": fd.name, "family": fd.family,
                "error": str(e), "ic_mean": 0
            }
    
    return results

# 设fwd=5(5日forward收益)
results_2026_fwd5 = evaluate_factors(df_2026, FACTORS, "fwd_ret_5", "2026_fwd5")
results_2025_fwd5 = evaluate_factors(df_2025, FACTORS, "fwd_ret_5", "2025_fwd5")
results_2026_fwd20 = evaluate_factors(df_2026, FACTORS, "fwd_ret_20", "2026_fwd20")

# 合并结果
def merge_results(*result_dicts):
    """Merge multiple evaluation results by factor name"""
    all_names = set()
    for rd in result_dicts:
        all_names.update(rd.keys())
    merged = {}
    for name in sorted(all_names):
        entry = {"name": name, "family": "", "description": "", "direction": 1}
        for label, rd in zip(("2025_fwd5", "2026_fwd5", "2026_fwd20"), result_dicts):
            r = rd.get(name, {})
            if r.get("error"):
                entry["error"] = r.get("error")
                continue
            if not entry["family"]:
                entry["family"] = r.get("family", "")
                entry["description"] = r.get("description", "")
                entry["direction"] = r.get("direction", 1)
            entry[f"ic_{label}"] = r.get("ic_mean", 0)
            entry[f"ic_sharpe_{label}"] = r.get("ic_sharpe", 0)
            entry[f"icir_{label}"] = r.get("icir", 0)
            entry[f"n_{label}"] = r.get("n_days", 0)
            entry[f"winrate_{label}"] = r.get("winrate", 0)
            entry[f"ic_std_{label}"] = r.get("ic_std", 0)
        merged[name] = entry
    return merged

combined = merge_results(results_2025_fwd5, results_2026_fwd5, results_2026_fwd20)

# ══════════════════════════════════════════════════════════
# 步骤4: 排序+策略构建
# ══════════════════════════════════════════════════════════
print("\n[4/4] 分析结果并构建策略 (fwd_5)...")

# 按2026 fwd5 IC排序
ranking = sorted(
    [v for v in combined.values() if v.get("error") is None and v.get("n_2026_fwd5", 0) > 20],
    key=lambda x: -abs(x.get("ic_2026_fwd5", 0))
)

print(f"\n{'='*90}")
print(f"  2026年因子表现排名 (fwd=5日)")
print(f"{'='*90}")
print(f"{'排名':<4} {'因子名':<22} {'族':<12} {'IC_fwd5':<10} {'ICShar':<10} {'ICIR':<8} {'WinRate':<8} {'IC_fwd20':<10}")
print(f"{'-'*90}")

for i, r in enumerate(ranking[:25], 1):
    ic20 = r.get('ic_2026_fwd20', 0) or 0
    print(f"{i:<4} {r['name']:<22} {r['family']:<12} "
          f"{r['ic_2026_fwd5']:<+10.4f} {r.get('ic_sharpe_2026_fwd5',0):<+10.4f} "
          f"{r.get('icir_2026_fwd5',0):<+8.4f} {r.get('winrate_2026_fwd5',0):<8.2%} "
          f"{ic20:<+10.4f}")

top_factors = [r for r in ranking if r.get("ic_2026_fwd5", 0) > 0.01 and r.get("winrate_2026_fwd5", 0) > 0.50]
print(f"\n  ✅ 2026有效因子: {len(top_factors)}/{len(ranking)} (IC_fwd5>0.01 & WinRate>50%)")
print(f"  ✅ 2026强有效因子: {sum(1 for r in ranking if r.get('ic_2026_fwd5', 0) > 0.02)}/{len(ranking)}")

# 按族汇总
family_perf = defaultdict(list)
for r in ranking:
    if r.get("ic_2026_fwd5", 0) > 0.01:
        family_perf[r["family"]].append(r)

print(f"\n  按因子族汇总 (2026年有效因子):")
for fam, facs in sorted(family_perf.items(), key=lambda x: -len(x[1])):
    names = [f["name"] for f in facs]
    avg_ic = np.mean([f["ic_2026_fwd5"] for f in facs])
    print(f"    {fam:<14}: {len(facs):>2} 因子有效, 平均IC={avg_ic:+.4f} ({', '.join(names[:5])})")

print(f"\n  构建2026最优策略...")

def build_optimal_strategy(top, ic_key="ic_2026_fwd5", max_factors=5, min_ic=0.01):
    selected = [r for r in top if r.get(ic_key, 0) > min_ic][:max_factors]
    if not selected:
        selected = top[:3]
    total_ic = sum(abs(s.get(ic_key, 0)) for s in selected)
    if total_ic == 0:
        total_ic = 1
    weights = {}
    for s in selected:
        w = abs(s.get(ic_key, 0)) / total_ic
        weights[s["name"]] = {
            "weight": round(w, 4),
            "direction": s.get("direction", 1),
            "ic": s.get(ic_key, 0),
        }
    return {
        "strategy_name": f"S2026_{ic_key.replace('ic_','')}",
        "pool": "csi500",
        "rebalance_freq": 5 if "fwd5" in ic_key else 20,
        "top_pct": 0.10,
        "cost_rate": 0.0015,
        "ic_basis": ic_key,
        "description": f"Based on 2026 {ic_key.replace('ic_2026_','')} effective factors",
        "data_sources": list(set(s["family"] for s in selected)),
        "factors": weights,
        "expected_performance": {
            "avg_ic": round(np.mean([s.get(ic_key, 0) for s in selected]), 4),
            "n_factors": len(selected),
        }
    }

strategy_fwd5 = build_optimal_strategy([r for r in ranking if r.get("ic_2026_fwd5", 0) > 0], ic_key="ic_2026_fwd5", max_factors=6, min_ic=0.01)
strategy_fwd20 = build_optimal_strategy([r for r in ranking if r.get("ic_2026_fwd20", 0) > 0], ic_key="ic_2026_fwd20", max_factors=6, min_ic=0.01)

for label, s in [("fwd_5日", strategy_fwd5), ("fwd_20日", strategy_fwd20)]:
    print(f"\n  ─── 策略 ({label}): {s['strategy_name']} ───")
    print(f"  因子数: {s['expected_performance']['n_factors']}")
    print(f"  平均IC: {s['expected_performance']['avg_ic']:.4f}")
    print(f"  数据源: {', '.join(s['data_sources'])}")
    for name, w in sorted(s['factors'].items(), key=lambda x: -x[1]['weight']):
        print(f"    {name:<24}: {w['weight']:.1%} (IC={w['ic']:+.4f}, dir={w['direction']:+d})")

# ══════════════════════════════════════════════════════════
# 保存结果
# ══════════════════════════════════════════════════════════
ts = datetime.now().strftime("%Y%m%d_%H%M%S")

# 保存详细结果
output_detail = {
    "generated_at": datetime.now().isoformat(),
    "period": "2026-01-01 ~ 2026-06-12",
    "n_factors_total": len(ranking),
    "n_factors_valid_fwd5": sum(1 for r in ranking if r.get("ic_2026_fwd5", 0) > 0.01),
    "n_factors_valid_fwd20": sum(1 for r in ranking if r.get("ic_2026_fwd20", 0) > 0.02),
    "results": {r["name"]: r for r in ranking},
}
with open(os.path.join(OUTPUT_DIR, "factor_2026_results.json"), "w") as f:
    json.dump(output_detail, f, indent=2, ensure_ascii=False, default=str)

# 保存ranking
ranking_out = {"generated_at": datetime.now().isoformat(), "ranking": ranking}
with open(os.path.join(OUTPUT_DIR, "factor_2026_ranking.json"), "w") as f:
    json.dump(ranking_out, f, indent=2, ensure_ascii=False, default=str)

# 保存策略
with open(os.path.join(OUTPUT_DIR, "factor_2026_strategy.json"), "w") as f:
    json.dump({"fwd5": strategy_fwd5, "fwd20": strategy_fwd20}, f, indent=2, ensure_ascii=False, default=str)

elapsed = time.time() - t0
print(f"\n  ⏱ 耗时: {elapsed:.0f}s")
print(f"  结果已保存到 output/research/")
print(f"  - factor_2026_results.json (详细数据)")
print(f"  - factor_2026_ranking.json (排名)")
print(f"  - factor_2026_strategy.json (策略配置)")
print("=" * 70)
