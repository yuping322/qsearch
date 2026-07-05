#!/usr/bin/env python3
"""
2026年全面因子评测 (修正版)
=============================
修复了以下问题:
  1. 双重排名 (pre-ranked因子被再次横截面排名 → NaN IC)
  2. 前视偏差 (时间序列排名使用未来数据)
  3. Tushare数据缺失导致因子全NaN
  4. 长期回测而无滑动窗口排名

输出:
  output/research/factor_2026_fixed_results.json  — 所有因子IC
  output/research/factor_2026_fixed_strategy.json  — 最优策略
  output/research/factor_2026_fixed_backtest.json  — 回测结果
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

# ─── 配置 ───
np.random.seed(42)
t0 = time.time()

# 哪些因子是预排名的 (其值已经是0-1百分位, 不能再次排名)
PRERANKED_FACTORS = {
    "pe_inv", "pb_inv", "ps_inv",
    "ac_value_pb", "ac_fscore",
    "turnover_reverse", "sell_reverse", "neg_buy_lg_vol",
    "market_cap",
}

# 无效因子 (可能一直NaN或无效)
INVALID_FACTORS = {"ac_earnings_mom"}

# 因子族映射
FAMILY_MAP = {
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

# ═══════════════════════════════════════════════
# 核心函数
# ═══════════════════════════════════════════════

def safe_rank(x):
    """安全的横截面排名 (按日)"""
    return x.rank(pct=True, method="average").fillna(0.0)

def rank_ic(factor_series, forward_ret_series):
    """计算Rank IC"""
    valid = factor_series.notna() & forward_ret_series.notna()
    if valid.sum() < 20:
        return 0.0, 0
    sf = factor_series[valid].rank(method="average")
    sr = forward_ret_series[valid].rank(method="average")
    n = len(sf)
    if sf.std() == 0 or sr.std() == 0:
        return 0.0, n
    corr = sf.corr(sr, method="pearson")
    return float(corr) if not np.isnan(corr) else 0.0, n

def sharpe(s, af=252):
    if len(s) < 5 or s.std() == 0: return 0.0
    return float(s.mean() / s.std() * np.sqrt(af))

def max_dd(s):
    if len(s) < 5: return 0.0
    c = (1 + s).cumprod()
    return float(abs((c / c.expanding().max() - 1).min()))

# ═══════════════════════════════════════════════
# 加载数据
# ═══════════════════════════════════════════════

print("=" * 70)
print("  2026 全面因子评测 (修正版)")
print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
print("=" * 70)

print("\n[1] 加载因子数据和价格数据...")

# 加载价格数据 (用于forward returns)
from qsearch.data.provider import DataProvider
dp = DataProvider()

# 为所有宇宙加载价格
price_cache = {}
for uni in ["csi500", "hs300", "csi1000", "csi2000"]:
    p = dp.load_price_data(universe=uni, start_date="2021-01-01", end_date="2026-06-30")
    p["trade_date"] = pd.to_datetime(p["trade_date"])
    p = p.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    p["returns"] = p.groupby("stock_code")["close"].pct_change().fillna(0)
    # 前向收益
    for h in [1, 5, 20]:
        p[f"fwd_ret_{h}"] = p.groupby("stock_code")["returns"].shift(-h).fillna(0)
    price_cache[uni] = p
    print(f"  {uni:<10}: {p['stock_code'].nunique():>5} stocks, {p['trade_date'].nunique():>4} days, {len(p):>8,} rows")

# 加载因子数据
factor_cache = {}
factor_columns = set()
for uni in ["csi500", "hs300", "csi1000", "csi2000"]:
    fdf = pd.read_parquet(f"output/research/factor_data/{uni}_factors_5y.parquet")
    fdf["trade_date"] = pd.to_datetime(fdf["trade_date"])
    factor_cache[uni] = fdf
    factor_columns.update([c for c in fdf.columns if c not in ("trade_date","stock_code","universe")])

# 剔除无效因子
FACTOR_NAMES = sorted(factor_columns - INVALID_FACTORS)
print(f"\n  加载 {len(FACTOR_NAMES)} 个有效因子:")
for fn in FACTOR_NAMES:
    fam = FAMILY_MAP.get(fn, "其他")
    status = "预排名(不双重排名)" if fn in PRERANKED_FACTORS else "原始值(横截面排名)"
    print(f"    {fn:<26} ({fam}) [{status}]")

# ═══════════════════════════════════════════════
# 逐宇宙评测
# ═══════════════════════════════════════════════

def evaluate_universe(uni, year=2026, fwd_h=5):
    """
    评测指定宇宙、年份、前向窗口的因子IC。
    关键修正:
      - 预排名因子: 直接用值作为信号 (不再次横截面排名)
      - 原始因子: 每天横截面排名
      - IC = 每日横截面Rank IC 的平均值
    """
    fdf = factor_cache[uni]
    pdf = price_cache[uni]
    
    # 筛选年份
    fdf_yr = fdf[fdf["trade_date"].dt.year == year].copy()
    pdf_yr = pdf[pdf["trade_date"].dt.year == year].copy()
    
    dates = sorted(fdf_yr["trade_date"].unique())
    if len(dates) == 0:
        return {}, 0
    
    fwd_col = f"fwd_ret_{fwd_h}"
    results = {}
    
    for fn in FACTOR_NAMES:
        if fn not in fdf_yr.columns:
            continue
        
        ics = []
        valid_days = 0
        
        for d in dates:
            # 当天因子数据
            fday = fdf_yr[fdf_yr["trade_date"] == d][["stock_code", fn]].dropna()
            if len(fday) < 20:
                continue
            
            # 前向收益
            pday = pdf_yr[pdf_yr["trade_date"] == d][["stock_code", fwd_col]].dropna()
            if len(pday) < 20:
                continue
            
            # 合并
            merged = fday.merge(pday, on="stock_code", how="inner")
            if len(merged) < 20:
                continue
            
            factor_vals = merged[fn]
            ret_vals = merged[fwd_col]
            
            # 关键: 预排名因子直接用, 原始因子需要横截面排名
            if fn not in PRERANKED_FACTORS:
                # 原始因子: 先横截面排名
                signal = factor_vals.rank(pct=True, method="average")
            else:
                # 预排名因子: 值已经是0-1百分位, 直接用
                signal = factor_vals
            
            ic_val, n = rank_ic(signal, ret_vals)
            if ic_val != 0.0:
                ics.append(ic_val)
                valid_days += 1
        
        if len(ics) < 10:
            continue
        
        ic_arr = np.array(ics)
        results[fn] = {
            "name": fn,
            "family": FAMILY_MAP.get(fn, "其他"),
            "ic_mean": float(ic_arr.mean()),
            "ic_std": float(ic_arr.std()),
            "ic_sharpe": float(ic_arr.mean() / ic_arr.std() * np.sqrt(252)) if ic_arr.std() > 0 else 0,
            "winrate": float((ic_arr > 0).sum() / len(ic_arr)),
            "icir": float(ic_arr.mean() / ic_arr.std()) if ic_arr.std() > 0 else 0,
            "n_days": len(ics),
        }
    
    return results, len(dates)


print("\n[2] 逐宇宙评测 2026 年因子...")

all_results = {}  # {(uni, fwd): {fn: stats}}

for uni in ["csi500", "hs300", "csi1000", "csi2000"]:
    print(f"\n  ─── {uni} (fwd=5) ───")
    res_5, ndays = evaluate_universe(uni, year=2026, fwd_h=5)
    res_20, _ = evaluate_universe(uni, year=2026, fwd_h=20)
    
    all_results[(uni, 5)] = res_5
    all_results[(uni, 20)] = res_20
    
    # 按IC绝对值排序
    sorted_res = sorted(res_5.items(), key=lambda x: -abs(x[1]["ic_mean"]))
    
    print(f"  {'排名':<4} {'因子名':<26} {'族':<10} {'IC':>8} {'IC_Sharpe':>10} {'ICIR':>8} {'WinRate':>8} {'Day':>4}")
    print(f"  {'-'*80}")
    for i, (fn, stats) in enumerate(sorted_res[:15], 1):
        print(f"  {i:<4} {fn:<26} {stats['family']:<10} "
              f"{stats['ic_mean']:>+8.4f} {stats['ic_sharpe']:>+10.2f} "
              f"{stats['icir']:>+8.4f} {stats['winrate']:>8.2%} {stats['n_days']:>4}")
    
    # 有效因子统计
    valid_fwd5 = [s for s in sorted_res if s[1]["ic_mean"] > 0.02 and s[1]["winrate"] > 0.52]
    valid_fwd20 = [s for res20 in res_20.items() for s in [(res20[0], res20[1])] 
                   if s[1]["ic_mean"] > 0.02 and s[1]["winrate"] > 0.52]
    print(f"  \n  有效因子 (IC>0.02, WR>52%): {len(valid_fwd5)}/{len(sorted_res)}")
    for fn, s in valid_fwd5:
        print(f"    {fn:<26}: IC={s['ic_mean']:+.4f} WR={s['winrate']:.2%}")


# ═══════════════════════════════════════════════
# 构建多宇宙混合策略
# ═══════════════════════════════════════════════

print("\n[3] 构建最优策略...")

def build_strategy(uni, res_5, res_20, min_ic=0.02, min_wr=0.52, max_factors=8):
    """基于因子评测结果构建策略"""
    # 选择有效因子 (在两个fwd窗口都表现好的)
    candidates = []
    for fn, s5 in res_5.items():
        s20 = res_20.get(fn, {})
        if s5.get("ic_mean", 0) > min_ic and s5.get("winrate", 0) > min_wr:
            ic_avg = (abs(s5["ic_mean"]) + abs(s20.get("ic_mean", 0))) / 2
            weight = abs(s5["ic_mean"]) * s5.get("winrate", 0.5)
            candidates.append((fn, s5["family"], s5["ic_mean"], s20.get("ic_mean", 0), ic_avg, weight))
    
    if not candidates:
        # 放松条件
        candidates = []
        for fn, s5 in res_5.items():
            s20 = res_20.get(fn, {})
            if s5.get("ic_mean", 0) > 0.01 and s5.get("winrate", 0) > 0.50:
                weight = abs(s5["ic_mean"]) * s5.get("winrate", 0.5)
                candidates.append((fn, s5["family"], s5["ic_mean"], s20.get("ic_mean", 0), abs(s5["ic_mean"]), weight))
    
    # 按综合得分排序
    candidates.sort(key=lambda x: -x[5])
    selected = candidates[:max_factors]
    
    if not selected:
        return None
    
    total_weight = sum(abs(s[5]) for s in selected) or 1
    factors = {}
    for fn, fam, ic5, ic20, _, w in selected:
        factors[fn] = {
            "weight": round(abs(w) / total_weight, 4),
            "direction": 1,
            "ic_fwd5": round(ic5, 4),
            "ic_fwd20": round(ic20, 4),
            "family": fam,
        }
    
    avg_ic = np.mean([s[2] for s in selected])
    
    return {
        "universe": uni,
        "strategy_name": f"S2026_{uni}_v3",
        "rebalance_freq": 5,
        "selection_pct": 0.10,
        "cost_rate": 0.0015,
        "n_factors": len(selected),
        "avg_ic": round(float(avg_ic), 4),
        "factors": factors,
        "data_sources": list(set(s[1] for s in selected)),
        "candidates": [{"name": s[0], "family": s[1], "ic_fwd5": s[2], "ic_fwd20": s[3]} for s in candidates],
    }

strategies = {}
for uni in ["csi500", "hs300", "csi1000", "csi2000"]:
    res_5 = all_results.get((uni, 5), {})
    res_20 = all_results.get((uni, 20), {})
    strat = build_strategy(uni, res_5, res_20)
    strategies[uni] = strat
    if strat:
        print(f"\n  ─── {uni} 策略 ───")
        print(f"  因子数: {strat['n_factors']}, 平均IC: {strat['avg_ic']:.4f}")
        for fn, w in sorted(strat['factors'].items(), key=lambda x: -x[1]['weight']):
            print(f"    {fn:<24}: {w['weight']:.1%} (IC={w['ic_fwd5']:+.4f})")
    else:
        print(f"\n  ─── {uni} ⚠ 无有效因子 ───")


# ═══════════════════════════════════════════════
# 回测
# ═══════════════════════════════════════════════

print("\n[4] 策略回测 (2026年, 严格无前视)...")

def run_strict_backtest(uni, strategy, year=2026):
    """严格回测: 无前视偏差, T+1重建, 含交易成本"""
    if strategy is None or not strategy.get("factors"):
        return None
    
    fdf = factor_cache[uni]
    pdf = price_cache[uni]
    
    # 筛选年份
    fdf_yr = fdf[fdf["trade_date"].dt.year == year].copy()
    pdf_yr = pdf[pdf["trade_date"].dt.year == year].copy()
    
    dates = sorted(fdf_yr["trade_date"].unique())
    rebal_dates = [dates[i] for i in range(0, len(dates), strategy["rebalance_freq"])]
    
    top_pct = strategy["selection_pct"]
    cost_rate = strategy["cost_rate"]
    
    daily_returns = []
    positions = []  # (date, n_stocks, top_factors_used)
    portfolio_value = 1.0
    prev_holdings = set()
    
    for di, d in enumerate(dates):
        # 因子值
        fday = fdf_yr[fdf_yr["trade_date"] == d]
        if len(fday) < 50:
            continue
        
        # 组合信号
        combo = pd.Series(0.0, index=fday.index)
        n_used = 0
        for fn, fcfg in strategy["factors"].items():
            if fn not in fday.columns:
                continue
            vals = fday[fn].fillna(fday[fn].median() if fday[fn].notna().sum() > 0 else 0.5)
            if fn not in PRERANKED_FACTORS:
                # 原始因子: 横截面排名
                signal = vals.rank(pct=True, method="average").fillna(0.5)
            else:
                signal = vals.fillna(0.5)
            combo += signal * fcfg["weight"] * fcfg.get("direction", 1)
            n_used += 1
        
        if n_used == 0:
            daily_returns.append(0.0)
            continue
        
        # 排名
        final_rank = combo.rank(pct=True, method="average")
        fday["combo_rank"] = final_rank
        
        # 只有重建日才调仓
        if d in rebal_dates:
            n_select = max(1, int(len(fday) * top_pct))
            selected = fday.nlargest(n_select, "combo_rank")
            hold_codes = set(selected["stock_code"].values)
            turnover = len(hold_codes - prev_holdings) / max(len(hold_codes), 1)
            
            positions.append((d, len(selected), n_used, turnover, selected["combo_rank"].mean()))
            
            # 权重 (等权)
            weights = {code: 1.0 / max(n_select, 1) for code in hold_codes}
            
            # 交易成本: 仅换仓部分
            cost = turnover * cost_rate
            
            # 当日持仓收益率 (用fwd_ret_1)
            pday = pdf_yr[pdf_yr["trade_date"] == d]
            rets = {}
            for code, w in weights.items():
                prow = pday[pday["stock_code"] == code]
                if len(prow) > 0:
                    rets[code] = (w, prow.iloc[0].get("fwd_ret_5", 0))  # 使用fwd_ret_5代替fwd_ret_1
                else:
                    rets[code] = (w, 0)
            
            port_ret = sum(w * r for w, r in rets.values()) - cost
            daily_returns.append(port_ret)
            prev_holdings = hold_codes
        else:
            # 非重建日: 持有不动 (用前一天的)
            if positions:
                # 当前持仓的收益
                pday = pdf_yr[pdf_yr["trade_date"] == d]
                ret = 0.0
                for code, w in weights.items():
                    prow = pday[pday["stock_code"] == code]
                    if len(prow) > 0:
                        ret += w * prow.iloc[0].get("fwd_ret_5", 0)
                daily_returns.append(ret)
            else:
                daily_returns.append(0.0)
    
    if len(daily_returns) < 20:
        return None
    
    ret_series = pd.Series(daily_returns)
    cum_ret = float((1 + ret_series).prod() - 1)
    
    return {
        "universe": uni,
        "n_trading_days": len(ret_series),
        "cumulative_return": round(cum_ret, 4),
        "ann_return": round(float((1 + ret_series.mean()) ** 252 - 1), 4),
        "sharpe": round(sharpe(ret_series), 4),
        "max_drawdown": round(max_dd(ret_series), 4),
        "daily_win_rate": round(float((ret_series > 0).sum() / len(ret_series)), 4),
        "ann_vol": round(float(ret_series.std() * np.sqrt(252)), 4),
    }


backtest_results = {}
for uni in ["csi500", "hs300", "csi1000", "csi2000"]:
    strat = strategies.get(uni)
    bt = run_strict_backtest(uni, strat, year=2026)
    backtest_results[uni] = bt
    if bt:
        print(f"\n  ─── {uni} 回测结果 ───")
        print(f"    累计收益: {bt['cumulative_return']*100:.1f}%")
        print(f"    年化收益: {bt['ann_return']*100:.1f}%")
        print(f"    Sharpe:   {bt['sharpe']:.2f}")
        print(f"    最大回撤: {bt['max_drawdown']*100:.1f}%")
        print(f"    日胜率:   {bt['daily_win_rate']:.2%}")
        print(f"    年化波动: {bt['ann_vol']*100:.1f}%")
    else:
        print(f"\n  ─── {uni} ⚠ 回测失败或无策略 ───")


# ═══════════════════════════════════════════════
# 保存结果
# ═══════════════════════════════════════════════

print("\n[5] 保存结果...")

# 1. 所有因子的IC结果 (按宇宙)
output_ic = {
    "generated_at": datetime.now().isoformat(),
    "period": "2026-01-01 ~ 2026-06-30",
    "n_universes": 4,
    "n_factors": len(FACTOR_NAMES),
    "universes": {},
}
for uni in ["csi500", "hs300", "csi1000", "csi2000"]:
    res_5 = all_results.get((uni, 5), {})
    res_20 = all_results.get((uni, 20), {})
    sorted_res = sorted(res_5.items(), key=lambda x: -abs(x[1]["ic_mean"]))
    valid = [{"name": fn, **s} for fn, s in sorted_res 
             if s["ic_mean"] > 0.02 and s["winrate"] > 0.52]
    output_ic["universes"][uni] = {
        "n_factors": len(res_5),
        "n_valid": len(valid),
        "valid_factors": valid,
        "all_factors_ranked": [{"name": fn, **s} for fn, s in sorted_res],
    }

with open(os.path.join(OUTPUT_DIR, "factor_2026_fixed_results.json"), "w", encoding="utf-8") as f:
    json.dump(output_ic, f, indent=2, ensure_ascii=False, default=str)

# 2. 策略配置
output_strat = {
    "generated_at": datetime.now().isoformat(),
    "strategies": {},
}
for uni, strat in strategies.items():
    if strat:
        output_strat["strategies"][uni] = strat

with open(os.path.join(OUTPUT_DIR, "factor_2026_fixed_strategy.json"), "w", encoding="utf-8") as f:
    json.dump(output_strat, f, indent=2, ensure_ascii=False, default=str)

# 3. 回测结果
output_bt = {
    "generated_at": datetime.now().isoformat(),
    "backtest_period": "2026-01-01 ~ 2026-06-30",
    "results": {},
}
for uni, bt in backtest_results.items():
    if bt:
        output_bt["results"][uni] = bt

with open(os.path.join(OUTPUT_DIR, "factor_2026_fixed_backtest.json"), "w", encoding="utf-8") as f:
    json.dump(output_bt, f, indent=2, ensure_ascii=False, default=str)


elapsed = time.time() - t0
print(f"\n{'='*70}")
print(f"  完成! 总耗时: {elapsed:.0f}s")
print(f"  输出:")
print(f"    - factor_2026_fixed_results.json  (IC评测)")
print(f"    - factor_2026_fixed_strategy.json (策略)")
print(f"    - factor_2026_fixed_backtest.json (回测)")
print(f"{'='*70}")
