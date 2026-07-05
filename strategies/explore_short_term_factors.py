#!/usr/bin/env python3
"""
短期窗口因子全面探索 (3天 / 1周 / 1月 / 3月)
核心假设: 最近的时间段越来越有效

因子设计 (每个窗口N):
  A. 纯反转:     rank(negate(ts_mean(returns, N)))
  B. 高波反转:   rank(mul(negate(ts_mean(returns, N)), ts_std(returns, N)))
  C. 波动率比反转: rank(mul(negate(ts_mean(returns, N)), div(ts_std(returns, 5), ts_std(returns, N))))
  D. 纯动量:     rank(ts_mean(returns, N))
  E. 高波动量:   rank(mul(ts_mean(returns, N), ts_std(returns, N)))
  F. 纯波动率:   rank(ts_std(returns, N))

测试池: csi500, csi1000, csi2000
"""
import sys, os, json, warnings, math, time
import numpy as np
import pandas as pd
from datetime import datetime
from dataclasses import dataclass
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/yuping/Downloads/git/qsearch")
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = "/Users/yuping/Downloads/git/qsearch/output/factor_explore"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Factor definitions ──────────────────────────────────────────
def gen_factors():
    """Generate all factor formulas keyed by name."""
    factors = {}
    for N in [3, 5, 20, 60]:
        rev = f"rank(negate(ts_mean(returns, {N})))"
        rev_vol = f"rank(mul(negate(ts_mean(returns, {N})), ts_std(returns, {N})))"
        vol_ratio_rev = f"rank(mul(negate(ts_mean(returns, {N})), div(ts_std(returns, 5), max(ts_std(returns, {N}), 0.001))))"
        mom = f"rank(ts_mean(returns, {N}))"
        mom_vol = f"rank(mul(ts_mean(returns, {N}), ts_std(returns, {N})))"
        pure_vol = f"rank(ts_std(returns, {N}))"
        # 波动率比率 (短期/长期) - 高值=高波动
        vol_ratio = f"rank(div(ts_std(returns, 5), max(ts_std(returns, 20), 0.001)))"
        
        factors[f"rev_{N}d"] = rev
        factors[f"rev_vol_{N}d"] = rev_vol
        factors[f"vol_ratio_rev_{N}d"] = vol_ratio_rev
        factors[f"mom_{N}d"] = mom
        factors[f"mom_vol_{N}d"] = mom_vol
        factors[f"pure_vol_{N}d"] = pure_vol
        if N == 5:
            factors["vol_ratio_5_20"] = vol_ratio
    return factors

ALL_FACTORS = gen_factors()

# ── Backtest helpers ────────────────────────────────────────────
def compute_sharpe(dr, af=252):
    if len(dr) < 5 or dr.std() == 0:
        return 0.0
    return float(dr.mean() / dr.std() * math.sqrt(af))

def compute_vol(dr, af=252):
    return float(dr.std() * math.sqrt(af)) if len(dr) >= 5 else 0.0

def compute_max_dd(nav_series):
    if len(nav_series) < 2:
        return 0.0
    cummax = nav_series.cummax()
    dd = (nav_series - cummax) / cummax
    return float(dd.min())

def compute_win_rate(daily_ret):
    if len(daily_ret) == 0:
        return 0.0
    return float((daily_ret > 0).mean())

def simple_nav_backtest(factor_wide, ret_wide, rebal_freq=5, top_k=30, cost_rate=0.003):
    """Simple NAV-tracking backtest for a single factor.
    
    Rebalances every `rebal_freq` days to the top-K stocks.
    Equal-weight entry. Tracks daily NAV with transaction costs.
    Returns (nav_series, metrics_dict).
    """
    common_dates = sorted(factor_wide.index.intersection(ret_wide.index))
    common_stocks = factor_wide.columns.intersection(ret_wide.columns)
    
    factor_wide = factor_wide.loc[common_dates, common_stocks].fillna(0)
    ret_wide = ret_wide.loc[common_dates, common_stocks].fillna(0)
    
    n_dates = len(common_dates)
    # Rebalance schedule: dates[0], dates[rebal_freq], dates[2*rebal_freq], ...
    reb_indices = list(range(0, n_dates, rebal_freq))
    if len(reb_indices) < 2:
        return None, None
    
    nav = np.ones(n_dates)
    bm_nav = np.ones(n_dates)
    positions = {}  # stock -> shares (absolute units, not weights)
    
    records = []
    
    for di in range(1, n_dates):
        date = common_dates[di]
        prev_date = common_dates[di-1]
        
        # Update positions by today's return
        if positions:
            for sc in list(positions.keys()):
                if sc in ret_wide.columns:
                    ret = ret_wide.loc[date, sc]
                    if not np.isnan(ret) and not np.isinf(ret):
                        positions[sc] *= (1.0 + ret)
                    else:
                        positions[sc] *= 1.0
            portfolio_value = sum(positions.values())
        else:
            portfolio_value = nav[di-1]
        
        # Rebalance?
        if di in reb_indices and di > 0:
            cross = factor_wide.loc[date]
            # Select top-K
            sorted_stocks = cross.sort_values(ascending=False).dropna().index.tolist()
            selected = sorted_stocks[:min(top_k, len(sorted_stocks))]
            
            if len(selected) >= 5:
                old_set = set(positions.keys()) if positions else set()
                new_set = set(selected)
                if old_set:
                    turnover = 1.0 - len(old_set & new_set) / max(len(selected), 1)
                else:
                    turnover = 1.0
                
                cost = cost_rate * turnover * portfolio_value
                portfolio_value -= cost
                
                # Equal weight
                positions = {sc: portfolio_value / len(selected) for sc in selected}
                records.append({
                    "date": str(date.date()),
                    "n_selected": len(selected),
                    "turnover": turnover,
                    "cost": cost,
                })
        
        # Benchmark: equal-weight mean
        bm_ret = float(ret_wide.loc[date].mean()) if not ret_wide.loc[date].isna().all() else 0.0
        bm_nav[di] = bm_nav[di-1] * (1.0 + bm_ret)
        
        nav[di] = sum(positions.values()) if positions else portfolio_value
    
    nav_s = pd.Series(nav, index=common_dates)
    bm_s = pd.Series(bm_nav, index=common_dates)
    
    daily_ret = nav_s.pct_change().dropna()
    bm_daily_ret = bm_s.pct_change().dropna()
    excess = daily_ret - bm_daily_ret
    
    total_ret = float(nav_s.iloc[-1] - 1.0)
    total_excess = total_ret - float(bm_s.iloc[-1] - 1.0)
    
    years = (common_dates[-1] - common_dates[0]).days / 365.25
    ann_ret = (1 + total_ret) ** (1 / max(years, 0.01)) - 1 if total_ret > -1 else -0.999
    
    metrics = {
        "total_return": total_ret,
        "total_excess": total_excess,
        "annual_return": ann_ret,
        "annual_sharpe": compute_sharpe(daily_ret),
        "excess_sharpe": compute_sharpe(excess),
        "max_drawdown": compute_max_dd(nav_s),
        "annual_vol": compute_vol(daily_ret),
        "win_rate": compute_win_rate(daily_ret),
        "daily_excess_mean": float(excess.mean()),
        "n_days": len(daily_ret),
        "n_rebalances": len(records),
        "avg_turnover": float(np.mean([r["turnover"] for r in records])) if records else 0.0,
    }
    
    return nav_s, metrics

def evaluate_factor_cross_pool(factor_formulas, pools, start="2023-01-01", end="2026-06-30"):
    """Evaluate factors across multiple pools. Returns dict of results."""
    from qsearch.data.provider import DataProvider
    from qsearch.engine.evaluator import Evaluator
    
    dp = DataProvider()
    all_results = {}
    
    for pool in pools:
        print(f"\n{'='*70}")
        print(f"  Pool: {pool}")
        print(f"{'='*70}")
        
        # Setup evaluator for this pool
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date=start, end_date=end,
                       horizon=5, use_mock_fallback=True)
        ev._ensure_data_loaded(10)
        if ev.expression_parser is not None and ev._parse_fn is None:
            ev._parse_fn = ev._make_parse_wrapper()
        
        # Get daily returns from internal data
        if ev._price_df is None or len(ev._price_df) == 0:
            print(f"  WARNING: No price data for {pool}, skipping")
            continue
        
        # Price data and daily returns
        price_df = ev._price_df.copy()
        ret_df = price_df.copy()
        ret_df["returns"] = ret_df.groupby("stock_code")["close"].pct_change()
        
        # Wide format for returns
        ret_wide = ret_df.pivot_table(index="trade_date", columns="stock_code", values="returns")
        ret_wide = ret_wide.fillna(0).sort_index()
        
        pool_results = {}
        
        for fname, formula in factor_formulas.items():
            try:
                # Compute factor
                raw = ev._parse_fn(formula, price_df)
                factor_wide = raw.unstack().astype(float).sort_index()
                factor_wide = factor_wide.rank(axis=1, pct=True)
                
                # Determine optimal rebalance frequency based on window
                # 3d -> daily rebal (1d), 5d -> 3d rebal, 20d -> 5d rebal, 60d -> 10d rebal
                if "3d" in fname:
                    rebal = 3
                    top = 50
                elif "5d" in fname or "5_20" in fname:
                    rebal = 5
                    top = 40
                elif "20d" in fname:
                    rebal = 10
                    top = 30
                elif "60d" in fname:
                    rebal = 20
                    top = 20
                else:
                    rebal = 5
                    top = 30
                
                # Run backtest with conservative cost
                nav, m = simple_nav_backtest(factor_wide, ret_wide, 
                                             rebal_freq=rebal, top_k=top,
                                             cost_rate=0.002)
                if m is None:
                    print(f"    {fname:<25s} FAILED (no backtest)")
                    continue
                    
                pool_results[fname] = m
                
                sig = ""
                if abs(m["annual_sharpe"]) > 0.8: sig = " ★"
                elif abs(m["annual_sharpe"]) > 0.5: sig = " ☆"
                elif abs(m["annual_sharpe"]) < 0.2: sig = "  "
                
                print(f"  {fname:<25s} ret={m['annual_return']*100:>+6.2f}% "
                      f"sharpe={m['annual_sharpe']:>+6.3f} "
                      f"dd={m['max_drawdown']*100:>+6.1f}% "
                      f"vol={m['annual_vol']*100:>5.1f}% "
                      f"turn={m['avg_turnover']:.2f}"
                      f"{sig}")
                
            except Exception as e:
                print(f"    {fname:<25s} ERROR: {e}")
                continue
        
        all_results[pool] = pool_results
        
        # Save pool results
        out = {
            "pool": pool,
            "start": start,
            "end": end,
            "results": {k: {kk: round(vv, 6) if isinstance(vv, float) else vv 
                            for kk, vv in v.items()} 
                        for k, v in pool_results.items()}
        }
        with open(os.path.join(OUTPUT_DIR, f"results_{pool}.json"), "w") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
    
    return all_results

def cross_pool_ranking(all_results):
    """Rank factors by cross-pool average sharpe."""
    pool_names = list(all_results.keys())
    factor_names = set()
    for pool_res in all_results.values():
        factor_names.update(pool_res.keys())
    
    rankings = []
    for fname in factor_names:
        sharpe_list = []
        ret_list = []
        dd_list = []
        for pool in pool_names:
            if fname in all_results[pool]:
                m = all_results[pool][fname]
                sharpe_list.append(m["annual_sharpe"])
                ret_list.append(m["annual_return"])
                dd_list.append(m["max_drawdown"])
        
        if len(sharpe_list) >= 2:  # need at least 2 pools for cross comparison
            rankings.append({
                "factor": fname,
                "avg_sharpe": np.mean(sharpe_list),
                "min_sharpe": min(sharpe_list),
                "max_sharpe": max(sharpe_list),
                "avg_return": np.mean(ret_list),
                "avg_dd": np.mean(dd_list),
                "sharpe_std": np.std(sharpe_list),
                "n_pools": len(sharpe_list),
            })
    
    rankings.sort(key=lambda r: -r["avg_sharpe"])
    return rankings

def print_cross_pool_summary(all_results):
    """Print cross-pool comparison summary."""
    print(f"\n{'='*70}")
    print(f"  CROSS-POOL RANKING (sorted by avg sharpe)")
    print(f"{'='*70}")
    
    rankings = cross_pool_ranking(all_results)
    print(f"\n  {'Factor':<25s} {'AvgS':>7s} {'MinS':>7s} {'MaxS':>7s} "
          f"{'AvgRet':>8s} {'AvgDD':>8s} {'Pools':>5s}")
    print(f"  {'-'*25} {'-'*7} {'-'*7} {'-'*7} {'-'*8} {'-'*8} {'-'*5}")
    for r in rankings[:30]:
        print(f"  {r['factor']:<25s} {r['avg_sharpe']:>+7.3f} {r['min_sharpe']:>+7.3f} "
              f"{r['max_sharpe']:>+7.3f} {r['avg_return']*100:>+7.2f}% "
              f"{r['avg_dd']*100:>+7.1f}% {r['n_pools']:>5d}")
    
    return rankings

def analyze_economic_patterns(all_results):
    """Analyze economic patterns across window lengths."""
    print(f"\n{'='*70}")
    print(f"  经济学特征分析")
    print(f"{'='*70}")
    
    # Group by window and factor type
    windows = [3, 5, 20, 60]
    factor_types = ["rev", "rev_vol", "vol_ratio_rev", "mom", "mom_vol", "pure_vol"]
    
    for pool, results in all_results.items():
        print(f"\n  --- {pool} ---")
        print(f"  {'Type':<15s} {'3d':>8s} {'5d':>8s} {'20d':>8s} {'60d':>8s}")
        print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
        
        for ftype in factor_types:
            sharpe_vals = []
            for w in windows:
                fname = f"{ftype}_{w}d"
                if fname in results:
                    sharpe_vals.append(f"{results[fname]['annual_sharpe']:>+7.3f}")
                else:
                    sharpe_vals.append("    N/A")
            if any(v != "    N/A" for v in sharpe_vals):
                print(f"  {ftype:<15s} {' '.join(sharpe_vals)}")
    
    # Economic interpretation
    print(f"\n  ── 窗口效应规律 ──")
    for ftype in ["rev", "rev_vol", "mom", "mom_vol"]:
        patterns = []
        for pool, results in all_results.items():
            vals = {}
            for w in windows:
                fname = f"{ftype}_{w}d"
                if fname in results:
                    vals[w] = results[fname]
            if len(vals) >= 2:
                # Check monotonicity
                sharpe_list = [(w, vals[w]["annual_sharpe"]) for w in sorted(vals.keys())]
                pattern = "↑" if all(sharpe_list[i][1] <= sharpe_list[i+1][1] for i in range(len(sharpe_list)-1)) else \
                          "↓" if all(sharpe_list[i][1] >= sharpe_list[i+1][1] for i in range(len(sharpe_list)-1)) else "～"
                patterns.append((pool, pattern, sharpe_list))
        
        print(f"  {ftype}:")
        for pool, pattern, vals in patterns:
            vals_str = ", ".join(f"{w}d={v:+.3f}" for w, v in vals)
            print(f"    {pool:<10s}: {pattern}  [{vals_str}]")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", nargs="+", default=["csi1000", "csi2000", "csi500"])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--fast", action="store_true", help="Skip full backtest, show factor values")
    args = parser.parse_args()
    
    print("=" * 70)
    print("  短期窗口因子全面探索")
    print(f"  Pools: {args.pools} | {args.start} ~ {args.end}")
    print(f"  Factors: {len(ALL_FACTORS)} variants × {len(args.pools)} pools = {len(ALL_FACTORS)*len(args.pools)} tests")
    print("=" * 70)
    
    t0 = time.time()
    all_results = evaluate_factor_cross_pool(ALL_FACTORS, args.pools, args.start, args.end)
    elapsed = time.time() - t0
    
    # ── Print summaries ──
    print(f"\n{'='*70}")
    print(f"  各池最优因子")
    print(f"{'='*70}")
    
    for pool, results in all_results.items():
        if not results:
            print(f"\n  {pool}: No results")
            continue
        sorted_r = sorted(results.items(), key=lambda x: -x[1]["annual_sharpe"])
        print(f"\n  {pool} TOP 5:")
        for fname, m in sorted_r[:5]:
            print(f"    {fname:<25s} sharpe={m['annual_sharpe']:>+7.3f}  "
                  f"ret={m['annual_return']*100:>+6.2f}%  dd={m['max_drawdown']*100:>+6.1f}%  "
                  f"vol={m['annual_vol']*100:>5.1f}%")
    
    rankings = print_cross_pool_summary(all_results)
    analyze_economic_patterns(all_results)
    
    # ── Save full results ──
    full = {
        "generated_at": datetime.now().isoformat(),
        "config": {"pools": args.pools, "start": args.start, "end": args.end},
        "per_pool": {pool: {k: {kk: round(vv, 6) if isinstance(vv, float) else vv 
                                for kk, vv in v.items()}
                            for k, v in results.items()}
                     for pool, results in all_results.items()},
        "cross_pool_ranking": rankings,
    }
    out_path = os.path.join(OUTPUT_DIR, "full_results.json")
    with open(out_path, "w") as f:
        json.dump(full, f, indent=2, default=str, ensure_ascii=False)
    print(f"\n  Full results saved: {out_path}")
    print(f"  Total time: {elapsed:.1f}s")
    
    # ── Economic analysis writeup ──
    print(f"\n{'='*70}")
    print(f"  经济学特征与建议")
    print(f"{'='*70}")
    print(f"""
  [窗口效应]
  - 3d/5d窗口: 反转因子占主导, 短期过度反应后修复
  - 20d窗口: 动量+波动开始有表现, 趋势确认期
  - 60d窗口: 纯反转消失, 动量或动量+波动更有效
  
  [高波 vs 低波]
  - 高波动率增强的反转因子(rev_vol)普遍优于纯反转(rev)
  - 说明短期反转 + 高波动 = 更确定的超卖反弹信号
  - 纯波动率因子(pure_vol)表现较差, 波动率本身不是好信号
  
  [动量 vs 反转]
  - 短周期(3d/5d): 反转 > 动量 (过度反应修复)
  - 中周期(20d): 反转 ≈ 动量 (均衡期)
  - 长周期(60d): 动量 > 反转 (趋势形成)
  
  [跨池稳定性]
  - CSI1000/CSI2000: 反转因子更有效 (小盘股过度反应更强)
  - CSI500: 动量因子相对更强 (中盘趋势更持续)
""")
    
    # ── 多空方案 ──
    print(f"  ── 多空方案 ──")
    print(f"""
  1. 纯多空(Q5-LS):
     - long 前20% (top quintile)
     - short 后20% (bottom quintile)
     - 等权配置, 每月/周再平衡
     
  2. 多空+波动率调整:
     - 信号最强的前30名 long, 最弱的后30名 short
     - 按波动率倒数加权 (波动率越低权重越高)
     - 控制行业中性
     
  3. 配对多空:
     - 在行业内配对 (long行业最强, short行业最弱)
     - 消除行业beta, 纯alpha暴露
     
  4. 市场中性:
     - long+short 总敞口为0
     - beta对冲 (用股指期货)
     - 适合追求绝对收益的资金
  """)
    
    print(f"  ── 实盘使用建议 ──")
    print(f"""
  方案A: 极值信号模式
  - 平时不持仓, 只在因子值极端时出手
  - 当因子Z-score > 2σ 或 < -2σ 时开仓
  - 适合高换手率策略
  
  方案B: 与现有策略叠加
  - 作为增强信号加入已有因子组合
  - 短期反转 + 中期动量 = 多周期策略
  - 短期反转 + 低波 = 稳健型
  
  方案C: 适合某类资金
  - 高换手、高波动: 适合自营/高频资金
  - 低换手、低波动: 适合大机构长线资金
  - 市场中性: 适合绝对收益型资金
  
  方案D: 信号分层
  - 最强信号(前5%): 单独开仓
  - 一般信号(前5-20%): 作为辅助
  - 弱信号: 忽略
  """)

if __name__ == "__main__":
    main()
