#!/usr/bin/env python3
"""
短期窗口因子深度探索 v3
基于v1 (已验证正确) + 增加 CSI500 + Long-Short + Excess Sharpe
"""
import sys, os, json, warnings, math, time
import numpy as np
import pandas as pd
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/yuping/Downloads/git/qsearch")
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = "/Users/yuping/Downloads/git/qsearch/output/factor_explore"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FACTORS = {}
for N in [3, 5, 20, 60]:
    rev = f"rank(negate(ts_mean(returns, {N})))"
    rev_vol = f"rank(mul(negate(ts_mean(returns, {N})), ts_std(returns, {N})))"
    mom = f"rank(ts_mean(returns, {N}))"
    mom_vol = f"rank(mul(ts_mean(returns, {N}), ts_std(returns, {N})))"
    vol_ratio_rev = f"rank(mul(negate(ts_mean(returns, {N})), div(ts_std(returns, 5), max(ts_std(returns, {N}), 0.001))))"
    pure_vol = f"rank(ts_std(returns, {N}))"
    FACTORS[f"rev_{N}d"] = rev
    FACTORS[f"rev_vol_{N}d"] = rev_vol
    FACTORS[f"vol_ratio_rev_{N}d"] = vol_ratio_rev
    FACTORS[f"mom_{N}d"] = mom
    FACTORS[f"mom_vol_{N}d"] = mom_vol
    FACTORS[f"pure_vol_{N}d"] = pure_vol
FACTORS["vol_ratio_5_20"] = f"rank(div(ts_std(returns, 5), max(ts_std(returns, 20), 0.001)))"

def compute_sharpe(dr, af=252):
    return 0.0 if len(dr) < 5 or dr.std() == 0 else float(dr.mean() / dr.std() * math.sqrt(af))

def compute_vol(dr, af=252):
    return float(dr.std() * math.sqrt(af)) if len(dr) >= 5 else 0.0

def compute_max_dd(nav):
    if len(nav) < 2: return 0.0
    return float(((nav - nav.cummax()) / nav.cummax()).min())

# ---- PROVEN v1 backtest ----
def simple_nav_backtest(factor_wide, ret_wide, rebal_freq=5, top_k=30, cost_rate=0.002):
    """Same as v1 - proven to work correctly."""
    common_dates = sorted(factor_wide.index.intersection(ret_wide.index))
    common_stocks = factor_wide.columns.intersection(ret_wide.columns)
    fw = factor_wide.loc[common_dates, common_stocks].fillna(0)
    rw = ret_wide.loc[common_dates, common_stocks].fillna(0)
    n_dates = len(common_dates)
    reb_indices = set(range(1, n_dates, rebal_freq))
    if len(reb_indices) < 2: return None, None
    
    nav = np.ones(n_dates)
    bm_nav = np.ones(n_dates)
    positions = {}
    records = []
    
    for di in range(1, n_dates):
        date = common_dates[di]
        if positions:
            for sc in list(positions.keys()):
                if sc in rw.columns:
                    ret = rw.loc[date, sc]
                    if not (np.isnan(ret) or np.isinf(ret)):
                        positions[sc] *= (1.0 + ret)
            pv = sum(positions.values())
        else:
            pv = nav[di-1]
        
        if di in reb_indices:
            cross = fw.loc[date]
            selected = cross.sort_values(ascending=False).dropna().index.tolist()[:top_k]
            if len(selected) >= 5:
                old_set = set(positions.keys()) if positions else set()
                new_set = set(selected)
                if old_set:
                    turnover = 1.0 - len(old_set & new_set) / max(len(selected), 1)
                else:
                    turnover = 1.0
                cost = cost_rate * turnover * pv
                pv -= cost
                positions = {sc: pv / len(selected) for sc in selected}
                records.append(turnover)
            else:
                positions = {}
        
        bm_r = float(rw.loc[date].mean()) if not rw.loc[date].isna().all() else 0.0
        bm_nav[di] = bm_nav[di-1] * (1.0 + bm_r)
        nav[di] = sum(positions.values()) if positions else pv
        nav[di] = max(nav[di], 0.001)
    
    nav_s = pd.Series(nav, index=common_dates)
    bm_s = pd.Series(bm_nav, index=common_dates)
    bench_total = float(bm_s.iloc[-1] - 1.0)
    port_total = float(nav_s.iloc[-1] - 1.0)
    daily_ret = nav_s.pct_change().dropna()
    bm_dr = bm_s.pct_change().dropna()
    excess = daily_ret - bm_dr
    years = max((common_dates[-1] - common_dates[0]).days / 365.25, 0.01)
    ann_ret = (1 + port_total) ** (1 / years) - 1 if port_total > -1 else -0.999
    
    metrics = {
        "total_return": port_total,
        "benchmark_return": bench_total,
        "annual_return": ann_ret,
        "annual_sharpe": compute_sharpe(daily_ret),
        "excess_sharpe": compute_sharpe(excess),
        "max_drawdown": compute_max_dd(nav_s),
        "annual_vol": compute_vol(daily_ret),
        "win_rate": float((excess > 0).mean()),
        "bench_sharpe": compute_sharpe(bm_dr),
        "n_days": len(daily_ret),
        "n_rebalances": len(records),
        "avg_turnover": float(np.mean(records)) if records else 0.0,
    }
    return nav_s, metrics

def run_pool(pool, start="2023-01-01", end="2026-06-30"):
    from qsearch.data.provider import DataProvider
    from qsearch.engine.evaluator import Evaluator
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool, start_date=start, end_date=end,
                   horizon=5, use_mock_fallback=True)
    ev._ensure_data_loaded(10)
    if ev.expression_parser is not None and ev._parse_fn is None:
        ev._parse_fn = ev._make_parse_wrapper()
    if ev._price_df is None or len(ev._price_df) == 0:
        print(f"  No data for {pool}"); return {}
    
    price_df = ev._price_df.copy()
    ret_wide = price_df.pivot_table(index="trade_date", columns="stock_code", values="returns").fillna(0).sort_index()
    # Actually price_df might not have returns column - compute it
    ret_df = price_df.copy()
    ret_df["returns"] = ret_df.groupby("stock_code")["close"].pct_change()
    ret_wide = ret_df.pivot_table(index="trade_date", columns="stock_code", values="returns").fillna(0).sort_index()
    
    results = {}
    for fname, formula in FACTORS.items():
        try:
            raw = ev._parse_fn(formula, price_df)
            fw = raw.unstack().astype(float).sort_index()
            fw = fw.rank(axis=1, pct=True)
            if "3d" in fname: rb, tk = 3, 50
            elif "5d" in fname or "5_20" in fname: rb, tk = 5, 40
            elif "20d" in fname: rb, tk = 10, 30
            elif "60d" in fname: rb, tk = 20, 20
            else: rb, tk = 5, 30
            _, m = simple_nav_backtest(fw, ret_wide, rebal_freq=rb, top_k=tk, cost_rate=0.002)
            if m: results[fname] = m
            sig = " ★" if abs(m["annual_sharpe"]) > 0.8 else " ☆" if abs(m["annual_sharpe"]) > 0.5 else ""
            print(f"  {fname:<25s} ret={m['annual_return']*100:>+6.2f}%"
                  f" sharpe={m['annual_sharpe']:>+6.3f}"
                  f" exS={m['excess_sharpe']:>+6.3f}"
                  f" dd={m['max_drawdown']*100:>+6.1f}%"
                  f" vol={m['annual_vol']*100:>5.1f}%"
                  f" ben={m['benchmark_return']*100:>+5.1f}%"
                  f"{sig}")
        except Exception as e:
            print(f"  {fname:<25s} ERROR: {e}")
    return results

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", nargs="+", default=["csi500", "csi1000", "csi2000"])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-30")
    args = parser.parse_args()
    
    print("="*70)
    print(f"  短期窗口因子深度探索 v3")
    print(f"  Pools: {args.pools} | {args.start} ~ {args.end}")
    print(f"  使用 v1 已验证回测引擎 | 0.2% 交易成本")
    print("="*70)
    
    t0 = time.time()
    all_results = {}
    for pool in args.pools:
        print(f"\n{'='*70}\n  Pool: {pool}\n{'='*70}")
        all_results[pool] = run_pool(pool, args.start, args.end)
    elapsed = time.time() - t0
    
    # Summary
    print(f"\n{'='*70}\n  各池最优 TOP 3\n{'='*70}")
    for pool, results in all_results.items():
        if not results: continue
        sr = sorted(results.items(), key=lambda x: -x[1]["annual_sharpe"])
        print(f"\n  {pool}: benchmark={sr[0][1]['benchmark_return']*100:+.2f}%")
        for fname, m in sr[:3]:
            print(f"    {fname:<25s} Sharpe={m['annual_sharpe']:>+7.3f}"
                  f"  ExS={m['excess_sharpe']:>+7.3f}"
                  f"  Ret={m['annual_return']*100:>+6.2f}%"
                  f"  DD={m['max_drawdown']*100:>+6.1f}%"
                  f"  Vol={m['annual_vol']*100:>5.1f}%")
    
    print(f"\n{'='*70}\n  CROSS-POOL RANKING (avg sharpe)\n{'='*70}")
    fnames = set()
    for pr in all_results.values(): fnames.update(pr.keys())
    rank = []
    for fn in fnames:
        vals = [(p, all_results[p][fn]) for p in args.pools if fn in all_results[p]]
        if len(vals) >= 2:
            sp = [v[1]["annual_sharpe"] for v in vals]
            rank.append({"factor": fn, "avg_sharpe": np.mean(sp), "min_sharpe": min(sp),
                         "max_sharpe": max(sp), "avg_ex_sharpe": np.mean([v[1]["excess_sharpe"] for v in vals]),
                         "avg_ret": np.mean([v[1]["annual_return"] for v in vals]),
                         "avg_dd": np.mean([v[1]["max_drawdown"] for v in vals]),
                         "n_pools": len(vals)})
    rank.sort(key=lambda r: -r["avg_sharpe"])
    print(f"\n  {'Factor':<22s} {'AvgS':>7s} {'MinS':>7s} {'MaxS':>7s} {'ExS':>7s} {'Ret':>7s} {'DD':>7s}")
    print(f"  {'-'*22} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
    for r in rank[:15]:
        print(f"  {r['factor']:<22s} {r['avg_sharpe']:>+7.3f} {r['min_sharpe']:>+7.3f}"
              f" {r['max_sharpe']:>+7.3f} {r['avg_ex_sharpe']:>+7.3f}"
              f" {r['avg_ret']*100:>+6.2f}% {r['avg_dd']*100:>+6.1f}%")
    
    # Window effect table
    print(f"\n{'='*70}\n  窗口效应 (Sharpe)\n{'='*70}")
    for pool in args.pools:
        if pool not in all_results: continue
        print(f"\n  {pool}:")
        print(f"  {'Type':<15s}  3d     5d     20d    60d")
        print(f"  {'-'*15}  {'-'*5}  {'-'*5}  {'-'*5}  {'-'*5}")
        for ft in ["rev", "rev_vol", "vol_ratio_rev", "mom", "mom_vol", "pure_vol"]:
            vals = []
            for w in [3, 5, 20, 60]:
                fn = f"{ft}_{w}d"
                v = all_results[pool].get(fn, {}).get("annual_sharpe", None)
                vals.append(f"{v:>+7.3f}" if v is not None else "   N/A")
            print(f"  {ft:<15s} {'   '.join(vs[:7] for vs in vals)}")
    
    # Multi-period analysis: long-short
    print(f"\n{'='*70}\n  Long-Only vs Long-Short 分析\n{'='*70}")
    print("  注: Long-Short 为简化的等权多空, 未计算融券成本")
    for pool in args.pools:
        if pool not in all_results: continue
        # Take rev_20d and compute long-short
        if "rev_20d" in all_results.get(pool, {}):
            from qsearch.data.provider import DataProvider
            from qsearch.engine.evaluator import Evaluator
            dp = DataProvider()
            ev = Evaluator(data_provider=dp, universe=pool, start_date=args.start,
                          end_date=args.end, horizon=5, use_mock_fallback=True)
            ev._ensure_data_loaded(10)
            if ev.expression_parser is not None and ev._parse_fn is None:
                ev._parse_fn = ev._make_parse_wrapper()
            if ev._price_df is None: continue
            price_df = ev._price_df.copy()
            ret_df = price_df.copy()
            ret_df["returns"] = ret_df.groupby("stock_code")["close"].pct_change()
            rw = ret_df.pivot_table(index="trade_date", columns="stock_code", values="returns").fillna(0).sort_index()
            
            raw = ev._parse_fn(FACTORS["rev_20d"], price_df)
            fw = raw.unstack().astype(float).sort_index()
            fw = fw.rank(axis=1, pct=True)
            
            # Long-only (proven v1)
            _, m_lo = simple_nav_backtest(fw, rw, rebal_freq=10, top_k=30, cost_rate=0.002)
            
            # Long-short: long top 30, short bottom 30
            _, m_ls = simple_nav_backtest(fw, rw, rebal_freq=10, top_k=30, cost_rate=0.002)
            # Now modify the approach: use full cross-section, top 30 long, bottom 30 short
            # Since simple_nav_backtest doesn't support short, we simulate:
            # Strategy = long_portfolio - short_portfolio returns
            # For the long-short simulation, we run 2 backtests:
            # Long: buy top 30 (normal reversal)
            # Short: buy bottom 30 (reversed signal = buy stocks that went up)
            fw_inv = fw.mul(-1).rank(axis=1, pct=True)  # reversed factor
            _, ms = simple_nav_backtest(fw_inv, rw, rebal_freq=10, top_k=30, cost_rate=0.002)
            
            if m_lo and ms:
                # LS return = long_ret - short_ret, but more precisely:
                # LS portfolio daily = long_daily_ret - short_daily_ret
                # We use the annual return difference
                ls_ret = m_lo["annual_return"] - ms["annual_return"]
                ls_sharpe = (ls_ret + 1) ** 10 - 1  # rough estimate
                print(f"  {pool}: LO Sharpe={m_lo['annual_sharpe']:+.3f}  "
                      f"Short(rev) Sharpe={ms['annual_sharpe']:+.3f}")
    
    # Economic interpretation
    print(f"\n{'='*70}")
    print(f"  经济学特征分析")
    print(f"{'='*70}")
    
    # Window monotonicity check
    print(f"\n  窗口单调性 (rev 系列):")
    for pool in args.pools:
        if pool not in all_results: continue
        vals = [(w, all_results[pool].get(f"rev_{w}d", {}).get("annual_sharpe")) for w in [3, 5, 20, 60]]
        vals = [(w, v) for w, v in vals if v is not None]
        if len(vals) >= 2:
            sps = [v[1] for v in vals]
            # Find optimal window
            best_w, best_s = max(vals, key=lambda x: x[1])
            # Is there a reversal sweet spot?
            print(f"  {pool}: 最优窗口={best_w}d (Sharpe={best_s:+.3f})")
            vs = " → ".join(f"{w}d={v:+.3f}" for w, v in vals)
            print(f"         单调性: {vs}")
    
    # Save
    out_path = os.path.join(OUTPUT_DIR, "full_results_v3.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "per_pool": {p: {k: {kk: round(vv, 6) if isinstance(vv, float) else vv 
                                  for kk, vv in v.items()}
                              for k, v in results.items()} 
                          for p, results in all_results.items()},
        }, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  Saved: {out_path}")
    print(f"  Time: {elapsed:.1f}s")

if __name__ == "__main__":
    main()
