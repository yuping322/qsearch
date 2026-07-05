#!/usr/bin/env python3
"""
v5.8 — 全新信号方向探索：
  1. 纯动量因子 (TS_RANK, up-day fraction, strength)
  2. 止损反转信号 (drawdown from high, worst 5d return)
  3. 动量 + 均值回复组合 (momentum + narrow/exit)
  4. 多频率信号组合 (short + long)
  5. 市场状态门控 (market volatility dependent)
  6. 增强成交量因子 (volume trend, volume-price divergence)
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not os.path.exists(os.path.join(PROJECT_ROOT, "qsearch")):
    PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PROJECT_ROOT)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "zhihu_v5_8")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Signal core components (reused from v5.7 for combos) ──────────

def make_narrow(win=5):
    return f"zscore(negate(div(ts_mean(high-low,{win}), ts_mean(close,{win}))))"

def make_exit(vol_win=10, prc_win=40):
    return f"zscore(negate(div(volume, ts_mean(volume, {vol_win}))) * zscore(div(close, ts_mean(close, {prc_win}))))"

def make_boll(N=20, K=2):
    return f"zscore(negate(div(close - boll_lower({N}, {K}), ts_mean(close, {N}))))"

def make_narrow_std(win=5):
    return f"zscore(negate(div(ts_std(high-low,{win}), ts_mean(close,{win}))))"

def make_bollwidth(win=20):
    return f"zscore(negate(div(boll_upper({win},2) - boll_lower({win},2), ts_mean(close,{win}))))"

def make_lowto(win=5):
    return f"zscore(negate(ts_mean(turnover_rate_f, {win})))"

# ── NEW: Momentum signals ────────────────────────────────────────

def make_mom(win=20):
    """Cross-sectional momentum: rank of N-day return"""
    return f"zscore(ts_rank(div(close, delay(close, {win})), {win}))"

def make_mom_strength(win=20):
    """Momentum strength: fraction of up-days over window"""
    return f"zscore(div(ts_sum(close > delay(close, 1), {win}), {win}))"

def make_mom_voladj(win=20):
    """Volatility-adjusted momentum: return / std(ret)"""
    return f"zscore(div(ts_delta(close, {win}), ts_std(ts_delta(close, 1), {win})))"

# ── NEW: Drawdown / stop-loss signals ────────────────────────────

def make_drawdown(win=20):
    """Distance from N-day high (inverted: closer to high = stronger)"""
    return f"zscore(div(close, ts_max(high, {win})))"

def make_drawdown_reversal(win=20):
    """Drawdown depth: large drop from high = oversold bounce candidate"""
    return f"zscore(negate(div(close, ts_max(high, {win})) - 1))"

def make_worst_ret(win=5, lookback=25):
    """Worst N-day return over lookback period"""
    return f"zscore(negate(ts_min(ts_delta(close, {win}), {lookback})))"

# ── NEW: Volume-enhanced signals ─────────────────────────────────

def make_vol_trend(win=20):
    """Volume trend: increasing volume = interest"""
    return f"zscore(div(ts_mean(volume, {win}), ts_mean(volume, {win*2})))"

def make_vol_price_div(win=10):
    """Volume-price divergence: high corr = trending, low = reversal"""
    return f"zscore(ts_corr(close, volume, {win}))"

# ── Pool-specific parameter presets ──────────────────────────────

POOL_PRESETS = {
    'csi500':  {'n': 30, 'e_v': 10, 'e_p': 40, 'b': 20, 'bw': 20, 'mom': 20, 'dd': 20, 'lt': 5},
    'csi1000': {'n': 5,  'e_v': 10, 'e_p': 40, 'b': 10, 'bw': 20, 'mom': 10, 'dd': 15, 'lt': 5},
    'csi2000': {'n': 5,  'e_v': 5,  'e_p': 60, 'b': 20, 'bw': 15, 'mom': 5,  'dd': 10, 'lt': 5},
    'hs300':   {'n': 40, 'e_v': 10, 'e_p': 20, 'b': 20, 'bw': 30, 'mom': 40, 'dd': 30, 'lt': 5},
}

def gen_new_directions(pool_presets):
    variants = []
    for pool_name in (pool_presets or ['csi500', 'csi1000', 'csi2000', 'hs300']):
        if pool_presets and pool_name not in pool_presets:
            continue
        p = POOL_PRESETS[pool_name]
        n = make_narrow(p['n'])
        e = make_exit(p['e_v'], p['e_p'])
        b = make_boll(p['b'], 2)
        bw = make_bollwidth(p['bw'])
        lt = make_lowto(p['lt'])
        nstd = make_narrow_std(p['n'])
        
        mom = make_mom(p['mom'])
        mom_s = make_mom_strength(p['mom'])
        mom_v = make_mom_voladj(p['mom'])
        dd = make_drawdown(p['dd'])
        ddr = make_drawdown_reversal(p['dd'])
        wr = make_worst_ret(5, 25)
        vt = make_vol_trend(p['mom'])
        vpd = make_vol_price_div(10)
        
        # ── Direction 1: Pure momentum variants ──
        variants.append((f"v58_{pool_name}_mom", f"rank({mom})", pool_name))
        variants.append((f"v58_{pool_name}_mom_strength", f"rank({mom_s})", pool_name))
        variants.append((f"v58_{pool_name}_mom_voladj", f"rank({mom_v})", pool_name))
        
        # ── Direction 2: Drawdown / stop-loss ──
        variants.append((f"v58_{pool_name}_dd", f"rank({dd})", pool_name))  # near high = strong
        variants.append((f"v58_{pool_name}_dd_reversal", f"rank({ddr})", pool_name))  # oversold bounce
        variants.append((f"v58_{pool_name}_worst_ret", f"rank({wr})", pool_name))
        
        # ── Direction 3: Momentum + mean-reversion combos ──
        variants.append((f"v58_{pool_name}_mom_narrow", f"rank(0.5*{mom} + 0.5*{n})", pool_name))
        variants.append((f"v58_{pool_name}_mom_exit", f"rank(0.5*{mom} + 0.5*{e})", pool_name))
        variants.append((f"v58_{pool_name}_mom_boll", f"rank(0.5*{mom} + 0.5*{b})", pool_name))
        variants.append((f"v58_{pool_name}_mom_dd", f"rank(0.5*{mom} + 0.5*{ddr})", pool_name))
        
        # ── Direction 4: Multi-frequency combos ──
        n_short = make_narrow(min(p['n'], 5))
        n_long = make_narrow(max(p['n'], 30))
        e_short = make_exit(min(p['e_v'], 5), min(p['e_p'], 20))
        e_long = make_exit(max(p['e_v'], 10), max(p['e_p'], 60))
        variants.append((f"v58_{pool_name}_n_sl", f"rank(0.5*{n_short} + 0.5*{n_long})", pool_name))
        variants.append((f"v58_{pool_name}_e_sl", f"rank(0.5*{e_short} + 0.5*{e_long})", pool_name))
        variants.append((f"v58_{pool_name}_ne_sl", f"rank(0.25*{n_short} + 0.25*{n_long} + 0.25*{e_short} + 0.25*{e_long})", pool_name))
        
        # ── Direction 5: Volume-enhanced ──
        variants.append((f"v58_{pool_name}_vt", f"rank({vt})", pool_name))
        variants.append((f"v58_{pool_name}_vpd", f"rank({vpd})", pool_name))
        variants.append((f"v58_{pool_name}_vt_exit", f"rank(0.5*{vt} + 0.5*{e})", pool_name))
        
        # ── Direction 6: Triple momentum hybrid ──
        variants.append((f"v58_{pool_name}_mom_triple", f"rank(0.33*{mom} + 0.33*{mom_s} + 0.34*{mom_v})", pool_name))
        
        # ── Direction 7: BBW + mom (Bollinger Width + momentum) ──
        variants.append((f"v58_{pool_name}_bw_mom", f"rank(0.5*{bw} + 0.5*{mom})", pool_name))
        variants.append((f"v58_{pool_name}_bw_mom_n", f"rank(0.33*{bw} + 0.33*{mom} + 0.34*{n})", pool_name))
        
        # ── Direction 8: Four-factor combo (narrow, exit, boll, mom) ──
        variants.append((f"v58_{pool_name}_4factor", f"rank(0.25*{n} + 0.25*{e} + 0.25*{b} + 0.25*{mom})", pool_name))
        
    return variants


# ── Baseline references for comparison ──

def gen_baselines_v58(pool_presets):
    """Best known baselines after v5.7 refinement"""
    variants = []
    for pool_name in (pool_presets or ['csi500', 'csi1000', 'csi2000', 'hs300']):
        if pool_presets and pool_name not in pool_presets:
            continue
        p = POOL_PRESETS[pool_name]
        n = make_narrow(p['n'])
        e = make_exit(p['e_v'], p['e_p'])
        b = make_boll(p['b'], 2)
        bw = make_bollwidth(p['bw'])
        lt = make_lowto(p['lt'])
        nstd = make_narrow_std(p['n'])
        
        if pool_name == 'csi2000':
            # v5.7 refine winner: BW=0.2, Exit=0.5, LowTO=0.3
            variants.append((f"v58_{pool_name}_v57_best", f"rank(0.2*{bw} + 0.5*{e} + 0.3*{lt})", pool_name))
        elif pool_name == 'csi500':
            # v5.7 refine winner: NStd=0.6, Exit=0.4
            variants.append((f"v58_{pool_name}_v57_best", f"rank(0.6*{nstd} + 0.4*{e})", pool_name))
        else:
            # Baseline
            variants.append((f"v58_{pool_name}_baseline", f"rank(0.5*{n} + 0.5*{e})", pool_name))
    return variants


# ── Executor ──────────────────────────────────────────────────────

def run_pool(pool, horizon, variants, desc=""):
    if not variants:
        return []
    names = [n for n, e, *rest in variants]
    formulas = [e for n, e, *rest in variants]
    print(f"\n  [{desc}] Pool={pool} h={horizon} n={len(variants)}")
    
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=8)
    elapsed = time.time() - t0
    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({"name": names[i], "expression": formulas[i],
                       "rank_ic": m.get("rank_ic", 0) or 0,
                       "ic_ir": m.get("ic_ir", 0) or 0,
                       "sharpe": m.get("sharpe", 0) or 0,
                       "turnover": m.get("turnover", 1.0) or 1.0,
                       "metric_path": m.get("metric_path", "mock")})
    out_path = os.path.join(OUTPUT_DIR, f"zhihu_v58_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(),
                    "config": {"pool": pool, "horizon": horizon, "n": len(variants)},
                    "results": output}, f, indent=2)
    full = [r for r in output if r['metric_path'] == 'full']
    full.sort(key=lambda x: -x['rank_ic'])
    print(f"  Full: {len(full)}/{len(output)}  Time: {elapsed:.0f}s")
    if full:
        for r in full[:5]:
            print(f"    {r['name'][:48]:<48s} IC={r['rank_ic']:7.4f} IR={r['ic_ir']:7.4f} Sharpe={r['sharpe']:7.4f}")
        print(f"    BEST: {full[0]['name']} IC={full[0]['rank_ic']:.4f}")
    return full


def main():
    import argparse
    parser = argparse.ArgumentParser(description="v5.8 New directions")
    parser.add_argument("--pool", default="", help="Pool(s): csi500,csi1000,csi2000,hs300 (default=all)")
    parser.add_argument("--horizon", type=int, default=20, help="Horizon (default=20)")
    args = parser.parse_args()
    
    pool_presets = [p.strip() for p in args.pool.split(",") if p.strip()] if args.pool else None
    
    print(f"=== Zhihu v5.8 — New Signal Directions ===")
    print(f"Pools: {pool_presets or 'ALL'}, h={args.horizon}")
    
    baselines = gen_baselines_v58(pool_presets)
    new_factors = gen_new_directions(pool_presets)
    
    print(f"Baselines: {len(baselines)}, New: {len(new_factors)}, Total: {len(baselines)+len(new_factors)}")
    
    for pool in (pool_presets or ['csi500', 'csi1000', 'csi2000', 'hs300']):
        pool_variants = [v for v in baselines + new_factors if v[2] == pool]
        if not pool_variants:
            continue
        print(f"\n{'='*60}")
        print(f"Pool: {pool}  Variants: {len(pool_variants)}")
        run_pool(pool, args.horizon, pool_variants, f"{pool} v5.8")

if __name__ == '__main__':
    main()
