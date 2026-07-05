#!/usr/bin/env python3
"""
v5.7 — New directions for Zhihu factor mining:
  1. Multiplication-style combination (Narrow * Exit)
  2. Min/Max aggregation
  3. EMA-weighted variants
  4. Where-gated conditional signals
  5. RSI oversold + LowTO boost (new orthogonal signal)
  6. Bollinger-width (enhanced narrow)
  7. Industry-neutralized narrow+exit
  8. Covariance-based: volume-price correlation

Usage:
  .venv_qsearch/bin/python3 /tmp/zhihu_v5_7_sweep.py [--pool csi2000] [--quick]
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")

# Add project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not os.path.exists(os.path.join(PROJECT_ROOT, "qsearch")):
    PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PROJECT_ROOT)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "zhihu_v5_7")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Signal core components ──────────────────────────────────────────

def make_narrow(win=5):
    return f"zscore(negate(div(ts_mean(high-low,{win}), ts_mean(close,{win}))))"

def make_narrow_std(win=5):
    """Enhanced narrow: use std instead of mean to amplify compression signal"""
    return f"zscore(negate(div(ts_std(high-low,{win}), ts_mean(close,{win}))))"

def make_exit(vol_win=10, prc_win=40):
    return f"zscore(negate(div(volume, ts_mean(volume, {vol_win}))) * zscore(div(close, ts_mean(close, {prc_win}))))"

def make_boll(N=20, K=2):
    return f"zscore(negate(div(close - boll_lower({N}, {K}), ts_mean(close, {N}))))"

def make_ema_narrow(win=5):
    """EMA-weighted narrow range"""
    return f"zscore(negate(div(ema(high-low, {win}), ema(close, {win}))))"

def make_ema_exit(vol_win=10, prc_win=40):
    """EMA-weighted exit signal"""
    return f"zscore(negate(div(volume, ema(volume, {vol_win}))) * zscore(div(close, ema(close, {prc_win}))))"

def make_lowto(win=5):
    return f"zscore(negate(ts_mean(turnover_rate_f, {win})))"

def make_rsi_oversold(win=14):
    """RSI oversold: low RSI means oversold"""
    return f"zscore(negate(rsi(close, {win})))"

def make_bollwidth(win=20):
    """Bollinger band width as volatility gauge (inverted: narrow=good)"""
    return f"zscore(negate(div(boll_upper({win},2) - boll_lower({win},2), ts_mean(close,{win}))))"

def make_vol_price_corr(win=15):
    """Volume-price correlation (inverted: high corr=trending)"""
    return f"zscore(negate(ts_corr(volume, ts_delta(close, 5), {win})))"

# ── Direction 1: Multiplication combos ──────────────────────────────

def gen_multiplication(pool_presets):
    """Test multiplication vs addition for Narrow×Exit, Narrow×Boll, Exit×Boll"""
    variants = []
    n, e, b, r = "NARROW", "EXIT", "BOLL", "RSI"
    base_map = {
        'csi500':  (make_narrow(30), make_exit(10, 40), make_boll(20,2), make_rsi_oversold(20)),
        'csi1000': (make_narrow(5),  make_exit(10, 40), make_boll(10,2), make_rsi_oversold(14)),
        'csi2000': (make_narrow(5),  make_exit(5, 60),  make_boll(20,2), make_rsi_oversold(14)),
        'hs300':   (make_narrow(40), make_exit(10, 20), make_boll(20,2), make_rsi_oversold(20)),
    }
    for name, (narrow, exit, boll, rsi) in base_map.items():
        if pool_presets and name not in pool_presets:
            continue
        # 1a. Pure multiplication: rank(Narrow * Exit)
        variants.append((f"v57_{name}_mul_nx", f"rank({narrow} * {exit})", name))
        # 1b. rank(Narrow * Boll)
        variants.append((f"v57_{name}_mul_nb", f"rank({narrow} * {boll})", name))
        # 1c. rank(Exit * Boll)
        variants.append((f"v57_{name}_mul_xb", f"rank({exit} * {boll})", name))
        # 1d. Triple multiplication: rank(Narrow * Exit * Boll)
        variants.append((f"v57_{name}_mul_triple", f"rank({narrow} * {exit} * {boll})", name))
        # 1e. Mixed: rank(Narrow + Exit * Boll)  - Exit*Boll as compound
        variants.append((f"v57_{name}_mix_n_xb", f"rank(0.5*{narrow} + 0.5*({exit} * {boll}))", name))
        # 1f. Mixed: rank(Narrow * Exit + Boll)
        variants.append((f"v57_{name}_mix_nx_b", f"rank(0.5*({narrow} * {exit}) + 0.5*{boll})", name))
        # 1g. rank(Exit × RSI oversold)  — exit + oversold compound
        variants.append((f"v57_{name}_mul_xrsi", f"rank({exit} * {rsi})", name))
    return variants

# ── Direction 2: Min/Max aggregation ────────────────────────────────

def gen_minmax(pool_presets):
    variants = []
    base_map = {
        'csi500':  (make_narrow(30), make_exit(10, 40), make_boll(20,2)),
        'csi1000': (make_narrow(5),  make_exit(10, 40), make_boll(10,2)),
        'csi2000': (make_narrow(5),  make_exit(5, 60),  make_boll(20,2)),
        'hs300':   (make_narrow(40), make_exit(10, 20), make_boll(20,2)),
    }
    for name, (narrow, exit, boll) in base_map.items():
        if pool_presets and name not in pool_presets:
            continue
        # 2a. min(Narrow, Exit)
        variants.append((f"v57_{name}_min_nx", f"rank(min({narrow}, {exit}))", name))
        # 2b. max(Narrow, Exit)
        variants.append((f"v57_{name}_max_nx", f"rank(max({narrow}, {exit}))", name))
        # 2c. min(Narrow, Exit, Boll) via two-step: min(min(a,b),c)
        variants.append((f"v57_{name}_min_nxb", f"rank(min(min({narrow}, {exit}), {boll}))", name))
        # 2d. max(max(a,b),c)
        variants.append((f"v57_{name}_max_nxb", f"rank(max(max({narrow}, {exit}), {boll}))", name))
        # 2e. sum of max: max(Narrow, 0) + max(Exit, 0)
        variants.append((f"v57_{name}_pos_sum", f"rank(max({narrow}, 0) + max({exit}, 0))", name))
    return variants

# ── Direction 3: EMA-weighted ───────────────────────────────────────

def gen_ema(pool_presets):
    variants = []
    base_map = {
        'csi500':  (make_ema_narrow(30), make_ema_exit(10, 40), make_boll(20,2)),
        'csi1000': (make_ema_narrow(5),  make_ema_exit(10, 40), make_boll(10,2)),
        'csi2000': (make_ema_narrow(5),  make_ema_exit(5, 60),  make_boll(20,2)),
        'hs300':   (make_ema_narrow(40), make_ema_exit(10, 20), make_boll(20,2)),
    }
    for name, (narrow, exit, boll) in base_map.items():
        if pool_presets and name not in pool_presets:
            continue
        # 3a. EMA-Narrow + EMA-Exit (additive combo)
        variants.append((f"v57_{name}_ema_nx", f"rank(0.5*{narrow} + 0.5*{exit})", name))
        # 3b. EMA-Narrow + Exit
        e_std = make_exit(10, 40) if name == 'csi500' else (make_exit(10, 40) if name == 'csi1000' else make_exit(5, 60) if name == 'csi2000' else make_exit(10, 20))
        n_std = make_narrow(30) if name == 'csi500' else (make_narrow(5) if name in ('csi1000','csi2000') else make_narrow(40))
        variants.append((f"v57_{name}_eman_stdx", f"rank(0.5*{narrow} + 0.5*{e_std})", name))
        # 3c. EMA-Narrow + EMA-Exit + Boll
        variants.append((f"v57_{name}_ema_triple", f"rank(0.33*{narrow} + 0.33*{exit} + 0.34*{boll})", name))
    return variants

# ── Direction 4: Where-gated ────────────────────────────────────────

def gen_gated(pool_presets):
    variants = []
    base_map = {
        'csi500':  (make_narrow(30), make_exit(10, 40), make_boll(20,2)),
        'csi1000': (make_narrow(5),  make_exit(10, 40), make_boll(10,2)),
        'csi2000': (make_narrow(5),  make_exit(5, 60),  make_boll(20,2)),
        'hs300':   (make_narrow(40), make_exit(10, 20), make_boll(20,2)),
    }
    for name, (narrow, exit, boll) in base_map.items():
        if pool_presets and name not in pool_presets:
            continue
        # 4a. where(Narrow > -1, Exit, 0)  — only use exit when narrow is not extreme
        variants.append((f"v57_{name}_gate_ngt", f"rank(where({narrow} > -1, {exit}, 0))", name))
        # 4b. where(Narrow > -0.5, Exit, Narrow) — switch between signals
        variants.append((f"v57_{name}_gate_switch", f"rank(where({narrow} > -0.5, 0.5*{narrow}+0.5*{exit}, {narrow}))", name))
        # 4c. sign-based gating: sign(Narrow+1) × Exit
        variants.append((f"v57_{name}_sign_gate", f"rank(sign({narrow}+1) * {exit})", name))
    return variants

# ── Direction 5: RSI oversold + LowTO boost ────────────────────────

def gen_rsiboost(pool_presets):
    variants = []
    base_map = {
        'csi500':  (make_narrow(30), make_exit(10, 40), make_boll(20,2), make_rsi_oversold(20)),
        'csi1000': (make_narrow(5),  make_exit(10, 40), make_boll(10,2), make_rsi_oversold(14)),
        'csi2000': (make_narrow(5),  make_exit(5, 60),  make_boll(20,2), make_rsi_oversold(14)),
        'hs300':   (make_narrow(40), make_exit(10, 20), make_boll(20,2), make_rsi_oversold(20)),
    }
    for name, (narrow, exit, boll, rsi) in base_map.items():
        if pool_presets and name not in pool_presets:
            continue
        # 5a. narrow + rsi (additive)
        variants.append((f"v57_{name}_rsi_n", f"rank(0.7*{narrow} + 0.3*{rsi})", name))
        # 5b. exit + rsi
        variants.append((f"v57_{name}_rsi_x", f"rank(0.7*{exit} + 0.3*{rsi})", name))
        # 5c. narrow + exit + rsi (triple)
        variants.append((f"v57_{name}_rsi_triple", f"rank(0.4*{narrow} + 0.4*{exit} + 0.2*{rsi})", name))
        # 5d. narrow * rsi (multiplicative)
        variants.append((f"v57_{name}_rsi_mul", f"rank({narrow} * {rsi})", name))
    return variants

# ── Direction 6: Bollinger-width (alternative narrow) ──────────────

def gen_bollwidth(pool_presets):
    variants = []
    base_map = {
        'csi500':  (make_bollwidth(20), make_exit(10, 40)),
        'csi1000': (make_bollwidth(20), make_exit(10, 40)),
        'csi2000': (make_bollwidth(15), make_exit(5, 60)),
        'hs300':   (make_bollwidth(30), make_exit(10, 20)),
    }
    lt5 = make_lowto(5)
    for name, (bw, exit) in base_map.items():
        if pool_presets and name not in pool_presets:
            continue
        # 6a. BW standalone
        variants.append((f"v57_{name}_bw", f"rank({bw})", name))
        # 6b. BW + Exit
        variants.append((f"v57_{name}_bw_x", f"rank(0.5*{bw} + 0.5*{exit})", name))
        # 6c. BW + LowTO
        variants.append((f"v57_{name}_bw_lowto", f"rank(0.5*{bw} + 0.5*{lt5})", name))
        # 6d. BW + Exit + LowTO (triple)
        variants.append((f"v57_{name}_bw_triple", f"rank(0.33*{bw} + 0.33*{exit} + 0.34*{lt5})", name))
    return variants

# ── Direction 7: Enhanced narrow (std-based) ───────────────────────

def gen_enhanced_narrow(pool_presets):
    variants = []
    base_map = {
        'csi500':  (make_narrow_std(30), make_exit(10, 40)),
        'csi1000': (make_narrow_std(5),  make_exit(10, 40)),
        'csi2000': (make_narrow_std(5),  make_exit(5, 60)),
        'hs300':   (make_narrow_std(40), make_exit(10, 20)),
    }
    for name, (nstd, exit) in base_map.items():
        if pool_presets and name not in pool_presets:
            continue
        n_std = make_narrow(30) if name == 'csi500' else (make_narrow(5) if name in ('csi1000','csi2000') else make_narrow(40))
        # 7a. NStd standalone
        variants.append((f"v57_{name}_nstd", f"rank({nstd})", name))
        # 7b. NStd + Exit (additive)
        variants.append((f"v57_{name}_nstd_x", f"rank(0.5*{nstd} + 0.5*{exit})", name))
        # 7c. NStd + N (mean) mixed
        variants.append((f"v57_{name}_nstd_n", f"rank(0.5*{nstd} + 0.5*{n_std})", name))
    return variants

# ── Direction 8: Covariance-based ──────────────────────────────────

def gen_cov(pool_presets):
    variants = []
    base_map = {
        'csi500':  (make_vol_price_corr(15), make_exit(10, 40)),
        'csi1000': (make_vol_price_corr(10), make_exit(10, 40)),
        'csi2000': (make_vol_price_corr(10), make_exit(5, 60)),
        'hs300':   (make_vol_price_corr(20), make_exit(10, 20)),
    }
    for name, (corr, exit) in base_map.items():
        if pool_presets and name not in pool_presets:
            continue
        n = make_narrow(30) if name == 'csi500' else (make_narrow(5) if name in ('csi1000','csi2000') else make_narrow(40))
        # 8a. Corr standalone
        variants.append((f"v57_{name}_corr", f"rank({corr})", name))
        # 8b. Corr + Exit
        variants.append((f"v57_{name}_corr_x", f"rank(0.5*{corr} + 0.5*{exit})", name))
        # 8c. Corr + Narrow
        variants.append((f"v57_{name}_corr_n", f"rank(0.5*{corr} + 0.5*{n})", name))
    return variants

# ── Direction 9: Enhanced Exit (price obv / av-diff) ──────────────

def gen_enhanced_exit(pool_presets):
    """New exit signal: using OBV divergence + volume ratio"""
    variants = []
    for name in (pool_presets or ['csi500','csi1000','csi2000','hs300']):
        if pool_presets and name not in pool_presets:
            continue
        n = make_narrow(30) if name == 'csi500' else (make_narrow(5) if name in ('csi1000','csi2000') else make_narrow(40))
        e = make_exit(10, 40) if name == 'csi500' else (make_exit(10, 40) if name == 'csi1000' else make_exit(5, 60) if name == 'csi2000' else make_exit(10, 20))
        # obv_avdiff: OBV × average volume divergence
        obv_sig = f"zscore(negate(ts_av_diff(obv(close, volume), 5)))"
        # Price + volume ratio combined
        vr_sig = f"zscore(negate(div(volume, ts_mean(volume, 10))))"
        pr_sig = f"zscore(negate(div(close, ts_max(close, 60)) - 1))"
        # 9a. N + OBV
        variants.append((f"v57_{name}_obv_n", f"rank(0.6*{n} + 0.4*{obv_sig})", name))
        # 9b. OBV + Exit
        variants.append((f"v57_{name}_obv_x", f"rank(0.5*{obv_sig} + 0.5*{e})", name))
        # 9c. Price retracement + volume ratio
        variants.append((f"v57_{name}_pr_vr", f"rank(0.5*{pr_sig} + 0.5*{vr_sig})", name))
    return variants

# ── Baseline references ────────────────────────────────────────────

def gen_baselines(pool_presets):
    """Known best baselines for each pool (for comparison)"""
    variants = []
    for name in (pool_presets or ['csi500','csi1000','csi2000','hs300']):
        if pool_presets and name not in pool_presets:
            continue
        if name == 'csi500':
            n30 = make_narrow(30); e30 = make_exit(10, 40)
            variants.append((f"v57_{name}_baseline", f"rank(0.50*{n30} + 0.50*{e30})", name))
        elif name == 'csi1000':
            n5 = make_narrow(5); e10 = make_exit(10, 40); b10 = make_boll(10, 2)
            variants.append((f"v57_{name}_baseline", f"rank(0.15*{n5} + 0.65*{e10} + 0.20*{b10})", name))
        elif name == 'csi2000':
            n5 = make_narrow(5); e5 = make_exit(5, 60); b20 = make_boll(20, 2)
            variants.append((f"v57_{name}_baseline", f"rank(0.10*{n5} + 0.70*{e5} + 0.20*{b20})", name))
        elif name == 'hs300':
            n40 = make_narrow(40); e10 = make_exit(10, 20); b20 = make_boll(20, 2)
            variants.append((f"v57_{name}_baseline", f"rank(0.65*{n40} + 0.25*{e10} + 0.10*{b20})", name))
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
    out_path = os.path.join(OUTPUT_DIR, f"zhihu_v57_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(),
                    "config": {"pool": pool, "horizon": horizon, "n": len(variants)},
                    "results": output}, f, indent=2)
    full = [r for r in output if r['metric_path'] == 'full']
    full.sort(key=lambda x: -x['rank_ic'])
    print(f"  Full: {len(full)}/{len(output)}  Time: {elapsed:.0f}s")
    if full:
        for r in full[:5]:
            print(f"    {r['name'][:48]:<48s} IC={r['rank_ic']:7.4f} IR={r['ic_ir']:7.4f}")
        print(f"    BEST: {full[0]['name']} IC={full[0]['rank_ic']:.4f}")
    return full


def main():
    import argparse
    parser = argparse.ArgumentParser(description="v5.7 New directions")
    parser.add_argument("--pool", default="", help="Pool(s): csi500,csi1000,csi2000,hs300 (default=all)")
    parser.add_argument("--horizon", type=int, default=20, help="Horizon (default=20)")
    parser.add_argument("--quick", action="store_true", help="Quick mode: only run 2 pools")
    args = parser.parse_args()
    
    pool_presets = [p.strip() for p in args.pool.split(",") if p.strip()] if args.pool else None
    if args.quick:
        pool_presets = ['csi2000', 'csi500']
    
    print(f"=== Zhihu v5.7 New Directions Sweep ===")
    print(f"Pools: {pool_presets or 'ALL'}, h={args.horizon}")
    
    all_directions = [
        ("baseline", gen_baselines(pool_presets)),
        ("multiplication", gen_multiplication(pool_presets)),
        ("minmax", gen_minmax(pool_presets)),
        ("ema", gen_ema(pool_presets)),
        ("gated", gen_gated(pool_presets)),
        ("rsi_boost", gen_rsiboost(pool_presets)),
        ("bollwidth", gen_bollwidth(pool_presets)),
        ("enhanced_narrow", gen_enhanced_narrow(pool_presets)),
        ("cov", gen_cov(pool_presets)),
        ("enhanced_exit", gen_enhanced_exit(pool_presets)),
    ]
    
    total = sum(len(v) for _, v in all_directions)
    print(f"Total variants across all directions: {total}")
    
    for pool in (pool_presets or ['csi500', 'csi1000', 'csi2000', 'hs300']):
        pool_variants = []
        for dir_name, variants in all_directions:
            pool_variants.extend([v for v in variants if v[2] == pool])
        if not pool_variants:
            continue
        print(f"\n{'='*60}")
        print(f"Pool: {pool}  Variants: {len(pool_variants)}")
        run_pool(pool, args.horizon, pool_variants, f"{pool} full v5.7")

if __name__ == '__main__':
    main()
