#!/usr/bin/env python3
"""v5.6 — Fine-tuning & CSI500 oversold fix.

1. CSI500: oversold (max_drawdown × consecutive decline via ts_sum, not ts_count)
2. CSI2000: fine weight grid around (0.10, 0.70, 0.20) ±0.05
3. CSI1000: fine weight grid around (0.15, 0.65, 0.20) ±0.05
4. CSI2000: best weight + best exit param (vol=3, boll=10)
5. Cross-horizon validation of best combos
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_v5_6")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def make_narrow(win=5):
    return f"zscore(negate(div(ts_mean(high-low,{win}), ts_mean(close,{win}))))"
def make_exit(vol_win=10, prc_win=40):
    return f"zscore(negate(div(volume, ts_mean(volume, {vol_win}))) * zscore(div(close, ts_mean(close, {prc_win}))))"
def make_boll(N=20, K=2):
    return f"zscore(negate(div(close - boll_lower({N}, {K}), ts_mean(close, {N}))))"
def make_reversal():
    return "zscore(negate(indneutralize(zscore(ts_mean(returns, 20)), industry)))"
def make_oversold_v2(dd_win=60):
    """Pure max_drawdown factor — no ts_count dependency"""
    return f"zscore(negate(div(ts_min(close, {dd_win}), ts_max(close, {dd_win})) - 1))"
def make_cons_decline(win=5):
    """Rolling count of down days via ts_sum of boolean"""
    return f"zscore(ts_sum(close < shift(close, 1), {win}))"

# ── Generators ──

def gen_csi500_oversold_v2():
    """CSI500 oversold v2: max_drawdown + consecutive_decline"""
    variants = []
    # Pure drawdown
    for dd in [30, 45, 60, 90]:
        n = make_oversold_v2(dd)
        name = f"v56a_csi500_dd{dd}"
        expr = f"rank({n})"
        variants.append((name, expr, 'csi500'))
    # Drawdown × consecutive decline (dual)
    for dd in [45, 60, 90]:
        for cd in [3, 5, 8]:
            os_sig = make_oversold_v2(dd)
            cd_sig = make_cons_decline(cd)
            name = f"v56a_csi500_dd{dd}cd{cd}"
            expr = f"rank({os_sig} * {cd_sig})"
            variants.append((name, expr, 'csi500'))
    # Drawdown + consecutive decline (additive)
    for dd in [45, 60]:
        for cd in [3, 5]:
            os_sig = make_oversold_v2(dd)
            cd_sig = make_cons_decline(cd)
            for w_os in [0.5, 0.6, 0.7]:
                w_cd = round(1 - w_os, 2)
                name = f"v56a_csi500_dd{dd}cd{cd}_w{w_os:.0f}"
                expr = f"rank({w_os}*{os_sig} + {w_cd}*{cd_sig})"
                variants.append((name, expr, 'csi500'))
    # Drawdown + exit (Narrow+Exit style combo for CSI500)
    e30 = make_exit(10, 40)
    for dd in [45, 60]:
        os_sig = make_oversold_v2(dd)
        for w_os, w_e in [(0.5, 0.5), (0.4, 0.6), (0.3, 0.7), (0.6, 0.4)]:
            name = f"v56a_csi500_dd{dd}e_w{w_os:.0f}"
            expr = f"rank({w_os}*{os_sig} + {w_e}*{e30})"
            variants.append((name, expr, 'csi500'))
    # Drawdown + consecutive decline + exit (triple)
    e30 = make_exit(10, 40)
    for dd in [45, 60]:
        os_sig = make_oversold_v2(dd)
        cd_sig = make_cons_decline(5)
        name = f"v56a_csi500_triple_dd{dd}"
        expr = f"rank(0.30*{os_sig} + 0.30*{cd_sig} + 0.40*{e30})"
        variants.append((name, expr, 'csi500'))
    # Baseline (existing best)
    n30 = make_narrow(30)
    e30 = make_exit(10, 40)
    variants.append(("v56a_csi500_baseline_50-50", f"rank(0.50*{n30} + 0.50*{e30})", 'csi500'))
    return variants

def gen_csi2000_fine_grid():
    """Fine weight grid around (0.10, 0.70, 0.20) for Narrow+Exit+Boll"""
    core_n = make_narrow(5)
    exit_sig = make_exit(5, 60)
    boll_sig = make_boll(20, 2)
    variants = []
    # Fine grid: narrow 0.05-0.20, exit 0.60-0.80, boll 0.10-0.30
    for wn in [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20]:
        for we in [0.60, 0.63, 0.65, 0.68, 0.70, 0.73, 0.75, 0.78, 0.80]:
            wb = round(1 - wn - we, 2)
            if wb < 0.05 or wb > 0.35:
                continue
            name = f"v56b_csi2000_n{wn:.0f}e{we:.0f}b{wb:.0f}"
            expr = f"rank({wn}*{core_n} + {we}*{exit_sig} + {wb}*{boll_sig})"
            variants.append((name, expr, 'csi2000', (wn, we, wb)))
    return variants

def gen_csi2000_exit_weight_combo():
    """Best exit param (vol=3, boll=10) × weight tuned"""
    core_n = make_narrow(5)
    variants = []
    exit_params = [
        (5, 60, 10, 2),   # best from v55
        (3, 60, 20, 2),   # interesting vol=3 from v55
        (5, 60, 15, 2),   # close second
    ]
    for vol, prc, nb, kb in exit_params:
        exit_sig = make_exit(vol, prc)
        boll_sig = make_boll(nb, kb)
        for wn in [0.10, 0.12, 0.15]:
            for we in [0.65, 0.70, 0.68, 0.73]:
                wb = round(1 - wn - we, 2)
                if wb < 0.05: continue
                name = f"v56c_csi2000_v{vol}p{prc}b{nb}k{kb}_n{wn:.0f}e{we:.0f}"
                expr = f"rank({wn}*{core_n} + {we}*{exit_sig} + {wb}*{boll_sig})"
                variants.append((name, expr, 'csi2000', (vol, prc, nb, kb, wn, we, wb)))
    return variants

def gen_csi1000_fine_grid():
    """Fine weight grid around (0.15, 0.65, 0.20) for Narrow+Exit+Boll"""
    core_n = make_narrow(5)
    exit_sig = make_exit(10, 40)
    boll_sig = make_boll(10, 2)
    variants = []
    for wn in [0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25]:
        for we in [0.50, 0.53, 0.55, 0.58, 0.60, 0.63, 0.65, 0.68, 0.70]:
            wb = round(1 - wn - we, 2)
            if wb < 0.05 or wb > 0.35:
                continue
            name = f"v56d_csi1000_n{wn:.0f}e{we:.0f}b{wb:.0f}"
            expr = f"rank({wn}*{core_n} + {we}*{exit_sig} + {wb}*{boll_sig})"
            variants.append((name, expr, 'csi1000', (wn, we, wb)))
    return variants


def run_pool(pool, horizon, variants, desc=""):
    if not variants:
        return []
    names = [n for n, e, *rest in variants]
    formulas = [e for n, e, *rest in variants]
    print(f"\n  Pool={pool} h={horizon} n={len(variants)} {desc}")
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
    out_path = os.path.join(OUTPUT_DIR, f"zhihu_v56_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(),
                    "config": {"pool": pool, "horizon": horizon, "n": len(variants)},
                    "results": output}, f, indent=2)
    full = [r for r in output if r['metric_path'] == 'full']
    full.sort(key=lambda x: -x['rank_ic'])
    print(f"  Full: {len(full)}/{len(output)}")
    if full:
        for r in full[:3]:
            print(f"  {r['name'][:48]:<48s} IC={r['rank_ic']:7.4f} IR={r['ic_ir']:7.4f} SH={r['sharpe']:6.3f} TO={r['turnover']:.3f}")
        print(f"  BEST: {full[0]['name']} IC={full[0]['rank_ic']:.4f}")
    return full

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-csi500", action="store_true")
    args = parser.parse_args()

    # ── CSI500 oversold v2 ──
    if not args.skip_csi500:
        csi500_variants = gen_csi500_oversold_v2()
        full = run_pool('csi500', 20, csi500_variants, "oversold v2")
        if full:
            # X-val top 5
            top5 = [v for v in csi500_variants if v[0] in {f['name'] for f in full[:5]}]
            if top5:
                run_pool('csi500', 10, top5, "X-val h=10")
                run_pool('csi500', 5, top5, "X-val h=5")
    else:
        print("\n  Skipping CSI500 (--skip-csi500)")

    # ── CSI2000 fine grid ──
    csi2000_grid = gen_csi2000_fine_grid()
    full = run_pool('csi2000', 20, csi2000_grid, "fine grid")
    if full:
        top5 = [v for v in csi2000_grid if v[0] in {f['name'] for f in full[:5]}]
        if top5:
            run_pool('csi2000', 10, top5, "X-val h=10")
            run_pool('csi2000', 5, top5, "X-val h=5")

    # ── CSI2000 exit_param × weight combo ──
    csi2000_combo = gen_csi2000_exit_weight_combo()
    full = run_pool('csi2000', 20, csi2000_combo, "exit×weight")
    if full:
        top5 = [v for v in csi2000_combo if v[0] in {f['name'] for f in full[:5]}]
        if top5:
            run_pool('csi2000', 10, top5, "X-val h=10")
            run_pool('csi2000', 5, top5, "X-val h=5")

    # ── CSI1000 fine grid ──
    csi1000_grid = gen_csi1000_fine_grid()
    full = run_pool('csi1000', 20, csi1000_grid, "fine grid")
    if full:
        top5 = [v for v in csi1000_grid if v[0] in {f['name'] for f in full[:5]}]
        if top5:
            run_pool('csi1000', 10, top5, "X-val h=10")
            run_pool('csi1000', 5, top5, "X-val h=5")

    # ── Final summary ──
    print("\n\n" + "=" * 95)
    print("  V5.6 FINAL BEST vs ALL PREVIOUS (h=20)")
    print("=" * 95)

    from collections import defaultdict
    all_best = defaultdict(dict)
    version_dirs = [
        ('v5.2', 'zhihu_v52', 'output/zhihu_v5_2'),
        ('v5.3', 'zhihu_v53', 'output/zhihu_v5_3'),
        ('v5.4', 'zhihu_v54', 'output/zhihu_v5_4'),
        ('v5.5', 'zhihu_v55', 'output/zhihu_v5_5'),
        ('v5.6', 'zhihu_v56', 'output/zhihu_v5_6'),
    ]
    pools = ['csi500', 'csi1000', 'csi2000', 'hs300']

    print(f"  {'Pool':<10s}", end='')
    for label, *_ in version_dirs:
        print(f" {label:>6s}", end='')
    print(f" {'Best':>6s} {'Δfrom_v52':>10s}")

    for pool in pools:
        row = f"  {pool:<10s}"
        best_ever = 0.0
        for label, prefix, dirpath in version_dirs:
            fp = os.path.join(dirpath, f"{prefix}_{pool}_h20.json")
            ic = 0.0
            if os.path.exists(fp):
                try:
                    d = json.load(open(fp))
                    results = d.get('results', [])
                    if results:
                        if isinstance(results[0], dict):
                            full = [r for r in results if r.get('metric_path','')=='full']
                            if not full: full = results
                        if full:
                            ic = sorted(full, key=lambda x:-x['rank_ic'])[0]['rank_ic']
                except: pass
            row += f" {ic:>6.4f}"
            best_ever = max(best_ever, ic)
        v52_fp = os.path.join('output/zhihu_v5_2', f"zhihu_v52_{pool}_h20.json")
        v52_ic = 0.0
        if os.path.exists(v52_fp):
            try:
                d = json.load(open(v52_fp))
                results = d.get('results', [])
                if results:
                    if isinstance(results[0], dict):
                        full = [r for r in results if r.get('metric_path','')=='full']
                        if not full: full = results
                    if full:
                        v52_ic = sorted(full, key=lambda x:-x['rank_ic'])[0]['rank_ic']
            except: pass
        row += f" {best_ever:>6.4f} {best_ever - v52_ic:>+10.4f}"
        print(row)

    print("\n")


if __name__ == "__main__":
    main()
