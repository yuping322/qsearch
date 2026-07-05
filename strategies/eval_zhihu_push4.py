#!/usr/bin/env python3
"""
Zhihu Push Round 4: Test blind spots from the original article.
  Group A: Crash resistance (Rule 1) — market-relative vol-corr signal
  Group B: Deep drawdown reversal (Rule 8) — 50% from high + 8 consecutive drops
  Group C: Industry leader effect (Rule 9) — industry-neutral ranking
  Group D: Best composites combining winners from A/B/C
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_push")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# === Component Building Blocks (same as before) ===

def C1(mw=20, lw=15):
    return "zscore(ts_mean(returns,%d) * negate(ts_std(returns,%d)))" % (mw, lw)

def C2(vol_win=5, prc_win=120):
    return "zscore(negate(div(volume,ts_mean(volume,%d))) * zscore(div(close,ts_mean(close,%d))))" % (vol_win, prc_win)

def C3(win=5):
    return "zscore(negate(ts_mean(turnover_rate_f,%d)))" % win

def C4(min_win=3, decay_win=20):
    return "zscore(negate(ts_min(returns,%d)) + negate(ts_delta(close,%d) / ts_mean(close,%d)))" % (min_win, decay_win, decay_win)

def C4e2():
    return "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,20)/ts_mean(close,20)) + negate(ts_mean(turnover_rate_f,5)))"

def BW():
    return "zscore(negate(div(sub(boll_upper(15,2), boll_lower(15,2)), ts_mean(close,15))))"

# Best baseline composite
def BEST():
    return "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (C1(), C2(5, 180), C4e2(), BW())


# === Group A: Crash Resistance (Rule 1) ===

def gen_A_crash_resistance():
    """Direction A: stocks that hold up during market crashes (anti-vol-correlation)."""
    variants = []
    
    # A1: Low correlation with Q-VIX (vol index) — stocks that don't crash when vol spikes
    e = "negate(ts_corr(returns, qvix_300, 20))"
    variants.append(("A1_crash_resist", "rank(%s)" % e))
    
    # A2: Longer window
    e = "negate(ts_corr(returns, qvix_300, 60))"
    variants.append(("A2_crash_resist60", "rank(%s)" % e))
    
    # A3: Using pcr (put/call ratio) — market fear gauge, even more direct
    e = "negate(ts_corr(returns, pcr_300etf, 20))"
    variants.append(("A3_crash_resist_pcr", "rank(%s)" % e))
    
    # A4: if_basis — index futures basis (negative = bearish market)
    e = "negate(ts_corr(returns, if_basis, 20))"
    variants.append(("A4_crash_resist_basis", "rank(%s)" % e))
    
    # A5: crash_resist + C1 (high momentum low vol -> crash resistant)
    e = "zscore(%s) + zscore(negate(ts_corr(returns, qvix_300, 20)))" % C1()
    variants.append(("A5_c1_crash", "rank(%s)" % e))
    
    return variants


# === Group B: Deep Drawdown Reversal (Rule 8) ===

def gen_B_deep_reversal():
    """Direction B: extreme oversold — 50% from high + 8 consecutive drops."""
    variants = []
    
    # B1: Drawdown depth from 120-day high (higher = deeper drawdown)
    e = "negate(ts_max(close,120)/close - 1)"  # 0 at high, 0.5 at 50% down from high
    variants.append(("B1_drawdown120", "rank(%s)" % e))
    
    # B2: Consecutive negative days (higher = more red days)
    e = "ts_sum(negate(sign(returns)), 8)"  # -8 to +8, higher = more negative days
    variants.append(("B2_negdays8", "rank(%s)" % e))
    
    # B3: Combined drawdown + consecutive drops
    e = "zscore(negate(ts_max(close,120)/close - 1)) + zscore(ts_sum(negate(sign(returns)), 8))"
    variants.append(("B3_deep_reversal", "rank(%s)" % e))
    
    # B4: 120-day drawdown replacing C4's 20-day drawdown (merged with C1, C2)
    c4_ext = "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,120)/ts_mean(close,120)))"
    variants.append(("B4_ext_drawdown", "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (C1(), C2(5, 180), c4_ext, BW())))
    
    # B5: Drawdown only approach (simpler — just capture deep drawdown + low turnover)
    c4_deep = "zscore(negate(ts_max(close,120)/close - 1))"
    variants.append(("B5_deep_oversold", "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (C1(), C2(5, 180), c4_deep, BW())))
    
    # B6: Using 8-consecutive-drop binary signal via where()
    # where(ts_sum(negate(sign(returns)), 8) >= 8, 1, 0)
    e = "where(ts_sum(negate(sign(returns)), 8) >= 8, 1, 0)"
    variants.append(("B6_8consec_binary", "rank(%s)" % e))
    
    return variants


# === Group C: Industry Leader Effect (Rule 9) ===

def gen_C_industry_leader():
    """Direction C: only trade the leader within each industry."""

    variants = []
    
    # C1: Replace rank() with industry_zscore() — pick best stocks within each industry
    e = "industry_zscore(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (C1(), C2(5, 180), C4e2(), BW())
    # industry_zscore returns a z-score already, use scale or rank
    variants.append(("C1_indz_composite", "rank(%s)" % e))
    
    # C2: indneutralize each component, then combine
    c1n = "indneutralize(%s, industry)" % C1()
    c2n = "indneutralize(%s, industry)" % C2(5, 180)
    c4n = "indneutralize(%s, industry)" % C4e2()
    bwn = "indneutralize(%s, industry)" % BW()
    e = "0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s" % (c1n, c2n, c4n, bwn)
    variants.append(("C2_indneu_components", "rank(%s)" % e))
    
    # C3: indneutralize only C1 (momentum) — the "leader" part is in C1
    # C1 already captures high momentum / low vol, neutralize by industry to pick leaders
    e = "0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s" % (c1n, C2(5, 180), C4e2(), BW())
    variants.append(("C3_indneu_c1only", "rank(%s)" % e))
    
    # C4: composite -> indneutralize -> rank
    e = "indneutralize(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s, industry)" % (C1(), C2(5, 180), C4e2(), BW())
    variants.append(("C4_rawcomposite_indneu", "rank(%s)" % e))
    
    # C5: industry_zscore of the existing rank() — two-step
    e = "industry_zscore(%s)" % BEST()
    variants.append(("C5_indz_ranked", "rank(%s)" % e))
    
    # C6: indneutralize C4e2 (the oversold bounce) — oversold is often industry-correlated
    e = "0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s" % (C1(), C2(5, 180), c4n, BW())
    variants.append(("C6_indneu_c4e2", "rank(%s)" % e))
    
    return variants


# === Group D: Best Composite Lock — combine winners from A/B/C ===

def gen_D_best_composites(groupA_winners, groupB_winners, groupC_winners):
    """
    Build composites combining the best signals from each direction.
    Uses the already-identified best variant names.
    """
    variants = []
    
    # Best single variant from each group (to be selected after running)
    # We'll parameterize this
    
    # D1: Current best + crash resistance
    d1 = "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.10*%s + 0.05*negate(ts_corr(returns,qvix_300,20)))" % (C1(), C2(5, 180), C4e2(), BW())
    variants.append(("D1_best_plus_crash", d1))
    
    # D2: Current best + drawdown_depth_from_120
    d2 = "rank(0.35*%s + 0.25*%s + 0.15*%s + 0.15*%s + 0.10*negate(ts_max(close,120)/close-1))" % (C1(), C2(5, 180), C4e2(), BW())
    variants.append(("D2_best_plus_drawdown120", d2))
    
    # D3: Current best + consecutive negative days
    d3 = "rank(0.35*%s + 0.25*%s + 0.15*%s + 0.15*%s + 0.10*ts_sum(negate(sign(returns)),8))" % (C1(), C2(5, 180), C4e2(), BW())
    variants.append(("D3_best_plus_negdays", d3))
    
    # D4: Current best with industry_zscore (leader effect)
    d4 = "rank(industry_zscore(0.35*%s + 0.25*%s + 0.20*%s + 0.20*%s))" % (C1(), C2(5, 180), C4e2(), BW())
    variants.append(("D4_best_indz", d4))
    
    # D5: Remove BW, add crash + drawdown
    d5 = "rank(0.35*%s + 0.25*%s + 0.20*%s + 0.10*negate(ts_corr(returns,qvix_300,20)) + 0.10*negate(ts_max(close,120)/close-1))" % (C1(), C2(5, 180), C4e2())
    variants.append(("D5_crash_drawdown", d5))
    
    # D6: Keep BW + crash + negdays
    d6 = "rank(0.30*%s + 0.25*%s + 0.15*%s + 0.15*%s + 0.10*negate(ts_corr(returns,qvix_300,20)) + 0.05*ts_sum(negate(sign(returns)),8))" % (C1(), C2(5, 180), C4e2(), BW())
    variants.append(("D6_fullcrash_negdays", d6))
    
    return variants


# === Runner ===

def run_group(group_name, variants, pool="csi2000", h=20):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    try:
        dp = DataProvider()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=h, use_mock_fallback=True)
    except Exception as e:
        print("  DataProvider failed: %s, using mock" % e)
        ev = Evaluator(use_mock_fallback=True)
    
    names = [n for n, e in variants]
    formulas = [e for n, e in variants]
    
    print("  [%s] n=%d on %s h=%d" % (group_name, len(variants), pool, h))
    sys.stdout.flush()
    
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=h, max_workers=8)
    elapsed = time.time() - t0
    
    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock")
        })
    
    full = [r for r in output if r.get('metric_path') == 'full']
    all_count = len(full)
    full.sort(key=lambda x: -x['rank_ic'])
    
    print("  Full: %d/%d  Time: %ds" % (all_count, len(output), elapsed))
    if full:
        for r in full[:6]:
            print("    %-40s IC=%7.4f IR=%7.4f TO=%7.4f" % (r['name'][:38], r['rank_ic'], r['ic_ir'], r['turnover']))
        print("    >>> BEST: %s  IC=%.4f" % (full[0]['name'], full[0]['rank_ic']))
    
    return output


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="all", choices=["all", "standalone", "composite"])
    args = parser.parse_args()
    
    print("\n%s" % ("=" * 70))
    print("  Zhihu Push Round 4: Blind Spot Testing")
    print("  方向A: 抗跌性 (Rule 1)  |  方向B: 极端深跌 (Rule 8)  |  方向C: 龙头效应 (Rule 9)")
    print("%s" % ("=" * 70))
    
    all_results = {}
    
    # === Phase 1: Standalone tests on csi2000 h=20 ===
    print("\n--- Phase 1: Standalone Signals (csi2000, h=20) ---")
    
    results_A = run_group("A_crash_resist", gen_A_crash_resistance())
    all_results["A_crash"] = results_A
    
    results_B = run_group("B_deep_reversal", gen_B_deep_reversal())
    all_results["B_deep"] = results_B
    
    results_C = run_group("C_industry_leader", gen_C_industry_leader())
    all_results["C_leader"] = results_C
    
    # Determine best standalone from each group
    best_A = None
    best_B = None
    best_C = None
    for r in results_A:
        if r.get('metric_path') == 'full':
            if best_A is None or r['rank_ic'] > best_A['rank_ic']:
                best_A = r
    for r in results_B:
        if r.get('metric_path') == 'full':
            if best_B is None or r['rank_ic'] > best_B['rank_ic']:
                best_B = r
    for r in results_C:
        if r.get('metric_path') == 'full':
            if best_C is None or r['rank_ic'] > best_C['rank_ic']:
                best_C = r
    
    def safe_name(r):
        return r['name'] if r else 'NONE'
    def safe_ic(r):
        return r['rank_ic'] if r else 0
    
    print("\n  Phase 1 Winners:")
    print("    A (crash):       %-35s IC=%.4f" % (safe_name(best_A), safe_ic(best_A)))
    print("    B (deep reversal): %-35s IC=%.4f" % (safe_name(best_B), safe_ic(best_B)))
    print("    C (industry lead): %-35s IC=%.4f" % (safe_name(best_C), safe_ic(best_C)))
    
    # baseline for reference
    print("\n  Baseline (P_c1_c2p180_c4e_bw): IC=0.1933 (from previous run)")
    
    # === Phase 2: Composite tests combining winners ===
    print("\n--- Phase 2: Best Composites (csi2000, h=20) ---")
    
    comp_variants = gen_D_best_composites(None, None, None)
    results_D = run_group("D_composites", comp_variants)
    all_results["D_composites"] = results_D
    
    # Send results back
    full_D = [r for r in results_D if r.get('metric_path') == 'full']
    full_D.sort(key=lambda x: -x['rank_ic'])
    
    if full_D:
        best_overall = full_D[0]
        print("\n" + "=" * 60)
        print("  >>> BEST OVERALL: %s  IC=%.4f  IR=%.4f  TO=%.4f" % (
            best_overall['name'], best_overall['rank_ic'], best_overall['ic_ir'], best_overall['turnover']))
        print("=" * 60)
        
        # Compare with baseline
        baseline_ic = 0.1933
        delta = best_overall['rank_ic'] - baseline_ic
        print("  vs Baseline (P_c1_c2p180_c4e_bw): IC=%.4f (delta: %+.4f)" % (baseline_ic, delta))
    
    # Save all results
    out_file = os.path.join(OUTPUT_DIR, "zhihu_push4_all_%s.json" % args.mode)
    # Flatten results into a list
    flat = []
    for k, v in all_results.items():
        for r in v:
            flat.append(r)
    # Deduplicate by name
    seen = set()
    unique = []
    for r in flat:
        if r['name'] not in seen:
            seen.add(r['name'])
            unique.append(r)
    unique.sort(key=lambda x: -x['rank_ic'])
    
    with open(out_file, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "mode": args.mode,
            "results": unique,
            "phase1_winners": {
                "A": safe_name(best_A),
                "B": safe_name(best_B),
                "C": safe_name(best_C),
            }
        }, f, indent=2)
    print("  Saved:", out_file)
    
    print("\nDone!")


if __name__ == '__main__':
    main()
