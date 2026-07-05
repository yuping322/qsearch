#!/usr/bin/env python3
"""
V17 Gap Analysis — Test whether the best factors from V13 are truly the ceiling
in each direction, or if identified gaps yield significant improvement.

Directions tested:
  Group A: SM (small-cap + low-turnover) filter on best multiplicative factors
  Group B: VPD (volume-price divergence) in multiplicative pattern
  Group C: lv_60 cross-pool + LV gap fillers
  Group D: RSI standalone / threshold / z-score (never tested standalone)
  Group E: Compound gaps (triple interactions, combined patterns)

Output: output/theme_eval/v17_gap_results.json
"""

import sys, os, json, time, warnings
from datetime import datetime
from collections import defaultdict
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def Z(sig):
    return f"zscore({sig})"

def R(sig):
    return f"rank(zscore({sig}))"

def ZSUM(*sigs):
    return R(" + ".join(Z(s) for s in sigs))

def R_SM(sig):
    """Original signal SM-filtered (small-cap + low-turnover preference)."""
    return R(f"{Z(sig)} + zscore(negate(log(total_mv))) + zscore(negate(turnover_rate_f))")

def MUL(signal):
    """Multiplicative pattern: rank(zscore(negate(AMP_5) * zscore(signal)))"""
    PRE = "negate(ts_mean(div(high - low, close), 5))"
    return R(f"{PRE} * {Z(signal)}")

AMP_NEG5 = "negate(ts_mean(div(high - low, close), 5))"
AMP_RAW = "div(high - low, close)"
LV_AMP = f"negate(ts_std({AMP_RAW}, 20))"
TURNOVER = "turnover_rate_f"
RETURNS = "returns"
VOLUME = "volume"
CLOSE = "close"
AMOUNT = "amount"

# ── Group A: SM filter on best V13 multiplicative factors ──
GROUP_A = [
    ("bl_mul_amp_turnover",  R(f"negate({AMP_RAW}) * {Z(TURNOVER)}"), "Baseline: mul_amp_turnover (V13)"),
    ("bl_mul_amp_cov",       R(f"negate({AMP_RAW}) * {Z('ts_cov(close, volume, 10)')}"), "Baseline: mul_amp_cov (V13)"),
    ("bl_new_amp_std_amount20", R(f"{AMP_NEG5} * {Z(f'ts_std({AMOUNT}, 20)')}"), "Baseline: new_amp_std_amount20 (DS)"),
    ("mul_amp_turnover_sm",  R_SM(f"negate({AMP_RAW}) * {Z(TURNOVER)}"), "GAP: mul_amp_turnover + SM"),
    ("mul_amp_cov_sm",       R_SM(f"negate({AMP_RAW}) * {Z('ts_cov(close, volume, 10)')}"), "GAP: mul_amp_cov + SM"),
    ("new_amp_std_amount20_sm", R_SM(f"{AMP_NEG5} * {Z(f'ts_std({AMOUNT}, 20)')}"), "GAP: new_amp_std_amount20 + SM"),
    ("mul_amp_vol_surge_sm", R_SM(f"negate({AMP_RAW}) * {Z(f'log(div({VOLUME}, ts_mean({VOLUME}, 20)))')}"), "GAP: mul_amp_vol_surge + SM"),
]

# ── Group B: VPD multiplicative ──
GROUP_B = [
    ("vpd_mul_5",    MUL(f"negate(vpd({CLOSE}, {VOLUME}, 5))"), "GAP: AMP × VPD(5) multi"),
    ("vpd_mul_10",   MUL(f"negate(vpd({CLOSE}, {VOLUME}, 10))"), "GAP: AMP × VPD(10) multi"),
    ("vpd_mul_20",   MUL(f"negate(vpd({CLOSE}, {VOLUME}, 20))"), "GAP: AMP × VPD(20) multi"),
    ("vpd_mul_10_sm", R_SM(f"{AMP_NEG5} * {Z(f'negate(vpd({CLOSE}, {VOLUME}, 10))')}"), "GAP: AMP×VPD(10) multi + SM"),
    ("vpd_bl_add",   ZSUM("negate(vpd(close, volume, 10))", AMP_NEG5), "Ref: additive VPD+AMP"),
    ("vpd_bl_add_sm", R_SM("zscore(negate(vpd(close, volume, 10))) + zscore(negate(ts_mean(div(high - low, close), 5)))"), "Ref: vpd_amp_sm"),
]

# ── Group C: LV gap fillers ──
GROUP_C = [
    ("lv_60",          R(f"negate(ts_std({RETURNS}, 60))"), "GAP: lv_60 cross-pool"),
    ("lv_60_sm",       R_SM(f"negate(ts_std({RETURNS}, 60))"), "GAP: lv_60 + SM"),
    ("lv_parkinson",   R(f"negate(ts_mean(div(high - low, 0.5*(high+low)), 20))"), "GAP: Parkison vol"),
    ("lv_amp_60",      R(f"negate(ts_std({AMP_RAW}, 60))"), "GAP: AMP vol at 60d"),
    ("lv_indneu",      R(f"indneutralize({LV_AMP}, industry)"), "GAP: industry-neutral LV"),
]

# ── Group D: RSI gap fillers ──
GROUP_D = [
    ("rsi_14_pure",    R(f"negate(rsi({CLOSE}, 14))"), "GAP: Pure RSI(14)"),
    ("rsi_7_pure",     R(f"negate(rsi({CLOSE}, 7))"), "GAP: Pure RSI(7)"),
    ("rsi_21_pure",    R(f"negate(rsi({CLOSE}, 21))"), "GAP: Pure RSI(21)"),
    ("rsi_14_sm",      R_SM(f"negate(rsi({CLOSE}, 14))"), "GAP: RSI(14) + SM"),
    ("rsi_zscore_20",  R(f"negate(ts_zscore(rsi({CLOSE}, 14), 20))"), "GAP: RSI z-score"),
    ("rsi_oversold",   R(f"negate(abs(rsi({CLOSE}, 14) - 30))"), "GAP: RSI proximity to 30"),
    ("rsi_ob_neg",     R(f"negate(abs(rsi({CLOSE}, 14) - 70))"), "GAP: RSI proximity to 70"),
    ("rsi_vol_mul",    MUL(f"negate(ts_zscore(rsi({CLOSE}, 14), 20))"), "GAP: AMP×RSI_zscore multi"),
    ("rsi_indneu",     R(f"indneutralize(negate(rsi({CLOSE}, 14)), industry)"), "GAP: industry-neutral RSI"),
]

# ── Group E: Compound ──
GROUP_E = [
    ("triple_amp_turn_cov",    R(f"negate({AMP_RAW}) * {Z(TURNOVER)} * {Z('ts_cov(close, volume, 10)')}"), "GAP: Triple AMP×Turn×Cov"),
    ("triple_amp_turn_cov_sm", R_SM(f"negate({AMP_RAW}) * {Z(TURNOVER)} * {Z('ts_cov(close, volume, 10)')}"), "GAP: Triple + SM"),
    ("mega_rev_lv",            ZSUM(AMP_NEG5, LV_AMP), "GAP: mega_rev_lv"),
    ("mega_rev_lv_sm",         R_SM(f"zscore({AMP_NEG5}) + zscore({LV_AMP})"), "GAP: mega_rev_lv + SM"),
    ("rev_amp_max",            ZSUM(AMP_NEG5, f"negate(ts_max({RETURNS}, 20))"), "GAP: rev_amp_max"),
    ("rev_amp_max_sm",         R_SM(f"zscore({AMP_NEG5}) + zscore(negate(ts_max({RETURNS}, 20)))"), "GAP: rev_amp_max + SM"),
    ("lv_turn_mul",            R(f"{LV_AMP} * {Z(TURNOVER)}"), "GAP: LV × Turnover multi"),
]

ALL_GROUPS = [
    ("A_SM_multiplicative", GROUP_A),
    ("B_VPD_multiplicative", GROUP_B),
    ("C_lowvol", GROUP_C),
    ("D_RSI", GROUP_D),
    ("E_compound", GROUP_E),
]

ALL_FACTORS = []
for gname, factors in ALL_GROUPS:
    for name, expr, desc in factors:
        ALL_FACTORS.append((name, expr, desc, gname))

print(f"\n{'='*70}")
print(f"  V17 Gap Analysis — {len(ALL_FACTORS)} new factors across {len(ALL_GROUPS)} groups")
print(f"{'='*70}")


def run_primary_test(horizon=5):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    pool = "csi1000"
    print(f"\n  ── Primary test: {pool} h={horizon} ──")
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    formulas = [e[1] for e in ALL_FACTORS]
    names = [e[0] for e in ALL_FACTORS]
    groups = [e[3] for e in ALL_FACTORS]
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=8)
    elapsed = time.time() - t0
    output_p = {}
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        ic = m.get("rank_ic", 0) or 0
        ir = m.get("ic_ir", 0) or 0
        to = m.get("turnover", 1.0) or 1.0
        path = m.get("metric_path", "mock")
        output_p[names[i]] = {"group": groups[i], "ic": ic, "ir": ir, "turnover": to, "metric_path": path}
        sign = "✓" if path == "full" else "~"
        print(f"    {names[i][:32]:<32s} IC={ic:>+8.4f} IR={ir:>+7.4f} TO={to:.4f} {sign}")
    print(f"\n    Done: {len(results)} factors in {elapsed:.1f}s")
    return output_p, ev


def run_cross_pool(names_to_exprs, horizon=5):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    results = defaultdict(dict)
    for pool in ["csi500", "hs300"]:
        print(f"\n  ── Cross-pool: {pool} h={horizon} ──")
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=horizon, use_mock_fallback=True)
        formulas = list(names_to_exprs.values())
        names = list(names_to_exprs.keys())
        batched = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=8)
        for i, entry in enumerate(batched):
            m = entry.metrics if hasattr(entry, "metrics") else {}
            ic = m.get("rank_ic", 0) or 0
            ir = m.get("ic_ir", 0) or 0
            to = m.get("turnover", 1.0) or 1.0
            path = m.get("metric_path", "mock")
            results[names[i]][pool] = {"ic": ic, "ir": ir, "to": to, "path": path}
            sign = "✓" if path == "full" else "~"
            print(f"    {names[i][:32]:<32s} IC={ic:>+8.4f} IR={ir:>+7.4f} TO={to:.4f} {sign}")
    return dict(results)


def run_horizon_test(names_to_exprs, pool="csi1000", horizons=[5, 10, 20]):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    results = {}
    for h in horizons:
        print(f"\n  ── Horizon: {pool} h={h} ──")
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=h, use_mock_fallback=True)
        formulas = list(names_to_exprs.values())
        names = list(names_to_exprs.keys())
        batched = ev.batch_evaluate(formulas, stock_pool=pool, horizon=h, max_workers=8)
        for i, entry in enumerate(batched):
            m = entry.metrics if hasattr(entry, "metrics") else {}
            ic = m.get("rank_ic", 0) or 0
            ir = m.get("ic_ir", 0) or 0
            to = m.get("turnover", 1.0) or 1.0
            path = m.get("metric_path", "mock")
            if names[i] not in results:
                results[names[i]] = {}
            results[names[i]][f"h{h}"] = {"ic": ic, "ir": ir, "to": to, "path": path}
            sign = "✓" if path == "full" else "~"
            print(f"    {names[i][:32]:<32s} IC={ic:>+8.4f} IR={ir:>+7.4f} TO={to:.4f} {sign}")
    return results


if __name__ == "__main__":
    t_start = time.time()

    # Part 1: Primary CSI1000 @ h=5
    primary_results, ev_obj = run_primary_test(horizon=5)

    output = {
        "generated_at": datetime.now().isoformat(),
        "config": {"pool": "csi1000", "horizon": 5, "test": "primary"},
    }
    factor_details = []
    for name, expr, desc, gname in ALL_FACTORS:
        if name in primary_results:
            factor_details.append({
                "name": name, "expression": expr, "description": desc, "group": gname,
                "metrics": primary_results[name],
            })
    output["factors"] = factor_details

    # Save primary
    with open(os.path.join(OUTPUT_DIR, "v17_primary_csi1000.json"), "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  Primary saved: v17_primary_csi1000.json")

    # Select promising factors for next stages
    PROMISING = {}
    for fd in factor_details:
        nm = fd["name"]
        ic = fd["metrics"]["ic"]
        ir = fd["metrics"]["ir"]
        full = fd["metrics"]["metric_path"] == "full"
        if full and (abs(ic) > 0.055 or (abs(ic) > 0.04 and ("sm" in nm or "rsi" in nm or "mega" in nm or "rev_amp" in nm))):
            PROMISING[nm] = fd["expression"]

    print(f"\n  Promising: {len(PROMISING)} factors")
    for nm, expr in sorted(PROMISING.items()):
        ic = primary_results[nm]["ic"]
        print(f"    {nm:35s} IC={ic:+.4f}")

    if PROMISING:
        # Part 2: Cross-pool
        cross_pool = run_cross_pool(PROMISING, horizon=5)
        output["cross_pool"] = cross_pool

        # Part 3: Horizon sensitivity (top 6)
        top6 = sorted(PROMISING.keys(), key=lambda n: -abs(primary_results[n]["ic"]))[:6]
        top6_exprs = {n: PROMISING[n] for n in top6}
        horizon_test = run_horizon_test(top6_exprs, pool="csi1000", horizons=[5, 10, 20])
        output["horizon_sensitivity"] = horizon_test

    output["elapsed_seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(OUTPUT_DIR, "v17_gap_results.json"), "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  Final saved: v17_gap_results.json ({output['elapsed_seconds']:.1f}s)")

    # Summary printout
    print(f"\n{'='*70}")
    print(f"  V17 GAP ANALYSIS — RESULTS SUMMARY")
    print(f"{'='*70}")
    for gname, _ in ALL_GROUPS:
        print(f"\n  {gname}:")
        for fd in factor_details:
            if fd["group"] == gname:
                nm = fd["name"]
                ic = fd["metrics"]["ic"]
                ir = fd["metrics"]["ir"]
                to = fd["metrics"]["turnover"]
                path = fd["metrics"]["metric_path"]
                sign = "★" if path == "full" else "~"
                print(f"    {sign} {nm:35s} IC={ic:.4f}  IR={ir:.4f}  TO={to:.4f}")
    print()
