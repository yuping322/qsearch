#!/usr/bin/env python3
"""Final evaluation: negate best negative factors, test cross-pool on hs300"""
import sys, os, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")

def Z(sig): return "zscore(" + sig + ")"
def R(sig): return "rank(zscore(" + sig + "))"
def NEG_MUL(sig1, sig2):
    """Negated multiplicative like rev_vol_cross pattern"""
    return "rank(zscore(negate(" + sig1 + " * zscore(" + sig2 + ")))"

BEST_NEGATED = {
    # amp_turnover had IC=-0.093 → negate to get +0.093
    "amp_turnover_rev":  "rank(zscore(negate(negate(ts_mean(div(high - low, close), 5)) * zscore(turnover_rate_f))))",
    
    # amp_cov_cross had IC=-0.076 → negate
    "amp_cov_rev":      "rank(zscore(negate(negate(ts_mean(div(high - low, close), 5)) * zscore(ts_cov(close, volume, 10)))))",
    
    # amp_vol_surge had IC=-0.063 → negate  
    "amp_vol_surge_rev": "rank(zscore(negate(negate(ts_mean(div(high - low, close), 5)) * zscore(log(div(volume, ts_mean(volume, 20)))))))",
    
    # amp_vol_corr had IC=-0.033 → negate (weak but test)
    "amp_vol_corr_rev":  "rank(zscore(negate(negate(ts_mean(div(high - low, close), 5)) * zscore(ts_corr(returns, volume, 5)))))",
}

LV_RET_AMP = {
    "lv_ret_amp":        "rank(zscore(negate(ts_std(returns, 20)) * negate(ts_mean(div(high - low, close), 5))))",
}

# Also test pure AMP + VWAP + RET_REV additive on hs300
ADDITIVE_BEST = {
    "rev_amp_vwap":      R(Z("negate(ts_mean(div(high - low, close), 5))") + " + " + Z("negate(abs(div(close, ts_mean(close, 10)) - 1))")),
    "rsi_amp_vwap":      R(Z("negate(rsi(close, 7) - rsi(close, 14))") + " + " + Z("negate(ts_mean(div(high - low, close), 5))") + " + " + Z("negate(abs(div(close, ts_mean(close, 10)) - 1))")),
    "mf_amp_vwap":       R(Z("net_mf_vol") + " + " + Z("negate(ts_mean(div(high - low, close), 5))") + " + " + Z("negate(abs(div(close, ts_mean(close, 10)) - 1))")),
}

# Combine all
all_factors = {}
all_factors.update(BEST_NEGATED)
all_factors.update(LV_RET_AMP)
all_factors.update(ADDITIVE_BEST)

# Also add the original rev_vol_cross and rev_vol_adj for reference
all_factors["rev_vol_cross"] = "rank(zscore(negate(ts_mean(div(high - low, close), 5)) * zscore(ts_corr(close, volume, 10))))"
all_factors["rev_vol_adj"] = "rank(zscore(negate(ts_mean(div(high - low, close), 5)) * zscore(ts_std(div(high - low, close), 20))))"

def run_eval(pool, factors_dict, workers=8):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    
    formulas = list(factors_dict.values())
    names = list(factors_dict.keys())
    
    print(f"\nEvaluating {len(formulas)} factors on {pool} h=5...")
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=5, use_mock_fallback=True)
    
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=5, max_workers=workers)
    elapsed = time.time() - t0
    print(f"Done: {elapsed:.1f}s")
    
    output = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        })
    
    output.sort(key=lambda r: -abs(r["rank_ic"]))
    
    print(f"\n  {'Name':<30s} {'IC':>9s} {'IC_IR':>9s} {'Sharpe':>9s} {'TO':>7s} {'Path':<10s}")
    print(f"  {'─'*73}")
    for d in output:
        icon = "★" if abs(d['rank_ic']) >= 0.08 else ("◆" if abs(d['rank_ic']) >= 0.05 else "·")
        print(f"  {icon} {d['name'][:28]:<28s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>6.2f} {d['metric_path'][:8]}")
    
    return output

# Run on hs300
print("="*75)
print("  FINAL EVALUATION: Negated factors + Additive best on hs300")
print("="*75)

hs300_results = run_eval("hs300", all_factors)
csi500_results = run_eval("csi500", all_factors)

# Print combined summary
print("\n" + "="*95)
print("  CROSS-POOL SUMMARY: Best Multiplicative Factors")
print("="*95)
print(f"  {'Name':<30s} {'csi1000':>10s} {'csi500':>10s} {'hs300':>10s} {'Avg':>10s} {'Delta':>8s}")
print(f"  {'─'*78}")

# We need to also check csi1000 results, let's collect from saved files
# Read saved csi1000 results
csi1000_results = None
for fname in ["v12_llm_mining_csi1000_h5.json"]:
    fpath = os.path.join(OUTPUT_DIR, fname)
    if os.path.exists(fpath):
        with open(fpath) as f:
            csi1000_results = json.load(f)["results"]
        break

# Create lookup dicts
csi1000_map = {d["name"]: d for d in csi1000_results} if csi1000_results else {}
csi500_map = {d["name"]: d for d in csi500_results} if csi500_results else {}
hs300_map = {d["name"]: d for d in hs300_results} if hs300_results else {}

# For rev_vol_cross/adj, we have them in hs300_results/csi500_results 
# but csi1000 values are from v11_llm_mining
v11_path = os.path.join(OUTPUT_DIR, "v11_llm_mining_csi1000_h5.json")
if os.path.exists(v11_path):
    with open(v11_path) as f:
        v11 = json.load(f)["results"]
        for d in v11:
            csi1000_map[d["name"]] = d

# Print multi-pool comparison
all_names = set()
for m in [csi1000_map, csi500_map, hs300_map]:
    all_names.update(m.keys())

for name in sorted(all_names):
    c1 = csi1000_map.get(name, {}).get("rank_ic", 0) or 0
    c5 = csi500_map.get(name, {}).get("rank_ic", 0) or 0  
    h3 = hs300_map.get(name, {}).get("rank_ic", 0) or 0
    c1_path = csi1000_map.get(name, {}).get("metric_path", "")
    c5_path = csi500_map.get(name, {}).get("metric_path", "")
    h3_path = hs300_map.get(name, {}).get("metric_path", "")
    
    # Only show factors with full path on at least 2 pools
    full_count = sum(1 for p in [c1_path, c5_path, h3_path] if p == "full")
    if full_count < 1:
        continue
    
    vals = [v for v in [c1, c5, h3] if abs(v) > 0.001]
    avg = sum(vals) / len(vals) if vals else 0
    # delta = max - min
    delta = max(abs(c1), abs(c5), abs(h3)) - min(abs(c1), abs(c5), abs(h3)) if all(abs(x) > 0.001 for x in [c1, c5, h3]) else 999
    
    # Determine if factor is from DeepSeek or pre-existing
    name_str = name[:28]
    
    icon = "★" if avg >= 0.08 else ("◆" if avg >= 0.05 else "·")
    print(f"  {icon} {name_str:<28s} {c1:>+10.4f} {c5:>+10.4f} {h3:>+10.4f} {avg:>+10.4f} {delta:>8.4f}" if delta < 0.1 else "")

print(f"\n  Full paths: csi1000={sum(1 for d in csi1000_map.values() if d.get('metric_path')=='full')}, "
      f"csi500={sum(1 for d in csi500_map.values() if d.get('metric_path')=='full')}, "
      f"hs300={sum(1 for d in hs300_map.values() if d.get('metric_path')=='full')}")
