#!/usr/bin/env python3
"""Final: Use CORRECT formulas from R4 (B4=c4_ext without turnover). Cross-validate best."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_push")
os.makedirs(OUTPUT_DIR, exist_ok=True)

C1 = "zscore(ts_mean(returns,20) * negate(ts_std(returns,15)))"
C2 = "zscore(negate(div(volume,ts_mean(volume,5))) * zscore(div(close,ts_mean(close,180))))"
C4e2 = "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,20)/ts_mean(close,20)) + negate(ts_mean(turnover_rate_f,5)))"
C4_120 = "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,120)/ts_mean(close,120)))"
BW = "zscore(negate(div(sub(boll_upper(15,2), boll_lower(15,2)), ts_mean(close,15))))"
CRASH = "negate(ts_corr(returns,qvix_300,20))"

variants = [
    # Baseline (20-day drawdown, csi2000 champion)
    ("REF_20dd", "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (C1, C2, C4e2, BW)),
    # R5 best: baseline + 15% crash (csi2000 champion)
    ("R_crash015", "rank(0.28*%s + 0.25*%s + 0.17*%s + 0.15*%s + 0.15*%s)" % (C1, C2, C4e2, BW, CRASH)),
    # B4: 120-day drawdown (csi1000 champion)
    ("B4_120dd", "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (C1, C2, C4_120, BW)),
    # D1B4: 120-day drawdown + 5% crash (csi1000 champion+crash)
    ("D1B4_crash120", "rank(0.35*%s + 0.28*%s + 0.17*%s + 0.15*%s + 0.05*%s)" % (C1, C2, C4_120, BW, CRASH)),
    # D1B4 + more crash: 120-day + 15% crash
    ("D1B4_crash15", "rank(0.30*%s + 0.24*%s + 0.16*%s + 0.15*%s + 0.15*%s)" % (C1, C2, C4_120, BW, CRASH)),
]

def run(pool, h, label):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    try:
        dp = DataProvider()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=h, use_mock_fallback=True)
    except:
        ev = Evaluator(use_mock_fallback=True)
    names = [n for n,_ in variants]
    formulas = [e for _,e in variants]
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=h, max_workers=8)
    elapsed = time.time() - t0
    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({"name": names[i], "rank_ic": m.get("rank_ic",0) or 0,
                       "ic_ir": m.get("ic_ir",0) or 0, "turnover": m.get("turnover",1.0) or 1.0,
                       "metric_path": m.get("metric_path","mock")})
    full = [r for r in output if r.get('metric_path') == 'full']
    full.sort(key=lambda x: -x['rank_ic'])
    print("  [%s] %s h=%d  %d/%d  %ds" % (label, pool, h, len(full), len(output), elapsed))
    for r in full:
        print("    %-20s IC=%7.4f IR=%7.4f TO=%7.4f" % (r['name'][:18], r['rank_ic'], r['ic_ir'], r['turnover']))
    print("    >>> WINNER: %s IC=%.4f" % (full[0]['name'], full[0]['rank_ic']))
    return output

print("\n%s" % ("="*70))
print("  FINAL: Cross-pool/horizon validation of top 5 variants")
print("%s" % ("="*70))

all_r = {}

for pool in ["hs300", "csi500", "csi1000", "csi2000"]:
    all_r["xpool_%s" % pool] = run(pool, 20, "xpool")

for h in [5, 10]:
    all_r["xhorizon_h%d" % h] = run("csi2000", h, "xhorizon")

# Summary
print("\n" + "="*60)
print("  FINAL RANKING (average IC across all 6 tests)")
print("="*60)
from collections import defaultdict
by_name = defaultdict(list)
for k, v in all_r.items():
    for r in v:
        if r.get('metric_path') == 'full':
            by_name[r['name']].append(r)

for name, results in sorted(by_name.items(), key=lambda x: -sum(r['rank_ic'] for r in x[1])/len(x[1])):
    avg_ic = sum(r['rank_ic'] for r in results)/len(results)
    avg_ir = sum(r['ic_ir'] for r in results)/len(results)
    print("  %-20s avg IC=%.4f  avg IR=%.4f  (n=%d)" % (name, avg_ic, avg_ir, len(results)))

out_file = os.path.join(OUTPUT_DIR, "zhihu_push7_final_champion.json")
with open(out_file, "w") as f:
    json.dump({"generated_at": datetime.now().isoformat(), "results": {k: v for k, v in all_r.items()}}, f)
print("\n  Saved:", out_file)
print("Done!")
