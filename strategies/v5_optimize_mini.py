#!/usr/bin/env python3
"""Mini V5: A4 horizon optimization + composite tests (minimal version)."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/yuping/Downloads/git/qsearch")

OUTPUT_DIR = "/Users/yuping/Downloads/git/qsearch/output/zhihu_sentiment_v5"
SEEDS_DIR = "/Users/yuping/Downloads/git/qsearch/docs/knowledge/seeds"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SEEDS_DIR, exist_ok=True)

def build_exprs():
    """Build all test expressions."""
    exprs = []
    # A4 pure variants
    for w in [3, 5, 10, 20]:
        exprs.append((f"A4_margin_intensity_w{w}",
                      f"rank(negate(ts_mean(rzmre,{w}) / (ts_mean(rzye,{w})+1)))"))
    # A4 + lowto_narrow composites
    exprs.append(("A4_to5_narr5_10",
        "rank(zscore(negate(ts_mean(rzmre,10) / (ts_mean(rzye,10)+1))) + zscore(negate(ts_mean(turnover_rate_f,5))) + zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5)))))"))
    exprs.append(("A4_to5_narr10_10",
        "rank(zscore(negate(ts_mean(rzmre,10) / (ts_mean(rzye,10)+1))) + zscore(negate(ts_mean(turnover_rate_f,5))) + zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10)))))"))
    exprs.append(("A4_to10_narr5_10",
        "rank(zscore(negate(ts_mean(rzmre,10) / (ts_mean(rzye,10)+1))) + zscore(negate(ts_mean(turnover_rate_f,10))) + zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5)))))"))
    exprs.append(("A4_to10_narr10_10",
        "rank(zscore(negate(ts_mean(rzmre,10) / (ts_mean(rzye,10)+1))) + zscore(negate(ts_mean(turnover_rate_f,10))) + zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10)))))"))
    # A4 + A2 margin dual
    exprs.append(("A4A2_comp_b10_g10",
        "rank(zscore(negate(ts_mean(rzmre,10) / (ts_mean(rzye,10)+1))) + zscore(negate(ts_mean(rzye,10) / ts_mean(rzye,20) - 1)))"))
    # A4 + crash_lowto
    exprs.append(("A4_crash10_to5_10",
        "rank(zscore(negate(ts_mean(rzmre,10) / (ts_mean(rzye,10)+1))) + zscore(negate(ts_min(returns,10)) * negate(ts_mean(turnover_rate_f,5))))"))
    exprs.append(("A4_crash8_to5_10",
        "rank(zscore(negate(ts_mean(rzmre,10) / (ts_mean(rzye,10)+1))) + zscore(negate(ts_min(returns,8)) * negate(ts_mean(turnover_rate_f,5))))"))
    # V4 reference
    exprs.append(("V4_lowto5_narrow5_ref",
        "rank(zscore(negate(ts_mean(turnover_rate_f,5))) + zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5)))))"))
    exprs.append(("V4_lowto5_narrow10_ref",
        "rank(zscore(negate(ts_mean(turnover_rate_f,5))) + zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10)))))"))
    return exprs


def run_batch(pool, horizon, exprs, label):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    print(f"\n[{label}] {pool} H={horizon}  n={len(exprs)}  [{datetime.now().strftime('%H:%M:%S')}]", flush=True)
    t0 = time.time()

    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)

    names = [n for n,e in exprs]
    formulas = [e for n,e in exprs]
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=8)

    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r,'metrics') else {}
        output.append({"name": names[i], "expression": formulas[i],
            "rank_ic": float(m.get("rank_ic",0) or 0),
            "ic_ir": float(m.get("ic_ir",0) or 0),
            "sharpe": float(m.get("sharpe",0) or 0),
            "turnover": float(m.get("turnover",0) or 0),
            "metric_path": m.get("metric_path","mock")})

    full = [r for r in output if r["metric_path"] == "full"]
    elapsed = time.time() - t0
    print(f"  Done: {len(full)}/{len(output)} real in {elapsed:.0f}s", flush=True)
    for r in sorted(full, key=lambda x: -abs(x["rank_ic"]))[:10]:
        print(f"    {r['name']:35s} IC={r['rank_ic']:+.4f} IR={r['ic_ir']:+.4f} TO={r['turnover']:.4f}", flush=True)
    return output


print("=== V5 Mini Optimization ===", flush=True)
print(f"{datetime.now().isoformat()}", flush=True)

all_exprs = build_exprs()
print(f"Expressions: {len(all_exprs)}", flush=True)

all_results = {}

# Phase 1: Horizon sweep on CSI500
print("\n--- PHASE 1: CSI500 Horizon Sweep ---", flush=True)
for h in [5, 10, 20, 30, 40]:
    results = run_batch("csi500", h, all_exprs, f"csi500_h{h}")
    all_results[f"csi500_h{h}"] = results
    with open(os.path.join(OUTPUT_DIR, f"v5_csi500_h{h}.json"), "w") as f:
        json.dump({"config":{"pool":"csi500","horizon":h},"results":results}, f, indent=2)

# Phase 2: Best expressions cross-pool
name_expr = dict(all_exprs)
expr_avg = {}
for name,_ in all_exprs:
    scores = [abs(r["rank_ic"]) for hk in [f"csi500_h{h}" for h in [5,10,20,30,40]]
              for r in all_results.get(hk,[]) if r["name"]==name and r["metric_path"]=="full"]
    if scores:
        expr_avg[name] = sum(scores)/len(scores)

top = sorted(expr_avg, key=lambda n: -expr_avg[n])[:10]
top_list = [(n, name_expr[n]) for n in top]

print(f"\n--- PHASE 2: Cross-pool (top {len(top_list)}) ---", flush=True)
for pool in ["csi2000", "csi1000", "hs300"]:
    for h in [10, 20]:
        results = run_batch(pool, h, top_list, f"{pool}_h{h}")
        all_results[f"{pool}_h{h}"] = results
        with open(os.path.join(OUTPUT_DIR, f"v5_{pool}_h{h}.json"), "w") as f:
            json.dump({"config":{"pool":pool,"horizon":h},"results":results}, f, indent=2)

# Master compilation
master = []
for name, expr in all_exprs:
    row = {"name": name, "expression": expr}
    ics = []
    for key in sorted(all_results.keys()):
        for r in all_results[key]:
            if r["name"]==name and r["metric_path"]=="full":
                row[key] = r["rank_ic"]
                ics.append(r["rank_ic"])
                break
    if ics:
        row["avg_ic"] = round(sum(ics)/len(ics), 4)
        row["avg_abs_ic"] = round(sum(abs(v) for v in ics)/len(ics), 4)
        row["max_ic"] = max(ics, key=abs)
        row["n_pools"] = len(ics)
    master.append(row)
master.sort(key=lambda r: -abs(r.get("avg_abs_ic",0)))

print(f"\n{'Name':40s} {'Avg|IC|':>8s} {'AvgIC':>8s} {'MaxIC':>8s} {'N':>4s}", flush=True)
print(f"{'-'*70}", flush=True)
for r in master[:15]:
    print(f"{r['name']:40s} {r.get('avg_abs_ic',0):8.4f} {r.get('avg_ic',0):8.4f} {r.get('max_ic',0):8.4f} {r.get('n_pools',0):4d}", flush=True)

with open(os.path.join(OUTPUT_DIR, "v5_master.json"), "w") as f:
    json.dump({"generated_at":datetime.now().isoformat(),"master":master}, f, indent=2)

# Seed registration
print(f"\n--- SEEDS ---", flush=True)
for r in master[:5]:
    if r.get("avg_abs_ic",0) > 0.02:
        seed = {"source":"zhihu_sentiment_v5","expression":r["expression"],"name":r["name"],
                "category":"sentiment","subcategory":"retail_contrarian",
                "avg_ic":r.get("avg_ic",0),"max_ic":r.get("max_ic",0),
                "notes":"Combines A4 margin contrarian with volume/price signals"}
        sf = os.path.join(SEEDS_DIR, f"{r['name']}.json")
        with open(sf, "w") as f:
            json.dump(seed, f, indent=2)
        print(f"  {r['name']:40s} -> {sf}", flush=True)

print(f"\nDone! {OUTPUT_DIR}", flush=True)
