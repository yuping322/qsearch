#!/usr/bin/env python3
"""V6: Retail Folly Sentiment Factor Sweep (A5).

Tests retail sentiment expressions using small-order money flow data
(buy_sm_vol, sell_sm_vol) and margin data (rzye, rzmre).

Expressions:
  A5_pure families:
    - sm_buy_ratio_w5 : ts_mean(buy_sm_vol,5) / (ts_mean(buy_sm_vol,5) + ts_mean(sell_sm_vol,5) + 1)
    - sm_net_vol_w5   : (ts_mean(buy_sm_vol,5) - ts_mean(sell_sm_vol,5)) / ts_mean(close,5)
    - sm_md_buy_ratio_w5 : composite of small+mid buys vs sells
    - sm_buy_amount_ratio_w5 : amount-based version

  A4 + A5 composites:
    - A4_to_sm_w5_10 : A4 margin + retail buy ratio
    - A4_to_sm_md_w5_10 : A4 + small+mid buy ratio

  Retail vs large divergence:
    When small orders buy but large orders sell -> retail euphoria + smart money exits
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/yuping/Downloads/git/qsearch")

OUTPUT_DIR = "/Users/yuping/Downloads/git/qsearch/output/zhihu_v6_retail"
SEEDS_DIR = "/Users/yuping/Downloads/git/qsearch/docs/knowledge/seeds"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SEEDS_DIR, exist_ok=True)


def build_exprs():
    """Build retail sentiment expressions."""
    exprs = []

    # ── A5 Pure: Retail Small Order Sentiment ──
    # When small order buy ratio is high -> retail euphoria -> bearish contrarian
    for w in [3, 5, 10, 20]:
        # Direct buy ratio (volume)
        exprs.append((f"sm_buy_ratio_w{w}",
            f"rank(negate(ts_mean(buy_sm_vol,{w}) / (ts_mean(sell_sm_vol,{w}) + ts_mean(buy_sm_vol,{w}) + 1)))"))
        # Net small order volume scaled by close
        exprs.append((f"sm_net_vol_w{w}",
            f"rank(negate(ts_mean(buy_sm_vol,{w}) - ts_mean(sell_sm_vol,{w})))"))
        # Small + Mid buy ratio (mid orders may amplify retail signal)
        exprs.append((f"sm_md_buy_ratio_w{w}",
            f"rank(negate((ts_mean(buy_sm_vol,{w}) + ts_mean(buy_md_vol,{w})) / (ts_mean(sell_sm_vol,{w}) + ts_mean(sell_md_vol,{w}) + ts_mean(buy_sm_vol,{w}) + ts_mean(buy_md_vol,{w}) + 1)))"))

    # ── A4 + A5 Composites ──
    for w_margin in [5, 10]:
        for w_retail in [5, 10]:
            # A4 margin contrarian + retail buy ratio
            exprs.append((f"A4_w{w_margin}_sm_w{w_retail}",
                f"rank(zscore(negate(ts_mean(rzmre,{w_margin}) / (ts_mean(rzye,{w_margin})+1))) + "
                f"zscore(negate(ts_mean(buy_sm_vol,{w_retail}) / (ts_mean(sell_sm_vol,{w_retail}) + ts_mean(buy_sm_vol,{w_retail}) + 1))))"))
            # A4 + net retail volume
            exprs.append((f"A4_w{w_margin}_sm_net_w{w_retail}",
                f"rank(zscore(negate(ts_mean(rzmre,{w_margin}) / (ts_mean(rzye,{w_margin})+1))) + "
                f"zscore(negate(ts_mean(buy_sm_vol,{w_retail}) - ts_mean(sell_sm_vol,{w_retail}))))"))

    # ── Retail vs Large Divergence ──
    for w in [5, 10]:
        # Small buy ratio minus large sell -> if retail buying and large selling diverge
        exprs.append((f"retail_lg_div_w{w}",
            f"rank(zscore(negate(ts_mean(buy_sm_vol,{w}) / (ts_mean(sell_sm_vol,{w}) + ts_mean(buy_sm_vol,{w}) + 1))) - "
            f"zscore(ts_mean(buy_lg_vol,{w}) / (ts_mean(sell_lg_vol,{w}) + ts_mean(buy_lg_vol,{w}) + 1)))"))

    # ── V4+V5 Composite (turnover + range + retail) ──
    for w_to in [5, 10]:
        for w_narr in [5, 10]:
            for w_sm in [5, 10]:
                exprs.append((f"V4_sm_w{w_to}_w{w_narr}_w{w_sm}",
                    f"rank(zscore(negate(ts_mean(turnover_rate_f,{w_to}))) + "
                    f"zscore(negate(div(ts_mean(high-low,{w_narr}), ts_mean(close,{w_narr})))) + "
                    f"zscore(negate(ts_mean(buy_sm_vol,{w_sm}) / (ts_mean(sell_sm_vol,{w_sm}) + ts_mean(buy_sm_vol,{w_sm}) + 1))))"))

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

    names = [n for n, e in exprs]
    formulas = [e for n, e in exprs]
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=8)

    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({"name": names[i], "expression": formulas[i],
            "rank_ic": float(m.get("rank_ic", 0) or 0),
            "ic_ir": float(m.get("ic_ir", 0) or 0),
            "sharpe": float(m.get("sharpe", 0) or 0),
            "turnover": float(m.get("turnover", 0) or 0),
            "metric_path": m.get("metric_path", "mock")})

    full = [r for r in output if r["metric_path"] == "full"]
    elapsed = time.time() - t0
    print(f"  Done: {len(full)}/{len(output)} real in {elapsed:.0f}s", flush=True)
    for r in sorted(full, key=lambda x: -abs(x["rank_ic"]))[:10]:
        print(f"    {r['name']:35s} IC={r['rank_ic']:+.4f} IR={r['ic_ir']:+.4f} TO={r['turnover']:.4f}", flush=True)
    return output


print("=== V6 Retail Sentiment Sweep ===", flush=True)
print(f"{datetime.now().isoformat()}", flush=True)

all_exprs = build_exprs()
print(f"Expressions: {len(all_exprs)}", flush=True)

all_results = {}

# Phase 1: Full sweep on CSI500 across horizons
print("\n--- PHASE 1: CSI500 Horizon Sweep ---", flush=True)
for h in [5, 10, 20, 30, 40]:
    results = run_batch("csi500", h, all_exprs, f"csi500_h{h}")
    all_results[f"csi500_h{h}"] = results
    with open(os.path.join(OUTPUT_DIR, f"v6_csi500_h{h}.json"), "w") as f:
        json.dump({"config": {"pool": "csi500", "horizon": h}, "results": results}, f, indent=2)

# Phase 2: Top 10 expressions cross-pool
name_expr = dict(all_exprs)
expr_avg = {}
for name, _ in all_exprs:
    scores = [abs(r["rank_ic"]) for hk in [f"csi500_h{h}" for h in [5, 10, 20, 30, 40]]
              for r in all_results.get(hk, []) if r["name"] == name and r["metric_path"] == "full"]
    if scores:
        expr_avg[name] = sum(scores) / len(scores)

top = sorted(expr_avg, key=lambda n: -expr_avg[n])[:12]
top_list = [(n, name_expr[n]) for n in top]

print(f"\n--- PHASE 2: Cross-pool (top {len(top_list)}) ---", flush=True)
for pool in ["csi2000", "csi1000", "hs300"]:
    for h in [10, 20]:
        results = run_batch(pool, h, top_list, f"{pool}_h{h}")
        all_results[f"{pool}_h{h}"] = results
        with open(os.path.join(OUTPUT_DIR, f"v6_{pool}_h{h}.json"), "w") as f:
            json.dump({"config": {"pool": pool, "horizon": h}, "results": results}, f, indent=2)

# Master compilation
master = []
for name, expr in all_exprs:
    row = {"name": name, "expression": expr}
    ics = []
    for key in sorted(all_results.keys()):
        for r in all_results[key]:
            if r["name"] == name and r["metric_path"] == "full":
                row[key] = r["rank_ic"]
                ics.append(r["rank_ic"])
                break
    if ics:
        row["avg_ic"] = round(sum(ics) / len(ics), 4)
        row["avg_abs_ic"] = round(sum(abs(v) for v in ics) / len(ics), 4)
        row["max_ic"] = max(ics, key=abs)
        row["n_pools"] = len(ics)
    master.append(row)
master.sort(key=lambda r: -abs(r.get("avg_abs_ic", 0)))

print(f"\n{'Name':40s} {'Avg|IC|':>8s} {'AvgIC':>8s} {'MaxIC':>8s} {'N':>4s}", flush=True)
print(f"{'-'*70}", flush=True)
for r in master[:20]:
    print(f"{r['name']:40s} {r.get('avg_abs_ic', 0):8.4f} {r.get('avg_ic', 0):8.4f} {r.get('max_ic', 0):8.4f} {r.get('n_pools', 0):4d}", flush=True)

with open(os.path.join(OUTPUT_DIR, "v6_master.json"), "w") as f:
    json.dump({"generated_at": datetime.now().isoformat(), "master": master}, f, indent=2)

# Seed registration
print(f"\n--- SEEDS ---", flush=True)
for r in master[:5]:
    if r.get("avg_abs_ic", 0) > 0.02:
        seed = {"source": "zhihu_v6_retail", "expression": r["expression"], "name": r["name"],
                "category": "sentiment", "subcategory": "retail_contrarian",
                "avg_ic": r.get("avg_ic", 0), "max_ic": r.get("max_ic", 0),
                "notes": "Retail small-order sentiment contrarian factor"}
        sf = os.path.join(SEEDS_DIR, f"{r['name']}.json")
        with open(sf, "w") as f:
            json.dump(seed, f, indent=2)
        print(f"  {r['name']:40s} -> {sf}", flush=True)

with open(os.path.join(OUTPUT_DIR, "v6_report.md"), "w") as f:
    f.write(f"# V6 Retail Sentiment Sweep Report\n\n")
    f.write(f"Generated: {datetime.now().isoformat()}\n\n")
    f.write(f"| Rank | Name | Avg|IC| | AvgIC | MaxIC | N pools |\n")
    f.write(f"|------|------|--------|-------|-------|--------|\n")
    for i, r in enumerate(master[:20]):
        f.write(f"| {i+1} | {r['name']} | {r.get('avg_abs_ic',0):.4f} | {r.get('avg_ic',0):.4f} | {r.get('max_ic',0):.4f} | {r.get('n_pools',0)} |\n")
    f.write("\n## Top Expression\n")
    if master:
        f.write(f"```\n{master[0]['expression']}\n```\n")

print(f"\nDone! {OUTPUT_DIR}", flush=True)
