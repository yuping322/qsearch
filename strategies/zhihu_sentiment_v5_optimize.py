#!/usr/bin/env python3
"""
V5 Sentiment Optimization Sweep

Extends V3 with:
  1. Horizon optimization for A4 (H=10, H=30, H=40)
  2. A4 + top V4 composites (lowto_narrow)
  3. Cross-pool validation of best composites
  4. Seed registration output
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/yuping/Downloads/git/qsearch")

OUTPUT_DIR = "/Users/yuping/Downloads/git/qsearch/output/zhihu_sentiment_v5"
SEEDS_DIR = "/Users/yuping/Downloads/git/qsearch/docs/knowledge/seeds"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SEEDS_DIR, exist_ok=True)


def make_expressions():
    """Build a focused set of expressions."""
    # ── A4 variants: horizon flexibility ──
    exprs = []
    for w in [3, 5, 10, 20]:
        exprs.append((f"A4_margin_intensity_w{w}",
                      f"rank(negate(ts_mean(rzmre,{w}) / (ts_mean(rzye,{w})+1)))"))
    # ── A4 + V4 lowto_narrow composites ──
    for w_margin in [5, 10, 20]:
        for w_to in [5, 10]:
            for w_narr in [5, 10]:
                e = (f"rank(zscore(negate(ts_mean(rzmre,{w_margin}) / "
                     f"(ts_mean(rzye,{w_margin})+1))) + "
                     f"zscore(negate(ts_mean(turnover_rate_f,{w_to}))) + "
                     f"zscore(negate(div(ts_mean(high-low,{w_narr}), ts_mean(close,{w_narr})))))")
                exprs.append((f"A4_to{w_to}_narr{w_narr}_m{w_margin}", e))
    # ── A4 + rzye margin composite (双融双重确认) ──
    for w_buy in [5, 10]:
        for w_bal in [5, 10, 20]:
            e = (f"rank(zscore(negate(ts_mean(rzmre,{w_buy}) / "
                 f"(ts_mean(rzye,{w_buy})+1))) + "
                 f"zscore(negate(ts_mean(rzye,{w_bal}) / ts_mean(rzye,{w_bal*2}) - 1)))")
            exprs.append((f"A4_A2_comp_b{w_buy}_g{w_bal}", e))
    # ── A4 + crash_lowto (暴跌低换手确认) ──
    for w_margin in [5, 10]:
        for w_crash in [5, 8, 10]:
            for w_to in [5, 10]:
                e = (f"rank(zscore(negate(ts_mean(rzmre,{w_margin}) / "
                     f"(ts_mean(rzye,{w_margin})+1))) + "
                     f"zscore(negate(ts_min(returns,{w_crash})) * "
                     f"negate(ts_mean(turnover_rate_f,{w_to}))))")
                exprs.append((f"A4_crash{w_crash}_to{w_to}_m{w_margin}", e))
    return exprs


def run_optimization(pool, horizon, expressions, label):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    print(f"\n  [{label}] {pool} H={horizon}  n={len(expressions)}")
    t0 = time.time()

    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)

    names = [n for n, e in expressions]
    formulas = [e for n, e in expressions]
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=8)
    elapsed = time.time() - t0

    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": float(m.get("rank_ic", 0) or 0),
            "ic_ir": float(m.get("ic_ir", 0) or 0),
            "sharpe": float(m.get("sharpe", 0) or 0),
            "turnover": float(m.get("turnover", 0) or 0),
            "metric_path": m.get("metric_path", "mock"),
        })

    full = [r for r in output if r["metric_path"] == "full"]
    print(f"  Done: {len(output)} in {elapsed:.1f}s ({len(full)}/{len(output)} real)")
    for r in sorted(full, key=lambda x: -abs(x["rank_ic"]))[:10]:
        print(f"    {r['name']:35s} IC={r['rank_ic']:+.4f} IR={r['ic_ir']:+.4f} TO={r['turnover']:.4f}")

    return output


def main():
    print(f"=== Zhihu Sentiment V5 — Optimization Sweep ===")
    print(f"  {datetime.now().isoformat()}")
    print(f"  Output: {OUTPUT_DIR}")

    all_exprs = make_expressions()
    print(f"  Total expressions: {len(all_exprs)}")

    all_results = {}

    # ── Phase 1: Horizon optimization on CSI500 ──
    print("\n" + "═" * 70)
    print("PHASE 1: Horizon optimization (CSI500)")
    print("═" * 70)

    for h in [5, 10, 20, 30, 40]:
        results = run_optimization("csi500", h, all_exprs, f"v5_csi500_h{h}")
        all_results[f"csi500_h{h}"] = results

        outfile = os.path.join(OUTPUT_DIR, f"v5_csi500_h{h}.json")
        with open(outfile, "w") as f:
            json.dump({
                "generated_at": datetime.now().isoformat(),
                "config": {"pool": "csi500", "horizon": h},
                "results": results,
            }, f, indent=2)

    # ── Phase 2: Cross-pool validation of best expressions ──
    print("\n" + "═" * 70)
    print("PHASE 2: Cross-pool validation")
    print("═" * 70)

    name_expr_map = dict(all_exprs)
    expr_scores = {}
    for name, expr in all_exprs:
        scores = []
        for h in [5, 10, 20, 30, 40]:
            key = f"csi500_h{h}"
            for r in all_results.get(key, []):
                if r["name"] == name and r["metric_path"] == "full":
                    scores.append(abs(r["rank_ic"]))
        if scores:
            expr_scores[name] = sum(scores) / len(scores)

    top_names = sorted(expr_scores, key=lambda n: -expr_scores[n])[:15]
    top_exprs = [(n, name_expr_map[n]) for n in top_names]

    print(f"\n  Top {len(top_exprs)} candidates:")
    for name, expr in top_exprs:
        print(f"    {name:40s} avg|IC|={expr_scores[name]:.4f}")

    for pool in ["csi2000", "csi1000", "hs300"]:
        for h in [10, 20]:
            results = run_optimization(pool, h, top_exprs, f"v5_{pool}_h{h}")
            all_results[f"{pool}_h{h}"] = results

            outfile = os.path.join(OUTPUT_DIR, f"v5_{pool}_h{h}.json")
            with open(outfile, "w") as f:
                json.dump({
                    "generated_at": datetime.now().isoformat(),
                    "config": {"pool": pool, "horizon": h, "label": "phase2"},
                    "results": results,
                }, f, indent=2)

    # ── Phase 3: Generate master report ──
    print("\n" + "═" * 70)
    print("PHASE 3: Master cross-pool comparison")
    print("═" * 70)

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
            row["avg_ic"] = sum(ics) / len(ics)
            row["avg_abs_ic"] = sum(abs(v) for v in ics) / len(ics)
            row["max_ic"] = max(ics, key=abs)
            row["n_pools"] = len(ics)
        master.append(row)

    master.sort(key=lambda r: -abs(r.get("avg_abs_ic", 0)))

    print(f"\n  {'Name':40s} {'Avg|IC|':>8s} {'AvgIC':>8s} {'N':>4s}")
    print(f"  {'-'*65}")
    for r in master[:15]:
        print(f"  {r['name']:40s} {r.get('avg_abs_ic',0):8.4f} {r.get('avg_ic',0):8.4f} {r.get('n_pools',0):4d}")

    master_file = os.path.join(OUTPUT_DIR, "v5_master.json")
    with open(master_file, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "master": master,
        }, f, indent=2)

    # ── Phase 4: Generate seed files ──
    print("\n" + "═" * 70)
    print("PHASE 4: Seed registration")
    print("═" * 70)

    top_seeds = [r for r in master if r.get("avg_abs_ic", 0) > 0.03][:5]
    print(f"  Registering {len(top_seeds)} seeds...")

    for r in top_seeds:
        name = r["name"]
        expr = r["expression"]
        avg_ic = r.get("avg_ic", 0)
        max_ic = r.get("max_ic", 0)

        seed = {
            "source": "zhihu_sentiment_v5",
            "expression": expr,
            "name": name,
            "category": "sentiment",
            "subcategory": "retail_contrarian",
            "avg_ic": round(avg_ic, 4),
            "max_ic": round(max_ic, 4),
            "pools": sorted([k for k in all_results.keys() if k in r]),
            "formulation": datetime.now().isoformat(),
            "notes": ("Auto-generated from V5 optimization sweep. "
                      "Combines A4 margin contrarian signal with V4 volume/price signals.")
        }

        seed_file = os.path.join(SEEDS_DIR, f"{name}.json")
        with open(seed_file, "w") as f:
            json.dump(seed, f, indent=2)
        print(f"    {name:40s} -> {seed_file}")

    print(f"\n  Done! Seeds written to: {SEEDS_DIR}")

    print("\n" + "═" * 70)
    print("TOP 15 EXPRESSIONS BY AVG|IC|")
    print("═" * 70)
    print(f"\n  {'Rank':>5s} {'Name':40s} {'Avg|IC|':>8s} {'AvgIC':>8s} {'MaxIC':>8s} {'N':>4s}")
    print(f"  {'-'*75}")
    for rank, r in enumerate(master[:15], 1):
        print(f"  {rank:5d} {r['name']:40s} {r.get('avg_abs_ic',0):8.4f} {r.get('avg_ic',0):8.4f} {r.get('max_ic',0):8.4f} {r.get('n_pools',0):4d}")

    print(f"\n\nDone! Full results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
