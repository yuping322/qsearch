#!/usr/bin/env python3
"""快速评估 themes_v7.json 的所有 seed_hints — 使用 batch_evaluate 并行评估。

用法:
    python strategies/eval_theme_seeds_fast.py --pool csi500 --horizon 5
"""
import sys, os, json, time, warnings, logging
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

THEMES_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "themes_v7.json")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_theme_seeds():
    with open(THEMES_FILE) as f:
        themes = json.load(f)
    
    entries = []  # (name, expr, theme_name)
    for theme in themes:
        name = theme["name"]
        for i, seed in enumerate(theme.get("seed_hints", [])):
            fname = f"{name}_{i+1}"
            fname_clean = "".join(c if c.isalnum() or c in "_-" else "_" for c in fname)
            entries.append((fname_clean, seed, name))
    return entries, themes

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    
    entries, themes = load_theme_seeds()
    print(f"Loaded {len(entries)} seed hints from {len(themes)} themes")
    
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    
    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool, 
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"Evaluator init: {time.time()-t0:.1f}s")
    
    # Use batch_evaluate for parallel evaluation
    formulas = [e[1] for e in entries]
    names = [e[0] for e in entries]
    themes_list = [e[2] for e in entries]
    
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s each)")
    
    # Collect results
    output_results = []
    for i, (entry, name, theme) in enumerate(zip(results, names, themes_list)):
        m = entry.metrics if hasattr(entry, 'metrics') else {}
        d = {
            "name": name,
            "expression": formulas[i],
            "theme": theme,
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)
    
    # Save
    out_path = os.path.join(OUTPUT_DIR, f"theme_seeds_{args.pool}_h{args.horizon}_fast.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"  Theme Seed Evaluation Results: pool={args.pool} h={args.horizon}")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<36s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*80}")
    
    # Sort by abs(IC)
    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    
    for d in output_results:
        print(f"  {d['name'][:35]:<36s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")
    
    # Count L0 passes
    l0_pass = sum(1 for d in output_results if d['metric_path'] == 'full' and abs(d['rank_ic']) >= 0.02)
    print(f"\n  L0 passed: {l0_pass}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
