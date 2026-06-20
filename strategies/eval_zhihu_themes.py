#!/usr/bin/env python3
"""Evaluate themes_v11.json seed hints — extracted from Zhihu article factor mining ideas.

Usage:
    python strategies/eval_zhihu_themes.py --pool csi1000 --horizon 5
    python strategies/eval_zhihu_themes.py --pool csi2000 --horizon 5
    python strategies/eval_zhihu_themes.py --pool hs300 --horizon 5
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

THEMES_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "themes_v11.json")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_theme_seeds():
    with open(THEMES_FILE) as f:
        themes = json.load(f)
    entries = []
    for theme in themes:
        name = theme["name"]
        for i, seed in enumerate(theme.get("seed_hints", [])):
            fname = f"zhihu_{name[:12]}_{i+1}"
            fname_clean = "".join(c if c.isalnum() or c in "_-" else "_" for c in fname)
            entries.append((fname_clean, seed, name))
    return entries, themes

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000")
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
    print(f"DataProvider init: {time.time()-t0:.1f}s")

    t0 = time.time()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"Evaluator init ({args.pool} h={args.horizon}): {time.time()-t0:.1f}s")

    formulas = [e[1] for e in entries]
    names = [e[0] for e in entries]
    themes_list = [e[2] for e in entries]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s avg)")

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

    out_path = os.path.join(OUTPUT_DIR, f"zhihu_themes_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    # Summary
    output_results.sort(key=lambda r: -abs(r['rank_ic']))

    print(f"\n{'='*80}")
    print(f"  Zhihu Themes Seed Evaluation: pool={args.pool} h={args.horizon}")
    print(f"{'='*80}")
    print(f"\n  {'Expression':<48s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'Path':<8s}")
    print(f"  {'─'*80}")
    for d in output_results:
        print(f"  {d['expression'][:47]:<48s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['metric_path'][:8]:<8s}")

    l0_full = sum(1 for d in output_results if d['metric_path'] == 'full' and abs(d['rank_ic']) >= 0.02)
    l0_any = sum(1 for d in output_results if abs(d['rank_ic']) >= 0.02)
    print(f"\n  L0 passed (full eval): {l0_full}/{len(output_results)}")
    print(f"  L0 passed (any path):  {l0_any}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
