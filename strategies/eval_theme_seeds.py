#!/usr/bin/env python3
"""评估 themes_v7.json 中的所有 seed_hints 因子。

用法:
    python strategies/eval_theme_seeds.py
    python strategies/eval_theme_seeds.py --pool csi500 --horizon 5
"""
import sys, os, json, time, warnings, logging
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

from qsearch.strategy._runner import run_mining
from qsearch.strategy._config import MiningConfig, FactorSpec

THEMES_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "themes_v7.json")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_theme_seeds():
    with open(THEMES_FILE) as f:
        themes = json.load(f)
    
    factors = []
    for theme in themes:
        name = theme["name"]
        for i, seed in enumerate(theme.get("seed_hints", [])):
            fname = f"{name}_{i+1}"
            # Clean name for filesystem
            fname_clean = "".join(c if c.isalnum() or c in "_-" else "_" for c in fname)
            factors.append(FactorSpec(
                name=fname_clean,
                expr=seed,
                family=name
            ))
    return factors, themes

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500", help="Stock pool")
    parser.add_argument("--horizon", type=int, default=5, help="Horizon in days")
    parser.add_argument("--fast", action="store_true", default=True, help="Fast mode")
    parser.add_argument("--start", default="2024-01-01", help="Start date")
    parser.add_argument("--end", default="2025-06-01", help="End date")
    args = parser.parse_args()
    
    factors, themes = load_theme_seeds()
    print(f"Loaded {len(factors)} seed hints from {len(themes)} themes")
    for t in themes:
        n = sum(1 for f in factors if f.family == t["name"])
        print(f"  {t['name']}: {n} seeds")
    
    # Run evaluation
    cfg = MiningConfig(
        name=f"theme_seeds_{args.pool}_h{args.horizon}",
        pool=args.pool,
        horizon=args.horizon,
        start_date=args.start,
        end_date=args.end,
        fast_mode=args.fast,
        force_oos=False,
        checkpoint=True,
        write_to_zoo=False,
        output_dir=OUTPUT_DIR,
        verbose=True,
    )
    
    t0 = time.time()
    results = run_mining(factors, config=cfg)
    elapsed = time.time() - t0
    
    # Save results
    result_dicts = [r.to_dict() if hasattr(r, 'to_dict') else r for r in results]
    
    output = {
        "generated_at": datetime.now().isoformat(),
        "config": {"pool": args.pool, "horizon": args.horizon, "start": args.start, "end": args.end},
        "n_factors": len(results),
        "results": result_dicts
    }
    
    out_path = os.path.join(OUTPUT_DIR, f"theme_seeds_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"  Theme Seed Evaluation Results: pool={args.pool} h={args.horizon}")
    print(f"  Elapsed: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<36s} {'Grade':<6s} {'RankIC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s}")
    print(f"  {'─'*80}")
    
    # Sort by grade then sharpe
    def sort_key(r):
        d = r if isinstance(r, dict) else r.to_dict() if hasattr(r, 'to_dict') else {}
        grade = d.get('grade', 'Z')
        grade_order = {'A+': 0, 'A': 1, 'B': 2, 'C': 3, 'D': 4, 'FAIL': 5}
        return (grade_order.get(grade, 9), -abs(d.get('sharpe', 0)))
    
    results_sorted = sorted(results, key=sort_key)
    
    for r in results_sorted:
        d = r if isinstance(r, dict) else r.to_dict() if hasattr(r, 'to_dict') else {}
        name = d.get('name', '?')[:35]
        grade = d.get('grade', '?')
        ric = d.get('rank_ic', 0)
        ir = d.get('ic_ir', 0)
        s = d.get('sharpe', 0)
        to = d.get('turnover', 0)
        print(f"  {name:<36s} {grade:<6s} {ric:>+7.4f} {ir:>+7.4f} {s:>+7.4f} {to:>7.4f}")
    
    # Count grades
    grades = {}
    for r in results:
        d = r if isinstance(r, dict) else r.to_dict() if hasattr(r, 'to_dict') else {}
        g = d.get('grade', '?')
        grades[g] = grades.get(g, 0) + 1
    print(f"\n  Grade distribution: {grades}")
    print(f"\n  Saved: {out_path}")

if __name__ == "__main__":
    main()
