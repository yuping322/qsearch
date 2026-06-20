#!/usr/bin/env python3
"""
V12 Multi-Factor Composite Evaluation v2
Evaluates composite (combined) factor expressions directly.
"""
from __future__ import annotations
import argparse, json, logging, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("v12_composite")
from qsearch.engine._batch_run import create_evaluator

COMBOS = {
    "C0_单因子F3(最高IR)": "rank(negate(ts_corr(close, volume, 10)))",
    "C1_估值+价量": "rank(indneutralize(rank(negate(ts_delta(pe_ttm, 20))), industry) + rank(negate(ts_corr(close, volume, 10))))",
    "C2_估值+量趋势": "rank(indneutralize(rank(negate(ts_delta(pe_ttm, 20))), industry) + negate(rank(ts_mean(volume, 5) / ts_mean(volume, 60) - 1)))",
    "C3_估值+价量+量": "rank(indneutralize(rank(negate(ts_delta(pe_ttm, 20))), industry) + rank(negate(ts_corr(close, volume, 10))) + negate(rank(ts_mean(volume, 5) / ts_mean(volume, 60) - 1)))",
    "C4_估值+低波+价量+量": "rank(indneutralize(rank(negate(ts_delta(pe_ttm, 20))), industry) + negate(group_rank(ts_std(returns, 20), industry)) + rank(negate(ts_corr(close, volume, 10))) + negate(rank(ts_mean(volume, 5) / ts_mean(volume, 60) - 1)))",
    "C5_全5因子": "rank(indneutralize(rank(negate(ts_delta(pe_ttm, 20))), industry) + negate(group_rank(ts_std(returns, 20), industry)) + rank(negate(ts_corr(close, volume, 10))) + negate(rank(ts_mean(volume, 5) / ts_mean(volume, 60) - 1)) + rank(-ts_delta(pb, 20)))",
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--horizon", type=int, default=10)
    args = parser.parse_args()

    evaluator, _ = create_evaluator(universe=args.pool, holding_period=args.horizon)
    
    results = {}
    for idx, (name, expr) in enumerate(COMBOS.items()):
        t0 = time.time()
        logger.info(f"[{idx+1}/{len(COMBOS)}] {name}...")
        try:
            entry = evaluator.evaluate(expr, fast_mode=True)
            m = entry.metrics if hasattr(entry, 'metrics') else {}
            results[name] = {
                "rank_ic": m.get("rank_ic", 0),
                "ic_ir": m.get("ic_ir", 0),
                "sharpe": m.get("sharpe", 0),
                "turnover": m.get("turnover", 1.0),
                "n_dates": m.get("n_dates", 0),
            }
            logger.info(f"  → IC={results[name]['rank_ic']:+.4f} IR={results[name]['ic_ir']:+.4f} To={results[name]['turnover']:.1%} ({time.time()-t0:.1f}s)")
        except Exception as e:
            logger.warning(f"  ✗ {name}: {e}")
            results[name] = {"error": str(e)}
    
    # Print report
    print("\n" + "="*100)
    print("  V12 MULTI-FACTOR COMPOSITE EVALUATION")
    print(f"  Pool: {args.pool}  Horizon: {args.horizon}d")
    print("="*100)
    print(f"\n{'Combo':40s} {'IC':>8s} {'IR':>8s} {'TO':>8s}")
    print(f"{'─'*70}")
    
    valid = {n: r for n, r in results.items() if not r.get("error") and r.get("rank_ic")}
    for name, r in sorted(valid.items(), key=lambda x: -abs(x[1]["rank_ic"])):
        print(f"  {name:40s} {r['rank_ic']:+8.4f} {r['ic_ir']:+8.4f} {r['turnover']:7.1%}")
    
    if "C0_单因子F3(最高IR)" in valid:
        b = abs(valid["C0_单因子F3(最高IR)"]["rank_ic"])
        print(f"\n{'Diversification Benefit (vs C0):':50s}")
        for name in ["C3_估值+价量+量", "C4_估值+低波+价量+量", "C5_全5因子"]:
            if name in valid:
                r = valid[name]
                boost = (abs(r["rank_ic"]) / b - 1) * 100
                print(f"  {name:40s} |IC|={abs(r['rank_ic']):.4f} ({boost:+.0f}%) IR={r['ic_ir']:+.4f}")
    
    # Save
    out_dir = REPO_ROOT / "output" / "theme_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"v12_composite_{args.pool}_h{args.horizon}.json"
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": {"pool": args.pool, "horizon": args.horizon},
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved → {out_path}")

if __name__ == "__main__":
    main()
