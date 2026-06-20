#!/usr/bin/env python3
"""Evaluate Zhihu factors with rank(zscore(...)) normalization pattern.

Tests:
  1. Individual factors with rank(zscore()) normalization
  2. rank(zscore(sig1) + zscore(sig2)) dual composites
  3. rank(zscore(...) + ... + ...) triple composites
  4. rank(zscore(...) + ... + ... + ...) quadruple composites

Uses ONLY fields available in the evaluator:
  turnover_rate_f, returns, high, low, close, volume, pct_change, industry
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "zhihu_mutate")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Building blocks (only available fields) ===
LOW_TO = [("lto5", "negate(ts_mean(turnover_rate_f, 5))"),
          ("lto10", "negate(ts_mean(turnover_rate_f, 10))")]

LOW_VOL = [("lvol5", "negate(ts_std(returns, 5))"),
           ("lvol8", "negate(ts_std(returns, 8))")]

NARROW = [("narr5", "negate(ts_mean(high-low, 5) / ts_mean(close, 5))"),
          ("narr10", "negate(ts_mean(high-low, 10) / ts_mean(close, 10))")]

OVERSOLD = [("osold5", "negate(ts_min(returns, 5))"),
            ("osold8", "negate(ts_min(returns, 8))")]

DRAWDOWN = [("dd40", "negate(div(close, ts_max(close, 40)) - 1)"),
            ("dd60", "negate(div(close, ts_max(close, 60)) - 1)")]

ALL_BLOCKS = LOW_TO + LOW_VOL + NARROW + OVERSOLD + DRAWDOWN


def build_formulas():
    formulas = []
    descriptions = []

    # Part 1: Individual signals (rank(zscore(signal)))
    for name, expr in ALL_BLOCKS:
        formulas.append(f"rank(zscore({expr}))")
        descriptions.append(f"rz_{name}")

    # Part 2: Dual composites
    # low TO + low vol
    for n1, e1 in LOW_TO:
        for n2, e2 in LOW_VOL:
            formulas.append(f"rank(zscore({e1}) + zscore({e2}))")
            descriptions.append(f"dual_{n1}_{n2}")

    # low TO + narrow range
    for n1, e1 in LOW_TO:
        for n2, e2 in NARROW:
            formulas.append(f"rank(zscore({e1}) + zscore({e2}))")
            descriptions.append(f"dual_{n1}_{n2}")

    # low TO + oversold
    for n1, e1 in LOW_TO:
        for n2, e2 in OVERSOLD:
            formulas.append(f"rank(zscore({e1}) + zscore({e2}))")
            descriptions.append(f"dual_{n1}_{n2}")

    # low TO + drawdown
    for n1, e1 in LOW_TO:
        for n2, e2 in DRAWDOWN:
            formulas.append(f"rank(zscore({e1}) + zscore({e2}))")
            descriptions.append(f"dual_{n1}_{n2}")

    # low vol + oversold
    for n1, e1 in LOW_VOL:
        for n2, e2 in OVERSOLD:
            formulas.append(f"rank(zscore({e1}) + zscore({e2}))")
            descriptions.append(f"dual_{n1}_{n2}")

    # Part 3: Triple composites
    # low TO + low vol + narrow range (best combo)
    for n1, e1 in LOW_TO[:1]:
        for n2, e2 in LOW_VOL[:1]:
            for n3, e3 in NARROW[:1]:
                formulas.append(f"rank(zscore({e1}) + zscore({e2}) + zscore({e3}))")
                descriptions.append(f"triple_{n1}_{n2}_{n3}")

    # low TO + low vol + oversold
    for n1, e1 in LOW_TO[:1]:
        for n2, e2 in LOW_VOL[:1]:
            for n3, e3 in OVERSOLD[:1]:
                formulas.append(f"rank(zscore({e1}) + zscore({e2}) + zscore({e3}))")
                descriptions.append(f"triple_{n1}_{n2}_{n3}")

    # Part 4: Quadruple composites
    # low TO + low vol + narrow range + oversold
    formulas.append(f"rank(zscore({LOW_TO[0][1]}) + zscore({LOW_VOL[0][1]}) + zscore({NARROW[0][1]}) + zscore({OVERSOLD[0][1]}))")
    descriptions.append(f"quad_{LOW_TO[0][0]}_{LOW_VOL[0][0]}_{NARROW[0][0]}_{OVERSOLD[0][0]}")

    # low TO + low vol + drawdown + oversold
    formulas.append(f"rank(zscore({LOW_TO[0][1]}) + zscore({LOW_VOL[0][1]}) + zscore({DRAWDOWN[0][1]}) + zscore({OVERSOLD[0][1]}))")
    descriptions.append(f"quad_{LOW_TO[0][0]}_{LOW_VOL[0][0]}_{DRAWDOWN[0][0]}_{OVERSOLD[0][0]}")

    return formulas, descriptions


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pools", type=str, default="csi2000,hs300,csi1000")
    args = parser.parse_args()

    pools = [p.strip() for p in args.pools.split(",")]

    formulas, descriptions = build_formulas()
    print(f"Building rank(zscore()) composites: {len(formulas)} formulas")
    for d, f in zip(descriptions, formulas):
        print(f"  {d:>30s} | {f[:80]}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    dp = DataProvider()
    all_results = {}

    for pool in pools:
        t0 = time.time()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=5, use_mock_fallback=True)
        print(f"\nEvaluator init ({pool}): {time.time()-t0:.1f}s")

        t0 = time.time()
        res = ev.batch_evaluate(formulas, stock_pool=pool, horizon=5, max_workers=args.workers)
        eval_time = time.time() - t0

        pool_res = []
        for i, r in enumerate(res):
            m = r.metrics if hasattr(r, "metrics") else {}
            pool_res.append({
                "ic": m.get("rank_ic", 0) or 0,
                "ir": m.get("ic_ir", 0) or 0,
                "sharpe": m.get("sharpe", 0) or 0,
                "to": m.get("turnover", 1.0) or 1.0,
                "mp": m.get("metric_path", "mock"),
            })

        all_results[pool] = pool_res
        n_full = sum(1 for r in pool_res if r["mp"] == "full")
        print(f"  {pool}: {n_full}/{len(pool_res)} full evals in {eval_time:.1f}s")

    # Rank all formulas
    print(f"\n{'='*80}")
    print(f"  RANK ZSCORE COMPOSITES RESULTS")
    print(f"{'='*80}")
    print(f"  {'Desc':<28s} {'Avg|IC|':>8s} {'csi2000':>8s} {'hs300':>8s} {'csi1000':>8s} {'TO':>6s}")
    print(f"  {'─'*70}")

    ranked = []
    for i, (desc, formula) in enumerate(zip(descriptions, formulas)):
        ics = []
        tos = []
        full_count = 0
        for pool in pools:
            r = all_results[pool][i]
            if r["mp"] == "full":
                ics.append(r["ic"])
                tos.append(r["to"])
                full_count += 1
        if full_count == len(pools):
            avg_abs_ic = sum(abs(ic) for ic in ics) / len(ics)
            avg_to = sum(tos) / len(tos)
            ranked.append((avg_abs_ic, avg_to, desc, formula, ics, tos))

    ranked.sort(key=lambda x: -x[0])

    for avg_abs_ic, avg_to, desc, formula, ics, tos in ranked:
        ic_str = " | ".join(f"{ic:+.4f}" for ic in ics)
        print(f"  {desc:<28s} {avg_abs_ic:8.4f}   {ic_str}   {avg_to:.3f}")
        print(f"  {'':>28s} {formula[:70]}")

    # Save
    output = {
        "generated_at": datetime.now().isoformat(),
        "pools": pools,
        "n_formulas": len(formulas),
        "ranked": [
            {"desc": d, "formula": f, "avg_abs_ic": av, "avg_to": at,
             "ics": {p: all_results[p][formulas.index(f)]["ic"] for p in pools},
             "irs": {p: all_results[p][formulas.index(f)]["ir"] for p in pools},
             "tos": {p: all_results[p][formulas.index(f)]["to"] for p in pools}}
            for av, at, d, f, ics, tos in ranked
        ]
    }

    out_path = os.path.join(OUTPUT_DIR, "zhihu_rank_zscore_composites.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")
    return output


if __name__ == "__main__":
    main()
