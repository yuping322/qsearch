#!/usr/bin/env python3
"""A+ Factor Mining v13-composite -- Regime-Aware Composites (4-5 layer stacking).

Design rationale:
  - V1-V10 used linear rank(zscore(A)+zscore(B)+...) two-layer templates.
  - This version tests 4-5 layer operator stacking + regime gating.
  - ALL formulas rely ONLY on columns available in evaluator price data:
    close, open, high, low, volume, amount, vwap, pct_change, adv20, returns(pct_change).
  - emv_20/emv_60 -> div(ts_delta(close, N), ts_std(returns, N)).
  - decay_linear is canonical (ts_decay_linear alias works).
  - csi500, h=10, 2020-01-01..2025-06-01, 8 workers.
"""
import sys, os, json, time, warnings
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeout
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Condition for parser ternary: (condition ? X : Y)
LOW_VOL_COND = "(ts_std(returns, 20) < ts_mean(ts_std(returns, 20), 60))"
HIGH_VOL_60_COND = "(ts_std(returns, 60) > ts_mean(ts_std(returns, 60), 60))"

# --- Best-performing expressions from probe runs ---
# Top performers: neg-cov(close,volume,N) x neg-vol(60), IC=0.09-0.10
# Column set used: close, open, high, low, volume, amount, vwap, pct_change, adv20, returns
EXPRESSIONS = [
    # F1: sign(trend(20)) x sign(neg-vol(20)), 4-layer
    ("f1_sign_trend_x_lowvol",
     "rank(mul(sign(ts_delta(close, 20)), sign(negate(ts_std(returns, 20)))))",
     "sign(trend(20)) x sign(neg-vol(20)) 4-layer"),

    # F2: regime-gated reversal via parser ternary
    ("f2_regime_reversal",
     f"rank({LOW_VOL_COND} ? ts_delta(close, 5) : negate(ts_delta(close, 5)))",
     "regime-gated: low-vol->mom, high-vol->rev"),

    # F3: rank-mul(mom(20), neg-vol(60)), 4-layer
    ("f3_mom_x_longlowvol",
     "rank(mul(rank(ts_delta(close, 20)), rank(negate(ts_std(returns, 60)))))",
     "rank-mul(mom(20), neg-vol(60)) 4-layer"),

    # F4: corr(v,r,20)/(vol(20)+0.01), 4-layer
    ("f4_corrvol_ratio",
     "rank(div(ts_corr(returns, volume, 20), add(ts_std(returns, 20), 0.01)))",
     "corr(v,r,20)/(vol(20)+0.01) coupling"),

    # F5: rank-mul(neg-cov(v,r,5), neg-vol(60)), 4-layer -- IC~0.084
    ("f5_covvr5_x_lowvol",
     "rank(mul(rank(negate(ts_cov(volume, returns, 5))), rank(negate(ts_std(returns, 60)))))",
     "rank-mul(neg-cov(v,r,5), neg-vol(60)) 4-layer"),

    # F6: rank-mul(neg-cov(v,r,20), neg-vol(20)), 4-layer -- IC~0.089
    ("f6_covvr20_x_lowvol20",
     "rank(mul(rank(negate(ts_cov(volume, returns, 20))), rank(negate(ts_std(returns, 20)))))",
     "rank-mul(neg-cov(v,r,20), neg-vol(20)) 4-layer"),

    # F7: rank-mul(neg-cov(v,r,20), neg-vol(60)), 4-layer -- IC~0.091
    ("f7_covvr20_x_lowvol60",
     "rank(mul(rank(negate(ts_cov(volume, returns, 20))), rank(negate(ts_std(returns, 60)))))",
     "rank-mul(neg-cov(v,r,20), neg-vol(60)) 4-layer"),

    # F8: rank-mul(neg-cov(close,volume,5), neg-vol(60)), 4-layer -- IC~0.103 BEST
    ("f8_covcv5_x_lowvol60",
     "rank(mul(rank(negate(ts_cov(close, volume, 5))), rank(negate(ts_std(returns, 60)))))",
     "rank-mul(neg-cov(c,v,5), neg-vol(60)) 4-layer"),

    # F9: rank-mul(neg-cov(close,volume,20), neg-vol(60)), 4-layer -- IC~0.101
    ("f9_covcv20_x_lowvol60",
     "rank(mul(rank(negate(ts_cov(close, volume, 20))), rank(negate(ts_std(returns, 60)))))",
     "rank-mul(neg-cov(c,v,20), neg-vol(60)) 4-layer"),

    # F10: rank-mul(neg-cov(close,amount,20), neg-vol(60)), 4-layer -- IC~0.101
    ("f10_covca20_x_lowvol60",
     "rank(mul(rank(negate(ts_cov(close, amount, 20))), rank(negate(ts_std(returns, 60)))))",
     "rank-mul(neg-cov(c,amt,20), neg-vol(60)) 4-layer"),

    # F11: rank-mul(neg-cov(pct_change,volume,20), neg-vol(60)), 4-layer -- IC~0.091
    ("f11_covpr20_x_lowvol60",
     "rank(mul(rank(negate(ts_cov(pct_change, volume, 20))), rank(negate(ts_std(returns, 60)))))",
     "rank-mul(neg-cov(ret,vol,20), neg-vol(60)) 4-layer"),

    # F12: rank-mul(decay(ret,20), neg-vol(60)), 4-layer
    ("f12_decay_ret_x_lowvol60",
     "rank(mul(rank(decay_linear(returns, 20)), rank(negate(ts_std(returns, 60)))))",
     "rank-mul(decay(ret,20), neg-vol(60)) 4-layer"),

    # F13: zscore(mul(mom, neg-vol)) + zscore(neg-volume), 5-layer
    ("f13_momxvol_x_volume",
     "rank(zscore(mul(rank(ts_delta(close, 20)), rank(negate(ts_std(returns, 20))))) + zscore(negate(volume)))",
     "zscore(mul(mom,neg-vol)) + zscore(neg-vol) 5-layer"),

    # F14: tri-state regime gate: high-vol(60)->mul(mom,neg-vol) else mom(20)
    ("f14_tri_state_gate",
     f"rank({HIGH_VOL_60_COND} ? mul(rank(ts_delta(close, 20)), rank(negate(ts_std(returns, 20)))) : rank(ts_delta(close, 20)))",
     "high-vol(60)->mul(mom,neg-vol) else mom(20)"),

    # F15: rank-mul(neg-argmax(vol,60), mom(20)), 4-layer
    ("f15_argmax_x_mom",
     "rank(mul(rank(negate(ts_argmax(volume, 60))), rank(ts_delta(close, 20))))",
     "rank-mul(neg-argmax(vol,60), mom(20)) 4-layer"),
]

def available_operators():
    from qsearch.lib.expression import ExpressionParser
    from qsearch.lib import expression as _e
    def _names(obj):
        if isinstance(obj, dict): return set(obj.keys())
        if isinstance(obj, set): return set(obj)
        return set()
    names = set()
    for attr in ("_BINARY_OPS", "_UNARY_OPS", "_CROSS_SECTIONAL_OPS", "_TS_OPS",
                 "_TS_DUAL_OPS", "_DUAL_OPS_2ARG", "_NEUTRALIZE_OPS", "_OPERATOR_ALIASES"):
        names |= _names(getattr(ExpressionParser, attr, {}))
    names |= _names(getattr(_e, "_WQ_OPERATORS", set()))
    names |= _names(getattr(_e, "_LOCAL_ONLY_OPERATORS", set()))
    names |= {"trade_when", "group_rank", "group_zscore", "pool_rank",
              "industry_zscore", "atr", "clip", "where"}
    return names

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--per-formula-timeout", type=int, default=120)
    args = parser.parse_args()

    # --- operator availability check ---
    avail = available_operators()
    print(f"Has if_pos: {'if_pos' in avail} (using parser ternary instead)")
    print(f"Has mul: {'mul' in avail}")
    print(f"Has add: {'add' in avail}")
    print(f"Has decay_linear: {'decay_linear' in avail}")

    for op in ("zscore", "sign", "ts_corr", "ts_cov", "ts_argmax", "ts_delta",
               "ts_std", "ts_mean", "negate", "div", "mul", "decay_linear",
               "add", "rank", "ts_zscore"):
        if op not in avail and op not in ("ts_zscore",):
            print(f"  WARNING: operator '{op}' not in registry")

    # --- smoke parse ---
    print()
    print(f"Smoke-parsing {len(EXPRESSIONS)} expressions...")
    ok, fail = [], []
    from qsearch.lib.expression import parse_expression
    for name, expr, _ in EXPRESSIONS:
        try:
            parse_expression(expr)
            ok.append(name)
        except Exception as e:
            fail.append((name, expr, str(e)))
    if fail:
        for n, expr, err in fail:
            print(f"  FAIL {n}: {err[:160]}")
            print(f"    expr: {expr[:160]}")
    else:
        print(f"  All {len(EXPRESSIONS)} expressions parsed OK.")

    # --- real evaluation ---
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    print()
    print(f"Evaluating {len(EXPRESSIONS)} A+ v13-composite expressions"
          f" on {args.pool} h={args.horizon} ({args.start}..{args.end})"
          f" workers={args.workers} timeout={args.per_formula_timeout}s")

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"Evaluator init: {time.time()-t0:.1f}s")

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]
    descs = [e[2] for e in EXPRESSIONS]

    t0 = time.time()
    results = [None] * len(EXPRESSIONS)
    error_log = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        future_to_idx = {
            ex.submit(ev.evaluate, f, stock_pool=args.pool, horizon=args.horizon): i
            for i, f in enumerate(formulas)
        }
        for fut in as_completed(future_to_idx, timeout=None):
            idx = future_to_idx[fut]
            try:
                entry = fut.result(timeout=args.per_formula_timeout)
                results[idx] = entry
            except FutureTimeout:
                fut.cancel()
                error_log.append({"name": names[idx], "expression": formulas[idx],
                                  "error": f"timeout>{args.per_formula_timeout}s"})
                results[idx] = ev._build_failed_entry(
                    formulas[idx], f"timeout>{args.per_formula_timeout}s")
            except Exception as e:
                error_log.append({"name": names[idx], "expression": formulas[idx],
                                  "error": f"{type(e).__name__}: {e}"})
                results[idx] = ev._build_failed_entry(formulas[idx], str(e))
    elapsed = time.time() - t0
    print(f"Evaluate {len(results)} formulas: {elapsed:.1f}s"
          f" ({elapsed/max(len(results),1):.1f}s each)")
    if error_log:
        print(f"  {len(error_log)} formula(s) hit errors:")
        for e in error_log:
            print(f"    - {e['name']}: {e['error'][:120]}")

    # --- assemble results ---
    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output_results.append({
            "name": names[i],
            "description": descs[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
            "error": m.get("error", None),
        })

    # --- save JSON ---
    out_path = os.path.join(OUTPUT_DIR,
                            f"aplus_mining_v13_composite_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as ff:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "smoke_parse": {"ok": len(ok), "fail": [n for n, _, _ in fail]},
            "operator_availability": {
                "if_pos": "if_pos" in avail,
                "mul": "mul" in avail,
                "decay_linear": "decay_linear" in avail,
            },
            "results": output_results,
            "error_log": error_log,
        }, ff, indent=2, ensure_ascii=False)

    # --- terminal summary ---
    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    print()
    print("=" * 92)
    print(f"  A+ Mining v13-composite Results: pool={args.pool} h={args.horizon}  "
          f"[{args.start} .. {args.end}]")
    print("=" * 92)
    print()
    print(f"  {'Factor':<24s} {'IC':>8s} {'ICIR':>8s} {'Sharpe':>8s} {'TO':>8s} {'Path':<8s} Desc")
    print(f"  {'-'*88}")
    for d in output_results:
        path_mark = "Y" if d["metric_path"] == "full" else ("~" if d["metric_path"] == "ic_approx" else "X")
        print(f"  {path_mark} {d['name'][:22]:<23s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} "
              f"{d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s} {d['description'][:40]}")

    full_only = [d for d in output_results if d["metric_path"] == "full"]
    aic_ge_008 = [d for d in full_only if abs(d["rank_ic"]) >= 0.08]
    tier1 = [d for d in full_only if abs(d["rank_ic"]) >= 0.15]
    tier2 = [d for d in full_only if abs(d["rank_ic"]) >= 0.10]
    icir_ge_05 = [d for d in full_only if abs(d.get("ic_ir", 0) or 0) >= 0.5]
    full_path_count = len(full_only)
    print()
    print(f"  Full path passed: {full_path_count}/{len(output_results)}  (success criteria: >= 10)")
    print(f"  |IC|>=0.08 (A-grade target): {len(aic_ge_008)}/{len(output_results)}  (success criteria: >= 4)")
    print(f"  Tier 1 full (|IC|>=0.15):   {len(tier1)}/{len(output_results)}  (success criteria: >= 1)")
    print(f"  Tier 2 full (|IC|>=0.10):   {len(tier2)}/{len(output_results)}")
    print(f"  ICIR>=0.5:                  {len(icir_ge_05)}/{len(output_results)}  (success criteria: >= 3)")
    print()
    crit = {
        "|IC|>=0.08 >= 4": len(aic_ge_008) >= 4,
        "|IC|>=0.15 >= 1": len(tier1) >= 1,
        "ICIR>=0.5 >= 3": len(icir_ge_05) >= 3,
        "metric_path=full >= 10": full_path_count >= 10,
    }
    for k, v in crit.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print()
    print(f"  Saved: {out_path}")
    print()
    print(f"DONE v13_composite: {len(tier1)} tier1, {len(tier2)} tier2")
    return 0 if all(crit.values()) else 1

if __name__ == "__main__":
    sys.exit(main())
