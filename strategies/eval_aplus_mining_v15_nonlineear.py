#!/usr/bin/env python3
"""A+ Factor Mining v15 — Nonlinear / Distribution / Tail-Risk Operators (h=10)

Design:
- Targets nonlinear operators: if_pos/if_neg (via ternary), sqrt, log, cbrt
  (via sign_power), decay_linear, kurt, skew
- Distribution: ts_kurtosis (kurt), ts_skewness (skew) — higher-moment stats
- Tail-risk: upside/downside asymmetry, upside Sharpe, left-tail risk
- 14 templates: 7 pure (single-signal) + 7 G()-wrapped (composite)
- Dual pool: csi500 + csi1000, horizon=10
- Date window: 2020-01-01 to 2025-06-01 (5.5 years for robust IC)

Operator availability (verified 2026-06-14):
  if_pos / if_neg → NOT registered → use ternary (cond > 0 ? val : 0)
  ts_kurtosis    → aliased to kurt
  ts_skewness    → aliased to skew
  ts_decay_linear→ aliased to decay_linear
  cbrt           → NOT registered → use sign_power(x, 0.333)
  sqrt / log     → available
  sign_power     → available
  ts_max_drawdown / ts_quantile / tail_ratio / if_above → NOT registered
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---- Operator availability check ----
def available_operators():
    from qsearch.lib.expression import ExpressionParser
    return ExpressionParser._ALL_KNOWN_OP_NAMES

AVAIL = available_operators()
print("=" * 70)
print("  V15 Nonlinear — Operator Availability Report")
print("=" * 70)
_FALLBACKS = {
    'if_pos': '→ ternary (cond > 0 ? val : 0)',
    'if_neg': '→ ternary (cond < 0 ? val : 0)',
    'cbrt': '→ sign_power(x, 0.333)',
    'ts_kurtosis': '→ kurt (alias)',
    'ts_skewness': '→ skew (alias)',
    'ts_decay_linear': '→ decay_linear (alias)',
}
for op in ['if_pos', 'if_neg', 'ts_max_drawdown', 'ts_quantile', 'tail_ratio',
           'if_above', 'if_below', 'cond_value', 'cbrt', 'ts_kurtosis', 'ts_skewness',
           'ts_decay_linear', 'sqrt', 'log', 'sign_power', 'decay_linear', 'kurt', 'skew']:
    status = "YES" if op in AVAIL else "NO"
    fb = _FALLBACKS.get(op, "")
    print(f"  {op:>20s}: {status:>3s}  {fb}")
print("=" * 70)

# ---- G() helper (proven 4-signal wrapper from V8) ----
def G(sig):
    return f"rank(zscore({sig}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

# ---- Ternary replacements for if_pos / if_neg ----
# if_pos(returns, returns, 0) → ((returns > 0) ? returns : 0)
# if_neg(returns, returns, 0) → ((returns < 0) ? returns : 0)
POS = "((returns > 0) ? returns : 0)"
NEG = "((returns < 0) ? returns : 0)"

EXPRESSIONS = [
    # ===== Pure templates (7) — single-signal nonlinear/distribution/tail =====
    # 1. Upside/downside asymmetry (上下行不对称)
    ("updown_asym",
     f"rank(div(ts_sum({POS}, 60), add(ts_sum({NEG}, 60), 0.01)))"),
    # 2. Negative kurtosis (负峰度 — thinner tails = more predictable)
    ("neg_kurt",
     "rank(negate(kurt(returns, 60)))"),
    # 3. Negative skewness (负偏度 — left-tail risk, A股厚尾特征)
    ("neg_skew",
     "rank(negate(skew(returns, 60)))"),
    # 4. Upside momentum decay (上行动量线性衰减)
    ("up_decay",
     f"rank(decay_linear({POS}, 30))"),
    # 5. Downside risk decay (下行风险衰减, 取负)
    ("down_decay",
     f"rank(negate(decay_linear({NEG}, 30)))"),
    # 6. Square root momentum (平方根动量 — 压缩极端值)
    ("sqrt_mom",
     "rank(sqrt(returns))"),
    # 7. Cube root reversal (立方根反转 — sign_power 替代 cbrt)
    ("cbrt_ret",
     "rank(sign_power(returns, 0.333))"),

    # ===== G()-wrapped templates (7) — composite with proven core =====
    # 8. Neg kurtosis × quality (负峰度 × ROE 质量)
    ("negkurt_roe_g",
     G(f"mul(rank(negate(kurt(returns, 60))), rank(yjbb_roe))")),
    # 9. Up/down z-score separation (上下行 z-score 分离)
    ("updown_sep_g",
     G(f"zscore({POS}) + zscore(negate({NEG}))")),
    # 10. Neg skew × small cap (负偏度 × 小盘)
    ("negskew_smallcap_g",
     G(f"mul(rank(negate(skew(returns, 60))), rank(negate(market_cap)))")),
    # 11. Upside Sharpe (上行 Sharpe — 上行收益/总波动)
    ("up_sharpe_g",
     G(f"div(ts_sum({POS}, 20), add(ts_std(returns, 20), 0.01))")),
    # 12. Sqrt momentum × low vol (平方根动量 × 低波)
    ("sqrt_lowvol_g",
     G(f"mul(rank(sqrt(returns)), rank(negate(ts_std(returns, 20))))")),
    # 13. Log volume composite (对数量比方差稳定化)
    ("log_vol_g",
     G("negate(log(volume))")),
    # 14. Upside decay × gdhs (上行动量衰减 × 股东户数变化)
    ("updecay_gdhs_g",
     G(f"decay_linear({POS}, 20)")),
]


def run_pool(pool="csi500", horizon=10, workers=8, start="2020-01-01", end="2025-06-01"):
    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    print(f"\n{'='*70}")
    print(f"  V15 Nonlinear: {len(EXPRESSIONS)} factors on {pool} h={horizon}")
    print(f"  Window: {start} → {end}, workers={workers}")
    print(f"{'='*70}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date=start, end_date=end,
                   horizon=horizon, use_mock_fallback=True)
    print(f"  Init: {time.time()-t0:.1f}s")

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    elapsed = time.time() - t0
    print(f"  Eval {len(results)} formulas: {elapsed:.1f}s ({elapsed/max(len(results),1):.1f}s each)")

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output_results.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        })

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v15_nonlineear_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": {
                "pool": pool,
                "horizon": horizon,
                "start": start,
                "end": end,
                "workers": workers,
                "n_factors": len(output_results),
            },
            "n_factors": len(output_results),
            "results": output_results,
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    print(f"\n  {'Factor':<30s} {'IC':<9s} {'IC_IR':<9s} {'Sharpe':<9s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*75}")
    for d in output_results:
        ic = d["rank_ic"]
        ic_str = f"{ic:>+8.4f}"
        if abs(ic) >= 0.15:
            ic_str = f"**{ic:>+6.4f}**"
        elif abs(ic) >= 0.10:
            ic_str = f"*{ic:>+7.4f}*"
        print(f"  {d['name'][:29]:<30s} {ic_str:>8s} {d['ic_ir']:>+8.4f} "
              f"{d['sharpe']:>+8.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    full_pass = sum(1 for d in output_results
                    if d["metric_path"] in ("full", "ic_approx") and abs(d["rank_ic"]) >= 0.02)
    strong = sum(1 for d in output_results
                 if d["metric_path"] in ("full", "ic_approx") and abs(d["rank_ic"]) >= 0.10)
    tier1 = sum(1 for d in output_results
                if d["metric_path"] in ("full", "ic_approx") and abs(d["rank_ic"]) >= 0.15)
    icir_pass = sum(1 for d in output_results if abs(d.get("ic_ir", 0) or 0) >= 0.5)
    metric_full = sum(1 for d in output_results if d["metric_path"] == "full")

    print(f"\n  Full/ic_approx pass (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  Strong (|IC|>=0.10): {strong}/{len(output_results)}")
    print(f"  Tier 1 (|IC|>=0.15): {tier1}/{len(output_results)}")
    print(f"  ICIR>=0.5: {icir_pass}/{len(output_results)}")
    print(f"  metric_path=full: {metric_full}/{len(output_results)}")
    print(f"  Saved: {out_path}")
    return output_results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", nargs="+", default=["csi500", "csi1000"])
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    args = parser.parse_args()

    all_results = {}
    for pool in args.pools:
        all_results[pool] = run_pool(pool, args.horizon, args.workers, args.start, args.end)

    # ---- Final summary ----
    print(f"\n{'='*70}")
    print(f"  V15 Nonlinear — Final Summary (h={args.horizon})")
    print(f"{'='*70}")
    pass_500 = pass_1000 = 0
    for pool, results in all_results.items():
        full = [d for d in results if d["metric_path"] == "full"]
        ic04 = [d for d in full if abs(d["rank_ic"]) >= 0.04]
        ic08 = [d for d in full if abs(d["rank_ic"]) >= 0.08]
        icir05 = [d for d in full if abs(d.get("ic_ir", 0) or 0) >= 0.5]
        n_full = len(full)
        if pool == "csi500":
            pass_500 = len(ic04)
        if pool == "csi1000":
            pass_1000 = len(ic04)
        print(f"\n  {pool}:")
        print(f"    metric_path=full:           {n_full}/{len(results)}")
        print(f"    |IC|>=0.04 (full):          {len(ic04)}")
        print(f"    |IC|>=0.08 (full):          {len(ic08)}")
        print(f"    ICIR>=0.5 (full):           {len(icir05)}")

    # Global criteria check
    full_total = sum(1 for r in all_results.values() for d in r if d["metric_path"] == "full")
    ic04_any = max(pass_500, pass_1000)
    ic08_any = max(
        len([d for d in all_results.get("csi500", []) if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.08]),
        len([d for d in all_results.get("csi1000", []) if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.08]),
    )
    icir50_total = sum(1 for r in all_results.values() for d in r
                       if d["metric_path"] == "full" and abs(d.get("ic_ir", 0) or 0) >= 0.5)

    print(f"\n  Success criteria:")
    print(f"    metric_path=full >=6:  {full_total} {'✓' if full_total >= 6 else '✗'}")
    print(f"    |IC|>=0.04 (any pool)>=4: {ic04_any} {'✓' if ic04_any >= 4 else '✗'}")
    print(f"    |IC|>=0.08 (any pool)>=1: {ic08_any} {'✓' if ic08_any >= 1 else '✗'}")
    print(f"    ICIR>=0.5 >=3:           {icir50_total} {'✓' if icir50_total >= 3 else '✗'}")

    print(f"\n  DONE v15_nonlineear: csi500={pass_500} csi1000={pass_1000}")


if __name__ == "__main__":
    main()
