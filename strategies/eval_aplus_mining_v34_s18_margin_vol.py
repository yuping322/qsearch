#!/usr/bin/env python3
"""A+ Factor Mining v34 — Margin + volatility combos"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # ── Rzye (融资余额) + lowvol ──
    ("v34_rzye_lowvol_enh", "rank(mul(negate(zscore(rzye)), negate(ts_std(returns, 10))))"),

    # ── Rzmre (融券余额) + lowvol + turn ──
    ("v34_rzmre_lowvol_turn", "rank(zscore(negate(rzmre)) * 0.40 + zscore(negate(ts_std(returns, 10))) * 0.30 + zscore(negate(turnover_rate_f)) * 0.30)"),

    # ── Margin net (rzye - rzmre) value ──
    ("v34_margin_net_val", "rank(zscore(negate(sub(rzye, rzmre))) * 0.50 + zscore(negate(pb)) * 0.50)"),

    # ── Rzye delta + lowvol ──
    ("v34_rzye_delta_lowvol", "rank(mul(negate(ts_delta(rzye, 5)), negate(ts_std(returns, 10))))"),

    # ── Margin + range (振幅) ──
    ("v34_margin_range", "rank(zscore(negate(rzmre)) * 0.40 + zscore(negate(ts_mean(div(sub(high, low), close), 10))) * 0.30 + zscore(negate(turnover_rate_f)) * 0.30)"),

    # ── Margin + buy-large ──
    ("v34_margin_buylg", "rank(zscore(negate(rzmre)) * 0.40 + zscore(negate(buy_lg_amount)) * 0.30 + zscore(negate(turnover_rate_f)) * 0.30)"),

    # ── Rzye ts_zscore ──
    ("v34_rzye_tscore", "rank(negate(ts_zscore(rzye, 10)))"),

    # ── Rzmre ts_zscore ──
    ("v34_rzmre_tscore", "rank(negate(ts_zscore(rzmre, 10)))"),

    # ── Rzmre_smallcap_lowvol ──
    ("v34_rzmre_small_lowvol", "rank(zscore(negate(rzmre)) * 0.35 + zscore(negate(circ_mv)) * 0.35 + zscore(negate(ts_std(returns, 10))) * 0.30)"),

    # ── Rzye + rzmre divergence ──
    ("v34_margin_divergence", "rank(zscore(ts_delta(rzye, 5)) * 0.50 + zscore(negate(ts_delta(rzmre, 5))) * 0.50)"),

    # ── Margin + lowvol composite ──
    ("v34_margin_lowvol_combo", "rank(zscore(negate(rzmre)) * 0.30 + zscore(negate(ts_std(returns, 10))) * 0.25 + zscore(negate(turnover_rate_f)) * 0.25 + zscore(negate(pb)) * 0.20)"),

    # ── Rzye delta + momentum ──
    ("v34_rzye_delta_mom", "rank(mul(negate(ts_delta(rzye, 10)), ts_mean(returns, 10)))"),

    # ── Rzmre + limit quality ──
    ("v34_rzmre_limit", "rank(zscore(negate(rzmre)) * 0.50 + zscore(ts_mean(limit_status, 5)) * 0.50)"),

    # ── Margin + vol_cov ──
    ("v34_margin_volcov", "rank(zscore(negate(rzmre)) * 0.40 + zscore(negate(ts_corr(volume, close, 10))) * 0.30 + zscore(negate(turnover_rate_f)) * 0.30)"),

    # ── Rzye_smallcap_rev ──
    ("v34_rzye_small_rev", "rank(mul(negate(zscore(rzye)), mul(negate(circ_mv), negate(ts_mean(returns, 5)))))"),

    # ── Rzye_rzmre_ratio ──
    ("v34_margin_ratio", "rank(negate(div(rzye, rzmre)))"),

    # ── Rzye + value composite ──
    ("v34_rzye_val", "rank(zscore(negate(rzye)) * 0.50 + zscore(negate(pb)) * 0.50)"),

    # ── Margin + industry-neutral lowvol ──
    ("v34_margin_ind_lowvol", "rank(group_zscore(zscore(negate(rzmre)) * 0.40 + zscore(negate(ts_std(returns, 10))) * 0.30 + zscore(negate(turnover_rate_f)) * 0.30, industry))"),

    # ── Rzmre + hl_std ──
    ("v34_rzmre_hlstd", "rank(mul(negate(zscore(rzmre)), negate(ts_std(div(sub(high, low), close), 10))))"),

    # ── Rzye delta + intraday_range ──
    ("v34_rzye_range", "rank(mul(negate(ts_delta(rzye, 5)), negate(ts_mean(div(sub(high, low), close), 10))))"),
]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(f"Evaluating {len(EXPRESSIONS)} v34 on {args.pool} h={args.horizon}")
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool, start_date=args.start, end_date=args.end, horizon=args.horizon, use_mock_fallback=True)
    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output_results.append({"name": names[i], "expression": formulas[i], "rank_ic": m.get("rank_ic",0) or 0, "ic_ir": m.get("ic_ir",0) or 0, "sharpe": m.get("sharpe",0) or 0, "turnover": m.get("turnover",1.0) or 1.0, "metric_path": m.get("metric_path","mock")})
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v34_s18_margin_vol_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(), "config": vars(args), "n_factors": len(output_results), "results": output_results}, f, indent=2, ensure_ascii=False)
    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    print(f"\n  Results: pool={args.pool} h={args.horizon}")
    for d in output_results:
        print(f"  {d['name'][:35]:<36s} IC={d['rank_ic']:>+7.4f} IR={d['ic_ir']:>+7.4f} S={d['sharpe']:>+7.4f} {d['metric_path']:<8s}")
    l0_pass = sum(1 for d in output_results if d['metric_path']=="full" and abs(d["rank_ic"])>=0.02)
    print(f"  L0 passed: {l0_pass}/{len(output_results)}  Saved: {out_path}")
if __name__ == "__main__":
    main()
