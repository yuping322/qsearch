#!/usr/bin/env python3
"""A+ Factor Mining v31 — Multi-factor enhanced composites"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # ── v30 best combos, weighted by IC IR ──
    ("v31_triple_zscore_enh", "rank(zscore(negate(buy_lg_amount)) * 0.35 + zscore(negate(pb)) * 0.25 + zscore(negate(ts_corr(volume, close, 10))) * 0.25 + zscore(negate(ts_std(returns, 10))) * 0.15)"),
    ("v31_lowturn_pb_pe", "rank(zscore(negate(turnover_rate_f)) * 0.40 + zscore(negate(pb)) * 0.30 + zscore(negate(pe)) * 0.20 + zscore(negate(circ_mv)) * 0.10)"),
    ("v31_quant_alpha", "rank(zscore(negate(buy_lg_amount)) * 0.20 + zscore(negate(pb)) * 0.20 + zscore(negate(turnover_rate_f)) * 0.20 + zscore(negate(ts_corr(volume, close, 10))) * 0.20 + zscore(ts_mean(returns, 10)) * 0.10 + zscore(negate(ts_std(returns, 10))) * 0.10)"),

    # ── Buy-large + value + lowvol orthogonalized ──
    ("v31_buylg_val_lowvol", "rank(zscore(negate(buy_lg_amount)) * 0.30 + zscore(negate(pb)) * 0.25 + zscore(negate(ts_std(returns, 10))) * 0.25 + zscore(negate(turnover_rate_f)) * 0.20)"),

    # ── Low-turn + lowvol + value (triple defense) ──
    ("v31_defense_triple", "rank(zscore(negate(turnover_rate_f)) * 0.35 + zscore(negate(ts_std(returns, 10))) * 0.35 + zscore(negate(pb)) * 0.30)"),

    # ── Momentum + reversal composite ──
    ("v31_mom_rev_val", "rank(zscore(ts_mean(returns, 10)) * 0.30 + zscore(negate(ts_mean(returns, 5))) * 0.25 + zscore(negate(pb)) * 0.25 + zscore(negate(buy_lg_amount)) * 0.20)"),

    # ── Industry-neutral value + lowvol ──
    ("v31_ind_val_lowvol", "rank(group_zscore(zscore(negate(pb)) * 0.40 + zscore(negate(ts_std(returns, 10))) * 0.30 + zscore(negate(turnover_rate_f)) * 0.30, industry))"),

    # ── Vol-cov + value + lowturn ──
    ("v31_cov_val_turn", "rank(zscore(negate(ts_corr(volume, close, 10))) * 0.35 + zscore(negate(pb)) * 0.30 + zscore(negate(turnover_rate_f)) * 0.35)"),

    # ── MF delta + limit quality composite ──
    ("v31_mf_limit_combo", "rank(zscore(negate(buy_lg_amount)) * 0.25 + zscore(net_mf_vol) * 0.25 + zscore(ts_mean(limit_status, 5)) * 0.25 + zscore(negate(circ_mv)) * 0.25)"),

    # ── Rzye + lowvol + value (margin-value combo) ──
    ("v31_rzmre_val_lowvol", "rank(zscore(negate(rzmre)) * 0.40 + zscore(negate(pb)) * 0.30 + zscore(negate(ts_std(returns, 10))) * 0.30)"),

    # ── Sharpe-enhanced value ──
    ("v31_sharpe_val", "rank(mul(div(ts_mean(returns, 10), ts_std(returns, 10)), zscore(negate(pb))))"),

    # ── Cross-sectional reversal ──
    ("v31_cs_rev_buylg", "rank(mul(zscore(negate(ts_mean(returns, 5))), zscore(negate(buy_lg_amount))))"),

    # ── Decay-enhanced lowturn ──
    ("v31_decay_lowturn", "rank(mul(decay_linear(negate(turnover_rate_f), 10), zscore(negate(ts_corr(volume, close, 10)))))"),

    # ── EMA-value composite ──
    ("v31_ema_val", "rank(zscore(ema(negate(pb), 10)) * 0.40 + zscore(ema(negate(turnover_rate_f), 10)) * 0.30 + zscore(ema(negate(buy_lg_amount), 10)) * 0.30)"),

    # ── Consensus lowvol + value ──
    ("v31_consensus_val", "rank(zscore(negate(ts_std(returns, 10))) * 0.35 + zscore(negate(ts_corr(volume, close, 10))) * 0.25 + zscore(negate(pb)) * 0.25 + zscore(negate(turnover_rate_f)) * 0.15)"),

    # ── Range + value smallcap ──
    ("v31_range_val_small", "rank(zscore(negate(ts_mean(div(sub(high, low), close), 10))) * 0.35 + zscore(negate(pb)) * 0.30 + zscore(negate(circ_mv)) * 0.35)"),

    # ── Triple zscore + industry ──
    ("v31_triple_ind", "rank(group_zscore(zscore(negate(buy_lg_amount)) + zscore(negate(pb)) + zscore(negate(ts_corr(volume, close, 10))), industry))"),

    # ── Lowturn_lowvol_mul ──
    ("v31_turnvol_mul", "rank(mul(negate(turnover_rate_f), negate(ts_std(returns, 10))))"),

    # ── MF quiet accumulation (sell side) ──
    ("v31_mf_quiet_build", "rank(zscore(negate(sell_lg_vol)) * 0.50 + zscore(negate(turnover_rate_f)) * 0.50)"),

    # ── Limit + lowvol alpha ──
    ("v31_limit_alpha", "rank(mul(ts_mean(limit_status, 5), mul(negate(ts_std(returns, 10)), negate(circ_mv))))"),

    # ── All-in-one composite ──
    ("v31_master_composite", "rank(zscore(negate(buy_lg_amount)) * 0.15 + zscore(negate(pb)) * 0.15 + zscore(negate(turnover_rate_f)) * 0.15 + zscore(negate(ts_corr(volume, close, 10))) * 0.10 + zscore(negate(ts_std(returns, 10))) * 0.10 + zscore(negate(circ_mv)) * 0.10 + zscore(ts_mean(returns, 10)) * 0.10 + zscore(negate(ts_mean(returns, 5))) * 0.10 + zscore(net_mf_vol) * 0.05)"),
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
    print(f"Evaluating {len(EXPRESSIONS)} v31 on {args.pool} h={args.horizon}")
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
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v31_s15_multifactor_enhanced_{args.pool}_h{args.horizon}.json")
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
