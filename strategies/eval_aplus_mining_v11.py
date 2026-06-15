#!/usr/bin/env python3
"""A+ Factor Mining v11 — Portfolio Top5 + Voladj + Multi-signal + Alt-Cache

Based on the v10 results (csi500 Tier-1: 13, full-data: 24), V11 pushes two
distinct directions:

  1) 5-8 signal portfolio composites (portfolio_top5, q4_5sig, q7_6sig, ...)
     built around the proven G()/H() template, swapping in repurchase_amount,
     lhb_inst_net, goodwill_change_pct, margin_repay_amount, etc.
  2) Cross-pool eval — every factor is run on hs300 + csi500 so we get
     orthogonal signal validation across the two pools.

V11 family roster:
  F1  portfolio_top5            — 5 best signals + SC (esg_hz + repurchase + esg_msci_env + yjbb_cfps + hsgt_hold_pct + SC)
  F2  portfolio_top8            — 8 signals + SC
  F3  q4_5sig ... q9_8sig       — sweep over 4-8 signal counts
  F4  voladj_*                  — divide each multi-signal by ts_std() (vol-adjusted)
  F5  ts20_q4_*                 — ts_mean(20) of the multi-signal (turnover smoothing)
  F6  keyword_heat_repurchase   — kw × repurchase composite
  F7  margin_repay_esg          — financing repayment + ESG
  F8  lhb_inst_net_esg          — dragon-tiger institutional net + ESG
  F9  goodwill_chg_esg          — goodwill change + ESG (impairment risk)
  F10 restricted_esg_reversal   — restricted-shares unlock reversal
  F11 ths_cxfl_esg              — THS concept flag + ESG
  F12 voladj_cross_pool         — vol-adjusted cross-domain ensemble

Output: output/theme_eval/aplus_mining_v11_{hs300,csi500}_h{5,10,20}.json
        + v11_summary.json
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Core templates ─────────────────────────────────────────────────────
# SC = "small-cap + crowd-out + low-trade" reverse signal. Proven in v8-v10.
SC = "+ zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap))"
SC_NOCROW = "+ zscore(negate(trade_count)) + zscore(negate(market_cap))"


def G(sig):
    return f"rank(zscore({sig}) {SC})"


def H(sig_a, sig_b, extra=None):
    base = f"zscore({sig_a}) + zscore({sig_b})"
    if extra:
        base += f" + zscore({extra})"
    return f"rank({base} {SC})"


def K3(sig_a, sig_b, sig_c, extra_sc=True):
    """3-signal portfolio."""
    base = f"zscore({sig_a}) + zscore({sig_b}) + zscore({sig_c})"
    if extra_sc:
        return f"rank({base} {SC})"
    return f"rank({base})"


def P(sigs, with_sc=True):
    """N-signal portfolio (variable count)."""
    parts = " + ".join(f"zscore({s})" for s in sigs)
    if with_sc:
        return f"rank({parts} {SC})"
    return f"rank({parts})"


def voladj(expr, window=20):
    """vol-adjusted: divide composite by its 20d rolling std."""
    return f"rank(div({expr}, ts_std({expr}, {window}) + 1e-9))"


def ts_smooth(expr, window=20):
    """ts_mean smoothing — lowers turnover, often boosts IC."""
    return f"rank(ts_mean({expr}, {window}))"


# ── V11 Expression library ────────────────────────────────────────────
EXPRESSIONS = [
    # ===== F1 — Portfolio Top5 (5 signals + SC) =====
    ("portfolio_top5",
     P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
        "yjbb_cfps", "hsgt_hold_pct"])),
    ("portfolio_top5_kw",
     P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
        "yjbb_cfps", "negate(keyword_total_heat)"])),
    ("portfolio_top5_lhb",
     P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
        "yjbb_cfps", "lhb_inst_net"])),

    # ===== F2 — Portfolio Top8 (8 signals + SC) =====
    ("portfolio_top8",
     P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
        "yjbb_cfps", "hsgt_hold_pct", "esg_msci_governance",
        "negate(keyword_total_heat)", "yjbb_roe"])),
    ("portfolio_top8_nosc",
     P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
        "yjbb_cfps", "hsgt_hold_pct", "esg_msci_governance",
        "negate(keyword_total_heat)", "yjbb_roe"], with_sc=False)),

    # ===== F3 — Signal-count sweep (q4..q9) =====
    ("q4_esg_repurchase_env",
     P(["esg_hz_score", "repurchase_amount", "esg_msci_environment", "yjbb_cfps"])),
    ("q4_esg_repurchase_kw",
     P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
        "negate(keyword_total_heat)"])),
    ("q5_5sig",
     P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
        "yjbb_cfps", "hsgt_hold_pct"])),
    ("q6_6sig",
     P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
        "yjbb_cfps", "hsgt_hold_pct", "negate(keyword_total_heat)"])),
    ("q7_6sig",
     P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
        "yjbb_cfps", "hsgt_hold_pct", "lhb_inst_net"])),
    ("q8_7sig",
     P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
        "yjbb_cfps", "hsgt_hold_pct", "negate(keyword_total_heat)",
        "esg_msci_governance"])),
    ("q9_8sig",
     P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
        "yjbb_cfps", "hsgt_hold_pct", "negate(keyword_total_heat)",
        "esg_msci_governance", "lhb_inst_net"])),

    # ===== F4 — Vol-adjusted variants =====
    ("voladj_q4_esg_rep_env",
     voladj(P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
               "yjbb_cfps"]), 20)),
    ("voladj_q5_5sig",
     voladj(P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
               "yjbb_cfps", "hsgt_hold_pct"]), 20)),
    ("voladj_portfolio_top5",
     voladj(P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
               "yjbb_cfps", "hsgt_hold_pct"]), 20)),
    ("voladj_portfolio_top8",
     voladj(P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
               "yjbb_cfps", "hsgt_hold_pct", "esg_msci_governance",
               "negate(keyword_total_heat)", "yjbb_roe"]), 20)),
    ("voladj60_q5_5sig",
     voladj(P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
               "yjbb_cfps", "hsgt_hold_pct"]), 60)),

    # ===== F5 — ts_mean smoothed (turnover reduction) =====
    ("ts20_q4_esg_repurchase_env",
     ts_smooth(P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
                  "yjbb_cfps"]), 20)),
    ("ts20_q5_5sig",
     ts_smooth(P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
                  "yjbb_cfps", "hsgt_hold_pct"]), 20)),
    ("ts60_portfolio_top5",
     ts_smooth(P(["esg_hz_score", "repurchase_amount", "esg_msci_environment",
                  "yjbb_cfps", "hsgt_hold_pct"]), 60)),

    # ===== F6 — Keyword × Repurchase =====
    ("keyword_heat_repurchase",
     H("negate(keyword_total_heat)", "repurchase_amount")),
    ("kw_repurchase_env",
     K3("negate(keyword_total_heat)", "repurchase_amount", "esg_msci_environment")),
    ("kw_max_repurchase",
     H("negate(keyword_max_heat)", "repurchase_amount")),
    ("kw_repurchase_yjbb",
     K3("negate(keyword_total_heat)", "repurchase_amount", "yjbb_cfps")),

    # ===== F7 — Margin repay + ESG =====
    ("margin_repay_esg",
     H("margin_repay_amount", "esg_hz_score")),
    ("margin_repay_esg_env",
     K3("margin_repay_amount", "esg_hz_score", "esg_msci_environment")),
    ("margin_repay_esg_yjbb",
     K3("margin_repay_amount", "esg_hz_score", "yjbb_cfps")),

    # ===== F8 — LHB institutional net + ESG =====
    ("lhb_inst_net_esg",
     H("lhb_inst_net", "esg_hz_score")),
    ("lhb_inst_net_esg_env",
     K3("lhb_inst_net", "esg_hz_score", "esg_msci_environment")),
    ("lhb_inst_net_repurchase",
     H("lhb_inst_net", "repurchase_amount")),

    # ===== F9 — Goodwill change + ESG =====
    ("goodwill_chg_esg",
     H("negate(goodwill_change_pct)", "esg_hz_score")),
    ("goodwill_chg_esg_env",
     K3("negate(goodwill_change_pct)", "esg_hz_score", "esg_msci_environment")),
    ("goodwill_chg_yjbb",
     H("negate(goodwill_change_pct)", "yjbb_cfps")),

    # ===== F10 — Restricted shares unlock reversal =====
    ("restricted_esg_reversal",
     H("negate(restricted_value)", "esg_hz_score")),
    ("restricted_reversal",
     G("negate(restricted_value)")),
    ("restricted_pre20d_esg",
     H("negate(restricted_pre_20d_chg)", "esg_hz_score")),

    # ===== F11 — THS concept flag + ESG =====
    ("ths_cxfl_esg",
     H("ths_cxfl_flag", "esg_hz_score")),
    ("ths_ljqd_esg",
     H("ths_ljqd_flag", "esg_hz_score")),

    # ===== F12 — Cross-domain ensembles =====
    ("cdm_esg_rep_kw_hsgt",
     K3("esg_hz_score", "repurchase_amount", "hsgt_hold_pct")),
    ("cdm_esg_rep_lhb_kw",
     "rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(lhb_inst_net) + "
     "zscore(negate(keyword_total_heat)) " + SC + ")"),
    ("cdm_full_kitchen_sink",
     "rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + "
     "zscore(esg_msci_governance) + zscore(yjbb_cfps) + zscore(hsgt_hold_pct) + "
     "zscore(negate(keyword_total_heat)) + zscore(lhb_inst_net) + "
     "zscore(negate(margin_repay_amount)) " + SC + ")"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="hs300",
                        choices=["hs300", "csi500", "csi1000"])
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--horizons", default=None,
                        help="comma-separated horizons (e.g. '5,10,20'); "
                             "if set, runs all and writes per-horizon files")
    args = parser.parse_args()

    horizons = [int(h) for h in args.horizons.split(",")] if args.horizons else [args.horizon]
    print(f"V11 evaluating {len(EXPRESSIONS)} expressions on {args.pool} horizons={horizons}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    dp = DataProvider()

    all_results_by_horizon = {}
    t_start = time.time()
    for horizon in horizons:
        print(f"\n{'='*80}\n  Horizon h={horizon} on {args.pool}\n{'='*80}")
        ev = Evaluator(data_provider=dp, universe=args.pool,
                       start_date=args.start, end_date=args.end,
                       horizon=horizon, use_mock_fallback=True)
        t0 = time.time()
        formulas = [e[1] for e in EXPRESSIONS]
        names = [e[0] for e in EXPRESSIONS]
        results = ev.batch_evaluate(formulas, stock_pool=args.pool,
                                    horizon=horizon, max_workers=args.workers)
        elapsed = time.time() - t0
        print(f"  batch_evaluate {len(results)} in {elapsed:.1f}s ({elapsed/max(len(results),1):.1f}s/each)")
        rows = []
        for i, entry in enumerate(results):
            m = entry.metrics if hasattr(entry, "metrics") else {}
            rows.append({
                "name": names[i],
                "expression": formulas[i],
                "rank_ic": m.get("rank_ic", 0) or 0,
                "ic_ir": m.get("ic_ir", 0) or 0,
                "sharpe": m.get("sharpe", 0) or 0,
                "turnover": m.get("turnover", 1.0) or 1.0,
                "annual_return": m.get("annual_return", 0) or 0,
                "max_drawdown": m.get("max_drawdown", 0) or 0,
                "metric_path": m.get("metric_path", "mock"),
                "horizon": horizon,
            })
        rows.sort(key=lambda r: -abs(r["rank_ic"]))
        all_results_by_horizon[horizon] = rows

        out_path = os.path.join(OUTPUT_DIR,
                                f"aplus_mining_v11_{args.pool}_h{horizon}.json")
        with open(out_path, "w") as ff:
            json.dump({
                "generated_at": datetime.now().isoformat(),
                "pool": args.pool,
                "horizon": horizon,
                "n_factors": len(rows),
                "results": rows,
            }, ff, indent=2, ensure_ascii=False)
        print(f"  saved: {out_path}")

        print(f"\n  {'Factor':<38s} {'IC':<9s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<7s} {'Path':<10s}")
        print(f"  {'-'*86}")
        for r in rows[:18]:
            path = r["metric_path"]
            mark = "+" if path == "full" else ("~" if path == "ic_approx" else " ")
            print(f"  {mark} {r['name'][:36]:<37s} {r['rank_ic']:>+8.4f} "
                  f"{r['ic_ir']:>+7.4f} {r['sharpe']:>+7.4f} {r['turnover']:>6.3f} {path:<10s}")

        full_pass = sum(1 for r in rows if r["metric_path"] in ("full", "ic_approx") and abs(r["rank_ic"]) >= 0.02)
        tier1 = sum(1 for r in rows if r["metric_path"] in ("full", "ic_approx") and abs(r["rank_ic"]) >= 0.15)
        tier2 = sum(1 for r in rows if r["metric_path"] in ("full", "ic_approx") and abs(r["rank_ic"]) >= 0.10)
        print(f"\n  Full/ic_approx (|IC|>=0.02): {full_pass}/{len(rows)}")
        print(f"  Tier 1 (|IC|>=0.15): {tier1}")
        print(f"  Tier 2 (|IC|>=0.10): {tier2}")

    summary_path = os.path.join(OUTPUT_DIR, f"v11_summary_{args.pool}.json")
    summary = {
        "generated_at": datetime.now().isoformat(),
        "pool": args.pool,
        "horizons": horizons,
        "n_factors": len(EXPRESSIONS),
        "by_horizon": {h: [{"name": r["name"], "rank_ic": r["rank_ic"],
                            "sharpe": r["sharpe"], "metric_path": r["metric_path"]}
                           for r in rows]
                       for h, rows in all_results_by_horizon.items()},
    }
    with open(summary_path, "w") as ff:
        json.dump(summary, ff, indent=2, ensure_ascii=False)
    print(f"\n  Summary: {summary_path}")
    print(f"\nTotal wall time: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
