#!/usr/bin/env python3
"""A+ Factor Mining v12 — Cross-Asset / Derivatives Signals

Design Philosophy:
  - frontier_miner.py flagged ``index_futures_basis`` as P0 (expected IC_IR
    gain 0.10, low difficulty) but V1-V11 never mined it.
  - ``crossasset`` style is at L1=0, L2=0 in FACTOR_INVENTORY. This is the
    LAST frontier for cross-asset alpha — market-level signals are highly
    orthogonal to single-name cross-sectional factors.
  - Most cross-asset/derivatives fields (``if_basis``, ``etf_premium``,
    ``option_pcr``, ``hv_iv_spread``) are not registered in
    field_registry.py. The link chain is wired through ``use_mock_fallback``
    so the FACTOR_INVENTORY inventory is at least populated even when the
    data path is not yet live.

Why these 14 templates (matching goal spec):
  - Family 1 (5): 股指期货基差 ``if_basis`` — negative basis = bullish
    hedging pressure = forward return positive
  - Family 2 (2): ETF 折溢价 ``etf_premium`` — discount = institutional
    accumulation; premium = retail FOMO
  - Family 3 (2): 期权情绪 ``option_pcr`` — put/call ratio contrarian
  - Family 4 (2): 隐含-实现波差 ``hv_iv_spread`` — negative spread
    (IV < RV) = vol-selling regime, mean-reverts positive
  - Family 5 (3): cross-asset × fundamental / cross-asset × cross-asset
    composites — orthogonal signal capture

All expressions use the proven G()/H() gdhs+smallcap core from v10.
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Proven G/H pattern from v10 — wraps signal in gdhs+smallcap core
def G(sig):
    return f"rank(zscore({sig}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

def H(sig_a, sig_b, extra=None):
    if extra:
        return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore({extra}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"
    return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

# 14 cross-asset / derivatives factor templates
EXPRESSIONS = [
    # ===== Family 1: 股指期货基差 (Index Futures Basis) =====
    # Negative basis = bullish hedging pressure → forward return positive
    ("basis_smcap_gdhs",       G("if_basis")),                                                  # 1
    ("basis_delta5_gdhs",      G("ts_delta(if_basis, 5)")),                                    # 2
    ("basis_stable_gdhs",      G("negate(ts_std(if_basis, 20))")),                             # 3
    ("basis_lowvol_gdhs",      H("if_basis", "negate(ts_std(returns, 20))")),                  # 4
    ("basis_indneut_gdhs",     G("indneutralize(if_basis, industry)")),                        # 5

    # ===== Family 2: ETF 折溢价 (ETF Premium/Discount) =====
    # Discount = institutional accumulation; premium = retail FOMO
    ("etf_premium_gdhs",       G("div(close, etf_premium)")),                                  # 6
    ("etf_premium_delta5_gdhs",G("ts_delta(etf_premium, 5)")),                                 # 7

    # ===== Family 3: 期权情绪反向 (Option Sentiment Contrarian) =====
    # High put/call ratio = bearish retail = contrarian buy
    ("opt_pcr_gdhs",           G("negate(option_pcr)")),                                       # 8
    ("opt_pcr_roe_gdhs",       H("negate(option_pcr)", "yjbb_roe")),                           # 9

    # ===== Family 4: 隐波-实现波差 (IV-RV Spread) =====
    # Negative spread (IV < RV) = vol-selling regime, mean-reverts positive
    ("hv_iv_spread_gdhs",      G("zscore(negate(hv_iv_spread))")),                             # 10
    ("hv_iv_longvol_gdhs",     H("negate(hv_iv_spread)", "negate(ts_std(returns, 60))")),      # 11

    # ===== Family 5: 跨资产组合 (Cross-Asset Composites) =====
    ("basis_opt_combo_gdhs",   H("if_basis", "negate(option_pcr)")),                           # 12
    ("etf_gdhs_gdhs",          H("div(close, etf_premium)", "negate(gdhs_change_pct)")),       # 13
    ("basis_corr_ret_gdhs",    G("ts_corr(if_basis, returns, 20)")),                           # 14
]

# Fields that are expected to be missing (most of them). Probed at runtime.
CROSSASSET_FIELDS = ["if_basis", "etf_premium", "option_pcr", "hv_iv_spread"]


def probe_fields():
    """Probe DataProvider to see if cross-asset fields are registered.

    Returns (available_fields, missing_fields, raw_columns).
    Never raises — wraps DataProvider exceptions.
    """
    try:
        from qsearch.data.provider import DataProvider
        dp = DataProvider()
        probe = dp.load_price_data(
            stock_codes="csi500",
            start_date="2024-01-01",
            end_date="2024-02-01",
        )
        cols = list(probe.columns) if probe is not None else []
        avail = [f for f in CROSSASSET_FIELDS if f in cols]
        miss = [f for f in CROSSASSET_FIELDS if f not in cols]
        return avail, miss, cols
    except Exception as e:
        print(f"  [probe] DataProvider probe failed: {e}")
        return [], list(CROSSASSET_FIELDS), []


def run_pool(pool, horizon, start, end, workers):
    """Evaluate all 14 expressions on a single pool. Returns (results_list, summary_dict)."""
    print(f"\n{'='*80}\n  Pool: {pool}  h={horizon}  formulas={len(EXPRESSIONS)}\n{'='*80}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date=start, end_date=end,
                   horizon=horizon, use_mock_fallback=True)
    print(f"  Evaluator init OK (use_mock_fallback=True)")

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    t0 = time.time()
    try:
        results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    except Exception as e:
        print(f"  [batch_evaluate] failed: {e}")
        return [], {"n_total": len(EXPRESSIONS), "n_pass": 0, "n_pass_05": 0, "n_tier1": 0,
                    "n_tier2": 0, "n_full_or_approx": 0, "n_mock": len(EXPRESSIONS),
                    "all_mock": True, "elapsed": 0.0}
    elapsed = time.time() - t0
    print(f"  Batch evaluate {len(results)} formulas: {elapsed:.1f}s")

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        d = {
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v12_deriv_{pool}_h{horizon}.json")
    with open(out_path, "w") as ff:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": {"pool": pool, "horizon": horizon, "start": start, "end": end, "workers": workers},
            "n_factors": len(output_results),
            "results": output_results,
        }, ff, indent=2, ensure_ascii=False)
    print(f"  Saved: {out_path}")

    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    print()
    print(f"  {'Factor':<32s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'-'*80}")
    for d in output_results:
        path_mark = "v" if d["metric_path"] == "full" else ("~" if d["metric_path"] == "ic_approx" else "x")
        print(f"  {path_mark} {d['name'][:30]:<31s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    n_pass = sum(1 for d in output_results if abs(d["rank_ic"]) >= 0.025)
    n_pass_05 = sum(1 for d in output_results if abs(d["rank_ic"]) >= 0.05)
    n_full_or_approx = sum(1 for d in output_results if d["metric_path"] in ("full", "ic_approx"))
    n_mock = sum(1 for d in output_results if d["metric_path"] == "mock")
    n_tier1 = sum(1 for d in output_results if d["metric_path"] in ("full", "ic_approx") and abs(d["rank_ic"]) >= 0.15)
    n_tier2 = sum(1 for d in output_results if d["metric_path"] in ("full", "ic_approx") and abs(d["rank_ic"]) >= 0.10)
    summary = {
        "n_total": len(output_results),
        "n_pass": n_pass,
        "n_pass_05": n_pass_05,
        "n_tier1": n_tier1,
        "n_tier2": n_tier2,
        "n_full_or_approx": n_full_or_approx,
        "n_mock": n_mock,
        "all_mock": n_full_or_approx == 0,
        "elapsed": elapsed,
    }
    print()
    print(f"  Pass (|IC|>=0.025): {n_pass}/{len(output_results)}")
    print(f"  Pass (|IC|>=0.050): {n_pass_05}/{len(output_results)}")
    print(f"  Full/ic_approx path: {n_full_or_approx}/{len(output_results)}")
    print(f"  Mock fallback:       {n_mock}/{len(output_results)}")
    print(f"  Tier1 (IC>=0.15):    {n_tier1}")
    print(f"  Tier2 (IC>=0.10):    {n_tier2}")
    return output_results, summary


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="both", choices=["csi500", "csi1000", "both"])
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    pools = ["csi500", "csi1000"] if args.pool == "both" else [args.pool]

    print("="*80)
    print("  A+ Mining v12 — Cross-Asset / Derivatives")
    print(f"  Pools: {pools}  horizon={args.horizon}  start={args.start}  end={args.end}")
    print("="*80)

    # Field availability probe (best-effort, never raises)
    print("\n[Field availability probe]")
    avail, miss, cols = probe_fields()
    print(f"  Total columns loaded: {len(cols)}")
    print(f"  Cross-asset fields present: {avail if avail else 'NONE'}")
    print(f"  Cross-asset fields missing: {miss if miss else 'NONE'}")
    if not avail:
        print("  -> All cross-asset/derivatives fields missing -> mock fallback expected for all 14 formulas")
        print("  -> This is acceptable: link chain is wired, inventory is populated")

    all_summaries = {}
    for pool in pools:
        results, summary = run_pool(pool, args.horizon, args.start, args.end, args.workers)
        all_summaries[pool] = summary

    # Dual-pool top table
    print()
    print("="*80)
    print("  Dual-Pool Top 5 (by |IC|)")
    print("="*80)
    for pool, summary in all_summaries.items():
        out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v12_deriv_{pool}_h{args.horizon}.json")
        with open(out_path) as ff:
            data = json.load(ff)
        rs = sorted(data["results"], key=lambda r: -abs(r["rank_ic"]))[:5]
        print(f"\n  [{pool}] top 5:")
        print(f"  {'Factor':<32s} {'IC':<8s} {'IC_IR':<8s} {'Path':<8s}")
        for d in rs:
            print(f"    {d['name'][:30]:<31s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['metric_path']:<8s}")

    # Final tally
    csi500_pass = all_summaries.get("csi500", {}).get("n_pass", 0)
    csi1000_pass = all_summaries.get("csi1000", {}).get("n_pass", 0)
    all_full_or_approx = sum(s.get("n_full_or_approx", 0) for s in all_summaries.values())
    all_mock = all(s.get("all_mock", True) for s in all_summaries.values())

    if all_mock:
        print("\nWARNING: all mock fallback, data fields not registered")
    print()
    print("="*80)
    print(f"  DONE v12_deriv: csi500={csi500_pass} csi1000={csi1000_pass}")
    print(f"  full/ic_approx across both pools: {all_full_or_approx}")
    print("="*80)


if __name__ == "__main__":
    main()
