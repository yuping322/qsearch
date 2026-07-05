#!/usr/bin/env python3
"""
Zhihu Sentiment V3 — Focused sweep for retail investor sentiment factors.

Key changes from V2 ST block:
  1. Removes variants using buy_sm_vol/sell_sm_vol/buy_md_vol/sell_md_vol
     (not cached in data/tushare/moneyflow parquet — only buy_lg/elg available)
  2. Tests both unconditional (contrarian) and conditional (×market regime) hypotheses
  3. Tests both H=5 and H=20 horizons
  4. Focuses on margin sentiment (rzye/rzmre) + large order flow (net_mf_vol/buy_lg/sell_lg)
     + turnover/volume sentiment (turnover_rate_f/volume_ratio)
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/yuping/Downloads/git/qsearch")

OUTPUT_DIR = "/Users/yuping/Downloads/git/qsearch/output/zhihu_sentiment_v3"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════
# Hypothesis A: 无条件逆向情绪 (Unconditional contrarian sentiment)
# ═══════════════════════════════════════

def block_margin_contrarian():
    """Margin-based contrarian: high margin → sell."""
    variants = []
    for w in [3, 5, 10]:
        e = "negate(ts_delta(rzye,%d) / ts_mean(abs(rzye)+1,%d))" % (w, max(w*2, 20))
        variants.append(("A1_margin_accel_w%d" % w, "rank(%s)" % e))
    for w in [5, 10, 20]:
        bl = min(w*2, 60)
        e = "negate(ts_mean(rzye,%d) / ts_mean(rzye,%d) - 1)" % (w, bl)
        variants.append(("A2_margin_growth_w%d" % w, "rank(%s)" % e))
    for w in [5, 10, 20]:
        e = "negate(rzmre / (ts_mean(rzmre,%d)+1))" % w
        variants.append(("A3_margin_buy_surge_w%d" % w, "rank(%s)" % e))
    for w in [5, 10]:
        e = "negate(ts_mean(rzmre,%d) / (ts_mean(rzye,%d)+1))" % (w, w)
        variants.append(("A4_margin_buy_intensity_w%d" % w, "rank(%s)" % e))
    return variants


def block_volume_contrarian():
    """Volume/Turnover contrarian: high turnover/volume → sell."""
    variants = []
    for w1 in [3, 5, 10]:
        for w2 in [10, 20, 30]:
            e = "negate(ts_delta(turnover_rate_f,%d) / ts_mean(turnover_rate_f,%d))" % (w1, w2)
            variants.append(("B1_to_accel_w%d_b%d" % (w1, w2), "rank(%s)" % e))
    for w in [5, 10, 20]:
        e = "negate(volume_ratio / ts_mean(volume_ratio,%d))" % w
        variants.append(("B2_vr_anomaly_w%d" % w, "rank(%s)" % e))
    for w in [5, 10, 20]:
        e = "negate(div(volume, ts_mean(volume,%d)))" % w
        variants.append(("B3_vol_surge_w%d" % w, "rank(%s)" % e))
    return variants


def block_moneyflow_contrarian():
    """Money flow contrarian: net outflow → buy, net inflow → sell."""
    variants = []
    for w in [5, 10]:
        e = "negate(ts_mean(sell_lg_vol,%d) / (ts_mean(buy_lg_vol,%d) + ts_mean(sell_lg_vol,%d) + 1))" % (w, w, w)
        variants.append(("C1_lg_sell_pressure_w%d" % w, "rank(%s)" % e))
    for w in [5, 10]:
        e = "negate(ts_mean(net_mf_amount,%d) / (ts_std(net_mf_amount,%d)+1))" % (w, w)
        variants.append(("C2_net_mf_intensity_w%d" % w, "rank(%s)" % e))
    for w in [5, 10, 20]:
        e = "negate(ts_mean(net_mf_vol,%d))" % w
        variants.append(("C3_net_mf_trend_w%d" % w, "rank(%s)" % e))
    for w in [5, 10]:
        e = "ts_mean(buy_lg_vol,%d) / (ts_mean(buy_lg_vol,%d) + ts_mean(sell_lg_vol,%d) + 1)" % (w, w, w)
        variants.append(("C4_lg_buy_ratio_w%d" % w, "rank(%s)" % e))
    for w in [5, 10]:
        e = "ts_mean(buy_elg_vol,%d) / (ts_mean(buy_elg_vol,%d) + ts_mean(sell_elg_vol,%d) + 1)" % (w, w, w)
        variants.append(("C5_elg_buy_ratio_w%d" % w, "rank(%s)" % e))
    return variants


# ═══════════════════════════════════════
# Hypothesis D: 条件博傻情绪 (Conditional sentiment × market regime)
# ═══════════════════════════════════════

def block_conditional_sentiment():
    """Conditional: sentiment × market regime."""
    variants = []
    for w_margin in [5, 10]:
        for w_ret in [5, 10, 20]:
            e = "zscore(ts_mean(rzye,%d) / ts_mean(rzye,%d) - 1) * zscore(ts_mean(close,%d) / ts_mean(close,%d) - 1)" % (w_margin, max(w_margin*2, 20), w_ret, max(w_ret*2, 40))
            variants.append(("D1_margin_x_ret_w%d_r%d" % (w_margin, w_ret), "rank(%s)" % e))
    for w in [5, 10]:
        e = "zscore(rzmre / (ts_mean(rzmre,%d)+1)) * zscore(ts_delta(close,%d))" % (w, w)
        variants.append(("D2_margin_buy_x_ret_w%d" % w, "rank(%s)" % e))
    for w_to in [3, 5]:
        for w_ret in [5, 10]:
            e = "zscore(ts_delta(turnover_rate_f,%d) / ts_mean(turnover_rate_f,%d)) * zscore(ts_delta(close,%d))" % (w_to, max(w_to*4, 20), w_ret)
            variants.append(("D3_to_x_ret_w%d_r%d" % (w_to, w_ret), "rank(%s)" % e))
    for w in [5, 10]:
        e = "zscore(ts_mean(net_mf_vol,%d)) * zscore(ts_delta(close,%d))" % (w, w)
        variants.append(("D4_netmf_x_ret_w%d" % w, "rank(%s)" % e))
    for w in [5, 10, 20]:
        e = "zscore(div(volume, ts_mean(volume,%d))) * zscore(ts_delta(close,5))" % w
        variants.append(("D5_vol_x_ret_w%d" % w, "rank(%s)" % e))
    return variants


# ═══════════════════════════════════════
# Hypothesis E: 博傻综合模式 (Composite sentiment)
# ═══════════════════════════════════════

def block_composite():
    """Combined sentiment composites."""
    variants = []
    for w in [5, 10]:
        e = "negate(zscore(ts_mean(rzye,%d) / ts_mean(rzye,%d) - 1) + zscore(ts_delta(turnover_rate_f,%d) / ts_mean(turnover_rate_f,%d)))" % (w, max(w*2, 20), max(w//2, 3), max(w*2, 20))
        variants.append(("E1_margin_to_comp_w%d" % w, "rank(%s)" % e))
    for w in [5, 10]:
        e = "negate(zscore(ts_mean(rzye,%d) / ts_mean(rzye,%d) - 1) + zscore(volume_ratio))" % (w, max(w*2, 20))
        variants.append(("E2_margin_vr_comp_w%d" % w, "rank(%s)" % e))
    for w in [5, 10]:
        e = "negate(zscore(ts_mean(rzye,%d) / ts_mean(rzye,%d) - 1) + zscore(ts_delta(turnover_rate_f,%d) / ts_mean(turnover_rate_f,%d)) + zscore(div(volume, ts_mean(volume,%d))))" % (w, max(w*2, 20), max(w//2, 3), max(w*2, 20), max(w*2, 20))
        variants.append(("E3_triple_comp_w%d" % w, "rank(%s)" % e))
    for w in [5, 10]:
        e = "negate(zscore(rzmre / (ts_mean(rzmre,%d)+1)) + zscore(ts_delta(turnover_rate_f,%d) / ts_mean(turnover_rate_f,%d)))" % (w, max(w//2, 3), max(w*2, 20))
        variants.append(("E4_marginbuy_to_comp_w%d" % w, "rank(%s)" % e))
    e = "negate(zscore(ts_mean(net_mf_vol,5)) + zscore(ts_delta(turnover_rate_f,5) / ts_mean(turnover_rate_f,20)))"
    variants.append(("E5_netmf_to_comp", "rank(%s)" % e))
    for w in [5, 10]:
        e = "negate(zscore(ts_mean(sell_lg_vol,%d) - ts_mean(buy_lg_vol,%d)) + zscore(ts_delta(turnover_rate_f,%d) / ts_mean(turnover_rate_f,%d)))" % (w, w, max(w//2, 3), max(w*3, 20))
        variants.append(("E6_lgsell_to_comp_w%d" % w, "rank(%s)" % e))
    for v in [5, 10]:
        for m in [5, 10]:
            e = "div(volume, ts_mean(volume,%d)) * negate(zscore(ts_delta(close,%d)))" % (v, m)
            variants.append(("E7_crash_vol_v%d_m%d" % (v, m), "rank(%s)" % e))
    return variants


# ═══════════════════════════════════════
# Hypothesis F: 情绪与动量博弈 (Sentiment × momentum)
# ═══════════════════════════════════════

def block_interaction():
    """Interaction between sentiment and momentum."""
    variants = []
    for w in [5, 10]:
        e = "zscore(ts_delta(close,5)) * negate(zscore(ts_mean(rzye,%d) / ts_mean(rzye,%d) - 1))" % (w, max(w*2, 20))
        variants.append(("F1_price_x_negmargin_w%d" % w, "rank(%s)" % e))
    for w_to in [5, 10]:
        e = "zscore(ts_delta(close,5)) * negate(zscore(ts_delta(turnover_rate_f,%d) / ts_mean(turnover_rate_f,%d)))" % (w_to, max(w_to*2, 20))
        variants.append(("F2_price_x_negto_w%d" % w_to, "rank(%s)" % e))
    for w in [5, 10, 20]:
        e = "negate(ts_mean(net_mf_amount,%d))" % w
        variants.append(("F3_smart_distribution_w%d" % w, "rank(%s)" % e))
    e = "zscore(ts_delta(close,5)) * zscore(negate(ts_mean(rzye,5) / ts_mean(rzye,20) - 1)) * zscore(negate(ts_delta(turnover_rate_f,5) / ts_mean(turnover_rate_f,30)))"
    variants.append(("F4_buy_quietly", "rank(%s)" % e))
    return variants


# ═══════════════════════════════════════
# Runner
# ═══════════════════════════════════════

def run_pool(pool, h, variants, mode_name):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    if not variants:
        return []

    print(f"  [{mode_name}] {pool} h={h}  n={len(variants)}")
    t0 = time.time()
    try:
        dp = DataProvider()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=h, use_mock_fallback=False)
    except Exception as e:
        print(f"  DataProvider failed: {e}, falling back to mock")
        ev = Evaluator(use_mock_fallback=True)

    names = [n for n, e in variants]
    formulas = [e for n, e in variants]
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=h, max_workers=8)
    elapsed = time.time() - t0

    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": float(m.get("rank_ic", 0) or 0),
            "ic_ir": float(m.get("ic_ir", 0) or 0),
            "sharpe": float(m.get("sharpe", 0) or 0),
            "turnover": float(m.get("turnover", 0) or 0),
            "metric_path": m.get("metric_path", "mock" if ev.use_mock_fallback else "full"),
        })

    outfile = os.path.join(OUTPUT_DIR, f"{mode_name}_{pool}_h{h}.json")
    with open(outfile, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": {"pool": pool, "horizon": h, "mode": mode_name, "n": len(variants)},
            "results": output,
        }, f, indent=2)

    elapsed = time.time() - t0
    print(f"  [{mode_name}] {pool} h={h} done: {len(output)} results in {elapsed:.1f}s")
    for r in sorted(output, key=lambda x: -abs(x['rank_ic'])):
        ic_s = f"+{r['rank_ic']:.4f}" if r['rank_ic'] > 0 else f"{r['rank_ic']:.4f}"
        ir_s = f"+{r['ic_ir']:.4f}" if r['ic_ir'] > 0 else f"{r['ic_ir']:.4f}"
        print(f"    {r['name']:35s} IC={ic_s} IR={ir_s} TO={r['turnover']:.4f}")

    return output


def main():
    print(f"=== Zhihu Sentiment V3 — {datetime.now().isoformat()} ===")
    print(f"Data loads from qsearch DataProvider + Tushare cache\n")

    all_variants = []

    v = block_margin_contrarian()
    print(f"  A_margin_contrarian: {len(v)} variants")
    all_variants.append(("A_margin_contrarian", v))

    v = block_volume_contrarian()
    print(f"  B_volume_contrarian: {len(v)} variants")
    all_variants.append(("B_volume_contrarian", v))

    v = block_moneyflow_contrarian()
    print(f"  C_moneyflow_contrarian: {len(v)} variants")
    all_variants.append(("C_moneyflow_contrarian", v))

    v = block_conditional_sentiment()
    print(f"  D_conditional_sentiment: {len(v)} variants")
    all_variants.append(("D_conditional_sentiment", v))

    v = block_composite()
    print(f"  E_composite: {len(v)} variants")
    all_variants.append(("E_composite", v))

    v = block_interaction()
    print(f"  F_interaction: {len(v)} variants")
    all_variants.append(("F_interaction", v))

    total_variants = sum(len(v) for _, v in all_variants)
    print(f"\n  Total: {total_variants} variants\n")

    for mode_name, variants in all_variants:
        for h in [5, 20]:
            run_pool("csi2000", h, variants, mode_name)

    print("\n\n" + "=" * 70)
    print("SUMMARY: Top 10 factors by |IC| across all blocks & horizons")
    print("=" * 70)
    all_results = []
    for fname in sorted(os.listdir(OUTPUT_DIR)):
        if not fname.endswith(".json"):
            continue
        fp = os.path.join(OUTPUT_DIR, fname)
        with open(fp) as f:
            data = json.load(f)
        for r in data["results"]:
            r["_file"] = fname
            all_results.append(r)
    top = sorted(all_results, key=lambda x: -abs(x["rank_ic"]))[:10]
    for r in top:
        ic_s = f"+{r['rank_ic']:.4f}" if r['rank_ic'] > 0 else f"{r['rank_ic']:.4f}"
        print(f"  {r['name']:35s} IC={ic_s} IR={r['ic_ir']:.4f} TO={r['turnover']:.4f} ({r['_file']})")

    print(f"\nDone! Output in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
