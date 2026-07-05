#!/usr/bin/env python3
"""
Cross-pool validation for V3 sentiment (散户博傻情绪) factors.

Evaluates top V3 sentiment expressions on CSI500, CSI1000, HS300
at H=5 and H=20 to confirm the margin contrarian signal is pool-agnostic.

Usage:
    python strategies/zhihu_sentiment_crosspool.py
"""
import sys, os, json, time, warnings
from datetime import datetime
from collections import OrderedDict

warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/yuping/Downloads/git/qsearch")

OUTPUT_DIR = "/Users/yuping/Downloads/git/qsearch/output/zhihu_sentiment_v3"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════
# Top sentiment expressions from V3 CSI2000 sweep (rank_ic ≥ 0.07)
# ═══════════════════════════════════════════════════════════════════

BEST_SENTIMENT_EXPRESSIONS = OrderedDict([
    # === A: Margin Contrarian ===
    ("A4_margin_buy_intensity_w5",
     "rank(negate(ts_mean(rzmre,5) / (ts_mean(rzye,5)+1)))"),
    ("A4_margin_buy_intensity_w10",
     "rank(negate(ts_mean(rzmre,10) / (ts_mean(rzye,10)+1)))"),
    ("A2_margin_growth_w10",
     "rank(negate(ts_mean(rzye,10) / ts_mean(rzye,20) - 1))"),
    ("A2_margin_growth_w5",
     "rank(negate(ts_mean(rzye,5) / ts_mean(rzye,10) - 1))"),
    ("A1_margin_accel_w10",
     "rank(negate(ts_delta(rzye,10) / ts_mean(abs(rzye)+1,20)))"),
    ("A1_margin_accel_w5",
     "rank(negate(ts_delta(rzye,5) / ts_mean(abs(rzye)+1,20)))"),
    ("A1_margin_accel_w3",
     "rank(negate(ts_delta(rzye,3) / ts_mean(abs(rzye)+1,20)))"),
    ("A3_margin_buy_surge_w20",
     "rank(negate(rzmre / (ts_mean(rzmre,20)+1)))"),

    # === E: Composite ===
    ("E1_margin_to_comp_w10",
     "rank(negate(zscore(ts_mean(rzye,10) / ts_mean(rzye,20) - 1) + zscore(ts_delta(turnover_rate_f,5) / ts_mean(turnover_rate_f,20))))"),
    ("E1_margin_to_comp_w5",
     "rank(negate(zscore(ts_mean(rzye,5) / ts_mean(rzye,20) - 1) + zscore(ts_delta(turnover_rate_f,3) / ts_mean(turnover_rate_f,20))))"),
    ("E2_margin_vr_comp_w5",
     "rank(negate(zscore(ts_mean(rzye,5) / ts_mean(rzye,20) - 1) + zscore(volume_ratio)))"),
    ("E2_margin_vr_comp_w10",
     "rank(negate(zscore(ts_mean(rzye,10) / ts_mean(rzye,20) - 1) + zscore(volume_ratio)))"),
    ("E3_triple_comp_w10",
     "rank(negate(zscore(ts_mean(rzye,10) / ts_mean(rzye,20) - 1) + zscore(ts_delta(turnover_rate_f,5) / ts_mean(turnover_rate_f,20)) + zscore(div(volume, ts_mean(volume,20)))))"),
    ("E3_triple_comp_w5",
     "rank(negate(zscore(ts_mean(rzye,5) / ts_mean(rzye,20) - 1) + zscore(ts_delta(turnover_rate_f,3) / ts_mean(turnover_rate_f,20)) + zscore(div(volume, ts_mean(volume,20)))))"),

    # === E7: Crash Vol ===
    ("E7_crash_vol_v5_m10",
     "rank(div(volume, ts_mean(volume,5)) * negate(zscore(ts_delta(close,10))))"),
    ("E7_crash_vol_v5_m5",
     "rank(div(volume, ts_mean(volume,5)) * negate(zscore(ts_delta(close,5))))"),
    ("E7_crash_vol_v10_m10",
     "rank(div(volume, ts_mean(volume,10)) * negate(zscore(ts_delta(close,10))))"),

    # === C: Money Flow Contrarian ===
    ("C1_lg_sell_pressure_w5",
     "rank(negate(ts_mean(sell_lg_vol,5) / (ts_mean(buy_lg_vol,5) + ts_mean(sell_lg_vol,5) + 1)))"),
    ("C1_lg_sell_pressure_w10",
     "rank(negate(ts_mean(sell_lg_vol,10) / (ts_mean(buy_lg_vol,10) + ts_mean(sell_lg_vol,10) + 1)))"),
    ("C4_lg_buy_ratio_w5",
     "rank(ts_mean(buy_lg_vol,5) / (ts_mean(buy_lg_vol,5) + ts_mean(sell_lg_vol,5) + 1))"),
    ("C5_elg_buy_ratio_w5",
     "rank(ts_mean(buy_elg_vol,5) / (ts_mean(buy_elg_vol,5) + ts_mean(sell_elg_vol,5) + 1))"),

    # === F: Interaction ===
    ("F2_price_x_negto_w5",
     "rank(zscore(ts_delta(close,5)) * negate(zscore(ts_delta(turnover_rate_f,5) / ts_mean(turnover_rate_f,20))))"),
    ("F2_price_x_negto_w10",
     "rank(zscore(ts_delta(close,5)) * negate(zscore(ts_delta(turnover_rate_f,10) / ts_mean(turnover_rate_f,20))))"),
])


def run_pool(pool, horizon, expressions_dict, mode_name):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    n = len(expressions_dict)
    print(f"\n  [{mode_name}] {pool} h={horizon}  n={n}")
    t0 = time.time()

    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)

    names = list(expressions_dict.keys())
    formulas = list(expressions_dict.values())
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=8)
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
            "metric_path": m.get("metric_path", "mock"),
        })

    full = [r for r in output if r["metric_path"] == "full"]
    mock = [r for r in output if r["metric_path"] == "mock"]
    full.sort(key=lambda x: -abs(x["rank_ic"]))

    print(f"    Elapsed: {elapsed:.1f}s | Full: {len(full)}/{n} | Mock: {len(mock)}")
    for r in full[:5]:
        print(f"    {r['name']:35s} IC={r['rank_ic']:+.4f} IR={r['ic_ir']:+.4f} TO={r['turnover']:.4f}")
    if mock:
        print(f"    *** WARNING: {len(mock)} mock results (missing data)")
        for r in mock:
            print(f"    MOCK: {r['name']:35s}")

    return output


def main():
    print("=" * 70)
    print("  V3 Sentiment Factor Cross-Pool Validation")
    print(f"  {datetime.now().isoformat()}")
    print("=" * 70)
    print(f"\n  Testing {len(BEST_SENTIMENT_EXPRESSIONS)} expressions")
    print(f"  Pools: CSI500, CSI1000, HS300")
    print(f"  Horizons: H=5, H=20")

    all_crosspool = {}

    for pool in ["csi500", "csi1000", "hs300"]:
        for horizon in [5, 20]:
            results = run_pool(pool, horizon, BEST_SENTIMENT_EXPRESSIONS, "sentiment")
            key = f"{pool}_h{horizon}"
            all_crosspool[key] = results

            # Save individual result
            outfile = os.path.join(OUTPUT_DIR, f"sentiment_crosspool_{pool}_h{horizon}.json")
            with open(outfile, "w") as f:
                json.dump({
                    "generated_at": datetime.now().isoformat(),
                    "config": {"pool": pool, "horizon": horizon},
                    "results": results,
                }, f, indent=2)

    # ── Cross-pool comparison report ──
    print("\n\n" + "=" * 90)
    print("  CROSS-POOL COMPARISON — SENTIMENT FACTORS")
    print("=" * 90)

    # Compare H=20 results across all pools
    print(f"\n  {'Name':30s} {'CSI2000':>8s} {'CSI500':>8s} {'CSI1000':>8s} {'HS300':>8s}  {'AvgIC':>8s}  {'AvgIR':>8s}  {'AvgTO':>8s}")
    print(f"  {'-'*95}")

    # Load CSI2000 reference
    csi2000_h20 = {}
    ref_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith("_csi2000_h20.json")]
    for rf in ref_files:
        with open(os.path.join(OUTPUT_DIR, rf)) as f:
            data = json.load(f)
        for r in data["results"]:
            if r["metric_path"] == "full" and r["name"] not in csi2000_h20:
                csi2000_h20[r["name"]] = r

    for name in BEST_SENTIMENT_EXPRESSIONS.keys():
        vals = []
        csi2000_r = csi2000_h20.get(name, {})
        csi2000_ic = csi2000_r.get("rank_ic", 0)
        inter_ics = []
        inter_irs = []
        inter_tos = []

        row = {"csi2000": csi2000_ic}
        for pool in ["csi500", "csi1000", "hs300"]:
            key = f"{pool}_h20"
            match = [r for r in all_crosspool.get(key, []) if r["name"] == name and r["metric_path"] == "full"]
            if match:
                ic = match[0]["rank_ic"]
                ir = match[0]["ic_ir"]
                to = match[0]["turnover"]
                row[pool] = ic
                inter_ics.append(ic)
                inter_irs.append(ir)
                inter_tos.append(to)

        if inter_ics:
            avg_ic = sum(inter_ics) / len(inter_ics)
            avg_ir = sum(inter_irs) / len(inter_irs)
            avg_to = sum(inter_tos) / len(inter_tos)
            print(f"  {name:30s} {csi2000_ic:8.4f} {row.get('csi500',0):8.4f} {row.get('csi1000',0):8.4f} {row.get('hs300',0):8.4f}  {avg_ic:8.4f}  {avg_ir:8.4f}  {avg_to:6.3f}")
        vals.append((name, row, inter_ics, inter_irs, inter_tos))

    print(f"\n\n  {'═'*95}")
    print(f"  BEST CROSS-POOL SENTIMENT FACTORS (ranked by avg|IC|)")
    print(f"  {'═'*95}")

    ranked = []
    for name, row, ics, irs, tos in vals:
        if ics:
            ranked.append((sum(abs(ic) for ic in ics) / len(ics), sum(irs)/len(irs), sum(tos)/len(tos), name, row, ics))
    ranked.sort(key=lambda x: -x[0])

    print(f"  {'Name':30s} {'Avg|IC|':>8s} {'AvgIR':>8s} {'AvgTO':>8s}  {'CSI2000':>8s} {'CSI500':>8s} {'CSI1000':>8s} {'HS300':>8s}")
    print(f"  {'-'*90}")
    for avg_ic, avg_ir, avg_to, name, row, ics in ranked[:10]:
        print(f"  {name:30s} {avg_ic:8.4f} {avg_ir:8.4f} {avg_to:8.4f}  {row.get('csi2000',0):8.4f} {row.get('csi500',0):8.4f} {row.get('csi1000',0):8.4f} {row.get('hs300',0):8.4f}")

    # Save master crosspool result
    master = {"generated_at": datetime.now().isoformat(), "all": all_crosspool}
    with open(os.path.join(OUTPUT_DIR, "sentiment_crosspool_master.json"), "w") as f:
        json.dump(master, f, indent=2)

    print(f"\n\nDone! Results in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
