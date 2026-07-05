#!/usr/bin/env python3
"""编译 v34 验证报告"""
import json, os, sys

BASE = "/Users/yuping/Downloads/git/qsearch/output/theme_eval"
OUT = "/Users/yuping/Downloads/git/qsearch/output/v34_val_report.json"

POOLS = ["csi500","hs300","csi1000","csi2000"]
HORIZONS = [5, 10, 20]

# Hard-code the expressions since they're not in the JSON
EXPRESSIONS = [
    ("v34_bottom_awaken", "rank(zscore(negate(ts_zscore(close, 60))) * 0.35 + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.30 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.35)"),
    ("v34_squeeze_breakout", "rank(zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.35 + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.35 + zscore(negate(ts_zscore(close, 60))) * 0.30)"),
    ("v34_divergence_awaken", "rank(zscore(negate(ts_zscore(close, 60))) * 0.25 + zscore(negate(ts_corr(close, volume, 10))) * 0.40 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.35)"),
    ("v34_super_awaken", "rank(zscore(negate(ts_zscore(close, 60))) * 0.25 + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.25 + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.25 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.25)"),
]

def load(fname):
    path = os.path.join(BASE, fname)
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        print(f"  skip {fname}: {e}")
        return None

all_univ = {}
for pool in POOLS:
    pool_data = {}
    for h in HORIZONS:
        fname = f"v34_low_level_vol_expansion_{pool}_h{h}.json"
        d = load(fname)
        if d:
            pool_data[h] = d["results"]
    all_univ[pool] = pool_data

# Build report
report = {
    "generated_at": "2026-06-23T13:45:00",
    "meta": {
        "name": "低位徘徊+波动率放大→上涨 因子验证 (v34)",
        "concept": "股票在低位徘徊很久(60日均线下方/底部),然后波动率/成交量/振幅开始放大,后续大概率上涨",
        "universe_tested": POOLS,
        "horizons_tested": HORIZONS,
    },
    "summary": {},
    "details": {},
}

# Summary per universe-horizon
for pool in POOLS:
    for h in HORIZONS:
        if h not in all_univ.get(pool, {}):
            continue
        results = all_univ[pool][h]
        real = [r for r in results if r["metric_path"] != "mock"]
        ranked = sorted(real, key=lambda r: -abs(r["rank_ic"]))
        
        # Top factors
        top3 = ranked[:3]
        good = [r for r in ranked if abs(r["rank_ic"]) > 0.03 and r["ic_ir"] > 0.15]
        fair = [r for r in ranked if abs(r["rank_ic"]) > 0.02 and r["ic_ir"] > 0.08]
        
        key = f"{pool}_h{h}"
        report["summary"][key] = {
            "n_factors": len(results),
            "n_real": len(real),
            "n_A_tier": len(good),
            "n_B_tier": len(fair),
            "top1_name": top3[0]["name"] if top3 else None,
            "top1_ic": round(top3[0]["rank_ic"], 4) if top3 else None,
            "top1_ir": round(top3[0]["ic_ir"], 4) if top3 else None,
            "top1_turnover": round(top3[0]["turnover"], 4) if top3 else None,
            "top1_sharpe": round(top3[0]["sharpe"], 4) if top3 else None,
            "top3_avg_ic": round(sum(r["rank_ic"] for r in top3)/len(top3), 4) if top3 else None,
        }

# Cross-universe comparison at h=20
h20_summary = {}
for pool in POOLS:
    if 20 not in all_univ.get(pool, {}):
        continue
    results = sorted([r for r in all_univ[pool][20] if r["metric_path"] != "mock"],
                     key=lambda r: -abs(r["rank_ic"]))
    top = results[:5] if results else []
    h20_summary[pool] = [{
        "name": r["name"],
        "rank_ic": r["rank_ic"],
        "ic_ir": r["ic_ir"],
        "sharpe": r["sharpe"],
        "turnover": r["turnover"],
    } for r in top]

report["cross_universe_h20"] = h20_summary

# Best factor details
best_factors = {}
for pool in POOLS:
    if 20 not in all_univ.get(pool, {}):
        continue
    results = sorted([r for r in all_univ[pool][20] if r["metric_path"] != "mock"],
                     key=lambda r: -abs(r["rank_ic"]))
    if results:
        best = results[0]
        for e in EXPRESSIONS:
            if e[0].lower() == best["name"].lower():
                best["expression"] = e[1]
                break
        best_factors[pool] = best

report["best_factors_per_universe"] = best_factors
report["top_expressions"] = {name: expr for name, expr in EXPRESSIONS}

# Write report
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print("Report saved to:", OUT)
print(f"\nCross-universe h=20 comparison:")
for pool, top in h20_summary.items():
    t = top[0] if top else {}
    print(f"  {pool:<10s} Top: {t.get('name','?'):<36s} IC={t.get('rank_ic',0):>+7.4f} IR={t.get('ic_ir',0):>+7.4f}")

print(f"\n\nBest factor expressions (recommended for use):")
for name, expr in EXPRESSIONS:
    print(f"\n  {name}")
    print(f"  {'─' * (len(name) + 2)}")
    print(f"  {expr}")
