#!/usr/bin/env python3
"""
Generate Optimized Stock Picks using V3 composite
------------------------------------------------
Uses the 46-factor parquet + computed mf_bigplayer_lowvol proxy
to generate top stock recommendations.
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import json, os, sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "output", "research", "factor_data")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output", "research")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def cs_rank(series):
    """Cross-sectional rank -> [0,1] percentile"""
    arr = series.values.astype(np.float64)
    mask = np.isnan(arr) | np.isinf(arr)
    if mask.all():
        return pd.Series(np.nan, index=series.index)
    r = np.empty(len(arr))
    r[mask] = np.nan
    valid = ~mask
    if valid.any():
        r[valid] = rankdata(arr[valid]) / (len(arr[valid]) + 1)
    return pd.Series(r, index=series.index)

# ════════════════════════════════════════════
# Composite Design - V3 Optimized Alpha
# ════════════════════════════════════════════
# 8 factors that work in BOTH OOS25 and OOS26
FACTORS = {
    "rzye_avdiff_10": 0.18,    # Margin momentum (OOS25:0.62, OOS26:0.21)
    "cov_vr_10": 0.16,         # 量价协方差 (OOS25:0.08, OOS26:0.18)
    "neg_buy_lg_vol": 0.14,    # 大单流出 (OOS25:0.17, OOS26:0.15)
    "vwap_ratio": 0.14,        # 均价偏离 (2026 IC rank #1)
    "turnover_reverse": 0.12,  # 低换手反转 (OOS25:0.15, OOS26:0.14)
    "rzye_delta_5": 0.12,      # 短期margin (OOS25:0.59, OOS26:0.21)
    "mom_60": 0.08,            # 中期动量 (2026 IR 2.04)
    "cov_ret_vol_5": 0.06,     # 短期量价 (OOS25:0.10, OOS26:0.06)
}

print("=" * 60)
print("V3 Optimized Alpha - Stock Picks Generator")
print("=" * 60)

# Load factor data
print("\nLoading factor data...")
df = pd.read_parquet(os.path.join(DATA_DIR, "all_stocks_factors_5y.parquet"))
df = df[df["universe"] == "csi500"].copy()
print(f"  CSI500: {len(df)} rows, {df['stock_code'].nunique()} stocks")

# Check all factors available
missing = [f for f in FACTORS if f not in df.columns]
if missing:
    print(f"  ❌ MISSING: {missing}")
    sys.exit(1)

print(f"  ✅ All {len(FACTORS)} factors available")
print(f"  Factors: {list(FACTORS.keys())}")

# Load forward returns
print("\nLoading forward returns...")
fwd = pd.read_parquet(os.path.join(DATA_DIR, "fwd_ret_5d.parquet"))
print(f"  fwd_ret_5d: {fwd.shape}")

# ═══ Get latest date and compute composite ═══
latest_date = df["trade_date"].max()
print(f"\nLatest date: {latest_date.date()}")

latest = df[df["trade_date"] == latest_date].copy()
latest = latest.set_index("stock_code")

print(f"  Stocks on latest date: {len(latest)}")

# Compute composite
composite = pd.Series(0.0, index=latest.index)
factor_details = {}

for f, w in FACTORS.items():
    r = cs_rank(latest[f])
    factor_details[f] = r
    composite += r * w

composite.name = "composite_score"
factor_details["composite"] = composite

# Rank stocks
ranked = composite.rank(ascending=False)
n_top = min(50, len(ranked))

# Get top stocks
top_stocks = ranked.nsmallest(n_top).index
top_picks = ranked.nsmallest(50).index[:50]

print(f"\nTop 30 picks by V3 Optimized Alpha:")
print("-" * 80)

results = []
for i, code in enumerate(ranked.nsmallest(50).index, 1):
    score = composite[code]
    pct = composite[code] * 100  # percentile
    
    factors_contrib = {}
    for f, w in FACTORS.items():
        factors_contrib[f] = round(float(factor_details[f].get(code, 0) * w), 4)
    
    results.append({
        "rank": i,
        "stock_code": code,
        "composite_score": round(float(score), 4),
        "composite_pct": round(float(pct), 1),
        "factor_breakdown": factors_contrib,
    })
    
    if i <= 30:
        # Get fundamental data from latest row
        close_val = latest.loc[code].get('close_position', None) if 'close_position' in latest.columns else None
        print(f"  {i:2d}. {code:15s} score={score:.4f} ({pct*100:.1f}%)")

# Add market_cap info if available
print("\n\nEnhanced Top 30 with fundamentals:")
print("-" * 100)
for i, r in enumerate(results[:30], 1):
    code = r["stock_code"]
    factors_top = sorted(r["factor_breakdown"].items(), key=lambda x: x[1], reverse=True)[:3]
    factors_str = ", ".join([f"{f}={v:.2f}" for f, v in factors_top])
    print(f"  {i:2d}. {code:15s} score={r['composite_score']:.3f} | top3: [{factors_str}]")

# Save full results
out = {
    "generated_at": str(pd.Timestamp.now()),
    "latest_date": str(latest_date.date()),
    "composite_name": "V3_Optimized_Alpha",
    "factors": FACTORS,
    "n_csi500_stocks": len(latest),
    "top_picks": results[:30],
    "all_ranked_top50": results[:50],
    "user_stocks": {}
}

# Check user's stocks
for code in ["sh.600079", "sh.601005", "sh.601158"]:
    for stock_code in latest.index:
        if stock_code.endswith(code.split(".")[1]):
            if stock_code in composite.index:
                pct = float(composite[stock_code] * 100)
                rank = int(composite.rank(ascending=False)[stock_code])
                out["user_stocks"][code] = {
                    "stock_code": stock_code,
                    "composite_pct": round(pct, 1),
                    "rank_in_csi500": rank,
                    "n_total": len(composite),
                }
                break

out_path = os.path.join(OUTPUT_DIR, "v3_optimized_picks.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2, default=str)
print(f"\n✅ Saved to {out_path}")

# Print user stock analysis
print("\n\n📊 User Stock Analysis:")
for code, info in out["user_stocks"].items():
    print(f"  {code:15s}: pct={info['composite_pct']:.1f}% rank={info['rank_in_csi500']}/{info['n_total']}")

