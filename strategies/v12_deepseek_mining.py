#!/usr/bin/env python3
"""
V12 DeepSeek-Guided Factor Mining
===================================
Phase 1: Cross-pool evaluation of v11 LLM factors
Phase 2: Factor correlation analysis
Phase 3: New DeepSeek-guided expression generation
Phase 4: Evaluate new expressions

Targets:
  - Multiplicative combinations (AMP × volume, AMP × skewness, VWAP_dev × Lv)
  - Cross-pool robust factors (no small-cap filter)
  - Higher IR (>0.30) via non-linear interactions
"""

import sys, os, json, time, warnings, traceback
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

import numpy as np
import pandas as pd

# ── Helper functions ───
def Z(sig):
    return "zscore(" + sig + ")"

def R(sig):
    return "rank(zscore(" + sig + "))"

def ZSUM(*sigs):
    return R(" + ".join(Z(s) for s in sigs))

def ZSUM_FILTER(*sigs):
    inner = " + ".join(Z(s) for s in sigs) + " + zscore(negate(log(total_mv))) + zscore(negate(turnover_rate_f))"
    return R(inner)

def ZMUL(sig1, sig2):
    """Multiplicative composite: rank(zscore(A) * zscore(B))"""
    return "rank(zscore(" + Z(sig1) + " * " + Z(sig2) + "))"

# ── Building blocks ───
AMP_5       = "negate(ts_mean(div(high - low, close), 5))"
VWAP_DEV_10 = "negate(abs(div(close, ts_mean(close, 10)) - 1))"
RET_REV_5   = "negate(ts_mean(returns, 5))"
RET_REV_10  = "negate(ts_mean(returns, 10))"
RSI_7_14    = "negate(rsi(close, 7) - rsi(close, 14))"
VPD_10      = "negate(vpd(close, volume, 10))"
LV_AMP_20   = "negate(ts_std(div(high - low, close), 20))"
LV_RET_20   = "negate(ts_std(returns, 20))"
LV_RET_60   = "negate(ts_std(returns, 60))"
MAX_RET_20  = "negate(ts_max(returns, 20))"
NET_MF_VOL  = "net_mf_vol"
VOL_RATIO_20 = "div(volume, ts_mean(volume, 20))"
SKEW_RET_10 = "ts_skewness(returns, 10)"
KURT_RET_20 = "ts_kurtosis(returns, 20)"
CORR_CL_VOL_10 = "ts_corr(close, volume, 10)"
CORR_RET_VOL_5 = "negate(ts_corr(returns, volume, 5))"

# ── The best proven factors from v10_composites ───
# These are all additive ZSUM factors that work well
V10_BEST = {
    "rev_amp_vwap":       ZSUM(AMP_5, VWAP_DEV_10),
    "rev_amp_ret5":       ZSUM(AMP_5, RET_REV_5),
    "rev_amp_vwap_ret5":  ZSUM(AMP_5, VWAP_DEV_10, RET_REV_5),
    "rsi_amp":            ZSUM(RSI_7_14, AMP_5),
    "rsi_amp_vwap":       ZSUM(RSI_7_14, AMP_5, VWAP_DEV_10),
    "vpd_amp":            ZSUM(VPD_10, AMP_5),
    "super_rev_vpd":      ZSUM(AMP_5, VWAP_DEV_10, VPD_10),
    "super_rev_rsi_vpd":  ZSUM(AMP_5, VWAP_DEV_10, RSI_7_14, VPD_10),
    "super_all":          ZSUM(AMP_5, VWAP_DEV_10, VPD_10, RET_REV_10, RSI_7_14),
    "rev_stat":           ZSUM(AMP_5, SKEW_RET_10, KURT_RET_20),
    "super_rev_obv":      ZSUM(AMP_5, VWAP_DEV_10, "div(obv(close, volume), ts_mean(obv(close, volume), 20))"),
}

# ── Best from v101_gaps (without small-cap filter) ───
V101_BEST = {
    "ind_amp":            "rank(zscore(indneutralize(" + AMP_5 + ", industry)))",
    "ind_amp_vwap":       ZSUM("indneutralize(" + AMP_5 + ", industry)", "indneutralize(" + VWAP_DEV_10 + ", industry)"),
    "ind_amp_vwap_ret5":  ZSUM("indneutralize(" + AMP_5 + ", industry)", "indneutralize(" + VWAP_DEV_10 + ", industry)", "indneutralize(" + RET_REV_5 + ", industry)"),
    "lv_amp":             R(LV_AMP_20),
    "lv_20":              R(LV_RET_20),
    "lv_60":              R(LV_RET_60),
    "rev_amp_max":        ZSUM(AMP_5, MAX_RET_20),
    "rev_extreme_vwap":   ZSUM(MAX_RET_20, VWAP_DEV_10),
    "mf_amp_vwap":        ZSUM(NET_MF_VOL, AMP_5, VWAP_DEV_10),
    "mf_amp":             ZSUM(NET_MF_VOL, AMP_5),
    "mega_rev_lv":        ZSUM(AMP_5, VWAP_DEV_10, RET_REV_5, LV_RET_20),
    "corr_rv_20":         "rank(zscore(negate(ts_corr(returns, volume, 20))))",
}

# ── v11 LLM-mined factors ───
V11_LLM = {
    "rev_vol_cross":   "rank(zscore(negate(ts_mean(div(high - low, close), 5)) * zscore(ts_corr(close, volume, 10))))",
    "rev_vol_adj":     "rank(zscore(negate(ts_mean(div(high - low, close), 5)) * zscore(ts_std(div(high - low, close), 20))))",
    "mf_amp_skew":     "rank(zscore(zscore(net_mf_amount) + zscore(div(high - low, close)) + zscore(ts_skewness(close, 10))))",
    "mf_amp_vwap_skew":"rank(zscore(zscore(net_mf_amount) + zscore(div(high - low, close)) + zscore(ts_skewness(div(close, vwap), 15))))",
    "rsi_lv_convex":   "rank(zscore(negate(rsi(close, 7) - rsi(close, 14)) * negate(ts_std(div(high - low, close), 20))))",
    "rsi_lv_long":     "rank(zscore(negate(rsi(close, 14) - rsi(close, 28)) * negate(ts_mean(div(high - low, close), 30))))",
    "rsi_obv_corrd":   "rank(zscore(negate(rsi(close, 7) - rsi(close, 14)) * zscore(ts_corr(close, obv(close, volume), 10))))",
    "lv_skew_ratio":   "rank(zscore(negate(ts_std(div(high - low, close), 20)) * zscore(ts_skewness(returns, 10))))",
    "rev_vpd_convex":  "rank(zscore(negate(ts_mean(div(high - low, close), 5)) * zscore(vpd(close, volume, 15))))",
    "rsi_vpd_convex":  "rank(zscore(negate(rsi(close, 7) - rsi(close, 14)) * zscore(vpd(close, volume, 10))))",
    "lv_mf_ratio":     "rank(zscore(negate(ts_std(div(high - low, close), 20)) * zscore(div(net_mf_amount, amount))))",
}

# ── New v12 DeepSeek-inspired multiplicative factors ───
V12_NEW = {
    # Multiplicative: AMP × volume_ratio_skew → catch explosive reversal + volume surge
    "rev_vol_surge":    ZMUL(AMP_5, "div(volume, ts_mean(volume, 5))"),
    
    # AMP × close-volume correlation (like rev_vol_cross but cleaner)
    "rev_corr_cross":   ZMUL(AMP_5, CORR_CL_VOL_10),
    
    # Low vol skew: volatility × return_skewness (low vol + positive skew)
    "lv_skew_convex":   ZMUL(LV_AMP_20, SKEW_RET_10),
    
    # VPD × volume ratio (price-volume divergence intensifies)
    "vpd_vol_surge":    ZMUL(VPD_10, VOL_RATIO_20),
    
    # RSI × VWAP deviation (short-term strength + price dislocation)
    "rsi_vwap_cross":   ZMUL(RSI_7_14, VWAP_DEV_10),
    
    # Triple multiplicative: rev * amp * lv
    "rev_lv_triple":    "rank(zscore(" + Z(AMP_5) + " * " + Z(LV_RET_20) + " * " + Z(RET_REV_5) + "))",
    
    # AMP × return_corr_vol (reversal + price-volume confirmation)
    "rev_vol_conf":     ZMUL(AMP_5, CORR_RET_VOL_5),
    
    # Skew × kurtosis (fat tail reversal)
    "tail_rev":         ZMUL(SKEW_RET_10, KURT_RET_20),
    
    # Money flow × AMP (smart money catching reversal)
    "mf_amp_cross":     ZMUL(NET_MF_VOL, AMP_5),
    
    # Long-term reversal + short-term momentum (conflict signal)
    "conflict_rev":     "rank(zscore(" + Z(AMP_5) + " * " + Z("ts_mean(returns, 60)") + "))",
    
    # Industry-neutral amplitude × low vol
    "ind_amp_lv":       "rank(zscore(indneutralize(" + AMP_5 + ", industry)) * zscore(indneutralize(" + LV_RET_60 + ", industry)))",
    
    # Volatility of volume (volume instability = reversal signal)
    "vol_instability":  ZMUL(AMP_5, "ts_std(div(volume, ts_mean(volume, 20)), 10)"),
}


def print_results_table(results, title="Results", top_n=15):
    """Print sorted results table."""
    sorted_r = sorted(results, key=lambda r: -abs(r["rank_ic"]))
    print(f"\n{'='*95}")
    print(f"  {title}")
    print(f"{'='*95}")
    print(f"  {'Name':<30s} {'IC':>9s} {'IC_IR':>9s} {'Sharpe':>9s} {'TO':>7s} {'Path':<10s}")
    print(f"  {'─'*73}")
    for d in sorted_r[:top_n]:
        ic = d["rank_ic"]
        icon = "★" if abs(ic) >= 0.08 else ("◆" if abs(ic) >= 0.05 else "·")
        print(f"  {icon} {d['name'][:28]:<28s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>6.2f} {d['metric_path'][:8]}")
    
    full = [d for d in sorted_r if d["metric_path"] == "full"]
    strong_full = [d for d in full if abs(d["rank_ic"]) >= 0.05]
    tier2 = [d for d in full if abs(d["rank_ic"]) >= 0.10]
    print(f"\n  Full path: {len(full)}/{len(results)} | |IC|≥0.05: {len(strong_full)} | |IC|≥0.10: {len(tier2)}")
    return sorted_r


def evaluate(pool="csi1000", formulas_dict=None, horizon=5, workers=8, start="2024-01-01", end="2025-06-01"):
    """Evaluate a dictionary of named formulas."""
    if formulas_dict is None:
        formulas_dict = {}
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    
    formulas = list(formulas_dict.values())
    names = list(formulas_dict.keys())
    
    print(f"Evaluating {len(formulas)} factors on {pool} h={horizon}...")
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date=start, end_date=end,
                   horizon=horizon, use_mock_fallback=True)
    
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    elapsed = time.time() - t0
    print(f"Done: {elapsed:.1f}s ({elapsed/max(len(results),1):.1f}s each)")
    
    output = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        })
    return output


def compute_correlation_matrix(pool="csi1000", formulas_dict=None, horizon=5, start="2024-01-01", end="2025-06-01"):
    """Compute cross-sectional rank correlations between factors over time."""
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    
    names = list(formulas_dict.keys())
    formulas = list(formulas_dict.values())
    
    print(f"\nComputing factor correlation matrix ({len(names)} factors on {pool})...")
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date=start, end_date=end,
                   horizon=horizon, use_mock_fallback=True)
    
    # Use _compute_factors to get daily factor values
    df = ev._compute_factors(formulas, stock_pool=pool)
    if df is None or len(df) == 0:
        print("WARNING: No factor values returned, cannot compute correlation")
        return None
    
    # Rename columns
    df.columns = names
    
    # Compute daily cross-sectional correlations
    from scipy.stats import spearmanr
    
    dates = df.index.get_level_values(0).unique()
    n = len(names)
    
    # Collect correlation matrices per date, then average
    all_corrs = []
    for date in dates:
        try:
            slice_df = df.loc[date]
            # Only use rows with all valid values
            valid = slice_df.dropna()
            if len(valid) < 30:
                continue
            corr = valid.corr(method="spearman")
            all_corrs.append(corr.values)
        except Exception as e:
            pass
    
    if not all_corrs:
        print("WARNING: No valid correlation slices")
        return None
    
    avg_corr = np.nanmean(all_corrs, axis=0)
    
    # Print
    print(f"\n  Average Spearman Correlation Matrix ({len(dates)} dates):")
    print(f"  {'':>32s}", end="")
    for n in names:
        print(f"{n[:10]:>10s}", end="")
    print()
    
    for i, n1 in enumerate(names):
        print(f"  {n1[:30]:>30s}", end="")
        for j in range(n):
            print(f"{avg_corr[i][j]:>+10.4f}", end="")
        print()
    
    # Find pairs with low correlation
    low_corr_pairs = []
    for i in range(n):
        for j in range(i+1, n):
            c = abs(avg_corr[i][j])
            if c < 0.40:
                low_corr_pairs.append((names[i], names[j], avg_corr[i][j]))
    
    print(f"\n  Low-correlation pairs (|r| < 0.40):")
    for n1, n2, c in sorted(low_corr_pairs, key=lambda x: abs(x[2])):
        print(f"    {n1:<28s} vs {n2:<28s} r={c:+.4f}")
    
    return avg_corr, names


# ── Main ───
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="all", 
                        choices=["all", "v11_crosspool", "v12_new", "v10_corr", "v12_crosspool", "llm_generate"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-llm", action="store_true", help="Skip DeepSeek generation")
    args = parser.parse_args()
    
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # ─── Phase 1: Cross-pool v11 LLM evaluation ───
    if args.phase in ("all", "v11_crosspool"):
        for pool in ["csi500", "hs300"]:
            print(f"\n{'#'*65}")
            print(f"  PHASE 1: v11 LLM Factors on {pool}")
            print(f"{'#'*65}")
            results = evaluate(pool=pool, formulas_dict=V11_LLM, workers=args.workers)
            sorted_r = print_results_table(results, title=f"v11 LLM on {pool} h=5")
            
            # Save
            out_path = os.path.join(OUTPUT_DIR, f"v11_llm_mining_{pool}_h5.json")
            with open(out_path, "w") as f:
                json.dump({
                    "generated_at": datetime.now().isoformat(),
                    "pool": pool, "horizon": 5,
                    "n_factors": len(results), "results": sorted_r
                }, f, indent=2, ensure_ascii=False)
            print(f"  Saved: {out_path}")
    
    # ─── Phase 2: New v12 multiplicative factors ───
    if args.phase in ("all", "v12_new"):
        for pool in ["csi1000", "csi500"]:
            print(f"\n{'#'*65}")
            print(f"  PHASE 2: v12 New Multiplicative Factors on {pool}")
            print(f"{'#'*65}")
            results = evaluate(pool=pool, formulas_dict=V12_NEW, workers=args.workers)
            sorted_r = print_results_table(results, title=f"v12 New on {pool} h=5")
            
            out_path = os.path.join(OUTPUT_DIR, f"v12_new_mult_{pool}_h5.json")
            with open(out_path, "w") as f:
                json.dump({
                    "generated_at": datetime.now().isoformat(),
                    "pool": pool, "horizon": 5,
                    "n_factors": len(results), "results": sorted_r
                }, f, indent=2, ensure_ascii=False)
            print(f"  Saved: {out_path}")
    
    # ─── Phase 3: Correlation analysis ───
    if args.phase in ("all", "v10_corr"):
        print(f"\n{'#'*65}")
        print(f"  PHASE 3: Factor Correlation Analysis")
        print(f"{'#'*65}")
        
        # Combine top factors (without small-cap filter for broad applicability)
        corr_dict = {}
        corr_dict.update(V10_BEST)
        corr_dict.update(V101_BEST)
        corr_dict.update({k: v for k, v in V11_LLM.items() if k in ("rev_vol_cross", "rev_vol_adj", "lv_mf_ratio")})
        
        corr_result = compute_correlation_matrix(pool="csi1000", formulas_dict=corr_dict)
        
        if corr_result is not None:
            avg_corr, corr_names = corr_result
            # Save correlation table
            corr_df = pd.DataFrame(avg_corr, index=corr_names, columns=corr_names)
            corr_path = os.path.join(OUTPUT_DIR, f"v12_corr_matrix_{ts}.json")
            corr_df.to_json(corr_path)
            print(f"  Saved correlation matrix: {corr_path}")
    
    # ─── Phase 4: Cross-pool v12 evaluation ───
    if args.phase in ("all", "v12_crosspool"):
        for pool in ["hs300"]:
            print(f"\n{'#'*65}")
            print(f"  PHASE 4: v12 New Factors on {pool}")
            print(f"{'#'*65}")
            results = evaluate(pool=pool, formulas_dict=V12_NEW, workers=min(args.workers, 4))
            sorted_r = print_results_table(results, title=f"v12 New on {pool} h=5")
            
            out_path = os.path.join(OUTPUT_DIR, f"v12_new_mult_{pool}_h5.json")
            with open(out_path, "w") as f:
                json.dump({
                    "generated_at": datetime.now().isoformat(),
                    "pool": pool, "horizon": 5,
                    "n_factors": len(results), "results": sorted_r
                }, f, indent=2, ensure_ascii=False)
            print(f"  Saved: {out_path}")
    
    # ─── Phase 5: LLM-guided generation ───
    if args.phase in ("all", "llm_generate") and not args.no_llm:
        print(f"\n{'#'*65}")
        print(f"  PHASE 5: DeepSeek-Guided Factor Generation")
        print(f"{'#'*65}")
        try:
            from qsearch.llm_service import create_llm
            
            llm = create_llm("deepseek")
            
            prompt = """You are a quantitative factor designer for A-shares (Chinese stock market).
            
I need you to design 8~12 novel factor expressions that are **purely multiplicative or non-linear** (NOT simple z-score addition).

## Context
We have already explored additive ZSUM factors extensively. The best additive factors combine:
- AMP_5 = negate(ts_mean(div(high - low, close), 5)) (amplitude reversal)
- VWAP_DEV = negate(abs(div(close, ts_mean(close, 10)) - 1)) (price deviation)
- RET_REV = negate(ts_mean(returns, 5)) (short-term reversal)
- VPD = negate(vpd(close, volume, 10)) (volume-price divergence)
- RSI diff = negate(rsi(close, 7) - rsi(close, 14))

## What we need
We want **non-linear/multiplicative** expressions that use these operators:
- zscore(A) * zscore(B) → cross-product interaction
- Where(condition, signal, 0) → conditional exposure
- power(signal, exponent) → non-linear scaling
- sign_power(signal, exponent) → asymmetric transformation
- ts_corr(A, B, N) → interaction measurement
- rank(A) * rank(B) → ordinal interaction
- clip(signal, low, high) → tail truncation

## Available fields
close, open, high, low, volume, amount, vwap, returns
ts_mean, ts_std, ts_corr, ts_cov, ts_delta, ts_max, ts_min
ts_skewness, ts_kurtosis, ts_sum, ts_rank, ts_zscore
rsi, vpd, obv, zscore, rank, negate, div, mul, log, abs, sqrt
decay_linear, indneutralize, power, sign_power, where, clip
total_mv, circ_mv, turnover_rate_f, net_mf_vol, net_mf_amount
buy_lg_vol, sell_lg_vol

## Syntax rules
- ts_* operators require (col, N) with 2 args (3 for ts_corr/ts_cov)
- where(cond, true_val, false_val) takes exactly 3 args
- Use rank(...) and zscore(...) as the outermost wrapper
- Indneutralize requires (expr, industry) as 2 args
- Do NOT use ema, sma, wma (window must be int)
- Available window sizes: 5, 10, 15, 20, 30, 60

## Target phenotypes
1. **LowVol × Reversal**: Low volatility stocks that are also oversold → high upside with low risk
2. **Volume-surge reversal**: High amplitude + sudden volume spike → capitulation reversal
3. **Skewness reversal**: Negative return skewness + amplitude reversal → tail-risk hedging
4. **Money flow divergence**: Negative money flow + price strength (divergence)
5. **Multi-scale reversal**: Short-term reversal (5d) × long-term trend (60d)
6. **Conditional reversal**: Only apply reversal signal when RSI is below 40 (oversold)
7. **Volume-confirmed reversal**: Amplitude reversal × positive volume-price correlation change
8. **Triple screen**: RSI oversold + low vol + positive money flow

Generate 8~12 factor expressions. For each, provide:
1. A short English name (snake_case, ≤ 24 chars)
2. The full factor expression
3. A one-line economic rationale

Format as JSON list:
[
  {"name": "lv_rev_cross", "expression": "rank(zscore(zscore(negate(ts_std(returns, 20))) * zscore(negate(ts_mean(div(high - low, close), 5)))))", "rationale": "Low vol + high amplitude reversal: low risk stocks with recent selling pressure"},
  ...
]

Make sure all expressions are syntactically valid — check parentheses balance and argument counts."""
            
            print("  Calling DeepSeek for factor generation...")
            response = llm.generate(prompt, max_tokens=4096, temperature=0.8)
            
            # Parse JSON from response
            text = response.strip()
            # Extract JSON array
            import re as _re
            json_match = _re.search(r'\[.*\]', text, _re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                new_factors = json.loads(json_str)
            else:
                print("  WARNING: Could not parse DeepSeek response as JSON")
                print(f"  Response preview: {text[:500]}")
                new_factors = []
            
            print(f"  Generated {len(new_factors)} new factors from DeepSeek")
            
            # Validate expressions
            valid_factors = {}
            for f in new_factors:
                name = f.get("name", "unnamed")
                expr = f.get("expression", "")
                rationale = f.get("rationale", "")
                
                # Check basic validity
                if expr.count("(") != expr.count(")"):
                    print(f"  ✗ {name}: unbalanced parentheses")
                    continue
                if "zscore(" not in expr and "rank(" not in expr:
                    print(f"  ✗ {name}: missing zscore/rank wrapper")
                    continue
                if any(bad in expr for bad in ["ema(", "sma(", "wma("]):
                    print(f"  ✗ {name}: contains unsupported operator")
                    continue
                
                valid_factors[name] = expr
                print(f"  ✓ {name}: {rationale[:60]}")
            
            print(f"\n  Valid factors: {len(valid_factors)}/{len(new_factors)}")
            
            if valid_factors:
                # Evaluate on csi1000
                results = evaluate(pool="csi1000", formulas_dict=valid_factors, workers=args.workers)
                sorted_r = print_results_table(results, title="DeepSeek-Generated Factors on csi1000 h=5")
                
                # Save
                out_path = os.path.join(OUTPUT_DIR, f"v12_llm_mining_csi1000_h5.json")
                with open(out_path, "w") as f:
                    json.dump({
                        "generated_at": datetime.now().isoformat(),
                        "pool": "csi1000", "horizon": 5,
                        "source": "deepseek_llm",
                        "n_factors": len(results), "results": sorted_r
                    }, f, indent=2, ensure_ascii=False)
                print(f"  Saved: {out_path}")
                
                # Also evaluate strong ones on csi500
                strong = [d for d in sorted_r if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.03]
                if strong:
                    strong_dict = {d["name"]: valid_factors[d["name"]] for d in strong if d["name"] in valid_factors}
                    if strong_dict:
                        print(f"\n  Evaluating {len(strong_dict)} strong factors on csi500...")
                        results_csi500 = evaluate(pool="csi500", formulas_dict=strong_dict, workers=args.workers)
                        _ = print_results_table(results_csi500, title="DeepSeek Factors on csi500 h=5", top_n=20)
                        
                        out_path2 = os.path.join(OUTPUT_DIR, f"v12_llm_mining_csi500_h5.json")
                        with open(out_path2, "w") as f:
                            json.dump({
                                "generated_at": datetime.now().isoformat(),
                                "pool": "csi500", "horizon": 5,
                                "source": "deepseek_llm",
                                "n_factors": len(results_csi500), "results": results_csi500
                            }, f, indent=2, ensure_ascii=False)
                        print(f"  Saved: {out_path2}")
        except Exception as e:
            print(f"  ERROR in LLM generation: {e}")
            traceback.print_exc()
    
    print(f"\n{'='*65}")
    print(f"  DONE")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
