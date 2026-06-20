#!/usr/bin/env python3
"""
V13 Comprehensive Analysis — 5 Economic Perspectives Deep Dive

Deliverables:
  1. Cross-pool IC table for top factors (csi1000/csi500/hs300 @ h=5)
  2. Factor correlation matrix (orthogonality between best factors)
  3. Strategy-level backtest (composite long-short, csi500, OOS)
  4. Horizon sensitivity (h=5/10/20 for best multiplicative factors)
  5. New DeepSeek multiplicative factors (round 2, proven pattern)

Author: Codex / GPT-5
Date: 2026-06-17
"""

import sys, os, json, time, warnings
from datetime import datetime
from collections import defaultdict

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "output", "theme_eval"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

# ── Expression helpers ───────────────────────────────────────────
def Z(sig):
    return f"zscore({sig})"

def R(sig):
    return f"rank(zscore({sig}))"

def ZSUM(*sigs):
    return R(" + ".join(Z(s) for s in sigs))

# ── Building blocks ──────────────────────────────────────────────
AMP_NEG5  = "negate(ts_mean(div(high - low, close), 5))"   # negated AMP_5, positive = reversal
AMP_RAW   = "div(high - low, close)"                        # raw amplitude
VWAP_DEV  = "negate(abs(div(close, ts_mean(close, 10)) - 1))"
RET_REV5  = "negate(ts_mean(returns, 5))"
RSI_DIFF  = "negate(rsi(close, 7) - rsi(close, 14))"
MOM_20    = "ts_mean(returns, 20)"
LV_RET20  = "negate(ts_std(returns, 20))"
LV_AMP    = f"negate(ts_std({AMP_RAW}, 20))"

# Multiplicative prefix (negated AMP so positive IC = reversal-aligned)
MUL_PRE   = "negate(ts_mean(div(high - low, close), 5))"  # same as AMP_NEG5
def MUL(signal):
    """Proven multiplicative pattern: rank(zscore(A * zscore(B))) where A = negate(AMP_5)"""
    return R(f"{MUL_PRE} * zscore({signal})")

# ── MASTER FACTOR REGISTRY ──────────────────────────────────────
FACTORS_CORE = [
    # ── Additive (ZSUM pattern, all factors negated for reversal) ──
    ("add_rev_amp_vwap",   ZSUM(AMP_NEG5, VWAP_DEV),        "反转 + 量价: AMP_5 + VWAP_DEV"),
    ("add_mf_amp_vwap",    ZSUM("net_mf_vol", AMP_NEG5, VWAP_DEV), "资金流 + 反转 + 量价: MF + AMP_5 + VWAP_DEV"),
    ("add_rsi_amp_vwap",   ZSUM(RSI_DIFF, AMP_NEG5, VWAP_DEV),  "RSI + 反转 + 量价: RSI_7_14 + AMP_5 + VWAP_DEV"),
    ("add_rev_all",        ZSUM(AMP_NEG5, VWAP_DEV, RET_REV5),   "多重反转: AMP_5 + VWAP_DEV + RET_REV_5"),
    ("add_ind_amp",        R(f"indneutralize({AMP_NEG5}, industry)"), "行业中性反转: IndNeut(AMP_5)"),
    ("add_lv_amp",         R(LV_AMP),                            "低波幅度: negate(ts_std(AMP_RAW, 20))"),
    ("add_lv_ret20",       R(LV_RET20),                          "低波收益: negate(ts_std(returns, 20))"),
    ("add_mom_20",         R(MOM_20),                            "动量: ts_mean(returns, 20)"),

    # ── Multiplicative (correct pattern: rank(zscore(A * zscore(B)))) ──
    ("mul_rev_vol_adj",    R(f"{AMP_NEG5} * zscore({LV_AMP})"),         "反转×幅度波动: AMP_5 × AMP_STD_20"),
    ("mul_rev_vol_cross",  R(f"{AMP_NEG5} * zscore(negate(ts_corr(close, volume, 10)))"), "反转×量价相关: AMP_5 × Corr(close,vol)"),
    ("mul_amp_turnover",   R(f"negate({AMP_RAW}) * zscore(turnover_rate_f)"), "幅度×换手率: AMP × Turnover(neg)"),
    ("mul_lv_ret_amp",     R(f"negate(ts_mean(returns, 20)) * {AMP_RAW}"), "低波×反转: negate(Ret_20) × AMP"),
    ("mul_amp_cov",        R(f"negate({AMP_RAW}) * zscore(ts_cov(close, volume, 10))"), "幅度×量价协方差: AMP × Cov(close,vol)"),
    ("mul_amp_vol_surge",  R(f"negate({AMP_RAW}) * zscore(log(div(volume, ts_mean(volume, 20))))"), "幅度×成交量激增: AMP × VolSurge"),
]

# ── New DeepSeek generation (Round 2) ───────────────────────────
# Using the proven pattern: rank(zscore(negate(AMP_5) * zscore(signal)))
# Targeting under-explored signals
NEW_FACTORS_DEEPSEEK = [
    ("new_amp_mf_amount",   MUL("net_mf_amount"),                    "AMP_5 × 资金净流入金额"),
    ("new_amp_kurt_ret20",  MUL("ts_kurtosis(returns, 20)"),         "AMP_5 × 收益峰度(尾部风险)"),
    ("new_amp_skew_close10", MUL("ts_skewness(close, 10)"),          "AMP_5 × 价格偏度"),
    ("new_amp_vpd10",       MUL("vpd(close, volume, 10)"),           "AMP_5 × 量价背离"),
    ("new_amp_mf_vol",      MUL("net_mf_vol"),                       "AMP_5 × 资金净流入量"),
    ("new_amp_skew_ret10",  MUL("ts_skewness(returns, 10)"),         "AMP_5 × 收益偏度"),
    ("new_amp_std_amount20", MUL("ts_std(amount, 20)"),              "AMP_5 × 成交额波动"),
    ("new_amp_obv_ratio",   MUL("div(ts_delta(obv(close, volume), 5), ts_mean(obv(close, volume), 20))"), "AMP_5 × OBV变化率"),
    ("new_amp_buy_sell_ratio", MUL("div(buy_lg_vol, sell_lg_vol)"),  "AMP_5 × 大单买入/卖出比"),
    ("new_amp_cov_close_vol15", MUL("ts_cov(close, volume, 15)"),    "AMP_5 × 量价协方差(15d)"),
]

# ======================================================================
# PART 0: Helper – Load existing results
# ======================================================================
def load_existing_results():
    """Scan all JSON files in output/theme_eval and build a lookup dict."""
    all_results = {}  # name -> {pool: {rank_ic, ic_ir, ...}}
    for fname in sorted(os.listdir(OUTPUT_DIR)):
        if not fname.endswith("_h5.json"):
            continue
        fpath = os.path.join(OUTPUT_DIR, fname)
        try:
            with open(fpath) as f:
                data = json.load(f)
        except:
            continue
        pool = data.get("pool", data.get("config", {}).get("pool", ""))
        if pool not in ("csi1000", "csi500", "hs300"):
            continue
        for r in data.get("results", []):
            name = r["name"]
            if name not in all_results:
                all_results[name] = {}
            all_results[name][pool] = {
                "rank_ic": r.get("rank_ic", 0) or 0,
                "ic_ir": r.get("ic_ir", 0) or 0,
                "sharpe": r.get("sharpe", 0) or 0,
                "turnover": r.get("turnover", 1.0) or 1.0,
                "metric_path": r.get("metric_path", ""),
            }
    return all_results


# ======================================================================
# PART 1: Cross-pool IC table for all core factors
# ======================================================================
def run_cross_pool_evaluation(args):
    """Evaluate all core factors on all 3 pools (csi1000/csi500/hs300) at h=5."""
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    
    pool_ics = defaultdict(dict)
    dp = DataProvider()
    
    for pool in ["csi1000", "csi500", "hs300"]:
        print(f"\n  ── {pool} h=5 ──")
        t0 = time.time()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=5, use_mock_fallback=True)
        
        formulas = [e[1] for e in FACTORS_CORE]
        names = [e[0] for e in FACTORS_CORE]
        
        results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=5, max_workers=8)
        elapsed = time.time() - t0
        
        for i, entry in enumerate(results):
            m = entry.metrics if hasattr(entry, "metrics") else {}
            ic = m.get("rank_ic", 0) or 0
            ir = m.get("ic_ir", 0) or 0
            sharpe = m.get("sharpe", 0) or 0
            to = m.get("turnover", 1.0) or 1.0
            path = m.get("metric_path", "mock")
            pool_ics[names[i]][pool] = {"ic": ic, "ir": ir, "sharpe": sharpe, "to": to, "path": path}
            
            # Print as we go
            sign = "✓" if path == "full" else "~"
            print(f"    {names[i][:28]:<28s} IC={ic:>+8.4f} IR={ir:>+7.4f} {sign} {elapsed/len(results):.1f}s avg")
    
    # Save
    output = {
        "generated_at": datetime.now().isoformat(),
        "horizon": 5,
        "factors": [],
    }
    for name in [e[0] for e in FACTORS_CORE]:
        expr = [e[1] for e in FACTORS_CORE if e[0] == name][0]
        desc = [e[2] for e in FACTORS_CORE if e[0] == name][0]
        row = {"name": name, "expression": expr, "description": desc}
        for pool in ["csi1000", "csi500", "hs300"]:
            if pool in pool_ics[name]:
                row[pool] = pool_ics[name][pool]
        output["factors"].append(row)
    
    out_path = os.path.join(OUTPUT_DIR, "v13_crosspool_ictable.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  Cross-pool IC table saved: {out_path}")
    
    return pool_ics


# ======================================================================
# PART 2: Factor Correlation Matrix
# ======================================================================
def compute_correlation_matrix(pool="csi1000", n_factors=13):
    """
    Compute cross-sectional rank correlation matrix between top factors.
    Uses Evaluator internal data for full-field availability.
    """
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    
    print(f"\n  ── Correlation Matrix: {pool}, top {n_factors} factors ──")
    
    factors = FACTORS_CORE[:n_factors]
    names = [e[0] for e in factors]
    expressions = [e[1] for e in factors]
    
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=5, use_mock_fallback=True)
    
    # Load data by evaluating a dummy formula
    t0 = time.time()
    ev.evaluate("rank(ts_mean(returns, 5))", fast_mode=True)
    print(f"    Data loaded: {ev._price_df.shape} ({time.time()-t0:.1f}s)")
    
    # Compute factor values for all factors
    factor_series = {}
    t0 = time.time()
    for name, expr, desc in factors:
        fv = ev._parse_fn(expr, ev._price_df)
        factor_series[name] = fv
    print(f"    Computed {len(factors)} factor values in {time.time()-t0:.1f}s")
    
    # Build a panel: date -> stock_code -> factor_values
    df_flat = ev._price_df[["trade_date", "stock_code"]].copy()
    for name, fv in factor_series.items():
        df_flat[name] = fv.values
    
    # Compute daily cross-sectional rank correlations
    dates = df_flat["trade_date"].unique()
    n = len(names)
    corr_accum = np.zeros((n, n))
    valid_days = 0
    
    for dt in dates:
        day_data = df_flat[df_flat["trade_date"] == dt].dropna(subset=names)
        if len(day_data) < 30:
            continue
        # Compute rank correlations
        ranks = day_data[names].rank()
        corr_day = ranks.corr(method="pearson").values  # pearson on ranks = spearman
        if np.any(np.isnan(corr_day)):
            continue
        corr_accum += corr_day
        valid_days += 1
    
    corr_avg = corr_accum / max(valid_days, 1)
    
    # Build output
    corr_rows = []
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            if i < j:
                corr_rows.append({
                    "factor_i": ni,
                    "factor_j": nj,
                    "rank_corr": round(float(corr_avg[i, j]), 4),
                })
    
    # Also build matrix format
    corr_matrix = {}
    for i, ni in enumerate(names):
        corr_matrix[ni] = {}
        for j, nj in enumerate(names):
            corr_matrix[ni][nj] = round(float(corr_avg[i, j]), 4)
    
    output = {
        "generated_at": datetime.now().isoformat(),
        "pool": pool,
        "valid_days": valid_days,
        "correlation_pairs": sorted(corr_rows, key=lambda x: -abs(x["rank_corr"])),
        "correlation_matrix": corr_matrix,
        "factor_names": names,
    }
    
    out_path = os.path.join(OUTPUT_DIR, "v13_corr_matrix.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"    Correlation matrix saved: {out_path} ({valid_days} valid days)")
    
    return output


# ======================================================================
# PART 3: Strategy-Level Backtest
# ======================================================================
def run_strategy_test(pool="csi500"):
    """
    Build a long-short strategy on csi500 (2025-01 to 2025-06 OOS).
    Uses top 3 orthogonal factors with equal weights.
    """
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    
    print(f"\n  ── Strategy Backtest: {pool} (2024-01 to 2025-06) ──")
    
    # Define the composite strategy: 3 factor equal weight
    strategy = {
        "name": "V13_Composite_3F",
        "factors": [
            ("add_rev_amp_vwap", 1/3, "Core reversal"),
            ("add_mf_amp_vwap",  1/3, "Money flow reversal"),
            ("mul_rev_vol_adj",  1/3, "Multiplicative vol-adj reversal"),
        ],
        "cost_per_side": 0.0015,  # 15bp
        "insample_end": "2024-12-31",
        "oos_start": "2025-01-01",
    }
    
    factor_map = {e[0]: e[1] for e in FACTORS_CORE}
    strategy_names = [s[0] for s in strategy["factors"]]
    strategy_weights = [s[1] for s in strategy["factors"]]
    
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=5, use_mock_fallback=True)
    
    # Load data
    t0 = time.time()
    ev.evaluate("rank(ts_mean(returns, 5))", fast_mode=True)
    print(f"    Data loaded: {ev._price_df.shape} ({time.time()-t0:.1f}s)")
    
    # Compute factor values
    factor_series = {}
    t0 = time.time()
    for name in strategy_names:
        expr = factor_map[name]
        factor_series[name] = ev._parse_fn(expr, ev._price_df)
    print(f"    Factor values computed ({time.time()-t0:.1f}s)")
    
    # Build composite signal
    df = ev._price_df[["trade_date", "stock_code"]].copy()
    for name in strategy_names:
        df[name] = factor_series[name].values
    df["fwd_ret"] = ev._forward_returns.values
    df["fwd_ret"] = df["fwd_ret"].fillna(0.0)
    
    # For each date, z-score each factor, then equal-weight composite
    dates_sorted = sorted(df["trade_date"].unique())
    signals = []
    forward_rets = []
    
    for dt in dates_sorted:
        day_data = df[df["trade_date"] == dt].copy()
        if len(day_data) < 30:
            continue
        
        # Compute composite signal
        composite = np.zeros(len(day_data))
        has_data = np.ones(len(day_data), dtype=bool)
        for name, w in zip(strategy_names, strategy_weights):
            vals = day_data[name].values
            # z-score within day
            mu, sigma = np.nanmean(vals), np.nanstd(vals)
            if sigma < 1e-10:
                has_data[:] = False
                continue
            z = (vals - mu) / sigma
            composite += w * z
            has_data &= ~np.isnan(vals)
        
        composite[~has_data] = np.nan
        
        # Rank within day
        valid = ~np.isnan(composite)
        if valid.sum() < 20:
            continue
        
        ranks = np.zeros(len(composite))
        ranks[valid] = rankdata(composite[valid])
        ranks[~valid] = np.nan
        
        # Long top 30%, short bottom 30%
        n_valid = valid.sum()
        n_long = max(1, int(n_valid * 0.3))
        n_short = max(1, int(n_valid * 0.3))
        
        long_mask = (ranks > n_valid - n_long) & valid
        short_mask = (ranks <= n_short) & valid
        
        # Forward return (h=5)
        # fwd_ret is already aligned via ev._forward_returns
        long_ret = np.nanmean(day_data["fwd_ret"].values[long_mask]) if long_mask.sum() > 0 else 0
        short_ret = np.nanmean(day_data["fwd_ret"].values[short_mask]) if short_mask.sum() > 0 else 0
        ls_return = long_ret - short_ret
        
        # Cost (2 × per side for round-trip, but we apply per rebalance)
        cost = strategy["cost_per_side"] * 2
        ls_return_net = ls_return - cost
        
        signals.append({
            "date": dt,
            "n_long": int(long_mask.sum()),
            "n_short": int(short_mask.sum()),
            "long_ret": float(long_ret),
            "short_ret": float(short_ret),
            "ls_return_gross": float(ls_return),
            "ls_return_net": float(ls_return_net),
            "period": "insample" if dt < pd.Timestamp(strategy["insample_end"]) else "oos",
        })
    
    # Compute performance stats
    df_signals = pd.DataFrame(signals)
    
    results = {}
    for period_name, period_label in [("insample", "2024-01 to 2024-12"), ("oos", "2025-01 to 2025-06"), ("all", "2024-01 to 2025-06")]:
        if period_name == "all":
            subset = df_signals
        else:
            subset = df_signals[df_signals["period"] == period_name]
        if len(subset) < 5:
            continue
        
        gross_rets = subset["ls_return_gross"].values
        net_rets = subset["ls_return_net"].values
        
        sharpe_gross = np.mean(gross_rets) / max(np.std(gross_rets, ddof=1), 1e-10) * np.sqrt(252)
        sharpe_net = np.mean(net_rets) / max(np.std(net_rets, ddof=1), 1e-10) * np.sqrt(252)
        
        cum_gross = np.cumprod(1 + gross_rets)
        cum_net = np.cumprod(1 + net_rets)
        
        # Max drawdown
        peak_gross = np.maximum.accumulate(cum_gross)
        dd_gross = (cum_gross - peak_gross) / peak_gross
        max_dd_gross = float(np.min(dd_gross))
        
        peak_net = np.maximum.accumulate(cum_net)
        dd_net = (cum_net - peak_net) / peak_net
        max_dd_net = float(np.min(dd_net))
        
        # Hit rate
        hit_rate = float(np.mean(gross_rets > 0))
        hit_rate_net = float(np.mean(net_rets > 0))
        
        # Annualized return
        ann_ret_gross = float(np.mean(gross_rets) * 252)
        ann_ret_net = float(np.mean(net_rets) * 252)
        
        results[period_name] = {
            "period": period_label,
            "n_trades": len(subset),
            "ann_ret_gross": round(ann_ret_gross, 4),
            "ann_ret_net": round(ann_ret_net, 4),
            "sharpe_gross": round(sharpe_gross, 4),
            "sharpe_net": round(sharpe_net, 4),
            "max_dd_gross": round(max_dd_gross, 4),
            "max_dd_net": round(max_dd_net, 4),
            "hit_rate_gross": round(hit_rate, 4),
            "hit_rate_net": round(hit_rate_net, 4),
            "calmar_gross": round(ann_ret_gross / max(abs(max_dd_gross), 0.001), 4),
            "calmar_net": round(ann_ret_net / max(abs(max_dd_net), 0.001), 4),
        }
    
    output = {
        "generated_at": datetime.now().isoformat(),
        "pool": pool,
        "strategy": strategy,
        "results": results,
        "n_signals": len(signals),
    }
    
    out_path = os.path.join(OUTPUT_DIR, "v13_strategy_test.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"    Strategy test saved: {out_path}")
    
    # Print summary
    print(f"\n  Strategy: {strategy['name']}")
    for name, w, desc in strategy["factors"]:
        print(f"    {name:<28s} weight={w:.2f}  {desc}")
    print(f"    Cost: {strategy['cost_per_side']:.4f} per side")
    print()
    
    for period_name, r in results.items():
        print(f"  [{period_name.upper()}] {r['period']}")
        print(f"    Sharpe (gross/net): {r['sharpe_gross']:.3f} / {r['sharpe_net']:.3f}")
        print(f"    Ann Ret (gross/net): {r['ann_ret_gross']:.2%} / {r['ann_ret_net']:.2%}")
        print(f"    Max DD (gross/net):  {r['max_dd_gross']:.2%} / {r['max_dd_net']:.2%}")
        print(f"    Calmar (gross/net):  {r['calmar_gross']:.2f} / {r['calmar_net']:.2f}")
        print(f"    Hit Rate: {r['hit_rate_gross']:.0%} / {r['hit_rate_net']:.0%} (gross/net)")
        print(f"    N trades: {r['n_trades']}")
    
    return output


# ======================================================================
# PART 4: Horizon Sensitivity
# ======================================================================
def run_horizon_sensitivity(pool="csi1000", horizons=[5, 10, 20]):
    """Test the best multiplicative factors at multiple horizons."""
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    
    print(f"\n  ── Horizon Sensitivity: {pool} h={horizons} ──")
    
    # Select multiplicative factors + best additive for comparison
    test_factors = [
        e for e in FACTORS_CORE 
        if e[0].startswith("mul_") or e[0] in ("add_rev_amp_vwap", "add_mf_amp_vwap", "add_lv_amp")
    ]
    names = [e[0] for e in test_factors]
    expressions = [e[1] for e in test_factors]
    
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=5, use_mock_fallback=True)
    
    horizon_results = {}
    for h in horizons:
        print(f"\n    h={h}...")
        t0 = time.time()
        results = ev.batch_evaluate(expressions, stock_pool=pool, horizon=h, max_workers=8)
        elapsed = time.time() - t0
        
        h_data = {}
        for i, entry in enumerate(results):
            m = entry.metrics if hasattr(entry, "metrics") else {}
            h_data[names[i]] = {
                "ic": m.get("rank_ic", 0) or 0,
                "ir": m.get("ic_ir", 0) or 0,
                "sharpe": m.get("sharpe", 0) or 0,
                "to": m.get("turnover", 1.0) or 1.0,
            }
        horizon_results[h] = h_data
        print(f"      {elapsed:.1f}s for {len(expressions)} factors")
    
    output = {
        "generated_at": datetime.now().isoformat(),
        "pool": pool,
        "horizons": horizons,
        "results": {},
    }
    for h in horizons:
        output["results"][f"h{h}"] = horizon_results[h]
    
    out_path = os.path.join(OUTPUT_DIR, "v13_horizon_sensitivity.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n    Horizon sensitivity saved: {out_path}")
    
    # Print summary
    print(f"\n    {'Factor':<28s} ", end="")
    for h in horizons:
        print(f"IC_h{h:<2d} {'IR_h'+str(h):>9s} ", end="")
    print()
    print(f"    {'─'*70}")
    
    for name in names:
        print(f"    {name[:26]:<26s} ", end="")
        for h in horizons:
            d = horizon_results[h].get(name, {})
            ic = d.get("ic", 0)
            ir = d.get("ir", 0)
            print(f"{ic:>+7.4f} {ir:>+7.4f} ", end="")
        print()
    
    return output


# ======================================================================
# PART 5: New DeepSeek Multiplicative Factors (Round 2)
# ======================================================================
def run_new_deepseek_factors(pool="csi1000", horizon=5):
    """Evaluate new DeepSeek-generated multiplicative factors."""
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    
    print(f"\n  ── New DeepSeek Factors (Round 2): {pool} h={horizon} ──")
    
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    
    formulas = [e[1] for e in NEW_FACTORS_DEEPSEEK]
    names = [e[0] for e in NEW_FACTORS_DEEPSEEK]
    descriptions = [e[2] for e in NEW_FACTORS_DEEPSEEK]
    
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=8)
    elapsed = time.time() - t0
    
    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        d = {
            "name": names[i],
            "expression": formulas[i],
            "description": descriptions[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)
    
    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    
    output = {
        "generated_at": datetime.now().isoformat(),
        "pool": pool,
        "horizon": horizon,
        "n_factors": len(output_results),
        "source": "deepseek_llm_round2",
        "results": output_results,
    }
    
    out_path = os.path.join(OUTPUT_DIR, "v13_deepseek_mult2.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"    Saved: {out_path}")
    
    # Print
    print(f"\n    {'Factor':<30s} {'IC':>9s} {'IR':>9s} {'Sharpe':>9s} {'TO':>7s} {'Path':<7s}")
    print(f"    {'─'*75}")
    for d in output_results:
        path_mark = "✓" if d["metric_path"] == "full" else "~"
        print(f"    {d['name'][:28]:<30s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>6.2f} {path_mark:<1s} {d['metric_path'][:7]}")
    
    return output


# ======================================================================
# MAIN
# ======================================================================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-crosspool", action="store_true", help="Skip cross-pool IC evaluation")
    parser.add_argument("--skip-correlation", action="store_true", help="Skip correlation matrix")
    parser.add_argument("--skip-strategy", action="store_true", help="Skip strategy backtest")
    parser.add_argument("--skip-horizon", action="store_true", help="Skip horizon sensitivity")
    parser.add_argument("--skip-deepseek", action="store_true", help="Skip new DeepSeek factors")
    parser.add_argument("--pool", default="csi1000", help="Default pool")
    args = parser.parse_args()
    
    print("=" * 90)
    print("  V13 Comprehensive Factor Mining — 5 Economic Perspectives")
    print("  Generated:", datetime.now().strftime("%Y-%m-%d %H:%M"))
    print("=" * 90)
    
    t_start = time.time()
    
    # Part 1: Cross-pool IC table
    if not args.skip_crosspool:
        print("\n" + "=" * 90)
        print("  PART 1: Cross-Pool IC Table")
        print("=" * 90)
        pool_ics = run_cross_pool_evaluation(args)
    else:
        print("\n  Skipping Part 1 (--skip-crosspool)")
    
    # Part 2: Correlation Matrix
    if not args.skip_correlation:
        print("\n" + "=" * 90)
        print("  PART 2: Factor Correlation Matrix")
        print("=" * 90)
        corr = compute_correlation_matrix(pool=args.pool)
    else:
        print("\n  Skipping Part 2 (--skip-correlation)")
    
    # Part 3: Strategy Test
    if not args.skip_strategy:
        print("\n" + "=" * 90)
        print("  PART 3: Strategy-Level Backtest")
        print("=" * 90)
        strat = run_strategy_test(pool="csi500")
    else:
        print("\n  Skipping Part 3 (--skip-strategy)")
    
    # Part 4: Horizon Sensitivity
    if not args.skip_horizon:
        print("\n" + "=" * 90)
        print("  PART 4: Horizon Sensitivity")
        print("=" * 90)
        horiz = run_horizon_sensitivity(pool=args.pool)
    else:
        print("\n  Skipping Part 4 (--skip-horizon)")
    
    # Part 5: New DeepSeek Factors
    if not args.skip_deepseek:
        print("\n" + "=" * 90)
        print("  PART 5: New DeepSeek Multiplicative Factors (Round 2)")
        print("=" * 90)
        deepseek = run_new_deepseek_factors(pool=args.pool)
    else:
        print("\n  Skipping Part 5 (--skip-deepseek)")
    
    elapsed = time.time() - t_start
    print("\n" + "=" * 90)
    print(f"  V13 Analysis complete: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"  Outputs in: {OUTPUT_DIR}")
    print("=" * 90)


if __name__ == "__main__":
    main()
