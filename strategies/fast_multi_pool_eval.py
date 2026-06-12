#!/usr/bin/env python3
"""
快速多池子×多周期 因子评估 — 只评估 RESEARCH 中引用的 30 个因子。
直接从 YAML 加载 FactorSpec，过滤后传入 run_mining，避免评估全部 99 个因子。
"""
import sys, os, json, time, warnings, logging
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qsearch.strategy._loader import load_yaml
from qsearch.strategy._runner import run_mining
from qsearch.strategy._config import MiningConfig
from qsearch.data.provider import DataProvider

OUTPUT_DIR = "output/research"
os.makedirs(OUTPUT_DIR, exist_ok=True)
RESEARCH_YAML = os.path.join(os.path.dirname(__file__), "research_factors.yaml")

# 只评估这些 YAML factor names (来自 YAML_TO_REF mapping 的唯二键集)
TARGET_FACTORS = {
    "short_term_reversal_1w", "short_term_reversal_5d",
    "earnings_reversal_proxy", "earnings_drift_reversal",
    "month_end_proxy", "payday_proxy", "options_expiry_proxy",
    "small_cap_premium", "small_cap_market_cap", "small_cap_ind_neutral",
    "value_pb_low", "value_ps_low", "value_pe_low", "value_pb_ind_neutral", "value_combined",
    "low_vol_returns_20", "low_vol_pct_60", "low_vol_hybrid", "low_vol_ind_neutral",
    "anti_beta_market_corr", "anti_beta_vol_adjusted",
    "basic_momentum_20d", "basic_momentum_60d", "basic_momentum_raw_20d",
    "residual_momentum_ind_neut", "residual_momentum_demean",
    "consistent_momentum_6m", "consistent_momentum_filtered",
    "asset_growth_effect", "equity_growth_effect", "asset_growth_ind_neutral",
    "roa_effect_raw", "roa_ind_neutral", "roa_roe_combined", "roa_roe_growth",
    "earnings_premium_proxy", "earnings_surprise_momentum",
    "earnings_quality_ocf", "earnings_quality_netprofit_margin",
    "industry_momentum_60d", "industry_momentum_20d", "industry_momentum_risk_adj",
    "smart_factor_momentum", "smart_factor_value_mom",
    "mom_rev_vol_combo", "mom_rev_refined",
    "style_rotation_simple",
    "synthetic_lending_rate", "margin_sentiment",
    "vol_risk_premium_proxy", "vol_risk_premium_stable",
    "trend_following_3m", "trend_following_6m", "trend_following_risk_adj", "trend_following_ema_cross",
    "high_52w_effect", "high_52w_risk_adj", "high_52w_momentum",
    "fscore_short_reversal", "fscore_simple", "fscore_reversal_combo",
    "sell_short_interest", "margin_change_momentum",
    "asset_growth_momentum", "asset_growth_momentum_refined",
    "dispersion_trade_proxy", "fund_momentum_proxy",
    "december_effect_proxy",
    "cross_sectional_dispersion_proxy",
    "market_liquidity_rotation", "market_liquidity_delta",
    "margin_sentiment_buy", "margin_price_convergence",
    "turnover_anomaly", "turnover_volume_ratio",
    "limit_order_pressure_up", "limit_order_pressure_down",
}

def eval_pool(pool: str, horizon: int = 5):
    print(f"\n{'='*60}")
    print(f"  Evaluating pool={pool} h={horizon}")
    print(f"{'='*60}")
    
    # Load all factors from YAML
    all_factors = load_yaml(RESEARCH_YAML, group=None)
    print(f"  Loaded {len(all_factors)} factors from YAML")
    
    # Filter to only target factors
    factors = [f for f in all_factors if f.name in TARGET_FACTORS]
    print(f"  Filtered to {len(factors)} target factors")
    
    if not factors:
        print("  No target factors found!")
        return {}
    
    cfg = MiningConfig(
        name=f"fast_eval_{pool}_h{horizon}",
        pool=pool,
        horizon=horizon,
        fast_mode=True,
        force_oos=False,
        checkpoint=True,
        write_to_zoo=False,
        output_dir=OUTPUT_DIR,
        verbose=True
    )
    
    t0 = time.time()
    results = run_mining(factors, config=cfg)
    elapsed = time.time() - t0
    print(f"  Completed {len(results)} factors in {elapsed:.1f}s")
    
    results_dict = {}
    for r in results:
        d = r.to_dict() if hasattr(r, 'to_dict') else r
        results_dict[d.get('name', '?')] = d
    return results_dict

def main():
    POOLS = ["csi500", "hs300", "csi1000"]
    HORIZON = 5
    
    all_results = {}
    for pool in POOLS:
        all_results[pool] = eval_pool(pool, HORIZON)
    
    # Save combined results
    output = {
        "generated_at": datetime.now().isoformat(),
        "pools": POOLS,
        "horizon": HORIZON,
        "n_factors_per_pool": {p: len(r) for p, r in all_results.items()},
        "results": all_results
    }
    
    out_path = os.path.join(OUTPUT_DIR, "fast_multi_pool_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}")
    
    # Print summary
    print("\n\n=== CROSS-POOL FACTOR COMPARISON ===")
    print(f"{'Factor':<30} | {'CSI500 Sharpe':<14} {'HS300 Sharpe':<14} {'CSI1000 Sharpe':<14}")
    print("-" * 75)
    
    # Get all factor names
    all_fnames = set()
    for pr in all_results.values():
        all_fnames.update(pr.keys())
    
    for fname in sorted(all_fnames):
        vals = []
        for pool in POOLS:
            r = all_results.get(pool, {}).get(fname, {})
            s = r.get('sharpe', None)
            if s is not None:
                vals.append(f"{s:>+8.3f}")
            else:
                vals.append(f"{'N/A':>8}")
        print(f"{fname:<30} | {vals[0]:<14} {vals[1]:<14} {vals[2]:<14}")

if __name__ == "__main__":
    main()
