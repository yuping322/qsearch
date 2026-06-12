#!/usr/bin/env python3
"""快速评估 category8 新因子 — 仅评估目标因子"""
import sys, os, json, time, warnings, logging
warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

from qsearch.strategy._loader import load_yaml
from qsearch.strategy._runner import run_mining
from qsearch.strategy._config import MiningConfig

YAML_PATH = os.path.join(os.path.dirname(__file__), "research_factors.yaml")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output", "research")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_NAMES = [
    "margin_price_convergence", "smart_money_north_margin",
    "sell_short_interest", "synthetic_lending_rate",
    # MPC × Value
    "mpc_x_value_sumrank", "mpc_x_value_indneut", "mpc_x_ps", "mpc_x_pe",
    # Weekly-frequency MPC
    "mpc_biweekly", "mpc_weekly_smooth", "mpc_weekly_long",
    # Cross-sectional residual
    "mpc_indsize_neutral", "mpc_cap_neutral", "mpc_triple_neutral",
    # MPC × Volatility
    "mpc_div_vol", "mpc_x_margin_vol", "mpc_x_range_vol", "mpc_x_invvol_keep",
    # Margin repayment
    "margin_repayment_rate", "margin_repayment_panic",
    "margin_repayment_vol", "margin_repayment_accel",
    # Existing benchmarks
    "value_pb_ind_neutral", "roa_ind_neutral", "consistent_momentum_6m",
    "high_52w_risk_adj", "trend_following_risk_adj",
    "dispersion_trade_proxy", "limit_pressure_combo",
    "margin_north_divergence", "margin_buy_momentum",
]

print("="*70)
print("  Fast Eval: category8 New Factors (CSI500 h=5)")
print("="*70)

all_factors = load_yaml(YAML_PATH, group=None)
print(f"  YAML: {len(all_factors)} total factors")

seen = set()
targets = []
for f in all_factors:
    if f.name in TARGET_NAMES and f.name not in seen:
        seen.add(f.name)
        targets.append(f)
print(f"  Selected: {len(targets)} unique factors")
for f in targets:
    print(f"    {f.name}")

cfg = MiningConfig(
    name="category8_eval_csi500_h5",
    pool="csi500",
    horizon=5,
    fast_mode=True,
    force_oos=False,
    checkpoint=True,
    write_to_zoo=False,
    output_dir=OUTPUT_DIR,
    verbose=False,
)

t0 = time.time()
results = run_mining(targets, config=cfg)
elapsed = time.time() - t0

print(f"\n{'='*70}")
print(f"  Done: {len(results)} factors in {elapsed:.1f}s")
print(f"{'='*70}")
print(f"\n  {'Factor':<32s} {'Grade':<5s} {'IC_Sharpe':<8s} {'Rank_IC':<8s} {'Sharpe':<8s}")
print(f"  {'─'*66}")
results.sort(key=lambda r: r.sharpe if hasattr(r,'sharpe') else 0, reverse=True)
for r in results:
    d = r.to_dict() if hasattr(r,'to_dict') else getattr(r,'__dict__',{})
    print(f"  {d.get('name','?'):<32s} {d.get('grade','?'):<5s} {d.get('ic_ir',0):<8.3f} {d.get('rank_ic',0):<8.4f} {d.get('sharpe',0):<8.3f}")

output = [r.to_dict() if hasattr(r,'to_dict') else r for r in results]
with open(os.path.join(OUTPUT_DIR, "category8_eval_results.json"), "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\n  Saved: {OUTPUT_DIR}/category8_eval_results.json")
