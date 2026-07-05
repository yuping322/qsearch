"""A4_ref Phase 4: L1 (DSR) + L2 (Purged Walk-Forward CV) 过拟合校验.
使用 Phase 3 raw baseline 的每日 NAV 序列.
"""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
from qsearch.hybrid._deflated_sharpe import compute_deflated_sharpe_ratio, compute_dsr_for_strategy
from qsearch.hybrid._purged_cv import purged_walk_forward_cv

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "output", "a4_ref_analysis")
os.makedirs(OUT_DIR, exist_ok=True)

print("[Phase 4] L1/L2 Overfitting Validation")

# 1. Load NAV from Phase 3 raw baseline (2024+ period)
nav = pd.read_csv(os.path.join(OUT_DIR, "v2_raw_nav.csv"), index_col=0, parse_dates=True).iloc[:, 0]
rets = nav.pct_change().dropna()
print(f"  NAV loaded: {len(nav)} days ({nav.index[0].date()} ~ {nav.index[-1].date()})")
print(f"  Returns: {len(rets)} obs, mean={rets.mean():.4%}, std={rets.std():.4%}")

# ── L1: Deflated Sharpe Ratio ──
# Trial count: A4 family variants ~ 18 (5H×3pool + neutralized variants), round up to 20
N_TRIALS = 20
skew = float(rets.skew())
kurt = float(rets.kurt()) + 3.0
obs_sr = float(rets.mean() / rets.std() * np.sqrt(252))

dsr_short = compute_dsr_for_strategy(rets, num_trials=N_TRIALS)
dsr_full = compute_deflated_sharpe_ratio(obs_sr, N_TRIALS, len(rets), skew, kurt)

print(f"\n── L1: Deflated Sharpe Ratio ──")
print(f"  Observed Sharpe: {obs_sr:.3f} (from rets), {dsr_full.get('observed_sr', 'N/A')}")
print(f"  DSR (full formula): {dsr_full.get('dsr', 'N/A')}, p={dsr_full.get('p_value', 'N/A')}")
print(f"  DSR (from series):  {dsr_short.get('dsr', 'N/A')}")
print(f"  Num trials (N): {N_TRIALS}")
l1_pass = dsr_full.get("p_value", 1.0) < 0.05
print(f"  L1 verdict: {'PASS ✓' if l1_pass else 'FAIL ✗'} (p<0.05 required)")

# ── L2: Purged Walk-Forward CV ──
# Build returns_by_factor (date × 1 factor — single strategy)
ret_factor = rets.to_frame("A4_ref_v2_raw")
cv = purged_walk_forward_cv(ret_factor, n_splits=5, purge_pct=0.1)
print(f"\n── L2: Purged Walk-Forward CV ──")
print(f"  n_splits={5}, purge=10%")
if "error" in cv:
    print(f"  Error: {cv['error']}")
else:
    print(f"  avg_train_sharpe={cv.get('avg_train_sharpe', 'N/A'):.3f}")
    print(f"  avg_test_sharpe={cv.get('avg_test_sharpe', 'N/A'):.3f}")
    print(f"  sharpe_decay={cv.get('sharpe_decay', 'N/A'):.3f}")
    decay = cv.get("sharpe_decay", 0)
    test_sharpe = cv.get("avg_test_sharpe", 0)
    l2_pass = test_sharpe > 0.3 and decay < 0.5
    print(f"  L2 verdict: {'PASS ✓' if l2_pass else 'FAIL ✗'} "
          f"(avg_test_sharpe>0.3 and decay<0.5 required)")
    if "folds" in cv:
        print(f"  Folds: {len(cv['folds'])}")
        for fi, f in enumerate(cv["folds"]):
            print(f"    Fold {fi}: train_SR={f.get('train_sharpe','N/A'):.3f}, "
                  f"test_SR={f.get('test_sharpe','N/A'):.3f}")

# ── Summary ──
print(f"\n{'='*50}")
print(f"  Overall: {'ALL PASS ✓ — Ready for Phase 5' if l1_pass and l2_pass else 'NOT READY ✗'}")
print(f"  L1 DSR: {'PASS' if l1_pass else 'FAIL'}  L2 CV: {'PASS' if l2_pass else 'FAIL'}")
print(f"{'='*50}")

# Save
result = {
    "generated_by": "scripts/a4_phase4_l1_l2.py",
    "data_source": "v2_raw_nav.csv",
    "n_trials": N_TRIALS,
    "l1_dsr": dsr_full if dsr_full else dsr_short,
    "l2_cv": cv,
    "verdict": {
        "l1_pass": l1_pass,
        "l2_pass": l2_pass,
        "overall": l1_pass and l2_pass,
    }
}
with open(os.path.join(OUT_DIR, "l1_l2_validation.json"), "w") as f:
    json.dump(result, f, indent=2, default=str)
print(f"\n  Saved -> output/a4_ref_analysis/l1_l2_validation.json")
