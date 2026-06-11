#!/usr/bin/env python3
"""快速测试 — 真实数据评估 2 个因子 (csi500, fast_mode=True)"""
import sys, os, warnings
warnings.filterwarnings('ignore')
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
sys.path.insert(0, os.path.join(SCRIPT_DIR, ".."))
os.environ.setdefault("QUANTGPT_CACHE_ROOT", "/Users/fengzhi/Downloads/git2/QuantGPT/data")

from qsearch.strategy._runner import run_mining

factors = [
    ("clv_20",          "rank((close - low) / (high - low + 0.001))"),
    ("force_index_13",  "rank(ema(ts_delta(close, 1) * volume, 13))"),
]
print(f"Testing {len(factors)} factors on csi500 h=5 fast=True\n", flush=True)
results = run_mining(factors, pool="csi500", horizon=5, fast_mode=True, checkpoint=False, name="test_load", output_dir="output/research")
print(f"\nDone: {len(results)} factors\n", flush=True)
for r in results:
    d = r.to_dict() if hasattr(r,"to_dict") else {}
    name = d.get("name","?")
    grade = d.get("grade","?")
    ic_ir = d.get("ic_ir",0) or 0
    rank_ic = d.get("rank_ic",0) or 0
    sharpe = d.get("sharpe",0) or 0
    print(f"  {name:<24s} grade={grade:<6s} IC_IR={ic_ir:<8.4f} Rank_IC={rank_ic:<10.4f} Sharpe={sharpe:<8.4f}", flush=True)
