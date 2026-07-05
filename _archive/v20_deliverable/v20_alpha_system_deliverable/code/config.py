"""
V20+ Alpha System — Configuration Parameters

All modifiable parameters for the factor system.
Edit this file to adjust backtest behavior, factor computation, and risk controls.
"""

import os

# ── Data paths —––––––––––––––––––––––––––––––––––––––––––––
# Default: expects to be run from qsearch/ directory
QSEARCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FWD_RET_PATH = os.path.join(QSEARCH_DIR, "data", "fwd_ret_5d.parquet")
INDUSTRY_MAP_PATH = os.path.join(QSEARCH_DIR, "data", "industry_map_v9.json")
V11_COMPARE_PATH = os.path.join(QSEARCH_DIR, "output", "weekly_v11_analysis_v2.parquet")
STANDARD_COMPARE_PATH = os.path.join(QSEARCH_DIR, "output", "stock_picks_analysis_0623.json")
CACHE_DIR = os.path.join(QSEARCH_DIR, "output", "factor_data", "v20")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__)) + "/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# ── Universe —––––––––––––––––––––––––––––––––––––––––––––––
STOCK_UNIVERSE = "csi500"        # Stock pool identifier
PRICE_START = "2025-12-01"       # Price lookback start (for factor computation)
PRICE_END = "2026-06-22"         # Price data end date
TEST_START = "2026-03-16"        # Backtest period start (for weekly rolls)
FWD_RET_MIN_DATE = "2026-03-01"  # Filter fwd_ret to >= this date

# ── Portfolio parameters —––––––––––––––––––––––––––––––––––
N_PICKS = 10                     # Top-N stocks per weekly rebalance
FWD_RET_CLIP_PCT = 30.0          # Winsorize 5-day fwd returns to ±this %% (decimal)
FWD_RET_SCALE = 100.0            # fwd_ret stored as percentage, divide by this

# ── Factor computation —–––––––––––––––––––––––––––––––––––
USE_CACHE = True                 # Reuse cached factor values if available

# ── IC analysis —––––––––––––––––––––––––––––––––––––––––––
IC_MIN_SAMPLES = 10              # Minimum stocks for IC computation

# ── Direction names —––––––––––––––––––––––––––––––––––––––
DIR_NAMES = {
    "d1": "D1-跨算子组合(decay_linear+ts_corr)",
    "d2": "D2-尾部风险(skew/kurt)",
    "d3": "D3-换手率结构(turnover_rate)",
    "d4": "D4-估值动量(pe/pb变化率)",
    "d5": "D5-截面时序交叉(group_rank/group_zscore)",
    "d6": "D6-时序动量截面化(ts_argmax/ts_argmin)",
}
DIR_ORDER = ["d1", "d2", "d3", "d4", "d5", "d6"]
