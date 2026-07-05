"""
V20+ Alpha System — Configuration Parameters

All modifiable parameters for the backtest system.
Edit this file to adjust backtest behavior, factor computation, and risk controls.
"""

import os
import sys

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
PRICE_START = "2023-01-01"       # Price lookback start (2+ years lookback)
PRICE_END = "2026-06-23"         # Price data end date (today)
TEST_START = "2023-04-08"        # Backtest period start (3 months warm-up)
FWD_RET_MIN_DATE = "2023-01-01"  # Filter fwd_ret to >= this date

# ── Portfolio parameters —––––––––––––––––––––––––––––––––––
N_PICKS = 20                     # Top-N stocks per weekly rebalance (more diversification)
FWD_RET_CLIP_PCT = 30.0          # Winsorize 5-day fwd returns to ±this %% (decimal)
FWD_RET_SCALE = 100.0            # fwd_ret stored as percentage, divide by this

# ── Factor computation —–––––––––––––––––––––––––––––––––––
USE_CACHE = True                # Reuse cached factor values if available
FORCE_RECOMPUTE = False          # Skip cache and recompute all factors

# ── IC-weighted composite & risk —––––––––––––––––––––––––––––
IC_MIN_SAMPLES = 10
IC_LOOKBACK_WEEKS = 16           # 12-week IC lookback (faster adaptation to regime changes)
IC_LONG_LOOKBACK = 96            # 96-week IC lookback for factor ranking
IR_USE_MEAN_STD = True            # Use IR (mean_ic/std_ic) — penalizes noisy/high-variance factors, more robust
TX_COST_PCT = 0.15               # 0.15%/wk transaction cost (51% avg turnover × 0.3% round trip)               # Transaction cost deduction per week (%)
STAT_SIGNIFICANCE_LEVEL = 0.05   # Statistical significance level for tests
MAX_DIR_WEIGHT = 0.30           # Max 30% weight per direction to prevent over-concentration

# ── Direction names —––––––––––––––––––––––––––––––––––––––
DIR_NAMES = {
    "d1": "D1-跨算子组合(decay_corr)",
    "d2": "D2-尾部风险(skew/kurt)",
    "d3": "D3-换手率结构(turnover_rate)",
    "d4": "D4-估值动量(pe/pb变化率)",
    "d5": "D5-截面时序交叉(group)",
    "d6": "D6-时序动量截面化(ts_argmax/ts_argmin)",
}
DIR_ORDER = ["d1", "d2", "d3", "d4", "d5", "d6"]

# ── Default stock pick target date (2026-06-22 Monday) —───
TARGET_DATE = "2026-06-22"
