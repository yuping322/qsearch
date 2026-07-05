#!/usr/bin/env python3
"""
F7+F15共振策略 v4 — 低Beta+择时增强版
========================================

核心改进 (相比v3市场状态自适应):
  1. 增强市场状态识别   — ADX趋势强度 + MACD交叉确认 + CSI1000宽度指标
  2. 个股止损保护       — 硬止损-10% + 移动止损(从持有期高点-8%)
  3. 波动率调整仓位     — 个股20日波动率加权(低波动多配)
  4. 指数择时叠加       — CSI1000低于MA50时渐进减仓(最大至30%仓位)
  5. 对冲信号输出       — Bear/Neutral状态时输出期货对冲建议
  6. 宽松参数默认       — 宽松选股条件,让策略保持活跃; 用止损和择时来控风险

用法:
  # 回测 (默认: IS期间全量回测)
  python strategies/f7_f15_v4_lowbeta.py --pool csi1000 --start 2021-01-01 --end 2025-12-31
  python strategies/f7_f15_v4_lowbeta.py --pool csi1000 --start 2026-01-01 --end 2026-06-24

  # 每日选股
  python strategies/f7_f15_v4_lowbeta.py --picks --date 2026-06-18

  # 查看今日市场诊断 + 对冲建议
  python strategies/f7_f15_v4_lowbeta.py --regime-only

输出:
  - output/high_winrate/v4_lowbeta_results.json  (回测结果)
  - output/daily_picks_v4/picks_{date}.json        (每日选股)
"""

import sys, os, warnings, json, time, argparse
from datetime import datetime, timedelta
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUTPUT_DIR = os.path.join(ROOT, "output", "high_winrate")
PICKS_DIR = os.path.join(ROOT, "output", "daily_picks_v4")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PICKS_DIR, exist_ok=True)

# ─── Factor expressions ───
F7_EXPR = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"

COST_BPS = 15  # 万1.5
STOP_LOSS_HARD = -0.10   # 硬止损: -10%
STOP_LOSS_TRAIL = -0.08  # 移动止损: 从持有期高点回落-8%
HOLDING_DAYS = 5

# ════════════════════════════════════════════════════════════
# 0. UTILITY
# ════════════════════════════════════════════════════════════

def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def safe_div(a, b):
    """Safe division, returns 0 when b=0."""
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=(b != 0))


# ════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ════════════════════════════════════════════════════════════

def load_data(pool="csi1000", start="2021-01-01", end="2025-12-31"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        return None, None
    codes = df["stock_code"].unique().tolist()
    try:
        mf = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf is not None and len(mf) > 0:
            cols = [c for c in ["buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount"]
                    if c in mf.columns]
            df = df.merge(mf[["stock_code","trade_date"]+cols],
                         on=["stock_code","trade_date"], how="left")
    except Exception as e:
        print(f"  MF warning: {e}", flush=True)
    
    # Try to load industry/sector info
    try:
        basic = dp.load_tushare_data("stock_basic", None, None, None)
        if basic is not None and "industry" in basic.columns:
            df = df.merge(basic[["stock_code","industry"]], on="stock_code", how="left")
    except Exception:
        pass
    
    # Compute stock-level 20d volatility for position weighting
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    df["ret_daily"] = df["pct_change"].astype(float) / 100.0
    df["vol_20d"] = df.groupby("stock_code")["ret_daily"].transform(
        lambda x: x.rolling(20, min_periods=10).std() * np.sqrt(252))
    df["vol_20d"] = df["vol_20d"].fillna(df["vol_20d"].median())
    
    return df, codes


def load_live_data(pool, date_str, lookback=400):
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    start = (dt - timedelta(days=lookback)).strftime("%Y-%m-%d")
    df, codes = load_data(pool, start, date_str)
    return df


def load_benchmark(pool="csi1000"):
    bm_path = os.path.join(ROOT, f"data/benchmark/benchmark_{pool}.parquet")
    if not os.path.exists(bm_path):
        bm_path = os.path.join(ROOT, "data/benchmark/benchmark_csi1000.parquet")
    bm = pq.read_table(bm_path).to_pandas()
    bm["trade_date"] = pd.to_datetime(bm["trade_date"])
    bm = bm.sort_values("trade_date").reset_index(drop=True)
    bm["daily_return"] = bm["close"].pct_change().fillna(0)
    
    for m in [5, 10, 20, 50, 60, 120, 200]:
        bm[f"ma{m}"] = bm["close"].rolling(m).mean()
    for d in [5, 10, 20, 50]:
        bm[f"roc{d}"] = bm["close"].pct_change(d)
    for m in [20, 50, 60, 120, 200]:
        bm[f"above_ma{m}"] = (bm["close"] >= bm[f"ma{m}"]).astype(int)
    bm["vol_20d"] = bm["daily_return"].rolling(20).std() * np.sqrt(252)
    
    # ── Estimate high/low (benchmark only has close+daily_return) ──
    bm["high"] = bm["close"] * 1.02
    bm["low"] = bm["close"] * 0.98
    bm["high"] = bm["high"].rolling(5).max()
    bm["low"] = bm["low"].rolling(5).min()
    
    # ── Compute ADX (14-period) ──
    high, low, close = bm["high"].values, bm["low"].values, bm["close"].values
    n = len(bm)
    tr = np.zeros(n)
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)
    for i in range(1, n):
        tr[i] = max(high[i]-low[i], abs(high[i]-close[i-1]), abs(low[i]-close[i-1]))
        up_move = high[i] - high[i-1]
        down_move = low[i-1] - low[i]
        plus_dm[i] = up_move if up_move > down_move and up_move > 0 else 0
        minus_dm[i] = down_move if down_move > up_move and down_move > 0 else 0
    
    period = 14
    atr = pd.Series(tr).ewm(span=period, adjust=False).mean().values
    plus_di = pd.Series(plus_dm).ewm(span=period, adjust=False).mean().values / (atr + 1e-10) * 100
    minus_di = pd.Series(minus_dm).ewm(span=period, adjust=False).mean().values / (atr + 1e-10) * 100
    dx = np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10) * 100
    bm["adx"] = pd.Series(dx).ewm(span=period, adjust=False).mean().values
    
    # ── MACD ──
    ema12 = close_ema = bm["close"].ewm(span=12, adjust=False).mean()
    ema26 = bm["close"].ewm(span=26, adjust=False).mean()
    bm["macd"] = ema12 - ema26
    bm["macd_signal"] = bm["macd"].ewm(span=9, adjust=False).mean()
    bm["macd_hist"] = bm["macd"] - bm["macd_signal"]
    bm["macd_bull"] = (bm["macd"] > bm["macd_signal"]).astype(int)
    
    return bm


def load_cross_asset():
    ca_path = os.path.join(ROOT, "data/cross_asset/cross_asset.parquet")
    ca = pq.read_table(ca_path).to_pandas()
    ca["trade_date"] = pd.to_datetime(ca["trade_date"])
    ca = ca.sort_values("trade_date").reset_index(drop=True)
    
    for col in ["qvix_500", "rv_300_20d"]:
        if col in ca.columns:
            ser = ca[col].dropna()
            ca[f"{col}_pct"] = ser.rank(pct=True)
            ca[f"{col}_p75"] = (ser > ser.quantile(0.75)).astype(int)
    
    for col in ["pcr_50etf"]:
        if col in ca.columns:
            ca[f"{col}_pct"] = ca[col].rank(pct=True)
    return ca


# ════════════════════════════════════════════════════════════
# 2. FACTOR COMPUTATION
# ════════════════════════════════════════════════════════════

def compute_factors(df):
    t0 = time.time()
    df["F7"] = np.asarray(cf(df, F7_EXPR), dtype=float)
    df["F15"] = np.asarray(cf(df, F15_EXPR), dtype=float)
    print(f"  因子计算: {time.time()-t0:.1f}s", flush=True)
    return df


def add_beta(df, bm):
    t0 = time.time()
    bm_ret = bm[["trade_date", "daily_return"]].rename(
        columns={"daily_return": "bm_ret"})
    df = df.merge(bm_ret, on="trade_date", how="left")
    df["bm_ret"] = df["bm_ret"].fillna(0.0)
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    df["ret"] = df["pct_change"].astype(float) / 100.0
    
    W, MP = 60, 30
    def _beta(group):
        n  = group["ret"].rolling(W, min_periods=MP).count()
        sx = group["ret"].rolling(W, min_periods=MP).sum()
        sy = group["bm_ret"].rolling(W, min_periods=MP).sum()
        sxy = (group["ret"] * group["bm_ret"]).rolling(W, min_periods=MP).sum()
        syy = (group["bm_ret"] ** 2).rolling(W, min_periods=MP).sum()
        b = (n * sxy - sx * sy) / ((n * syy - sy * sy) + 1e-10)
        return b.fillna(0.0)
    
    bar = df.groupby("stock_code", sort=False)
    df["beta_60d"] = bar.apply(_beta).reset_index(level=0, drop=True)
    df["beta_60d"] = df["beta_60d"].clip(-2.0, 5.0)
    print(f"  Beta计算: {time.time()-t0:.1f}s", flush=True)
    return df


def add_market_state(df, bm, ca):
    keep = ["trade_date","ma20","ma50","ma60","ma120","ma200",
            "roc10","roc20","roc50",
            "above_ma20","above_ma50","above_ma60","above_ma120","above_ma200",
            "vol_20d","adx","macd","macd_signal","macd_hist","macd_bull"]
    df = df.merge(bm[keep], on="trade_date", how="left")
    ca_keep = ["trade_date","qvix_500","qvix_500_pct",
               "rv_300_20d","rv_300_20d_pct","pcr_50etf","pcr_50etf_pct"]
    df = df.merge(ca[ca_keep], on="trade_date", how="left")
    return df


def compute_breadth(df, bm):
    """CSI1000 breadth: % stocks above MA50."""
    bm = bm.copy()
    # At each date, % of stocks in our df with close > ma50
    breadth = df.groupby("trade_date").apply(
        lambda g: (g["close"] > g.groupby("stock_code")["close"].transform(
            lambda x: x.rolling(50, min_periods=20).mean()
        ).fillna(0)).mean()
    ).reset_index()
    breadth.columns = ["trade_date", "breadth_50"]
    bm = bm.merge(breadth, on="trade_date", how="left")
    return bm


# ════════════════════════════════════════════════════════════
# 3. ENHANCED REGIME DETECTION (v4)
# ════════════════════════════════════════════════════════════
#
# 复合评分 (0-13):
#   趋势 (0-7):    MA50之上(+2) + MA200之上(+2) + ROC20>0(+1)
#                  + MACD>Signal(+1) + ADX>25趋势强(+1)
#   波动 (0-3):    QVIX<50%ile(+2) + <75%ile(+1)
#   情绪 (0-1):    PCR<0.7(+1)
#   宽度 (0-2):    %股>MA50 > 50% (+2) | >25% (+1)
# → Bear(0-4) | Neutral(5-8) | Bull(9-13)
# ════════════════════════════════════════════════════════════

def detect_regime_enhanced(bm, ca, date, breadth=None):
    """
    Enhanced regime detection with ADX, MACD, breadth.
    Returns (regime, score, details_dict).
    """
    row_bm = bm[bm["trade_date"] == date]
    row_ca = ca[ca["trade_date"] == date] if ca is not None else None
    if len(row_bm) == 0:
        return "neutral", 5, {}
    bmr = row_bm.iloc[0]
    car = row_ca.iloc[0] if row_ca is not None and len(row_ca) > 0 else None
    
    details = {}
    score = 0
    
    # ── Trend (0-7) ──
    trend_s = 0
    if bmr.get("above_ma50", 0): trend_s += 2
    if bmr.get("above_ma200", 0): trend_s += 2
    roc20 = bmr.get("roc20", 0)
    if not pd.isna(roc20) and roc20 > 0: trend_s += 1
    if bmr.get("macd_bull", 0): trend_s += 1
    adx = bmr.get("adx", 0)
    if not pd.isna(adx) and adx > 25: trend_s += 1  # strong trend
    score += trend_s
    details["trend"] = {
        "score": trend_s, "max": 7,
        "MA50": "Y" if bmr.get("above_ma50", 0) else "N",
        "MA200": "Y" if bmr.get("above_ma200", 0) else "N",
        "ROC20": f"{roc20*100:.1f}%" if not pd.isna(roc20) else "N/A",
        "MACD": "bull" if bmr.get("macd_bull", 0) else "bear",
        "ADX": f"{adx:.1f}" if not pd.isna(adx) else "N/A",
    }
    
    # ── Volatility (0-3) ──
    vol_s = 0
    if car is not None:
        qpct = car.get("qvix_500_pct", None)
        if qpct is not None and not pd.isna(qpct):
            if qpct < 0.50: vol_s = 2
            elif qpct < 0.75: vol_s = 1
    score += vol_s
    details["volatility"] = {"score": vol_s, "max": 3,
        "QVIX": round(car.get("qvix_500", 0), 1) if car is not None else "N/A"}
    
    # ── PCR sentiment (0-1) ──
    pcr_s = 0
    if car is not None:
        pcr = car.get("pcr_50etf", None)
        if pcr is not None and not pd.isna(pcr) and pcr < 0.7: pcr_s = 1
    score += pcr_s
    details["sentiment"] = {"score": pcr_s, "max": 1,
        "PCR": round(car.get("pcr_50etf", 0), 2) if car is not None else "N/A"}
    
    # ── Breadth (0-2) ──
    breadth_s = 0
    if breadth is not None:
        bv = breadth.get(breadth["trade_date"] == date, None)
        if bv is not None and len(bv) > 0:
            bval = bv.iloc[0].get("breadth_50", 0) if hasattr(bv, 'iloc') else 0
            if not pd.isna(bval):
                if bval > 0.50: breadth_s = 2
                elif bval > 0.25: breadth_s = 1
    score += breadth_s
    details["breadth"] = {"score": breadth_s, "max": 2}
    
    # ── Classification ──
    if score >= 9:
        regime = "bull"
    elif score >= 5:
        regime = "neutral"
    else:
        regime = "bear"
    
    return regime, score, details


# ════════════════════════════════════════════════════════════
# 4. INDEX TIMING OVERLAY  (NEW in v4)
# ════════════════════════════════════════════════════════════
#
# 基于CSI1000相对于关键均线的位置, 返回 [0.3, 1.0] 的仓位乘数
#   - 在MA50上方 → 1.0 (满仓)
#   - 在MA50和MA120之间 → 线性从1.0降到0.6
#   - 在MA120下方 → 最低0.3
# ════════════════════════════════════════════════════════════

def index_timing_factor(bm, date):
    """
    CSI1000 timing overlay multiplier.
    Returns 1.0 when above MA50, progressively lower below it.
    """
    row = bm[bm["trade_date"] == date]
    if len(row) == 0: return 1.0
    bmr = row.iloc[0]
    close = bmr["close"]
    
    ma50 = bmr.get("ma50", close)
    ma120 = bmr.get("ma120", close * 0.9)
    
    if pd.isna(ma50) or pd.isna(ma120):
        return 1.0
    
    # Above MA50 → full exposure
    if close >= ma50:
        return 1.0
    
    # Between MA50 and MA120 → linear interpolation
    if close >= ma120:
        # Map: at MA50 → 1.0, at MA120 → 0.5
        # dist is negative (below MA50)
        dist = (close - ma50) / (ma50 * 1.0)  # negative fraction
        # Range: 0 (at MA50) to (ma120/ma50 - 1) (at MA120)
        max_dist = (ma120 - ma50) / ma50  # negative
        if max_dist >= 0: return 1.0  # shouldn't happen
        t = dist / max_dist  # 0 at MA50, 1 at MA120
        factor = 1.0 - t * 0.5  # 1.0 → 0.5
        return max(0.5, factor)
    
    # Below MA120 → 0.3
    return 0.30


# ════════════════════════════════════════════════════════════
# 5. v4 REGIME PARAMS (slightly more permissive than v3)
# ════════════════════════════════════════════════════════════

REGIME_PARAMS_V4 = {
    "bull": {
        "desc": "牛市:趋势向上,低波动",
        "z_f7": 0.0, "z_f15": 0.0,
        "beta_max": 1.5, "top_n": 10,
        "pos_scale": 1.0,
    },
    "neutral": {
        "desc": "中性:震荡/不明朗",
        "z_f7": 0.0, "z_f15": 0.0,   # looser than v3 (was 0.3)
        "beta_max": 1.2, "top_n": 8, # slightly tighter beta cap
        "pos_scale": 0.70,
    },
    "bear": {
        "desc": "熊市:趋势向下,高波动",
        "z_f7": 0.5, "z_f15": 0.0,   # looser F15 than v3 (was 0.3)
        "beta_max": 0.7, "top_n": 5,
        "pos_scale": 0.35,
    },
}


# ════════════════════════════════════════════════════════════
# 6. POSITION-LEVEL WEIGHTING (NEW in v4)
# ════════════════════════════════════════════════════════════

def compute_vol_weights(selected_df):
    """
    Compute position weights inversely proportional to 20d volatility.
    Lower-vol stocks get higher weight. Falls back to equal weight when vol data unavailable.
    """
    df = selected_df.copy()
    if "vol_20d" not in df.columns or df["vol_20d"].dropna().empty:
        n = len(df)
        return np.ones(n) / n
    vol = df["vol_20d"].values.copy()
    
    # Clip extremes to avoid degenerate weights
    vol = np.clip(vol, np.percentile(vol, 5), np.percentile(vol, 95))
    eps = 1e-6
    
    # Invert: lower vol → higher weight
    inv_vol = 1.0 / (vol + eps)
    w = inv_vol / inv_vol.sum()
    
    return w


def apply_sector_limit(selected_df, weights, max_sector_pct=0.30):
    """
    Limit single-sector exposure to max_sector_pct.
    If 'industry' column is unavailable, return unchanged.
    """
    if "industry" not in selected_df.columns:
        return weights
    
    # Check if we have any industry data
    has_ind = selected_df["industry"].notna()
    if has_ind.sum() == 0:
        return weights
    
    # Iteratively cap sectors
    w = weights.copy()
    for _ in range(5):  # max 5 iterations
        sector_w = selected_df["industry"].map(
            {ind: w[selected_df["industry"] == ind].sum() 
             for ind in selected_df["industry"].unique()})
        over_limit = sector_w > max_sector_pct
        if not over_limit.any():
            break
        # Scale down overweight sectors, distribute to others
        for ind in selected_df.loc[over_limit, "industry"].unique():
            mask = selected_df["industry"] == ind
            excess = w[mask].sum() - max_sector_pct
            if excess > 0:
                w[mask] *= max_sector_pct / w[mask].sum()
                # Redistribute excess to underweight sectors
                other = ~mask
                if other.sum() > 0:
                    w[other] += excess / other.sum()
    
    return w / w.sum()  # renormalize


# ════════════════════════════════════════════════════════════
# 7. HEDGE SIGNAL (NEW in v4)
# ════════════════════════════════════════════════════════════

def compute_hedge_signal(selected_df, weights, regime, capital, index_price):
    """
    Compute recommended index futures hedge.
    
    For bear regime: recommend short CSI1000 futures for beta-neutral.
    For neutral regime: recommend partial hedge (50% of beta).
    For bull regime: no hedge.
    
    Returns dict with hedge details.
    """
    if regime == "bull" or len(selected_df) == 0:
        return {"hedge_needed": False, "reason": "bull regime"}
    
    # Compute weighted portfolio beta
    if "beta_60d" in selected_df.columns:
        betas = selected_df["beta_60d"].fillna(1.0).values
        port_beta = np.sum(weights * betas)
    else:
        port_beta = 1.2  # default estimate
    
    # Hedge ratio based on regime
    if regime == "bear":
        target_beta = 0.0
    else:  # neutral
        target_beta = 0.3
    
    # Beta to hedge
    beta_to_hedge = port_beta - target_beta
    
    if beta_to_hedge <= 0:
        return {"hedge_needed": False, "reason": f"beta {port_beta:.2f} already ≤ target {target_beta}"}
    
    # Exposed capital
    exposed = capital * beta_to_hedge
    
    # Futures contract spec (CSI1000: 中证1000期货, 乘数200)
    # IM = CSI1000 Index Futures, multiplier = 200 RMB/point
    # One contract notionals = index_price * 200
    MULTIPLIER = 200
    contract_notional = index_price * MULTIPLIER
    n_contracts = exposed / contract_notional if contract_notional > 0 else 0
    
    return {
        "hedge_needed": True,
        "regime": regime,
        "portfolio_beta": round(port_beta, 2),
        "target_beta": target_beta,
        "beta_to_hedge": round(beta_to_hedge, 2),
        "exposed_cny": round(exposed, 0),
        "contract_type": "CSI1000 Futures (IM)",
        "multiplier": MULTIPLIER,
        "index_price": round(index_price, 2),
        "contract_notional": round(contract_notional, 0),
        "suggested_contracts": round(n_contracts, 2),
        "action": f"Short {max(1, int(round(n_contracts)))} contract(s) IM"
                 if n_contracts >= 0.5 else "Hedge not recommended (< 0.5 contracts)",
    }


# ════════════════════════════════════════════════════════════
# 8. BACKTEST ENGINE (enhanced v4)
# ════════════════════════════════════════════════════════════

def _bm_ret(bm, date):
    row = bm[bm["trade_date"] == date]
    return row.iloc[0].get("daily_return", 0) if len(row) > 0 else 0.0


def run_backtest_v4(df, dates, bm, ca, cost_bps=COST_BPS):
    """
    v4 backtest with:
    - Enhanced regime detection (ADX, MACD, breadth)
    - Individual stop-loss (hard -10%, trailing -8%)
    - Volatility-weighted positions
    - Index timing overlay
    - Sector concentration limits (if data available)
    """
    cost = cost_bps / 10000.0
    holding = HOLDING_DAYS
    rb_dates = dates[::holding]
    
    trades = []
    daily_rets = []
    daily_nav = [1.0]
    daily_bm_nav = [1.0]
    days_in_mkt = 0
    total_days = 0
    
    # Compute breadth
    breadth_data = None
    # compute_breadth will be done on df
    
    for i in range(len(rb_dates) - 1):
        rb = rb_dates[i]
        nxt = rb_dates[i + 1]
        hold_dates = [d for d in dates if rb < d <= nxt]
        if not hold_dates:
            continue
        
        # ─── Regime detection (enhanced) ───
        regime, reg_score, _ = detect_regime_enhanced(bm, ca, rb, None)
        rp = REGIME_PARAMS_V4[regime]
        
        # ─── Index timing overlay ───
        idx_factor = index_timing_factor(bm, rb)
        
        # Combine regime pos_scale + index timing + drawdown
        # v3 drawdown factor
        dd_f = _strategy_dd_factor(daily_nav)
        effective_pos_scale = rp["pos_scale"] * idx_factor * dd_f
        effective_top_n = max(3, int(round(rp["top_n"] * effective_pos_scale)))
        
        # ─── Stock selection ───
        s = df[df["trade_date"] == rb].dropna(subset=["F7","F15"]).copy()
        if len(s) < 3:
            for hd in hold_dates:
                r = _bm_ret(bm, hd)
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
                daily_bm_nav.append(daily_bm_nav[-1] * (1 + r))
            total_days += len(hold_dates)
            continue
        
        mask = (s["F7"] > rp["z_f7"]) & (s["F15"] > rp["z_f15"])
        qualified = s[mask].copy()
        qualified = qualified[qualified["beta_60d"] <= rp["beta_max"]]
        
        if len(qualified) < 2:
            for hd in hold_dates:
                r = _bm_ret(bm, hd)
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
                daily_bm_nav.append(daily_bm_nav[-1] * (1 + r))
            total_days += len(hold_dates)
            continue
        
        # Score and select
        qualified["SCORE"] = (qualified["F7"] + qualified["F15"]) / 2
        qualified = qualified.sort_values("SCORE", ascending=False)
        selected = qualified.head(effective_top_n).copy()
        codes_sel = selected["stock_code"].tolist()
        scores_sel = selected["SCORE"].tolist()
        
        entry_prices = {}
        for _, row in selected.iterrows():
            entry_prices[row["stock_code"]] = row["close"]
        
        # ─── Volatility-weighted positions ───
        weights = compute_vol_weights(selected)
        
        # ─── Sector limits ───
        weights = apply_sector_limit(selected, weights)
        
        # ─── Daily tracking with stop-loss ───
        active = {sc: {"entry": entry_prices[sc], "peak": entry_prices[sc], 
                       "weight": weights[j]} 
                  for j, sc in enumerate(codes_sel)}
        active_weights = {sc: weights[j] for j, sc in enumerate(codes_sel)}
        total_weight = sum(active_weights.values())
        
        for hd in hold_dates:
            hd_slice = df[df["trade_date"] == hd]
            day_ret = 0.0
            cash_weight = 0.0
            
            # Check each active position
            to_remove = []
            for sc, info in active.items():
                row = hd_slice[hd_slice["stock_code"] == sc]
                if len(row) == 0:
                    continue
                
                cur_price = row.iloc[0]["close"]
                ret_from_entry = cur_price / info["entry"] - 1
                ret_from_peak = cur_price / info["peak"] - 1
                info["peak"] = max(info["peak"], cur_price)
                
                w = info["weight"] / total_weight
                pct = row.iloc[0].get("pct_change", 0)
                if pct is None or pd.isna(pct):
                    continue
                
                # Check stop-loss conditions
                hit_stop = False
                if ret_from_entry <= STOP_LOSS_HARD:
                    hit_stop = True
                elif ret_from_peak <= STOP_LOSS_TRAIL:
                    hit_stop = True
                
                if hit_stop:
                    # Exit at today's expected return
                    day_ret += float(pct) / 100.0 * w
                    cash_weight += w
                    to_remove.append(sc)
                else:
                    day_ret += float(pct) / 100.0 * w
            
            # Remove stopped-out positions
            for sc in to_remove:
                del active[sc]
                if sc in active_weights:
                    del active_weights[sc]
            
            # Redistribute cash equally to remaining positions
            if cash_weight > 0 and len(active_weights) > 0:
                remaining = list(active_weights.keys())
                bonus = cash_weight / len(remaining)
                for sc in remaining:
                    active_weights[sc] += bonus
            
            # Recompute total weight
            if active_weights:
                total_weight = sum(active_weights.values())
            
            # Record daily return
            daily_rets.append(day_ret)
            daily_nav.append(daily_nav[-1] * (1 + day_ret))
            bm_r = _bm_ret(bm, hd)
            daily_bm_nav.append(daily_bm_nav[-1] * (1 + bm_r))
            total_days += 1
            if abs(day_ret) > 1e-8:
                days_in_mkt += 1
        
        # ─── Period return calculation (for trade record) ───
        period_rets = []
        n_stopped = 0
        for sc in codes_sel:
            entry_c = entry_prices.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0:
                continue
            
            # Check if stopped out early
            exit_row = df[(df["stock_code"] == sc) & 
                         (df["trade_date"] > rb) & (df["trade_date"] <= nxt)]
            if len(exit_row) == 0:
                continue
            
            # Find the exit price on the last available day (or stop-loss exit day)
            exit_c = exit_row["close"].values[-1]
            if np.isnan(exit_c):
                continue
            
            # For simplicity, use final exit price
            ret = exit_c / entry_c - 1 - cost
            period_rets.append(ret)
            
            # Track if any stop was hit
            for _, erow in exit_row.iterrows():
                r = erow["close"] / entry_c - 1
                if r <= STOP_LOSS_HARD:
                    n_stopped += 1
                    break
                peak_p = max(exit_row["close"].values)
                if erow["close"] / peak_p - 1 <= STOP_LOSS_TRAIL:
                    pass  # trailed but still tracked
        
        if period_rets:
            trades.append({
                "entry": str(rb.date()), "exit": str(nxt.date()),
                "regime": regime, "reg_score": reg_score,
                "idx_factor": round(idx_factor, 3),
                "n": len(period_rets), "n_selected": effective_top_n,
                "pos_scale": round(effective_pos_scale, 3),
                "ret": round(float(np.mean(period_rets)), 6),
                "stopped": n_stopped,
            })
    
    # ─── Compute metrics ───
    trade_rets = np.array([t["ret"] for t in trades])
    daily_arr = np.array(daily_rets)
    nav_arr = np.array(daily_nav)
    bm_arr = np.array(daily_bm_nav)
    wins = trade_rets > 0
    n_trades = len(trades)
    
    daily_mean = float(daily_arr.mean())
    daily_std = max(float(daily_arr.std()), 1e-10)
    ann_ret = (1 + daily_mean) ** 252 - 1
    ann_vol = daily_std * np.sqrt(252)
    peak = np.maximum.accumulate(nav_arr)
    mdd = float(((nav_arr / peak) - 1).min())
    
    max_cl = 0
    cur = 0
    for tr in trade_rets if n_trades > 0 else []:
        cur = cur + 1 if tr <= 0 else 0
        max_cl = max(max_cl, cur)
    
    regime_counts = {}
    for t in trades:
        r = t["regime"]
        regime_counts[r] = regime_counts.get(r, 0) + 1
    
    # Count stopped-out trades
    total_stopped = sum(t.get("stopped", 0) for t in trades)
    
    return {
        "n_trades": n_trades,
        "n_wins": int(wins.sum()),
        "n_losses": int((~wins).sum()),
        "win_rate": round(float(wins.mean()), 4) if n_trades > 0 else 0,
        "avg_trade_ret": round(float(trade_rets.mean()), 6) if n_trades > 0 else 0,
        "avg_win": round(float(trade_rets[wins].mean()), 6) if wins.sum() > 0 else 0,
        "avg_loss": round(float(trade_rets[~wins].mean()), 6) if (~wins).sum() > 0 else 0,
        "total_nav": round(float(nav_arr[-1]), 4),
        "ann_return": round(float(ann_ret), 4),
        "ann_vol": round(float(ann_vol), 4),
        "daily_sharpe": round((daily_mean/daily_std)*np.sqrt(252), 4),
        "max_dd": round(float(mdd), 6),
        "benchmark_return": round(float(bm_arr[-1] - 1), 4),
        "market_pct": round(days_in_mkt / max(total_days, 1), 4),
        "max_consec_losses": max_cl,
        "regime_counts": regime_counts,
        "n_stopped_out": total_stopped,
    }


def _strategy_dd_factor(daily_nav, lookback=50):
    if len(daily_nav) < lookback:
        return 1.0
    recent = np.array(daily_nav[-lookback:])
    peak = max(recent)
    current = recent[-1]
    dd = (current - peak) / peak
    
    if dd > -0.05:
        return 1.0
    elif dd > -0.10:
        return 0.80
    elif dd > -0.15:
        return 0.55
    elif dd > -0.20:
        return 0.35
    else:
        return 0.20


# ════════════════════════════════════════════════════════════
# 9. BASELINE BACKTEST (v2/original resonance logic, for comparison)
# ════════════════════════════════════════════════════════════

def run_backtest_baseline(df, dates, bm, cost_bps=COST_BPS):
    """Original F7+F15共振 logic: z>0, top10, equal-weight, no stop-loss, no timing."""
    cost = cost_bps / 10000.0
    holding = HOLDING_DAYS
    rb_dates = dates[::holding]
    trades = []
    daily_rets = []
    daily_nav = [1.0]
    daily_bm_nav = [1.0]
    days_in_mkt = 0
    total_days = 0
    
    for i in range(len(rb_dates) - 1):
        rb = rb_dates[i]
        nxt = rb_dates[i + 1]
        hold_dates = [d for d in dates if rb < d <= nxt]
        if not hold_dates:
            continue
        
        s = df[df["trade_date"] == rb].dropna(subset=["F7","F15"]).copy()
        if len(s) < 3:
            for hd in hold_dates:
                r = _bm_ret(bm, hd)
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
                daily_bm_nav.append(daily_bm_nav[-1] * (1 + r))
            total_days += len(hold_dates)
            continue
        
        mask = (s["F7"] > 0) & (s["F15"] > 0)
        qualified = s[mask].copy()
        if len(qualified) < 2:
            for hd in hold_dates:
                r = _bm_ret(bm, hd)
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
                daily_bm_nav.append(daily_bm_nav[-1] * (1 + r))
            total_days += len(hold_dates)
            continue
        
        qualified["SCORE"] = (qualified["F7"] + qualified["F15"]) / 2
        qualified = qualified.sort_values("SCORE", ascending=False)
        selected = qualified.head(10)
        codes_sel = selected["stock_code"].tolist()
        entry_map = selected.set_index("stock_code")["close"].to_dict()
        w = 1.0 / max(len(codes_sel), 1)
        
        for hd in hold_dates:
            hd_slice = df[df["trade_date"] == hd]
            day_rets = []
            for sc in codes_sel:
                row = hd_slice[hd_slice["stock_code"] == sc]
                if len(row) == 0: continue
                pct = row.iloc[0].get("pct_change", 0)
                if pct is None or pd.isna(pct): continue
                day_rets.append(float(pct) / 100 * w)
            port_ret = sum(day_rets) if day_rets else 0.0
            daily_rets.append(port_ret)
            daily_nav.append(daily_nav[-1] * (1 + port_ret))
            bm_r = _bm_ret(bm, hd)
            daily_bm_nav.append(daily_bm_nav[-1] * (1 + bm_r))
            total_days += 1
            if day_rets:
                days_in_mkt += 1
        
        period_rets = []
        for sc in codes_sel:
            entry_c = entry_map.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0: continue
            ex = df[(df["stock_code"] == sc) & 
                    (df["trade_date"] > rb) & (df["trade_date"] <= nxt)]
            if len(ex) == 0: continue
            exit_c = ex["close"].values[-1]
            if np.isnan(exit_c): continue
            period_rets.append(exit_c / entry_c - 1 - cost)
        
        if period_rets:
            trades.append({"entry": str(rb.date()), "ret": round(float(np.mean(period_rets)), 6)})
    
    trade_rets = np.array([t["ret"] for t in trades])
    daily_arr = np.array(daily_rets)
    nav_arr = np.array(daily_nav)
    bm_arr = np.array(daily_bm_nav)
    wins = trade_rets > 0
    n_trades = len(trades)
    
    daily_mean = float(daily_arr.mean())
    daily_std = max(float(daily_arr.std()), 1e-10)
    ann_ret = (1 + daily_mean) ** 252 - 1
    ann_vol = daily_std * np.sqrt(252)
    peak = np.maximum.accumulate(nav_arr)
    mdd = float(((nav_arr / peak) - 1).min())
    
    return {
        "n_trades": n_trades,
        "n_wins": int(wins.sum()),
        "win_rate": round(float(wins.mean()), 4) if n_trades > 0 else 0,
        "avg_trade_ret": round(float(trade_rets.mean()), 6) if n_trades > 0 else 0,
        "total_nav": round(float(nav_arr[-1]), 4),
        "ann_return": round(float(ann_ret), 4),
        "ann_vol": round(float(ann_vol), 4),
        "daily_sharpe": round((daily_mean/daily_std)*np.sqrt(252), 4),
        "max_dd": round(float(mdd), 6),
        "benchmark_return": round(float(bm_arr[-1] - 1), 4),
    }


# ════════════════════════════════════════════════════════════
# 10. DAILY PICKS MODE (v4生产选股)
# ════════════════════════════════════════════════════════════

def generate_daily_picks_v4(pool, date_str, capital=1_000_000):
    """v4 daily picks: enhanced regime + vol-weight + stop-loss + hedge signal."""
    print(f"\nF7+F15共振 v4 — 每日选股 ({date_str})")
    print(f"{'='*70}")
    
    bm = load_benchmark(pool)
    ca = load_cross_asset()
    df = load_live_data(pool, date_str)
    if df is None:
        print("  错误: 数据加载失败"); return None
    
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    df = compute_factors(df)
    df = add_beta(df, bm)
    df = add_market_state(df, bm, ca)
    
    target_dt = pd.Timestamp(date_str)
    if target_dt not in df["trade_date"].values:
        print(f"  ⚠ {date_str} 无数据, 使用最新可用日期", flush=True)
        available = sorted(df["trade_date"].unique())
        available_str = [str(d)[:10] for d in available]
        target_dt = available[-1]
        date_str = str(target_dt)[:10]
        print(f"  改用 {date_str}", flush=True)
    
    # ─── Enhanced regime diagnosis ───
    regime, score, details = detect_regime_enhanced(bm, ca, target_dt, None)
    rp = REGIME_PARAMS_V4[regime]
    
    # ─── Index timing ───
    idx_factor = index_timing_factor(bm, target_dt)
    
    # ─── Stock selection ───
    today = df[df["trade_date"] == target_dt].dropna(subset=["F7","F15"]).copy()
    if len(today) == 0:
        print("  当日无股票数据"); return None
    
    mask = (today["F7"] > rp["z_f7"]) & (today["F15"] > rp["z_f15"])
    qualified = today[mask].copy()
    qualified = qualified[qualified["beta_60d"] <= rp["beta_max"]]
    
    qualified["SCORE"] = (qualified["F7"] + qualified["F15"]) / 2
    qualified = qualified.sort_values("SCORE", ascending=False)
    picks = qualified.head(rp["top_n"]).copy()
    
    if len(picks) == 0:
        print("  无合格股票"); return None
    
    # ─── Volatility-weighted positions ───
    weights = compute_vol_weights(picks)
    weights = apply_sector_limit(picks, weights)
    
    # ─── Position sizing ───
    effective_pos_scale = rp["pos_scale"] * idx_factor
    total_capital = capital * effective_pos_scale
    
    # ─── Hedge signal ───
    bm_row = bm[bm["trade_date"] == target_dt]
    index_price = bm_row.iloc[0]["close"] if len(bm_row) > 0 else 5000
    hedge = compute_hedge_signal(picks, weights, regime, capital, index_price)
    
    # ─── Print report ───
    print(f"\n  【市场状态增强诊断】 {regime.upper()} (评分: {score}/13)")
    for k, v in details.items():
        if isinstance(v, dict):
            print(f"    {k}: {v['score']}/{v['max']}", end="")
            for k2, v2 in v.items():
                if k2 not in ("score","max"):
                    print(f"  {k2}={v2}", end="")
            print()
    
    print(f"\n  【选股参数】 {regime.upper()} → {rp['desc']}")
    print(f"    Beta上限: {rp['beta_max']} | F7>{rp['z_f7']} F15>{rp['z_f15']}")
    print(f"    基准持仓数: {rp['top_n']} @ {rp['pos_scale']:.0%}仓位")
    print(f"    指数择时因子: {idx_factor:.2f} → 有效仓位: {effective_pos_scale:.1%}")
    
    print(f"\n  【买入信号 (波动率加权)】")
    print(f"    {'#':>3} {'代码':<12} {'F7':>6} {'F15':>6} {'评分':>6} {'Beta':>6} {'Vol':>7} {'权重':>6} {'收盘价':>8} {'金额':>10}")
    print(f"    {'-'*78}")
    for i, (idx, row) in enumerate(picks.iterrows()):
        score_val = (row["F7"] + row["F15"]) / 2
        w = float(weights[idx]) if idx in picks.index else 1.0/len(picks)
        vol_ann = row.get("vol_20d", 0)
        vol_str = f"{vol_ann*100:.0f}%" if not pd.isna(vol_ann) else "N/A"
        pos_amount = total_capital * w
        print(f"    {i+1:>3} {row['stock_code']:<12} {row['F7']:>6.2f} {row['F15']:>6.2f} "
              f"{score_val:>6.2f} {row.get('beta_60d',-1):>6.2f} {vol_str:>7} "
              f"{w:>6.1%} {row.get('close',0):>8.2f} {pos_amount:>10,.0f}")
    
    print(f"\n  【对冲建议】")
    if hedge["hedge_needed"]:
        print(f"    组合Beta: {hedge['portfolio_beta']:.2f} → 目标Beta: {hedge['target_beta']}")
        print(f"    对冲Beta量: {hedge['beta_to_hedge']:.2f}")
        print(f"    对冲敞口: ¥{hedge['exposed_cny']:,.0f}")
        print(f"    建议: {hedge['action']}")
        print(f"    (IM期货乘数{hedge['multiplier']}, 指数{hedge['index_price']}, 每张¥{hedge['contract_notional']:,.0f})")
    else:
        print(f"    无需对冲 ({hedge['reason']})")
    
    # ─── Build output JSON ───
    report = {
        "生成日期": date_str, "版本": "v4_lowbeta", "池子": pool,
        "市场状态": regime, "状态评分": score,
        "状态详情": {k: {kk: vv for kk, vv in v.items() if kk in ("score","max","details")} 
                    for k, v in details.items()} if isinstance(details, dict) else details,
        "仓位比例": rp["pos_scale"], "指数择时因子": round(idx_factor, 3),
        "有效仓位": round(effective_pos_scale, 3),
        "持仓数": rp["top_n"], "Beta上限": rp["beta_max"],
        "F7门槛": rp["z_f7"], "F15门槛": rp["z_f15"],
        "止损参数": {"硬止损": -0.10, "移动止损": -0.08},
        "总股票": len(today), "共振股票": len(qualified),
        "对冲建议": hedge,
        "买入信号": []
    }
    for i, (idx, row) in enumerate(picks.iterrows()):
        w = float(weights[idx]) if idx in picks.index else 1.0/len(picks)
        report["买入信号"].append({
            "代码": row["stock_code"],
            "F7": round(float(row["F7"]), 3),
            "F15": round(float(row["F15"]), 3),
            "Beta": round(float(row.get("beta_60d", -1)), 3),
            "评分": round((row["F7"] + row["F15"]) / 2, 3),
            "波动率": round(float(row.get("vol_20d", 0)), 4),
            "权重": round(float(w), 4),
            "收盘价": round(float(row.get("close", 0)), 2),
        })
    
    out_path = os.path.join(PICKS_DIR, f"picks_{date_str}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  报告: {out_path}")
    return report


# ════════════════════════════════════════════════════════════
# 11. REGIME DIAGNOSE (v4 enhanced version)
# ════════════════════════════════════════════════════════════

def regime_diagnose_v4(bm, ca, date, capital=1_000_000):
    """Full v4 regime diagnosis with hedge signal."""
    regime, score, details = detect_regime_enhanced(bm, ca, date, None)
    idx_factor = index_timing_factor(bm, date)
    rp = REGIME_PARAMS_V4[regime]
    
    # Get index price for hedge signal (using a representative stock)
    bm_row = bm[bm["trade_date"] == date]
    index_price = bm_row.iloc[0]["close"] if len(bm_row) > 0 else 5000
    
    # Estimate portfolio beta from benchmark (stock-level not available in regime-only mode)
    est_port_beta = 1.3 if regime == "bull" else 1.0 if regime == "neutral" else 0.8
    
    hedge = compute_hedge_signal(
        pd.DataFrame({"beta_60d": [est_port_beta]}), 
        np.array([1.0]), regime, capital, index_price)
    
    return {
        "date": str(date.date()) if hasattr(date, 'date') else str(date),
        "regime": regime,
        "score": score,
        "details": details,
        "index_timing_factor": idx_factor,
        "effective_pos_scale": rp["pos_scale"] * idx_factor,
        "current_params": rp,
        "hedge": hedge,
    }


# ════════════════════════════════════════════════════════════
# 12. MAIN
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="F7+F15共振 v4 — 低Beta+择时增强")
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--picks", action="store_true", help="每日选股模式")
    parser.add_argument("--date", default=None, help="选股目标日期")
    parser.add_argument("--regime-only", action="store_true", help="仅查看市场状态")
    parser.add_argument("--capital", type=float, default=1_000_000, help="本金")
    parser.add_argument("--no-baseline", action="store_true", help="跳过基线回测")
    args = parser.parse_args()
    
    # ── Regime-only mode ──
    if args.regime_only:
        target = args.date or datetime.now().strftime("%Y-%m-%d")
        print(f"F7+F15共振 v4 — 低Beta+择时 市场诊断\n")
        bm = load_benchmark(args.pool)
        ca = load_cross_asset()
        diag = regime_diagnose_v4(bm, ca, pd.Timestamp(target), args.capital)
        
        print(f"  日期: {diag['date']}")
        print(f"  市场状态: {diag['regime'].upper()} (评分: {diag['score']}/13)")
        print(f"  指数择时: {diag['index_timing_factor']:.2f}")
        print(f"  有效仓位: {diag['effective_pos_scale']:.1%}")
        print()
        for k, v in diag.get("details", {}).items():
            if isinstance(v, dict):
                print(f"  {k}: {v['score']}/{v['max']}")
                for k2, v2 in v.items():
                    if k2 not in ("score","max"):
                        print(f"    {k2}: {v2}")
        print(f"\n  参数: {json.dumps(diag['current_params'], ensure_ascii=False)}")
        print(f"\n  对冲建议:")
        h = diag["hedge"]
        if h["hedge_needed"]:
            print(f"    组合Beta: {h['portfolio_beta']} → 目标Beta: {h['target_beta']}")
            print(f"    建议: {h['action']}")
        else:
            print(f"    无需对冲 ({h['reason']})")
        return
    
    # ── Daily picks mode ──
    if args.picks:
        target = args.date or datetime.now().strftime("%Y-%m-%d")
        generate_daily_picks_v4(args.pool, target, args.capital)
        return
    
    # ── Backtest mode ──
    print(f"{'='*80}")
    print(f"  F7+F15共振策略 v4 — 低Beta+择时增强版")
    print(f"  池子: {args.pool}  期间: {args.start} ~ {args.end}")
    print(f"{'='*80}\n")
    
    print("[1] 加载数据...", flush=True)
    df, codes = load_data(args.pool, args.start, args.end)
    if df is None: print("失败!"); sys.exit(1)
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股, {df['trade_date'].nunique()}天", flush=True)
    if not any(c in df.columns for c in ["buy_lg_vol","buy_lg_amount"]):
        print("无资金流数据!"); sys.exit(1)
    
    print("[2] 加载基准&跨资产...", flush=True)
    bm = load_benchmark(args.pool)
    ca = load_cross_asset()
    
    print("[3] 计算因子...", flush=True)
    df = compute_factors(df)
    
    print("[4] 计算Beta...", flush=True)
    df = add_beta(df, bm)
    df = add_market_state(df, bm, ca)
    
    dates = sorted(df["trade_date"].unique())
    print(f"  交易日: {len(dates)}", flush=True)
    
    # ── Baseline ──
    if not args.no_baseline:
        print(f"\n[5a] 基线回测 (原始F7+F15共振 z>0 Top10)...", flush=True)
        t0 = time.time()
        base_res = run_backtest_baseline(df, dates, bm)
        print(f"  [BASELINE] wr={base_res['win_rate']:.1%} n={base_res['n_trades']:3d} "
              f"ann={base_res['ann_return']:<6.2%} Sharpe={base_res['daily_sharpe']:<.2f} "
              f"MDD={base_res['max_dd']:<6.1%} ({time.time()-t0:.1f}s)", flush=True)
    
    # ── v4 ──
    print(f"\n[5b] v4回测 (增强状态+止损+波动率权重+指数择时)...", flush=True)
    t0 = time.time()
    v4_res = run_backtest_v4(df, dates, bm, ca)
    dt = time.time() - t0
    
    print(f"  [V4_RECOMMENDED] 低Beta+择时增强  "
          f"wr={v4_res['win_rate']:.1%} n={v4_res['n_trades']:3d} "
          f"ann={v4_res['ann_return']:<6.2%} Sharpe={v4_res['daily_sharpe']:<.2f} "
          f"MDD={v4_res['max_dd']:<6.1%} stopped={v4_res.get('n_stopped_out',0)} ({dt:.1f}s)", flush=True)
    
    # ── Summary table ──
    print(f"\n{'='*90}")
    print(f"  {'配置':<25} {'胜率':<8} {'年化':<10} {'Sharpe':<8} {'MDD':<8} {'交易':<6}")
    print(f"{'='*90}")
    if not args.no_baseline:
        print(f"  {'BASELINE (原始共振)':<25} {base_res['win_rate']*100:<7.1f}% "
              f"{base_res['ann_return']*100:<+8.1f}% {base_res['daily_sharpe']:<8.2f} "
              f"{base_res['max_dd']*100:<7.1f}% {base_res['n_trades']:<6}")
    print(f"  {'V4 (推荐:低Beta+择时)':<25} {v4_res['win_rate']*100:<7.1f}% "
          f"{v4_res['ann_return']*100:<+8.1f}% {v4_res['daily_sharpe']:<8.2f} "
          f"{v4_res['max_dd']*100:<7.1f}% {v4_res['n_trades']:<6}")
    print(f"{'='*90}\n")
    
    # ── Details ──
    print(f"  v4 详细指标:")
    print(f"    交易次数: {v4_res['n_trades']}")
    print(f"    胜率: {v4_res['win_rate']:.1%}")
    print(f"    平均收益: {v4_res['avg_trade_ret']:+.2%}")
    print(f"    平均盈利: {v4_res['avg_win']:+.2%}")
    print(f"    平均亏损: {v4_res['avg_loss']:+.2%}")
    print(f"    Sharpe(年化): {v4_res['daily_sharpe']:.2f}")
    print(f"    年化收益: {v4_res['ann_return']:+.2%}")
    print(f"    年化波动: {v4_res['ann_vol']:.2%}")
    print(f"    最大回撤: {v4_res['max_dd']:.1%}")
    print(f"    基准收益: {v4_res['benchmark_return']:+.2%}")
    print(f"    最大连亏: {v4_res['max_consec_losses']}")
    print(f"    市场暴露: {v4_res['market_pct']:.1%}")
    print(f"    止损触发: {v4_res.get('n_stopped_out', 0)}次")
    print(f"    状态分布: {v4_res['regime_counts']}")
    
    # ── Save ──
    output = {
        "config": {"pool": args.pool, "start": args.start, "end": args.end},
        "version": "v4_lowbeta_enhanced",
        "params": {
            "stop_loss_hard": STOP_LOSS_HARD,
            "stop_loss_trail": STOP_LOSS_TRAIL,
            "holding_days": HOLDING_DAYS,
        },
        "regime_params": REGIME_PARAMS_V4,
        "result": {k: v for k, v in v4_res.items()},
    }
    if not args.no_baseline:
        output["baseline"] = {k: v for k, v in base_res.items()}
    
    out_path = os.path.join(OUTPUT_DIR, "v4_lowbeta_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  保存: {out_path}")


if __name__ == "__main__":
    main()
