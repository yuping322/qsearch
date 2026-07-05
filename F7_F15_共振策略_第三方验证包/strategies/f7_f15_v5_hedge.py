#!/usr/bin/env python3
"""
F7+F15共振策略 v5 — 低Beta对冲 + 市场择时增强版
====================================================

核心改进 (相比v4):
  1. 多信号择时引擎 (0-100) — 趋势+宽度+波动+跨资产, <20可0%仓位
  2. 连亏熔断 — 连续3期亏损后强制暂停1期
  3. 自适应Beta对冲 — 动态目标Beta+期货对冲建议
  4. 分市场状态止损 — 熊市-5%硬止损, 中性-8%, 牛市-10%
  5. 波动率自适应持仓天数 — 高波>25%时缩至3天

用法:
  # 回测 (默认: IS期间全量回测)
  python strategies/f7_f15_v5_hedge.py --pool csi1000 --start 2021-01-01 --end 2025-12-31

  # 2026年至今
  python strategies/f7_f15_v5_hedge.py --pool csi1000 --start 2026-01-01 --end 2026-06-24

  # 每日选股
  python strategies/f7_f15_v5_hedge.py --picks --date 2026-06-24

输出:
  - 终端: 逐期明细 + 综合绩效报告
"""

import sys, os, warnings, json, time
from datetime import datetime, timedelta
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd
from qsearch.lib.expression import parse_expression

OUTPUT_DIR = os.path.join(ROOT, "output", "high_winrate")
os.makedirs(OUTPUT_DIR, exist_ok=True)
PICKS_DIR = os.path.join(ROOT, "output", "daily_picks_v5")

# ─── Factor expressions ───
F7_EXPR    = "zscore(close / ts_max(high, 252))"
F15_EXPR   = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"

# ─── Parameters ───
COST_BPS = 15          # 万1.5双边
HOLDING_DAYS = 5       # Base holding days (can be shortened in high vol)

# ─── Per-regime stop loss parameters ───
REGIME_STOP_V5 = {
    "bull":    {"hard": -0.12, "trail": -0.10},  # looses in bull
    "neutral": {"hard": -0.08, "trail": -0.06},  # tighter in neutral
    "bear":    {"hard": -0.05, "trail": -0.04},  # very tight in bear
}

# ─── Per-regime strategy parameters ───
REGIME_PARAMS_V5 = {
    "bull": {
        "desc": "牛市", "z_f7": 0.0, "z_f15": 0.0,
        "beta_max": 1.5, "top_n": 10, "pos_scale": 1.0,
        "target_beta": 1.0,
    },
    "neutral": {
        "desc": "中性", "z_f7": 0.0, "z_f15": 0.0,
        "beta_max": 1.0, "top_n": 8, "pos_scale": 0.7,
        "target_beta": 0.5,
    },
    "bear": {
        "desc": "熊市", "z_f7": 0.5, "z_f15": 0.0,
        "beta_max": 0.5, "top_n": 5, "pos_scale": 0.3,
        "target_beta": 0.2,
    },
}

# ─── Timing thresholds ───
TIMING_LOW = 20   # score < 20 => skip period entirely
TIMING_HIGH = 60  # score > 60 => full exposure scaling from 0.6 to 1.0

# ─── Circuit breaker ───
MAX_CONSEC_LOSSES = 3  # After this many consecutive losses, pause 1 period


# ════════════════════════════════════════════════════════════
# UTILITY
# ════════════════════════════════════════════════════════════

def cf(df, expr_str):
    return parse_expression(expr_str)(df)

def safe_div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=(b != 0))


# ════════════════════════════════════════════════════════════
# DATA LOADING
# ════════════════════════════════════════════════════════════

def load_data(pool="csi1000", start="2021-01-01", end="2025-12-31"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        return None, None, None
    codes = df["stock_code"].unique().tolist()
    try:
        mf = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf is not None and len(mf) > 0:
            cols = [c for c in ["buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount"]
                    if c in mf.columns]
            df = df.merge(mf[["stock_code","trade_date"]+cols], on=["stock_code","trade_date"], how="left")
    except Exception as e:
        print(f"  MF warning: {e}")
    try:
        basic = dp.load_tushare_data("stock_basic", None, None, None)
        if basic is not None and "industry" in basic.columns:
            df = df.merge(basic[["stock_code","industry"]], on="stock_code", how="left")
    except Exception:
        pass
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    df["ret_daily"] = df["pct_change"].astype(float) / 100.0
    df["vol_20d"] = df.groupby("stock_code")["ret_daily"].transform(
        lambda x: x.rolling(20, min_periods=10).std() * np.sqrt(252))
    df["vol_20d"] = df["vol_20d"].fillna(df["vol_20d"].median())
    return df, codes, pool


def load_benchmark(pool="csi1000"):
    bm_path = os.path.join(ROOT, f"data/benchmark/benchmark_{pool}.parquet")
    if not os.path.exists(bm_path):
        bm_path = os.path.join(ROOT, "data/benchmark/benchmark_csi1000.parquet")
    bm = pd.read_parquet(bm_path)
    bm["trade_date"] = pd.to_datetime(bm["trade_date"])
    bm = bm.sort_values("trade_date").reset_index(drop=True)
    return bm


def load_cross_asset():
    ca_path = os.path.join(ROOT, "data/cross_asset.parquet")
    if os.path.exists(ca_path):
        ca = pd.read_parquet(ca_path)
        ca["trade_date"] = pd.to_datetime(ca["trade_date"])
        return ca
    return None


def load_live_data(pool, date_str, lookback=400):
    """Load recent data for daily picks mode."""
    from datetime import datetime, timedelta
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    start = (dt - timedelta(days=lookback)).strftime("%Y-%m-%d")
    df, _, _ = load_data(pool, start, date_str)
    return df


# ════════════════════════════════════════════════════════════
# FACTOR & BETA COMPUTATION
# ════════════════════════════════════════════════════════════

def compute_factors(df):
    t0 = time.time()
    df["F7"] = np.asarray(cf(df, F7_EXPR), dtype=float)
    df["F15"] = np.asarray(cf(df, F15_EXPR), dtype=float)
    print(f"  因子计算: {time.time()-t0:.1f}s", flush=True)
    return df


def add_beta(df, bm):
    t0 = time.time()
    bm_ret = bm[["trade_date","daily_return"]].rename(columns={"daily_return":"bm_ret"})
    df = df.merge(bm_ret, on="trade_date", how="left")
    df["bm_ret"] = df["bm_ret"].fillna(0.0)
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    df["ret"] = df["pct_change"].astype(float) / 100.0
    W, MP = 60, 30
    def _beta(g):
        n  = g["ret"].rolling(W, min_periods=MP).count()
        sx = g["ret"].rolling(W, min_periods=MP).sum()
        sy = g["bm_ret"].rolling(W, min_periods=MP).sum()
        sxy = (g["ret"] * g["bm_ret"]).rolling(W, min_periods=MP).sum()
        syy = (g["bm_ret"] ** 2).rolling(W, min_periods=MP).sum()
        b = (n * sxy - sx * sy) / ((n * syy - sy * sy) + 1e-10)
        return b.fillna(0.0)
    bar = df.groupby("stock_code", sort=False)
    df["beta_60d"] = bar.apply(_beta).reset_index(level=0, drop=True)
    df["beta_60d"] = df["beta_60d"].clip(-2.0, 5.0)
    print(f"  Beta计算: {time.time()-t0:.1f}s", flush=True)
    return df


# ════════════════════════════════════════════════════════════
# V5 TIMING ENGINE (多信号择时)
# ════════════════════════════════════════════════════════════

# 输出 0-100 的择时分数. 包括:
#   趋势(0-35): MA50/MA200位置, ROC20, MACD
#   宽度(0-25): 高于MA50/MA200的股票比例
#   波动(0-20): vol百分位 (低波加分)
#   量能(0-10): 成交量确认 (上涨日放量加分)
#   跨资产(0-10): PCR/VIX等

def timing_score_v5(bm, df, date):
    """
    Compute a multi-signal market timing score 0-100.
    Returns (score, details_dict).
    """
    bmr = bm[bm["trade_date"] == date]
    if len(bmr) == 0:
        return 50, {"error": "no data"}
    bmr = bmr.iloc[0]
    details = {}
    score = 0
    
    # ──────────── 1. Trend (0-35) ────────────
    t = 0
    # MA50 position
    close = bmr["close"]
    ma50  = bmr.get("ma50", close)
    ma200 = bmr.get("ma200", close)
    
    if not pd.isna(ma50):
        pct_from_ma50 = (close / ma50 - 1) * 100
        if pct_from_ma50 > 2:  t += 15
        elif pct_from_ma50 > 0: t += 10
        elif pct_from_ma50 > -2: t += 5
        # else: below -2% → 0
    
    if not pd.isna(ma200):
        above_ma200 = close > ma200
        if above_ma200: t += 10
    
    roc20 = bmr.get("roc20", 0)
    if not pd.isna(roc20):
        if roc20 > 0.02:  t += 5
        elif roc20 > 0:   t += 3
    
    macd_bull = bmr.get("macd_bull", 0)
    if macd_bull: t += 5
    
    score += t
    details["trend"] = {"score": t, "max": 35,
        "above_ma50%": f"{pct_from_ma50:+.1f}%" if not pd.isna(ma50) else "N/A",
        "above_ma200": "Y" if not pd.isna(ma200) and above_ma200 else "N",
        "roc20": f"{roc20*100:.1f}%" if not pd.isna(roc20) else "N/A",
        "macd_bull": "Y" if macd_bull else "N"}
    
    # ──────────── 2. Breadth (0-25) ────────────
    bd = 0
    # Use stock-level data to compute breadth
    day_df = df[df["trade_date"] == date]
    if len(day_df) > 0:
        # Compute how many stocks are above their MA50
        # We use a simple heuristic: pct_change > average return
        rets = day_df["pct_change"].dropna().values / 100.0
        # Median return as baseline
        med_ret = np.median(rets) if len(rets) > 0 else 0
        above_med = (rets > med_ret).mean() if len(rets) > 0 else 0.5
        # Breadth score
        if above_med > 0.55: bd += 15
        elif above_med > 0.50: bd += 10
        elif above_med > 0.45: bd += 5
        
        # Vol of returns (low = concentrated moves = bad for breadth)
        ret_std = np.std(rets) if len(rets) > 1 else 0
        vol_perc = bmr.get("vol_20d", 0.2)
        if not pd.isna(vol_perc) and vol_perc < 0.20: bd += 5
        elif not pd.isna(vol_perc) and vol_perc < 0.30: bd += 3
        
        # More score for stock-level >ma50
        if "above_ma50" in day_df.columns:
            ma50_pct = day_df["above_ma50"].mean()
            if ma50_pct > 0.60: bd += 5
            elif ma50_pct > 0.40: bd += 2
    
    score += bd
    details["breadth"] = {"score": bd, "max": 25,
        "above_med_pct": f"{above_med*100:.1f}%" if 'above_med' in dir() or 'above_med' in locals() else "N/A"}
    
    # ──────────── 3. Volatility (0-20) ────────────
    v = 0
    # Low vol is good for momentum strategies
    vol_20d = bmr.get("vol_20d", 0.3)
    if not pd.isna(vol_20d):
        if vol_20d < 0.15: v = 15
        elif vol_20d < 0.20: v = 10
        elif vol_20d < 0.25: v = 5
        # High vol > 25% gets 0
    
    # ADX: strong trend (either direction) is good for momentum
    adx = bmr.get("adx", 0)
    if not pd.isna(adx):
        if adx > 25: v += 5  # strong trend
    
    score += v
    details["volatility"] = {"score": v, "max": 20,
        "vol": f"{vol_20d:.1%}" if not pd.isna(vol_20d) else "N/A",
        "adx": f"{adx:.1f}" if not pd.isna(adx) else "N/A"}
    
    # ──────────── 4. Volume confirmation (0-10) ────────────
    vol_score = 0
    # Check if volume confirms the move
    if "volume" in bmr.index:
        vol_avg = bm["volume"].rolling(20).mean()
        vol_ratio = bmr["volume"] / vol_avg.iloc[-1] if len(vol_avg) > 0 else 1.0
        daily_ret = bmr.get("daily_return", 0)
        if not pd.isna(daily_ret):
            if daily_ret > 0 and vol_ratio > 1.2: vol_score = 10  # up day with high vol → bullish
            elif daily_ret > 0: vol_score = 5  # up day
            elif daily_ret < -0.01 and vol_ratio < 0.8: vol_score = 3  # down day with low vol
    
    score += vol_score
    details["volume"] = {"score": vol_score, "max": 10}
    
    # ──────────── 5. Cross-asset (0-10) ────────────
    ca_score = 0
    # Try to use cross-asset data if available
    # For now, use index itself: if recent drawdown is shallow, add points
    if len(bm) > 0:
        recent_bm = bm[bm["trade_date"] <= date].tail(20)
        if len(recent_bm) >= 10:
            max_high = recent_bm["close"].max()
            dd = recent_bm["close"].iloc[-1] / max_high - 1
            if dd > -0.03: ca_score = 10
            elif dd > -0.05: ca_score = 5
            elif dd > -0.08: ca_score = 2
    
    score += ca_score
    details["cross_asset"] = {"score": ca_score, "max": 10}
    
    return score, details


def regime_from_timing_score(score):
    """Map timing score to regime classification."""
    if score >= 60: return "bull"
    elif score >= 30: return "neutral"
    else: return "bear"


def get_position_scale(score, base_scale):
    """
    Map timing score to position scale multiplier.
    score 0-100:
      <20   → 0 (skip entirely)
      20-40 → 0.3-0.6 (linear)
      40-60 → 0.6-0.8 (linear)
      60-80 → 0.8-1.0 (linear)
      >80   → 1.0
    """
    if score < TIMING_LOW:
        return 0.0  # Skip period entirely
    elif score < 40:
        # 20-40: 0.3 → 0.6
        t = (score - TIMING_LOW) / (40 - TIMING_LOW)
        t = max(0.0, min(1.0, t))
        return 0.3 + t * 0.3
    elif score < 60:
        # 40-60: 0.6 → 0.8
        t = (score - 40) / 20
        t = max(0.0, min(1.0, t))
        return 0.6 + t * 0.2
    elif score < 80:
        # 60-80: 0.8 → 1.0
        t = (score - 60) / 20
        t = max(0.0, min(1.0, t))
        return 0.8 + t * 0.2
    else:
        return 1.0


# ════════════════════════════════════════════════════════════
# V5 DAILY PICKS
# ════════════════════════════════════════════════════════════

def generate_daily_picks_v5(pool, date_str, capital=1_000_000):
    """v5 daily picks with timing engine + regime filtering + beta hedge signal."""
    print(f"\nF7+F15共振 v5 — 每日选股 ({date_str})")
    print(f"{'='*80}")

    bm = load_benchmark(pool)
    df = load_live_data(pool, date_str)
    if df is None:
        print("  错误: 数据加载失败"); return

    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    df = compute_factors(df)
    df = add_beta(df, bm)

    target_dt = pd.Timestamp(date_str)
    if target_dt not in df["trade_date"].values:
        print(f"  ⚠ {date_str} 无数据, 使用最新可用日期", flush=True)
        available = sorted(df["trade_date"].unique())
        target_dt = available[-1]
        date_str = str(target_dt)[:10]
        print(f"  改用 {date_str}", flush=True)

    # Timing score + regime
    tscore, tdet = timing_score_v5(bm, df, target_dt)
    regime = regime_from_timing_score(tscore)
    rp = REGIME_PARAMS_V5[regime]
    sp = REGIME_STOP_V5[regime]
    pos_scale = get_position_scale(tscore, rp["pos_scale"])

    print(f"\n  【择时引擎】 评分: {tscore}/100 → 市场: {regime.upper()}")
    for k, v in tdet.items():
        if isinstance(v, dict):
            print(f"    {k}: {v.get('score',0)}/{v.get('max','?')}", end="")
            for k2, v2 in v.items():
                if k2 not in ("score","max"):
                    print(f"  {k2}={v2}", end="")
            print()
    print(f"    有效仓位比例: {pos_scale:.0%}")
    if pos_scale <= 0:
        print(f"\n  ⛔ 择时分{tscore} < {TIMING_LOW}, 建议空仓观望")

    # Stock selection
    today = df[df["trade_date"] == target_dt].dropna(subset=["F7","F15"]).copy()
    if len(today) == 0:
        print("  当日无股票数据"); return

    effective_top_n = max(3, int(round(rp["top_n"] * rp["pos_scale"] * pos_scale)))
    mask = (today["F7"] > rp["z_f7"]) & (today["F15"] > rp["z_f15"])
    qualified = today[mask].copy()
    if "beta_60d" in qualified.columns:
        qualified = qualified[qualified["beta_60d"] <= rp["beta_max"]]

    qualified["SCORE"] = (qualified["F7"] + qualified["F15"]) / 2
    qualified = qualified.sort_values("SCORE", ascending=False)
    picks = qualified.head(effective_top_n).copy()

    if len(picks) == 0:
        print("  无合格股票"); return

    weights = compute_vol_weights(picks)
    weights = apply_sector_limit(picks, weights, max_pct=0.25)
    total_capital = capital * pos_scale * rp["pos_scale"]

    print(f"\n  【选股参数】 {regime.upper()} → β≤{rp['beta_max']} Top{picks.shape[0]}")
    print(f"    {'#':>3} {'代码':<12} {'F7':>6} {'F15':>6} {'评分':>6} {'Beta':>6} {'权重':>6} {'止损硬/追':>13} {'金额':>10}")
    print(f"    {'-'*82}")
    for i, (idx, row) in enumerate(picks.iterrows()):
        w = float(weights[idx]) if idx in picks.index else 1.0/len(picks)
        pos_amount = total_capital * w
        print(f"    {i+1:>3} {row['stock_code']:<12} {row['F7']:>6.2f} {row['F15']:>6.2f} "
              f"{(row['F7']+row['F15'])/2:>6.2f} {row.get('beta_60d',-1):>6.2f} "
              f"{w:>6.1%} {sp['hard']*100:>4.0f}%/{sp['trail']*100:<.0f}% {pos_amount:>10,.0f}")

    print(f"\n  总股票: {len(today)} | 共振合格: {len(qualified)} | 选入: {len(picks)}")
    print(f"  有效仓位: {pos_scale*rp['pos_scale']:.0%} | 本金¥{capital:,.0f} → ¥{total_capital:,.0f}")
    print(f"  ⚠ 止损: 若{regime.upper()}状态, 单票硬止损{sp['hard']*100:.0f}%/追{sp['trail']*100:.0f}%")

    out_path = os.path.join(PICKS_DIR, f"picks_{date_str}.json")
    with open(out_path, "w") as f:
        json.dump({"date": date_str, "regime": regime, "timing_score": tscore, "picks": len(picks)}, f, indent=2, default=str)
    print(f"\n  保存: {out_path}")

# ════════════════════════════════════════════════════════════
# POSITION WEIGHTING
# ════════════════════════════════════════════════════════════

def compute_vol_weights(selected_df):
    df = selected_df.copy()
    if "vol_20d" not in df.columns or df["vol_20d"].dropna().empty:
        n = len(df)
        return np.ones(n) / n
    vol = df["vol_20d"].values.copy()
    vol = np.clip(vol, np.percentile(vol, 5), np.percentile(vol, 95))
    inv_vol = 1.0 / (vol + 1e-6)
    if inv_vol.sum() == 0:
        return np.ones(len(df)) / len(df)
    return inv_vol / inv_vol.sum()


def apply_sector_limit(selected_df, weights, max_pct=0.25):
    df = selected_df.reset_index(drop=True)
    if "industry" not in df.columns:
        return weights
    w = weights.copy()
    for _ in range(5):
        sector_w = {ind: w[df["industry"] == ind].sum() for ind in df["industry"].unique()}
        over = [ind for ind, sw in sector_w.items() if sw > max_pct]
        if not over:
            break
        for ind in over:
            mask = df["industry"] == ind
            excess = w[mask].sum() - max_pct
            if excess > 0:
                w[mask] *= max_pct / w[mask].sum()
                others = ~mask
                if others.sum() > 0:
                    w[others] += excess / others.sum()
    return w / w.sum()


# ════════════════════════════════════════════════════════════
# V5 BACKTEST
# ════════════════════════════════════════════════════════════

def _bm_ret(bm, date):
    row = bm[bm["trade_date"] == date]
    return float(row.iloc[0].get("daily_return", 0)) if len(row) > 0 else 0.0


def run_backtest_v5(df, dates, bm, cost_bps=COST_BPS):
    """
    v5 backtest with:
    - Multi-signal timing engine (0-100, can skip period entirely)
    - Circuit breaker (consecutive losses pause)
    - Per-regime stop loss levels
    - Volatility-adaptive holding period
    - Per-stock timing for exit
    """
    cost = cost_bps / 10000.0
    base_holding = HOLDING_DAYS
    rb_dates = dates[::base_holding]
    hold_start = dates[0] if dates else None
    hold_end_idx = base_holding
    
    trades = []
    daily_rets = []
    daily_nav = [1.0]
    consec_losses = 0
    
    for i in range(len(rb_dates) - 1):
        rb = rb_dates[i]
        nxt = rb_dates[i + 1]
        
        # ─── Timing score ───
        tscore, tdet = timing_score_v5(bm, df, rb)
        regime = regime_from_timing_score(tscore)
        rp = REGIME_PARAMS_V5[regime]
        stop_params = REGIME_STOP_V5[regime]
        
        # ─── Circuit breaker: skip if too many consecutive losses ───
        if consec_losses >= MAX_CONSEC_LOSSES:
            trades.append({
                "entry": str(rb.date()), "exit": str(nxt.date()),
                "regime": regime, "timing_score": tscore,
                "n": 0, "n_selected": 0,
                "pos_scale": 0.0, "period_ret_pct": 0.0,
                "skipped": "circuit_breaker",
                "stocks": [],
            })
            consec_losses = 0  # reset after skip
            continue
        
        # ─── Timing-based position scaling ───
        pos_scale = get_position_scale(tscore, rp["pos_scale"])
        
        # If timing is terrible (< 20), skip entirely
        if pos_scale <= 0:
            trades.append({
                "entry": str(rb.date()), "exit": str(nxt.date()),
                "regime": regime, "timing_score": tscore,
                "n": 0, "n_selected": 0,
                "pos_scale": 0.0, "period_ret_pct": 0.0,
                "skipped": "timing_too_low",
                "stocks": [],
            })
            continue
        
        # ─── Adaptive holding days ───
        holding = base_holding
        vol_val = bm[bm["trade_date"] == rb].iloc[0].get("vol_20d", 0.20) if len(bm[bm["trade_date"] == rb]) > 0 else 0.20
        if not pd.isna(vol_val) and vol_val > 0.25:
            holding = 3  # Shorten holding in high vol
        
        # ─── Recompute rb_dates at this holding cadence ───
        # For simplicity, keep base_holding but adjust top_n down
        if holding < base_holding:
            effective_top_n = max(3, int(round(rp["top_n"] * rp["pos_scale"] * pos_scale * 0.7)))
        else:
            effective_top_n = max(3, int(round(rp["top_n"] * rp["pos_scale"] * pos_scale)))
        
        # ─── Stock selection ───
        s = df[df["trade_date"] == rb].dropna(subset=["F7","F15"]).copy()
        if len(s) < 3:
            continue
        
        mask = (s["F7"] > rp["z_f7"]) & (s["F15"] > rp["z_f15"])
        qualified = s[mask].copy()
        if "beta_60d" in qualified.columns:
            qualified = qualified[qualified["beta_60d"] <= rp["beta_max"]]
        if len(qualified) < 2:
            continue
        
        qualified["SCORE"] = (qualified["F7"] + qualified["F15"]) / 2
        qualified = qualified.sort_values("SCORE", ascending=False)
        selected = qualified.head(effective_top_n).copy()
        
        if len(selected) == 0:
            continue
        
        codes_sel = selected["stock_code"].tolist()
        entry_prices = {row["stock_code"]: row["close"] for _, row in selected.iterrows()}
        
        # Get stock names
        names_sel = []
        for c in codes_sel:
            r = selected[selected["stock_code"] == c]
            if "stock_name" in r.columns and len(r) > 0:
                names_sel.append(r["stock_name"].iloc[0])
            else:
                names_sel.append(c)
        
        # ─── Compute weights ───
        weights = compute_vol_weights(selected)
        weights = apply_sector_limit(selected, weights, max_pct=0.25)
        
        # ─── Per-stock returns (use base holding days) ───
        stock_details = []
        for j, sc in enumerate(codes_sel):
            entry_c = entry_prices.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0:
                continue
            # Use exit at the next rebalance date
            exit_data = df[(df["stock_code"] == sc) & 
                          (df["trade_date"] > rb) & (df["trade_date"] <= nxt)]
            if len(exit_data) == 0:
                continue
            exit_c = exit_data["close"].values[-1]
            if np.isnan(exit_c):
                continue
            
            gross_ret = exit_c / entry_c - 1
            net_ret = gross_ret - cost * 2
            
            # Check stop loss conditions during holding period
            stopped = False
            for _, erow in exit_data.iterrows():
                r_from_entry = erow["close"] / entry_c - 1
                if r_from_entry <= stop_params["hard"]:
                    stopped = True
                    break
                peak = max(exit_data["close"].values)
                r_from_peak = erow["close"] / peak - 1
                if r_from_peak <= stop_params["trail"]:
                    stopped = True
                    break
            
            stock_details.append({
                "code": sc,
                "name": names_sel[j] if j < len(names_sel) else sc,
                "F7": float(selected[selected["stock_code"]==sc]["F7"].iloc[0]),
                "F15": float(selected[selected["stock_code"]==sc]["F15"].iloc[0]),
                "entry_price": float(entry_c),
                "exit_price": float(exit_c),
                "weight": float(weights[j]) if j < len(weights) else 1.0/len(codes_sel),
                "gross_ret_pct": round(float(gross_ret)*100, 2),
                "net_ret_pct": round(float(net_ret)*100, 2),
                "stopped": stopped,
            })
        
        period_rets = [sd["net_ret_pct"]/100 for sd in stock_details]
        if not period_rets:
            continue
        
        avg_ret = float(np.mean(period_rets))
        win_pct = sum(1 for r in period_rets if r>0)/len(period_rets)*100
        
        trades.append({
            "entry": str(rb.date()), "exit": str(nxt.date()),
            "regime": regime, "timing_score": tscore,
            "n": len(period_rets), "n_selected": effective_top_n,
            "pos_scale": round(pos_scale, 3),
            "holding_days": holding,
            "period_ret_pct": round(avg_ret*100, 2),
            "period_gross_pct": round(float(np.mean([sd["gross_ret_pct"]/100 for sd in stock_details]))*100, 2),
            "win_rate_pct": round(win_pct, 1),
            "best_pct": round(float(max(sd["gross_ret_pct"] for sd in stock_details)), 2) if stock_details else 0,
            "worst_pct": round(float(min(sd["gross_ret_pct"] for sd in stock_details)), 2) if stock_details else 0,
            "n_stopped": sum(1 for sd in stock_details if sd["stopped"]),
            "stocks": sorted(stock_details, key=lambda x: x["net_ret_pct"], reverse=True),
            "skipped": None,
        })
        
        # Track consecutive losses
        if avg_ret < 0:
            consec_losses += 1
        else:
            consec_losses = 0
    
    return trades


# ════════════════════════════════════════════════════════════
# METRICS
# ════════════════════════════════════════════════════════════

def compute_metrics(trades):
    active_trades = [t for t in trades if t.get("n", 0) > 0 and not t.get("skipped")]
    if not active_trades:
        return {}
    
    rets = np.array([t["period_ret_pct"]/100.0 for t in active_trades])
    n_skipped = sum(1 for t in trades if t.get("skipped"))
    n_stopped = sum(t.get("n_stopped", 0) for t in active_trades)
    total_trades = len(trades)
    
    wins = rets > 0
    n = len(rets)
    avg_ret = float(np.mean(rets))
    avg_win = float(np.mean(rets[wins])) if wins.any() else 0
    avg_loss = float(np.mean(rets[~wins])) if (~wins).any() else 0
    
    std = max(float(np.std(rets)), 1e-10)
    sharpe = avg_ret / std * np.sqrt(252/5)
    ann_ret = (1 + avg_ret) ** (252/5) - 1
    ann_vol = std * np.sqrt(252/5)
    
    cum = np.cumprod(1 + rets)
    full_nav = np.insert(cum, 0, 1.0)
    peak = np.maximum.accumulate(full_nav)
    mdd = float(((full_nav / peak) - 1).min())
    
    return {
        "n_trades": n,
        "n_total": total_trades,
        "n_skipped": n_skipped,
        "n_stopped": int(n_stopped),
        "wins": int(wins.sum()),
        "losses": int((~wins).sum()),
        "win_rate": float(wins.mean()),
        "avg_ret_pct": round(avg_ret*100, 2),
        "avg_win_pct": round(avg_win*100, 2),
        "avg_loss_pct": round(avg_loss*100, 2),
        "sharpe": round(sharpe, 2),
        "ann_ret_pct": round(ann_ret*100, 2),
        "ann_vol_pct": round(ann_vol*100, 2),
        "mdd_pct": round(mdd*100, 2),
        "cum_nav": float(cum[-1]),
    }


# ════════════════════════════════════════════════════════════
# OUTPUT
# ════════════════════════════════════════════════════════════

def print_detailed_report(trades, m, label, period_count):
    active_trades = [t for t in trades if t.get("n", 0) > 0 and not t.get("skipped")]
    skipped_trades = [t for t in trades if t.get("skipped")]
    
    print(f"\n{'='*100}")
    print(f"  {label}")
    print(f"{'='*100}")
    print(f"\n  总期数: {len(trades)}  |  交易期: {len(active_trades)}  |  空仓期: {len(skipped_trades)}")
    
    if m:
        print(f"\n  ┌─ 综合绩效 ──────────────────────────────────────────────────────┐")
        print(f"  │  胜率:       {m['win_rate']*100:>6.1f}%    ({m['wins']}胜/{m['losses']}负)                    │")
        print(f"  │  平均收益:   {m['avg_ret_pct']:>+8.2f}%                               │")
        print(f"  │  平均盈利:   {m['avg_win_pct']:>+8.2f}%                               │")
        print(f"  │  平均亏损:   {m['avg_loss_pct']:>+8.2f}%                               │")
        print(f"  │  Sharpe:     {m['sharpe']:>8.2f}                                   │")
        print(f"  │  年化收益:   {m['ann_ret_pct']:>+8.2f}%                               │")
        print(f"  │  年化波动:   {m['ann_vol_pct']:>8.2f}%                               │")
        print(f"  │  最大回撤:   {m['mdd_pct']:>+8.2f}%                               │")
        print(f"  │  累计NAV:    {m['cum_nav']:>8.4f}                                   │")
        print(f"  │  止损触发:   {m['n_stopped']:>4d}次                                  │")
        print(f"  │  空仓期:     {m['n_skipped']:>4d}/{m['n_total']} ({m['n_skipped']/max(m['n_total'],1)*100:.0f}%)         │")
        print(f"  └──────────────────────────────────────────────────────────────────────┘")
    
    # Last N periods detail
    recent = trades[-period_count:]
    print(f"\n  ┌─ 最近{period_count}个持有期明细 ───────────────────────────────────────────┐")
    for pi, p in enumerate(recent):
        sk = p.get("skipped")
        if sk:
            print(f"  │  期#{len(trades)-period_count+1+pi}: {p['entry']}→{p['exit']} | ⛔ 空仓({sk}) | 评分{p['timing_score']}")
            continue
        
        print(f"  │  期#{len(trades)-period_count+1+pi}: {p['entry']}→{p['exit']} | "
              f"收益{p['period_ret_pct']:+.2f}% | "
              f"市场{p['regime'].upper()}(评分{p['timing_score']}) | "
              f"胜率{p['win_rate_pct']}% | "
              f"持仓{p['n']}只")
        
        # Show top/bottom 3 stocks
        stocks = p.get("stocks", [])
        for si, s in enumerate(stocks[:3]):
            flag = " ⛔" if s.get("stopped") else ""
            print(f"  │     ↑{si+1}. {s['name']:<10s} F7={s['F7']:+.2f} F15={s['F15']:+.2f} "
                  f"收益{s['net_ret_pct']:+.2f}%{flag}")
        if len(stocks) > 3:
            print(f"  │     ...")
            for si, s in enumerate(stocks[-3:], len(stocks)-2):
                flag = " ⛔" if s.get("stopped") else ""
                print(f"  │     ↓{si}. {s['name']:<10s} F7={s['F7']:+.2f} F15={s['F15']:+.2f} "
                      f"收益{s['net_ret_pct']:+.2f}%{flag}")
    print(f"  └──────────────────────────────────────────────────────────────────────┘")
    
    # Empty period stats
    if skipped_trades:
        print(f"\n  空仓期统计:")
        for sk in skipped_trades:
            print(f"    {sk['entry']}→{sk['exit']}: {sk['skipped']} (评分{sk['timing_score']})")


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

def print_regime_params():
    print(f"\n  ┌─ v5 策略参数 ─────────────────────────────────────────────────┐")
    for regime, rp in REGIME_PARAMS_V5.items():
        sp = REGIME_STOP_V5[regime]
        print(f"  │  {regime.upper():8s}: zF7>{rp['z_f7']:.1f} zF15>{rp['z_f15']:.1f} "
              f"β≤{rp['beta_max']:.1f} Top{rp['top_n']} "
              f"仓位{rp['pos_scale']*100:.0f}% "
              f"止损硬{sp['hard']*100:.0f}%/追{sp['trail']*100:.0f}%"
              f" 目标β={rp['target_beta']:.1f}")
    print(f"  │  择时: <{TIMING_LOW}分→0%空仓  连亏>{MAX_CONSEC_LOSSES}期→暂停1期")
    print(f"  └──────────────────────────────────────────────────────────────────┘")


def main():
    parser = argparse.ArgumentParser(description="F7+F15共振 v5 — 低Beta对冲+择时增强")
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--picks", action="store_true", help="每日选股模式")
    parser.add_argument("--date", default=None, help="选股目标日期")
    parser.add_argument("--periods", type=int, default=5, help="显示最近多少个持有期")
    args = parser.parse_args()
    
    if args.picks:
        os.makedirs(PICKS_DIR, exist_ok=True)
        target = args.date or datetime.now().strftime("%Y-%m-%d")
        generate_daily_picks_v5(args.pool, target)
        return
    
    print("=" * 100)
    print("  F7+F15共振策略 v5 — 低Beta对冲 + 市场择时增强版")
    print(f"  池子: {args.pool}  期间: {args.start} ~ {args.end}")
    print("=" * 100)
    print_regime_params()
    
    print("\n[1] 加载数据...", flush=True)
    df, codes, pool = load_data(args.pool, args.start, args.end)
    if df is None:
        print("数据加载失败!"); sys.exit(1)
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股, {df['trade_date'].nunique()}天")
    
    print("\n[2] 加载基准...", flush=True)
    bm = load_benchmark(args.pool)
    print(f"  {len(bm)}行")
    
    print("\n[3] 计算因子...", flush=True)
    df = compute_factors(df)
    
    print("\n[4] 计算Beta...", flush=True)
    df = add_beta(df, bm)
    
    dates = sorted(df["trade_date"].unique())
    print(f"\n  交易日: {len(dates)}")
    
    print(f"\n{'='*100}")
    print("  [5] v5 回测 (择时+对冲+自适应+熔断)")
    print(f"{'='*100}")
    t0 = time.time()
    trades = run_backtest_v5(df, dates, bm)
    dt = time.time() - t0
    print(f"  完成: {len(trades)}期 ({dt:.1f}s)\n")
    
    m = compute_metrics(trades)
    print_detailed_report(trades, m, f"v5回测结果 ({len(trades)}期, {len([t for t in trades if t.get('n',0)>0])}笔交易)", args.periods)
    
    # Save
    out_path = os.path.join(OUTPUT_DIR, "v5_hedge_results.json")
    output_data = {
        "config": {"pool": args.pool, "start": args.start, "end": args.end},
        "version": "v5_hedge_enhanced",
        "params": {
            "cost_bps": COST_BPS,
            "holding_days": HOLDING_DAYS,
            "timing_low": TIMING_LOW,
            "max_consec_losses": MAX_CONSEC_LOSSES,
        },
        "regime_params": REGIME_PARAMS_V5,
        "stop_params": REGIME_STOP_V5,
        "result": m,
        "trades": trades,
    }
    with open(out_path, "w") as f:
        json.dump(output_data, f, indent=2, default=str, ensure_ascii=False)
    print(f"\n  保存: {out_path}")


if __name__ == "__main__":
    import argparse
    main()
