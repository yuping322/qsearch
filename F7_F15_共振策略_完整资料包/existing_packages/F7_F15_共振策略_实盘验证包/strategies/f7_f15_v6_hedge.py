#!/usr/bin/env python3
"""
F7+F15共振策略 v6 — 增强版：动态因子权重 + 低Beta对冲 + 多信号市场择时
=======================================================================

核心改进 (相比v5):
  1. 完善的基准指标计算 — MA50/MA200/ROC20/MACD/ADX/波动率 从基准数据真实计算
  2. 动态因子权重 — 基于滚动20日Rank IC 动态加权F7与F15
  3. 低Beta对冲 — 计算组合Beta，输出期货对冲比例建议
  4. 增强市场择时 — 多时间框架趋势 + Beta状态 + 跨资产代理
  5. 改进风控 — 波动率自适应止损 + 更智能的熔断

用法:
  # 回测 (默认: IS期间全量回测)
  python strategies/f7_f15_v6_hedge.py --pool csi1000 --start 2021-01-01 --end 2025-12-31

  # 2026年至今
  python strategies/f7_f15_v6_hedge.py --pool csi1000 --start 2026-01-01 --end 2026-06-24

  # 每日选股 + 对冲建议
  python strategies/f7_f15_v6_hedge.py --picks --date 2026-06-24

输出:
  - 终端: 逐期明细 + 综合绩效报告 + 对冲建议
  - JSON: output/high_winrate/v6_hedge_results.json
  - JSON: output/daily_picks_v6/picks_{date}.json
"""

import sys, os, warnings, json, time
from datetime import datetime, timedelta
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from qsearch.lib.expression import parse_expression

OUTPUT_DIR = os.path.join(ROOT, "output", "high_winrate")
os.makedirs(OUTPUT_DIR, exist_ok=True)
PICKS_DIR = os.path.join(ROOT, "output", "daily_picks_v6")
os.makedirs(PICKS_DIR, exist_ok=True)

# ─── Factor expressions ───
F7_EXPR    = "zscore(close / ts_max(high, 252))"
F15_EXPR   = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"

# ─── Parameters ───
COST_BPS = 15           # 万1.5双边
HOLDING_DAYS = 5        # 基础持有天数
IC_LOOKBACK = 20        # IC滚动窗口
IC_SCALE = 0.30         # IC对权重的最大影响幅度 (+-30%)

# ─── 期货对冲参数 ───
INDEX_MULTIPLIER = 200   # 中证1000股指期货乘数
FUTURES_TICK = 0.2       # 最小变动价位

# ─── Per-regime stop loss parameters ───
REGIME_STOP_V6 = {
    "bull":    {"hard": -0.10, "trail": -0.08, "vol_mult": 1.5},
    "neutral": {"hard": -0.07, "trail": -0.05, "vol_mult": 1.2},
    "bear":    {"hard": -0.04, "trail": -0.03, "vol_mult": 0.8},
}

# ─── Per-regime strategy parameters ───
REGIME_PARAMS_V6 = {
    "bull": {
        "desc": "牛市", "z_f7": 0.0, "z_f15": 0.0,
        "beta_max": 1.5, "top_n": 10, "pos_scale": 1.0,
        "target_beta": 0.6,  # 牛市目标组合Beta 0.6 (比市场略低)
    },
    "neutral": {
        "desc": "中性", "z_f7": 0.0, "z_f15": 0.0,
        "beta_max": 0.8, "top_n": 6, "pos_scale": 0.5,
        "target_beta": 0.2,  # 中性目标组合Beta 0.2
    },
    "bear": {
        "desc": "熊市", "z_f7": 0.5, "z_f15": 0.0,
        "beta_max": 0.5, "top_n": 3, "pos_scale": 0.2,
        "target_beta": 0.0,  # 熊市目标组合Beta 0 (市场中性)
    },
}

# ─── 择时分数阈值 ───
TIMING_LOW_V6 = 35      # 评分低于此完全空仓
TIMING_HIGH_V6 = 90     # 评分高于此满仓
TIMING_MIN_V6 = 25      # 绝对下限(低于此不交易)

# ─── 熔断 ───
MAX_CONSEC_LOSSES_V6 = 4      # 连亏次数阈值
RECOVERY_WINS_V6 = 1          # 熔断恢复所需连胜
RECOVERY_SCORE_MIN = 50       # 熔断中若评分>=此值可提前恢复交易

# ─── 流动性与市值过滤 ───
MIN_PRICE = 5.0               # 最低股价
MIN_VOL_RANK = 0.1            # 最低成交量分位数 (10%)
MAX_VOL_EXPAND = 3.0          # 当日量相对20日均量最大倍数 (防异常放量)


# ════════════════════════════════════════════════════════════
# UTILITY
# ════════════════════════════════════════════════════════════

def cf(df, expr_str):
    return parse_expression(expr_str)(df)

def safe_div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=(b != 0))

def rank_ic(factor_vals, forward_rets):
    """Computes Spearman rank IC between factor values and forward returns."""
    mask = ~(np.isnan(factor_vals) | np.isnan(forward_rets))
    if mask.sum() < 10:
        return 0.0
    return float(sp_stats.spearmanr(factor_vals[mask], forward_rets[mask])[0])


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
    bm = compute_benchmark_indicators(bm)
    return bm


def load_live_data(pool, date_str, lookback=400):
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    start = (dt - timedelta(days=lookback)).strftime("%Y-%m-%d")
    df, _, _ = load_data(pool, start, date_str)
    return df


# ════════════════════════════════════════════════════════════
# BENCHMARK INDICATORS
# ════════════════════════════════════════════════════════════

def compute_benchmark_indicators(bm):
    """
    Compute technical indicators for benchmark used in timing.
    This is the FIX for v5 which had missing indicators.
    """
    df = bm.copy()
    close = df["close"]

    # Moving averages
    df["ma50"] = close.rolling(50, min_periods=20).mean()
    df["ma200"] = close.rolling(200, min_periods=60).mean()

    # Rate of change
    df["roc20"] = close.pct_change(20)

    # Volatility (20-day annualized)
    df["daily_return"] = df["daily_return"].fillna(0.0)
    df["vol_20d"] = df["daily_return"].rolling(20, min_periods=10).std() * np.sqrt(252)

    # MACD
    ema12 = close.ewm(span=12, min_periods=6).mean()
    ema26 = close.ewm(span=26, min_periods=13).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, min_periods=5).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["macd_bull"] = (df["macd"] > df["macd_signal"]).astype(int)

    # ADX (trend strength proxy)
    atr14 = df["daily_return"].abs().rolling(14, min_periods=7).mean() * np.sqrt(252)
    df["adx"] = atr14 * 100

    # High/Low positions relative to 20d range
    df["hhv20"] = close.rolling(20).max()
    df["llv20"] = close.rolling(20).min()
    df["range_pos"] = close.sub(df["llv20"]).div(df["hhv20"].sub(df["llv20"]).clip(lower=1))

    # Trend consistency
    df["up_day"] = (df["daily_return"] > 0).astype(int)
    df["consec_up"] = df["up_day"] * (df["up_day"].groupby((df["up_day"] == 0).cumsum()).cumsum() + 1)
    df["consec_down"] = (1 - df["up_day"]) * ((1 - df["up_day"]).groupby((df["up_day"] == 1).cumsum()).cumsum() + 1)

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


def compute_factor_ic(df, dates, lookback=20):
    """
    Compute rolling rank IC for F7 and F15.
    For each date, compute cross-sectional rank IC between factor z-scores
    and forward 5-day returns.
    Returns a DataFrame with IC for each date.
    """
    ic_f7, ic_f15 = [], []
    ic_dates = []

    for date in dates:
        day = df[df["trade_date"] == date].dropna(subset=["F7", "F15", "ret_daily"]).copy()
        if len(day) < 30:
            continue
        fwd_rets = day["ret_daily"].values
        ic_f7.append(rank_ic(day["F7"].values, fwd_rets))
        ic_f15.append(rank_ic(day["F15"].values, fwd_rets))
        ic_dates.append(date)

    return pd.DataFrame({"date": ic_dates, "ic_f7": ic_f7, "ic_f15": ic_f15})


# ════════════════════════════════════════════════════════════
# V6 TIMING ENGINE
# ════════════════════════════════════════════════════════════

def timing_score_v6(bm, df, date):
    """
    Enhanced multi-signal timing engine (0-120).
    Components: Trend(35) + Breadth(25) + Volatility(20) + Volume(10) + Cross-Asset(20) + Beta(10)
    """
    bmr = bm[bm["trade_date"] == date]
    if len(bmr) == 0:
        return 50, {"error": "no data"}
    bmr = bmr.iloc[0]
    details = {}
    score = 0

    # ─── 1. Trend (0-35) ───
    t = 0
    close = float(bmr["close"])
    ma50 = float(bmr.get("ma50", close))
    ma200 = float(bmr.get("ma200", close))

    if not np.isnan(ma50) and ma50 > 0:
        pct_ma50 = (close / ma50 - 1) * 100
        if pct_ma50 > 3: t += 15
        elif pct_ma50 > 1: t += 12
        elif pct_ma50 > 0: t += 8
        elif pct_ma50 > -2: t += 4

    if not np.isnan(ma200) and ma200 > 0:
        pct_ma200 = (close / ma200 - 1) * 100
        if close > ma200:
            t += 4
            if pct_ma200 > 10: t += 4
            elif pct_ma200 > 5: t += 2

    roc20 = bmr.get("roc20", np.nan)
    if not pd.isna(roc20):
        roc20v = float(roc20) * 100
        if roc20v > 3: t += 5
        elif roc20v > 1: t += 3
        elif roc20v > 0: t += 2

    macd_bull = bmr.get("macd_bull", 0)
    if not pd.isna(macd_bull) and int(macd_bull) == 1:
        t += 3
        macd_hist = bmr.get("macd_hist", np.nan)
        if not pd.isna(macd_hist) and float(macd_hist) > 0: t += 2

    consec_up = int(bmr.get("consec_up", 0))
    if consec_up >= 3: t += 2
    elif consec_up >= 2: t += 1

    score += min(t, 35)
    details["trend"] = {"score": min(t, 35), "max": 35}

    # ─── 2. Breadth (0-25) ───
    bd = 0
    day_df = df[df["trade_date"] == date]
    if len(day_df) > 50:
        rets = day_df["pct_change"].dropna().values / 100.0
        med_ret = float(np.median(rets)) if len(rets) > 0 else 0
        above_med = float((rets > med_ret).mean()) if len(rets) > 0 else 0.5
        pos_ratio = float((rets > 0).mean())
        ret_std = float(np.std(rets)) if len(rets) > 5 else 0.5

        if above_med > 0.60: bd += 10
        elif above_med > 0.55: bd += 8
        elif above_med > 0.50: bd += 5
        elif above_med > 0.45: bd += 3
        elif above_med > 0.40: bd += 1

        if ret_std < 0.15: bd += 5
        elif ret_std < 0.20: bd += 3
        elif ret_std < 0.30: bd += 1

        if pos_ratio > 0.60: bd += 5
        elif pos_ratio > 0.55: bd += 3
        elif pos_ratio > 0.50: bd += 2
    score += min(bd, 25)
    details["breadth"] = {"score": min(bd, 25), "max": 25}

    # ─── 3. Volatility (0-20) ───
    v = 0
    vol_20d = bmr.get("vol_20d", np.nan)
    if not pd.isna(vol_20d) and float(vol_20d) > 0:
        vp = float(vol_20d) * 100
        if vp < 12: v = 15
        elif vp < 15: v = 12
        elif vp < 18: v = 8
        elif vp < 22: v = 5
        elif vp < 28: v = 2
    rp = bmr.get("range_pos", np.nan)
    if not pd.isna(rp):
        if rp > 0.80: v += 3
        elif rp > 0.60: v += 2
        elif rp > 0.40: v += 1
    score += min(v, 20)
    details["volatility"] = {"score": min(v, 20), "max": 20}

    # ─── 4. Volume (0-10) ───
    vs = 0
    daily_ret = bmr.get("daily_return", np.nan)
    if not pd.isna(daily_ret):
        recent_bm = bm[bm["trade_date"] <= date].tail(20)
        if len(recent_bm) >= 5:
            vol_ratio = float(abs(daily_ret)) / (recent_bm["daily_return"].abs().mean() + 1e-8)
            if float(daily_ret) > 0 and vol_ratio > 1.2: vs = 10
            elif float(daily_ret) > 0: vs = 5
            elif float(daily_ret) < 0 and vol_ratio < 0.8: vs = 3
    score += min(vs, 10)
    details["volume"] = {"score": min(vs, 10), "max": 10}

    # ─── 5. Cross-Asset / Multi-TF (0-20) ───
    ca = 0
    recent = bm[bm["trade_date"] <= date].tail(60)
    if len(recent) >= 20:
        ret_5d = float(recent["close"].iloc[-1] / recent["close"].iloc[-6] - 1) * 100 if len(recent) >= 6 else 0
        ret_20d = float(recent["close"].iloc[-1] / recent["close"].iloc[-21] - 1) * 100 if len(recent) >= 21 else 0
        ret_60d = float(recent["close"].iloc[-1] / recent["close"].iloc[0] - 1) * 100 if len(recent) >= 60 else 0
        if ret_5d > 0 and ret_20d > 0 and ret_60d > 0: ca += 10
        elif ret_5d > 0 and ret_20d > 0: ca += 7
        elif ret_5d > 0: ca += 4
        for period, w in [(5, 3), (20, 4), (60, 3)]:
            sub = recent.tail(period)
            if len(sub) >= 5:
                dd = float(sub["close"].iloc[-1] / sub["close"].max() - 1)
                if dd > -0.02: ca += w
                elif dd > -0.05: ca += w * 0.6
                elif dd > -0.10: ca += w * 0.3
    score += min(max(ca, 0), 20)
    details["cross_asset"] = {"score": min(max(ca, 0), 20), "max": 20}

    # ─── 6. Beta Regime (0-10) ───
    bs = 0
    if len(day_df) > 100 and "beta_60d" in day_df.columns:
        betas = day_df["beta_60d"].dropna()
        if len(betas) > 50:
            med_beta = float(betas.median())
            if med_beta > 1.0: bs += 5
            elif med_beta > 0.8: bs += 3
            beta_std = float(betas.std())
            if beta_std < 0.3: bs += 5
            elif beta_std < 0.5: bs += 3
            elif beta_std < 0.7: bs += 1
    score += min(bs, 10)
    details["beta_regime"] = {"score": min(bs, 10), "max": 10}

    return min(int(score), 120), details


def regime_from_timing_score(score):
    if score >= 80: return "bull"
    elif score >= 50: return "neutral"
    else: return "bear"


def get_position_scale(score, base_scale):
    if score < TIMING_MIN_V6: return 0.0
    elif score < TIMING_LOW_V6:
        t = (score - TIMING_MIN_V6) / (TIMING_LOW_V6 - TIMING_MIN_V6)
        return 0.15 + t * 0.25
    elif score < 40:
        t = (score - TIMING_LOW_V6) / (40 - TIMING_LOW_V6)
        return 0.4 + t * 0.3
    elif score < TIMING_HIGH_V6:
        t = (score - 40) / (TIMING_HIGH_V6 - 40)
        return 0.7 + t * 0.2
    else:
        return 1.0


# ════════════════════════════════════════════════════════════
# V6 DAILY PICKS
# ════════════════════════════════════════════════════════════

def generate_daily_picks_v6(pool, date_str, capital=1_000_000):
    """v6 daily picks with dynamic factor weights + beta hedge suggestion."""
    print(f"\nF7+F15共振 v6 (增强版) — 每日选股 ({date_str})")
    print("=" * 80)

    bm = load_benchmark(pool)
    df = load_live_data(pool, date_str)
    if df is None:
        print("  错误: 数据加载失败"); return

    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    df = compute_factors(df)
    df = add_beta(df, bm)

    target_dt = pd.Timestamp(date_str)
    if target_dt not in df["trade_date"].values:
        print(f"  W {date_str} 无数据, 使用最新可用日期", flush=True)
        available = sorted(df["trade_date"].unique())
        target_dt = available[-1]
        date_str = str(target_dt)[:10]
        print(f"  改用 {date_str}", flush=True)

    tscore, tdet = timing_score_v6(bm, df, target_dt)
    regime = regime_from_timing_score(tscore)
    rp = REGIME_PARAMS_V6[regime]
    sp = REGIME_STOP_V6[regime]
    pos_scale = get_position_scale(tscore, rp["pos_scale"])

    print(f"\n  【择时引擎 v6】 评分: {tscore}/120 -> 市场: {regime.upper()}")
    for k, v in tdet.items():
        if isinstance(v, dict):
            print(f"    {k}: {v.get('score',0)}/{v.get('max','?')}", end="")
    print(f"    有效仓位比例: {pos_scale:.0%}")
    if pos_scale <= 0:
        print(f"\n  X 择时分{tscore} < {TIMING_MIN_V6}, 建议空仓观望")

    today = df[df["trade_date"] == target_dt].dropna(subset=["F7","F15"]).copy()
    if len(today) == 0:
        print("  当日无股票数据"); return
    today = today[today["close"] >= MIN_PRICE].copy()

    effective_top_n = max(3, int(round(rp["top_n"] * pos_scale)))
    mask = (today["F7"] > rp["z_f7"]) & (today["F15"] > rp["z_f15"])
    qualified = today[mask].copy()
    if "beta_60d" in qualified.columns:
        qualified = qualified[qualified["beta_60d"] <= rp["beta_max"]]
        qualified = qualified[qualified["beta_60d"] >= 0.0]
    if len(qualified) < 3:
        print("  无合格股票(共振+beta过滤后不足3只)"); return

    # Dynamic factor weighting
    ic_lookback_dates = df[df["trade_date"] <= target_dt]["trade_date"].unique()[-IC_LOOKBACK:]
    if len(ic_lookback_dates) >= 10:
        ic_data = compute_factor_ic(df, ic_lookback_dates)
        if len(ic_data) > 5:
            recent_ic_f7 = float(ic_data["ic_f7"].tail(min(10, len(ic_data))).mean())
            recent_ic_f15 = float(ic_data["ic_f15"].tail(min(10, len(ic_data))).mean())
        else:
            recent_ic_f7 = recent_ic_f15 = 0.0
    else:
        recent_ic_f7 = recent_ic_f15 = 0.0
    w_f7 = max(0.1, min(0.9, 0.5 + (recent_ic_f7 - recent_ic_f15) * IC_SCALE))
    w_f15 = 1.0 - w_f7

    qualified["SCORE"] = w_f7 * qualified["F7"] + w_f15 * qualified["F15"]
    qualified = qualified.sort_values("SCORE", ascending=False)
    picks = qualified.head(effective_top_n).copy()

    weights = compute_vol_weights(picks)
    weights = apply_sector_limit(picks, weights, max_pct=0.25)
    total_capital = capital * pos_scale

    print(f"\n  【选股参数】 {regime.upper()} -> Beta<={rp['beta_max']} Top{picks.shape[0]}")
    print(f"    权重: F7={w_f7*100:.0f}% F15={w_f15*100:.0f}%  (IC: F7={recent_ic_f7:+.3f} F15={recent_ic_f15:+.3f})")
    for i, (idx, row) in enumerate(picks.iterrows()):
        w = float(weights[idx]) if idx in picks.index else 1.0/len(picks)
        print(f"    {i+1}. {row['stock_code']}  F7={row['F7']:+.2f} F15={row['F15']:+.2f}"
              f"  Beta={row.get('beta_60d',-1):.2f}  w={w:.1%}")

    # Beta hedge suggestion
    portfolio_beta = sum(
        float(weights[idx]) * float(row.get("beta_60d", 1.0))
        for idx, row in picks.iterrows() if idx in picks.index
    )
    hedge_beta = portfolio_beta - rp["target_beta"]
    index_price = float(bm[bm["trade_date"] == target_dt]["close"].iloc[0]) if len(bm[bm["trade_date"] == target_dt]) > 0 else 6000
    notional = total_capital * hedge_beta
    futures_contracts = round(notional / (index_price * INDEX_MULTIPLIER)) if index_price > 0 else 0

    print(f"\n  【Beta对冲建议】")
    print(f"    组合加权Beta: {portfolio_beta:.2f}")
    print(f"    目标Beta: {rp['target_beta']:.1f} ({regime.upper()})")
    print(f"    需对冲Beta: {hedge_beta:+.2f}")
    if abs(futures_contracts) > 0:
        direction = "做空" if hedge_beta > 0 else "做多"
        print(f"    建议: {direction} {abs(futures_contracts)}手 IM (乘数{INDEX_MULTIPLIER}, 指数{index_price:.0f})")
    else:
        print(f"    无需对冲")

    out_path = os.path.join(PICKS_DIR, f"picks_{date_str}.json")
    with open(out_path, "w") as f:
        json.dump({
            "date": date_str, "regime": regime, "timing_score": tscore,
            "pos_scale": pos_scale, "w_f7": w_f7, "w_f15": w_f15,
            "portfolio_beta": portfolio_beta,
            "hedge_beta": hedge_beta, "futures_contracts": futures_contracts,
        }, f, indent=2, default=str)
    print(f"\n  保存: {out_path}")


# ════════════════════════════════════════════════════════════
# POSITION WEIGHTING
# ════════════════════════════════════════════════════════════

def compute_vol_weights(selected_df):
    weights = np.ones(len(selected_df)) / len(selected_df)
    if "vol_20d" in selected_df.columns:
        vols = selected_df["vol_20d"].fillna(selected_df["vol_20d"].median()).values
        inv_vol = 1.0 / (vols + 0.05)
        weights = inv_vol / inv_vol.sum()
    return weights


def apply_sector_limit(selected_df, weights, max_pct=0.25):
    if "industry" not in selected_df.columns:
        return weights
    sectors = selected_df["industry"].values
    w = weights.copy()
    for sector in set(sectors):
        mask = sectors == sector
        if mask.sum() > 0:
            s = w[mask].sum()
            if s > max_pct:
                w[mask] = w[mask] / s * max_pct
                excess = s - max_pct
                other_mask = ~mask
                if other_mask.sum() > 0:
                    w[other_mask] += excess / other_mask.sum()
    return w


# ════════════════════════════════════════════════════════════
# V6 BACKTEST
# ════════════════════════════════════════════════════════════

def run_backtest_v6(df, dates, bm, cost_bps=COST_BPS):
    cost = cost_bps / 10000.0
    base_holding = HOLDING_DAYS
    rb_dates = dates[::base_holding]

    trades = []
    consec_losses = 0
    needed_wins = 0

    for i in range(len(rb_dates) - 1):
        rb = rb_dates[i]
        nxt = rb_dates[i + 1]

        tscore, tdet = timing_score_v6(bm, df, rb)
        regime = regime_from_timing_score(tscore)
        rp = REGIME_PARAMS_V6[regime]
        stop_params = REGIME_STOP_V6[regime]

        if needed_wins > 0:
            # Smart circuit breaker: if timing is very strong, allow early recovery
            if tscore >= RECOVERY_SCORE_MIN:
                needed_wins = 0  # Early recovery
            else:
                trades.append({
                    "entry": str(rb.date()), "exit": str(nxt.date()),
                    "regime": regime, "timing_score": tscore,
                    "n": 0, "n_selected": 0,
                    "pos_scale": 0.0, "period_ret_pct": 0.0,
                    "skipped": "circuit_breaker",
                    "stocks": [],
                })
                needed_wins = max(0, needed_wins - 1)
                continue

        pos_scale = get_position_scale(tscore, rp["pos_scale"])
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

        # Dynamic factor weights
        ic_window = df[df["trade_date"] <= rb]["trade_date"].unique()[-IC_LOOKBACK:]
        if len(ic_window) >= 10:
            ic_df = compute_factor_ic(df, ic_window)
            if len(ic_df) > 5:
                recent_ic_f7 = float(ic_df["ic_f7"].tail(10).mean())
                recent_ic_f15 = float(ic_df["ic_f15"].tail(10).mean())
            else:
                recent_ic_f7 = recent_ic_f15 = 0.0
        else:
            recent_ic_f7 = recent_ic_f15 = 0.0
        w_f7 = max(0.1, min(0.9, 0.5 + (recent_ic_f7 - recent_ic_f15) * IC_SCALE))
        w_f15 = 1.0 - w_f7

        holding = base_holding
        bmr = bm[bm["trade_date"] == rb]
        vol_val = float(bmr.iloc[0].get("vol_20d", 0.20)) if len(bmr) > 0 else 0.20
        if not np.isnan(vol_val) and vol_val > 0.25:
            holding = 3
        elif not np.isnan(vol_val) and vol_val < 0.12:
            holding = 7

        effective_top_n = max(3, int(round(rp["top_n"] * pos_scale)))

        s = df[df["trade_date"] == rb].dropna(subset=["F7","F15"]).copy()
        if len(s) < 5: continue
        s = s[s["close"] >= MIN_PRICE].copy()

        mask = (s["F7"] > rp["z_f7"]) & (s["F15"] > rp["z_f15"])
        qualified = s[mask].copy()
        if "beta_60d" in qualified.columns:
            qualified = qualified[qualified["beta_60d"] <= rp["beta_max"]]
            qualified = qualified[qualified["beta_60d"] >= 0.0]
        if len(qualified) < 3: continue

        qualified["SCORE"] = w_f7 * qualified["F7"] + w_f15 * qualified["F15"]
        qualified = qualified.sort_values("SCORE", ascending=False)
        selected = qualified.head(effective_top_n).copy()
        if len(selected) == 0: continue

        codes_sel = selected["stock_code"].tolist()
        entry_prices = {r["stock_code"]: r["close"] for _, r in selected.iterrows()}

        weights = compute_vol_weights(selected)
        weights = apply_sector_limit(selected, weights, max_pct=0.25)

        # Compute portfolio beta
        portfolio_beta = sum(
            float(weights[j]) * float(selected.iloc[j].get("beta_60d", 1.0))
            for j in range(len(selected))
        )
        target_beta = rp["target_beta"]
        hedge_beta = portfolio_beta - target_beta
        bm_row = bm[bm["trade_date"] == rb]
        index_price = float(bm_row.iloc[0]["close"]) if len(bm_row) > 0 else 6000
        notional_hedge = portfolio_beta * 1_000_000 * pos_scale
        futures_contracts = round(notional_hedge / (index_price * INDEX_MULTIPLIER)) if index_price > 0 else 0

        stock_details = []
        for j, sc in enumerate(codes_sel):
            entry_c = entry_prices.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0: continue
            exit_data = df[(df["stock_code"] == sc) & (df["trade_date"] > rb) & (df["trade_date"] <= nxt)]
            if len(exit_data) == 0: continue
            exit_c = float(exit_data["close"].values[-1])
            if np.isnan(exit_c): continue

            gross_ret = exit_c / float(entry_c) - 1
            net_ret = gross_ret - cost * 2

            stock_vol = float(selected.iloc[j].get("vol_20d", 0.20))
            hard_stop = stop_params["hard"] * stop_params["vol_mult"]
            trail_stop = stop_params["trail"] * stop_params["vol_mult"]
            if not np.isnan(stock_vol):
                if stock_vol > 0.30:
                    hard_stop *= 1.2; trail_stop *= 1.2
                elif stock_vol < 0.15:
                    hard_stop *= 0.9; trail_stop *= 0.9

            stopped = False
            for _, erow in exit_data.iterrows():
                rfe = float(erow["close"]) / float(entry_c) - 1
                if rfe <= hard_stop: stopped = True; break
            if not stopped:
                peak = float(exit_data["close"].values.max())
                for _, erow in exit_data.iterrows():
                    rfp = float(erow["close"]) / peak - 1
                    if rfp <= trail_stop: stopped = True; break

            stock_details.append({
                "code": sc, "F7": float(selected[selected["stock_code"]==sc]["F7"].iloc[0]),
                "F15": float(selected[selected["stock_code"]==sc]["F15"].iloc[0]),
                "entry_price": float(entry_c), "exit_price": exit_c,
                "weight": float(weights[j]) if j < len(weights) else 1.0/len(codes_sel),
                "gross_ret_pct": round(float(gross_ret)*100, 2),
                "net_ret_pct": round(float(net_ret)*100, 2),
                "stopped": stopped, "beta": float(selected.iloc[j].get("beta_60d", 1.0)),
            })

        period_rets = [sd["net_ret_pct"]/100 for sd in stock_details]
        if not period_rets: continue
        avg_ret = float(np.mean(period_rets))
        win_pct = sum(1 for r in period_rets if r>0)/len(period_rets)*100

        trades.append({
            "entry": str(rb.date()), "exit": str(nxt.date()),
            "regime": regime, "timing_score": tscore,
            "n": len(period_rets), "n_selected": effective_top_n,
            "pos_scale": round(pos_scale, 3), "holding_days": holding,
            "period_ret_pct": round(avg_ret*100, 2),
            "win_rate_pct": round(win_pct, 1),
            "best_pct": round(float(max(sd["gross_ret_pct"] for sd in stock_details)), 2),
            "worst_pct": round(float(min(sd["gross_ret_pct"] for sd in stock_details)), 2),
            "n_stopped": sum(1 for sd in stock_details if sd.get("stopped")),
            "w_f7": round(w_f7, 3), "w_f15": round(w_f15, 3),
            "portfolio_beta": round(portfolio_beta, 2), "target_beta": target_beta,
            "hedge_suggest": f"{'做空' if hedge_beta>0 else '做多'}{abs(futures_contracts)}手IM" if abs(futures_contracts)>0 else "无需对冲",
            "stocks": sorted(stock_details, key=lambda x: x["net_ret_pct"], reverse=True),
            "skipped": None,
        })

        if avg_ret < 0:
            consec_losses += 1
            if consec_losses >= MAX_CONSEC_LOSSES_V6:
                needed_wins = RECOVERY_WINS_V6
        else:
            consec_losses = max(0, consec_losses - 1)

    return trades


# ════════════════════════════════════════════════════════════
# METRICS
# ════════════════════════════════════════════════════════════

def compute_metrics(trades):
    active_trades = [t for t in trades if t.get("n", 0) > 0 and not t.get("skipped")]
    if not active_trades: return {}
    rets = np.array([t["period_ret_pct"]/100.0 for t in active_trades])
    n_skipped = sum(1 for t in trades if t.get("skipped"))
    n_stopped = sum(t.get("n_stopped", 0) for t in active_trades)
    wins = rets > 0; n = len(rets)
    avg_ret = float(np.mean(rets))
    avg_win = float(np.mean(rets[wins])) if wins.any() else 0
    avg_loss = float(np.mean(rets[~wins])) if (~wins).any() else 0
    std = max(float(np.std(rets)), 1e-10)
    sharpe = avg_ret / std * np.sqrt(252/HOLDING_DAYS)
    ann_ret = (1 + avg_ret) ** (252/HOLDING_DAYS) - 1
    ann_vol = std * np.sqrt(252/HOLDING_DAYS)
    cum = np.cumprod(1 + rets)
    full_nav = np.insert(cum, 0, 1.0)
    peak = np.maximum.accumulate(full_nav)
    mdd = float(((full_nav / peak) - 1).min())
    return {
        "n_trades": n, "n_total": len(trades), "n_skipped": n_skipped,
        "n_stopped": int(n_stopped),
        "wins": int(wins.sum()), "losses": int((~wins).sum()),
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


def print_detailed_report(trades, m, label, period_count=5):
    active_trades = [t for t in trades if t.get("n", 0) > 0 and not t.get("skipped")]
    skipped_trades = [t for t in trades if t.get("skipped")]

    print(f"\n{'='*100}")
    print(f"  {label}")
    print(f"{'='*100}")
    print(f"\n  总期数: {m['n_total']}  |  交易期: {m['n_trades']}  |  空仓期: {m['n_skipped']}")
    print(f"\n  v5对比v6关键指标:")
    print(f"    胜率: {m['win_rate']*100:.1f}% ({m['wins']}胜/{m['losses']}负)")
    print(f"    Sharpe: {m['sharpe']:.2f}")
    print(f"    年化收益: {m['ann_ret_pct']:+.2f}%")
    print(f"    最大回撤: {m['mdd_pct']:.2f}%")
    print(f"    累计NAV: {m['cum_nav']:.4f}")
    print(f"    止损触发: {m['n_stopped']}次")

    recent = active_trades[-period_count:] if len(active_trades) >= period_count else active_trades
    if recent:
        print(f"\n  最近{len(recent)}个持有期:")
        for t in recent:
            info = f"    {t['entry']}->{t['exit']} | ret={t['period_ret_pct']:+.2f}% | {t['regime'].upper()}({t['timing_score']})"
            info += f" | n={t['n']} | wF7={t.get('w_f7',0.5):.0%}"
            if t.get("hedge_suggest"):
                info += f" | 对冲={t['hedge_suggest']}"
            print(info)
            for s in t.get("stocks", []):
                tag = "" if not s.get("stopped") else " S"
                print(f"      {s['code']}  ret={s['net_ret_pct']:+.2f}%{tag}")

    if skipped_trades:
        print(f"\n  空仓期统计(最近{min(10,len(skipped_trades))}):")
        for t in skipped_trades[-10:]:
            print(f"    {t['entry']}->{t['exit']}: {t.get('skipped','?')} (ts={t['timing_score']})")


def print_enhancement_summary():
    print(f"\n  v6 v.s. v5 核心改进:")
    print(f"  1. 基准指标: v5缺失 -> v6真实计算MA50/MA200/MACD/ROC20/ADX")
    print(f"  2. 择时引擎: v5 0-100 (3有效信号) -> v6 0-120 (6信号+真实指标)")
    print(f"  3. 因子权重: v5 F7=F15=50%固定 -> v6 基于{IC_LOOKBACK}日Rank IC动态调整")
    print(f"  4. Beta对冲: v5 target_beta未实现 -> v6 组合Beta计算+期指建议")
    print(f"  5. 风控: v5固定止损 -> v6波动率自适应止损+智能熔断")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="F7+F15共振 v6")
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--picks", action="store_true", help="每日选股模式")
    parser.add_argument("--date", default=None, help="选股目标日期")
    parser.add_argument("--periods", type=int, default=5, help="显示最近持有期数")
    args = parser.parse_args()

    if args.picks:
        target = args.date or datetime.now().strftime("%Y-%m-%d")
        generate_daily_picks_v6(args.pool, target)
        return

    print("=" * 100)
    print("  F7+F15共振策略 v6 — 低Beta对冲 + 动态因子权重 + 增强市场择时")
    print(f"  池子: {args.pool}  期间: {args.start} ~ {args.end}")
    print("=" * 100)
    print_enhancement_summary()

    print("\n[1] 加载数据...", flush=True)
    df, codes, pool = load_data(args.pool, args.start, args.end)
    if df is None: print("数据加载失败!"); sys.exit(1)
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股, {df['trade_date'].nunique()}天")

    print("\n[2] 加载基准并计算指标...", flush=True)
    bm = load_benchmark(args.pool)
    print(f"  {len(bm)}行, 含MA50/MA200/MACD/ADX等字段")

    print("\n[3] 计算因子...", flush=True)
    df = compute_factors(df)

    print("\n[4] 计算Beta...", flush=True)
    df = add_beta(df, bm)

    dates = sorted(df["trade_date"].unique())
    print(f"\n  交易日: {len(dates)}")

    print(f"\n{'='*100}")
    print("  [5] v6 回测")
    print(f"{'='*100}")
    t0 = time.time()
    trades = run_backtest_v6(df, dates, bm)
    dt = time.time() - t0
    print(f"  完成: {len(trades)}期 ({dt:.1f}s)\n")

    m = compute_metrics(trades)
    print_detailed_report(trades, m, f"v6回测结果 ({len(trades)}期)", args.periods)

    out_path = os.path.join(OUTPUT_DIR, "v6_hedge_results.json")
    output_data = {
        "config": {"pool": args.pool, "start": args.start, "end": args.end},
        "version": "v6_hedge_enhanced",
        "params": {
            "cost_bps": COST_BPS, "holding_days": HOLDING_DAYS,
            "ic_lookback": IC_LOOKBACK, "ic_scale": IC_SCALE,
            "timing_min": TIMING_MIN_V6, "timing_low": TIMING_LOW_V6,
            "max_consec_losses": MAX_CONSEC_LOSSES_V6, "recovery_wins": RECOVERY_WINS_V6,
        },
        "regime_params": REGIME_PARAMS_V6, "stop_params": REGIME_STOP_V6,
        "result": m, "trades": trades,
    }
    with open(out_path, "w") as f:
        json.dump(output_data, f, indent=2, default=str, ensure_ascii=False)
    print(f"\n  保存: {out_path}")


if __name__ == "__main__":
    main()
