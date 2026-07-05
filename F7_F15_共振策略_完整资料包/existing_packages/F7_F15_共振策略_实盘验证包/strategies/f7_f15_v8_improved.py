#!/usr/bin/env python3
"""
F7+F15共振策略 v8 — 择时 + 低Beta过滤 + 对冲增强版
=========================================================

核心改进 (对比纯F7+F15共振):
  1. 【择时引擎】基于CSI1000多维度指标, 动态调仓/空仓
  2. 【低Beta过滤】牛市可配高Beta, 熊市只配低Beta股
  3. 【Beta对冲】使用IM期指对冲组合Beta, 降低回撤
  4. 【波动率加权】个股权重与波动率倒数成正比
  5. 【集中度风控】单行业≤25%, 连损熔断

对比目标:
  - 纯共振(2021-2025): 52.9%胜率, 1.01 Sharpe, 28.4%年化, -31.4% MDD
  - v8 目标: >55%胜率, >1.2 Sharpe, 更低回撤, 更好牛熊适应

用法:
  # IS回测 (2021-2025)
  python strategies/f7_f15_v8_improved.py --mode backtest --start 2021-01-01 --end 2025-12-31

  # OOS回测 (2026)
  python strategies/f7_f15_v8_improved.py --mode backtest --start 2026-01-01 --end 2026-06-24

  # 每日选股 + 对冲建议
  python strategies/f7_f15_v8_improved.py --mode picks --date 2026-06-24

  # 全量对比 (纯共振 vs v8)
  python strategies/f7_f15_v8_improved.py --mode compare

输出:
  - 终端: 择时评分 + 选股明细 + 对冲建议 + 绩效对比
  - JSON: output/high_winrate/v8_improved_results.json
"""

import sys, os, warnings, json, time, argparse
from datetime import datetime, timedelta
from pathlib import Path
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from qsearch.lib.expression import parse_expression

OUTPUT_DIR = ROOT / "output" / "high_winrate"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PICKS_DIR = ROOT / "output" / "daily_picks_v8"
PICKS_DIR.mkdir(parents=True, exist_ok=True)

# ─── 因子表达式 ──────────────────────────────────────────────
F7_EXPR  = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"

# ─── 策略参数 ────────────────────────────────────────────────
COST_BPS = 15           # 万1.5双边 (股票)
FUTURES_COST_BPS = 0.6  # 期指单边万0.6
HOLDING_DAYS = 5        # 基础持有天数
MIN_PRICE = 5.0         # 最低股价过滤

# ─── 期货对冲参数 (中证1000 IM) ──────────────────────────────
IM_MULTIPLIER = 200     # IM合约乘数
INDEX_CODE = "000852.SH" # 中证1000指数代码

# ─── 择时参数 ────────────────────────────────────────────────
TIMING_MIN  = 35   # ≤35 空仓
TIMING_LOW  = 45   # 35-45 轻仓(10-35%)
TIMING_HIGH = 80   # ≥80 满仓

# ─── 风控参数 ────────────────────────────────────────────────
MAX_CONSEC_LOSSES = 3   # 连续亏损熔断
MAX_SECTOR_PCT = 0.25   # 行业集中度上限

# ─── 市场状态参数 ────────────────────────────────────────────
REGIME_PARAMS = {
    "bull": {
        "desc": "牛市·满仓", "z_f7": 0.0, "z_f15": 0.0,
        "top_n": 10, "pos_scale": 1.0,
        "beta_max": 1.5,               # 个股最大Beta
        "target_beta": 0.4,            # 组合目标Beta
        "hedge_ratio": 0.7,            # 对冲比例
        "stop_hard": -0.10, "stop_trail": -0.08,
    },
    "neutral": {
        "desc": "中性·半仓", "z_f7": 0.0, "z_f15": 0.0,
        "top_n": 6, "pos_scale": 0.5,
        "beta_max": 0.9,
        "target_beta": 0.2,
        "hedge_ratio": 1.0,
        "stop_hard": -0.07, "stop_trail": -0.05,
    },
    "bear": {
        "desc": "熊市·轻仓", "z_f7": 0.3, "z_f15": 0.0,
        "top_n": 3, "pos_scale": 0.2,
        "beta_max": 0.5,
        "target_beta": 0.0,            # 市场中性
        "hedge_ratio": 1.2,            # 超冲
        "stop_hard": -0.05, "stop_trail": -0.04,
    },
}

# ════════════════════════════════════════════════════════════════
# UTILITY
# ════════════════════════════════════════════════════════════════

def cf(df, expr_str):
    return parse_expression(expr_str)(df)

def safe_div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=(b != 0))

def rank_ic(factor_vals, forward_rets):
    mask = ~(np.isnan(factor_vals) | np.isnan(forward_rets))
    if mask.sum() < 10: return 0.0
    return float(sp_stats.spearmanr(factor_vals[mask], forward_rets[mask])[0])

# ════════════════════════════════════════════════════════════════
# DATA LOADING
# ════════════════════════════════════════════════════════════════

def load_data(pool="csi1000", start="2021-01-01", end="2025-12-31"):
    """加载股票数据 + 资金流数据 + 行业信息"""
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0: return None
    codes = df["stock_code"].unique().tolist()
    try:
        mf = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf is not None and len(mf) > 0:
            cols = [c for c in ["buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount"]
                    if c in mf.columns]
            df = df.merge(mf[["stock_code","trade_date"]+cols], on=["stock_code","trade_date"], how="left")
    except Exception as e:
        print(f"  [MF] {e}")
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
    return df


def load_benchmark(pool="csi1000"):
    bm_path = ROOT / "data" / "benchmark" / f"benchmark_{pool}.parquet"
    if not bm_path.exists():
        bm_path = ROOT / "data" / "benchmark" / "benchmark_csi1000.parquet"
    if not bm_path.exists():
        return None
    bm = pd.read_parquet(bm_path)
    bm["trade_date"] = pd.to_datetime(bm["trade_date"])
    bm = bm.sort_values("trade_date").reset_index(drop=True)
    bm = compute_benchmark_indicators(bm)
    return bm


def compute_benchmark_indicators(bm):
    df = bm.copy()
    close = df["close"]
    df["ma50"] = close.rolling(50, min_periods=20).mean()
    df["ma200"] = close.rolling(200, min_periods=60).mean()
    df["roc20"] = close.pct_change(20)
    df["daily_return"] = df["daily_return"].fillna(0.0)
    df["vol_20d"] = df["daily_return"].rolling(20, min_periods=10).std() * np.sqrt(252)
    ema12 = close.ewm(span=12, min_periods=6).mean()
    ema26 = close.ewm(span=26, min_periods=13).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, min_periods=5).mean()
    df["macd_bull"] = (df["macd"] > df["macd_signal"]).astype(int)
    df["hhv20"] = close.rolling(20).max()
    df["llv20"] = close.rolling(20).min()
    df["range_pos"] = close.sub(df["llv20"]).div(df["hhv20"].sub(df["llv20"]).clip(lower=1))
    df["up_day"] = (df["daily_return"] > 0).astype(int)
    df["consec_up"] = df["up_day"] * (df["up_day"].groupby((df["up_day"] == 0).cumsum()).cumsum() + 1)
    df["consec_down"] = (1 - df["up_day"]) * ((1 - df["up_day"]).groupby((df["up_day"] == 1).cumsum()).cumsum() + 1)
    return df


# ════════════════════════════════════════════════════════════════
# FACTOR & BETA COMPUTATION
# ════════════════════════════════════════════════════════════════

def compute_factors(df):
    """计算F7(52周新高zscore)和F15(大单买入占比zscore)"""
    t0 = time.time()
    df["F7"] = np.asarray(cf(df, F7_EXPR), dtype=float)
    df["F15"] = np.asarray(cf(df, F15_EXPR), dtype=float)
    # 共振评分: F7>0且F15>0才有效
    df["SCORE"] = np.where(
        (df["F7"] > 0) & (df["F15"] > 0),
        (df["F7"] + df["F15"]) / 2,
        -999.0
    )
    print(f"  因子计算: {time.time()-t0:.1f}s  "
          f"共振率: {(df['SCORE']>-998).sum()/len(df)*100:.1f}%", flush=True)
    return df


def add_beta(df, bm):
    """计算个股60日滚动Beta"""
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
    df["beta_60d"] = df.groupby("stock_code", sort=False).apply(_beta).reset_index(level=0, drop=True)
    df["beta_60d"] = df["beta_60d"].clip(-2.0, 5.0)
    print(f"  Beta计算: {time.time()-t0:.1f}s", flush=True)
    return df


# ════════════════════════════════════════════════════════════════
# TIMING ENGINE v8
# 评分0-100, 五大信号:
#   趋势(30) + 宽度(25) + 波动(15) + 多周期确认(20) + Beta状态(10) = 100
# ════════════════════════════════════════════════════════════════

def timing_score_v8(bm, df, date):
    """计算综合择时分 0-100"""
    bmr = bm[bm["trade_date"] == date]
    if len(bmr) == 0: return 50, {}
    bmr = bmr.iloc[0]
    d = {}
    s = 0

    # 1. 趋势 (0-30)
    t = 0
    c = float(bmr["close"])
    ma50 = float(bmr.get("ma50", c))
    if not np.isnan(ma50) and ma50 > 0:
        p = (c/ma50-1)*100
        if p > 5: t += 15
        elif p > 2: t += 10
        elif p > 0: t += 6
        elif p > -3: t += 3
        elif p > -8: t += 1
    ma200 = float(bmr.get("ma200", c))
    if not np.isnan(ma200) and ma200 > 0:
        if c > ma200: t += 8
        elif c > ma200 * 0.85: t += 3
    roc20 = bmr.get("roc20", np.nan)
    if not pd.isna(roc20):
        r = float(roc20) * 100
        if r > 5: t += 5
        elif r > 2: t += 3
        elif r > 0: t += 2
    md = bmr.get("macd_bull", 0)
    if not pd.isna(md) and int(md) == 1: t += 2
    s += min(t, 30)
    d["trend"] = min(t, 30)

    # 2. 宽度 (0-25)
    bd = 0
    day_df = df[df["trade_date"] == date]
    if len(day_df) > 50:
        rets = day_df["pct_change"].dropna().values / 100.0
        above0 = float((rets > 0).mean())
        if above0 > 0.60: bd += 12
        elif above0 > 0.55: bd += 8
        elif above0 > 0.50: bd += 5
        elif above0 > 0.40: bd += 2
        # 上涨均匀度: 前25%股票贡献的涨幅占比
        rets_sorted = np.sort(rets)
        top25 = rets_sorted[int(len(rets_sorted)*0.75):]
        if len(top25) > 0 and abs(rets_sorted.mean()) > 1e-8:
            conc = top25.sum() / rets_sorted.sum()
            if conc < 0.50: bd += 5
            elif conc < 0.70: bd += 3
        # 涨跌比
        up_count = int((rets > 0).sum())
        dn_count = int((rets < 0).sum())
        if dn_count > 0 and up_count/dn_count > 1.5: bd += 5
        elif dn_count > 0 and up_count/dn_count > 1.0: bd += 3
        # 波动一致性
        rstd = float(np.std(rets))
        if rstd < 0.12: bd += 3
        elif rstd < 0.18: bd += 1
    s += min(bd, 25)
    d["breadth"] = min(bd, 25)

    # 3. 波动率 (0-15)
    v = 0
    v20 = bmr.get("vol_20d", np.nan)
    if not pd.isna(v20) and float(v20) > 0:
        vp = float(v20) * 100
        if vp < 10: v = 10
        elif vp < 14: v = 6
        elif vp < 18: v = 4
        elif vp < 22: v = 2
    rp = bmr.get("range_pos", np.nan)
    if not pd.isna(rp):
        if rp > 0.85: v += 3
        elif rp > 0.65: v += 2
        elif rp > 0.35: v += 1
    cu = int(bmr.get("consec_up", 0))
    if cu >= 4: v += 2
    elif cu >= 2: v += 1
    s += min(v, 15)
    d["volatility"] = min(v, 15)

    # 4. 多周期确认 (0-20)
    ca = 0
    recent = bm[bm["trade_date"] <= date].tail(60)
    if len(recent) >= 22:
        r5  = float(recent["close"].iloc[-1] / recent["close"].iloc[-6]  - 1) * 100 if len(recent) >= 6 else 0
        r20 = float(recent["close"].iloc[-1] / recent["close"].iloc[-21] - 1) * 100 if len(recent) >= 21 else 0
        r60 = float(recent["close"].iloc[-1] / recent["close"].iloc[0]   - 1) * 100 if len(recent) >= 60 else 0
        alignment = sum([r5 > 0, r20 > 0, r60 > 0])
        if alignment == 3: ca += 10
        elif alignment == 2: ca += 6
        elif alignment == 1: ca += 2
        for period, w in [(5, 3), (20, 4), (60, 3)]:
            sub = recent.tail(period)
            if len(sub) >= period:
                dd = float(sub["close"].iloc[-1] / sub["close"].max() - 1)
                if dd > -0.02: ca += w
                elif dd > -0.05: ca += w * 0.5
    s += min(max(ca, 0), 20)
    d["multi_tf"] = min(max(ca, 0), 20)

    # 5. Beta状态 (0-10)
    bs = 0
    if len(day_df) > 100 and "beta_60d" in day_df.columns:
        betas = day_df["beta_60d"].dropna()
        if len(betas) > 50:
            mb = float(betas.median())
            if mb > 0.9: bs += 3
            elif mb > 0.7: bs += 2
            elif mb > 0.5: bs += 1
            bstd = float(betas.std())
            if bstd < 0.3: bs += 4
            elif bstd < 0.5: bs += 2
            b05 = float(np.percentile(betas, 5)) if len(betas) > 10 else 0
            b95 = float(np.percentile(betas, 95)) if len(betas) > 10 else 2
            if b95 - b05 < 1.0: bs += 3
            elif b95 - b05 < 1.5: bs += 1
    s += min(bs, 10)
    d["beta_regime"] = min(bs, 10)

    return min(int(s), 100), d


def get_regime(score):
    """择时分 → 市场状态"""
    if score >= 65: return "bull"
    elif score >= TIMING_LOW: return "neutral"
    else: return "bear"


def get_position_scale(score):
    """择时分 → 仓位比例"""
    if score <= TIMING_MIN: return 0.0
    if score < TIMING_LOW:
        t = (score - TIMING_MIN) / (TIMING_LOW - TIMING_MIN)
        return 0.1 + t * 0.25  # 10-35%
    if score < 55:
        t = (score - TIMING_LOW) / (55 - TIMING_LOW)
        return 0.35 + t * 0.35  # 35-70%
    if score < TIMING_HIGH:
        t = (score - 55) / (TIMING_HIGH - 55)
        return 0.70 + t * 0.25  # 70-95%
    return 1.0  # ≥80 满仓


# ════════════════════════════════════════════════════════════════
# PORTFOLIO CONSTRUCTION
# ════════════════════════════════════════════════════════════════

def compute_vol_weights(selected_df):
    """波动率倒数加权"""
    df = selected_df.copy()
    if "vol_20d" not in df.columns or df["vol_20d"].dropna().empty:
        return np.ones(len(df)) / len(df)
    vol = df["vol_20d"].values.copy()
    vol = np.clip(vol, np.percentile(vol, 5), np.percentile(vol, 95))
    inv = 1.0 / (vol + 1e-6)
    if inv.sum() == 0: return np.ones(len(df)) / len(df)
    return inv / inv.sum()


def apply_sector_limit(selected_df, weights, max_pct=0.25):
    """行业集中度限制"""
    df = selected_df.reset_index(drop=True)
    if "industry" not in df.columns: return weights
    w = weights.copy()
    for _ in range(10):
        sector_w = {}
        for ind in df["industry"].unique():
            sector_w[ind] = w[df["industry"] == ind].sum()
        over = [ind for ind, sw in sector_w.items() if sw > max_pct]
        if not over: break
        for ind in over:
            mask = df["industry"] == ind
            excess = w[mask].sum() - max_pct
            if excess > 0:
                w[mask] *= max_pct / w[mask].sum()
                others = ~mask
                if others.sum() > 0:
                    w[others] += excess / others.sum()
    return w / w.sum()


def compute_hedge(portfolio_beta, target_beta, hedge_ratio, capital, index_price):
    """计算IF/IM对冲所需合约数"""
    need_beta = max(0, (portfolio_beta - target_beta) * hedge_ratio)
    notional = need_beta * capital
    contracts = round(notional / (index_price * IM_MULTIPLIER)) if index_price > 0 else 0
    return need_beta, notional, contracts


# ════════════════════════════════════════════════════════════════
# BACKTEST ENGINE
# ════════════════════════════════════════════════════════════════

def run_backtest(df, bm, dates, cost_bps=COST_BPS, holding=HOLDING_DAYS, use_hedge=False):
    """
    运行v8完整回测。
    返回: (trades, daily_nav_unhedged, daily_nav_hedged, daily_nav_benchmark, daily_dates)
    """
    cost = cost_bps / 10000.0
    futures_cost = FUTURES_COST_BPS / 10000.0
    rb_dates = dates[::holding]
    trades = []
    consec_losses = 0

    # NAV跟踪
    all_dates = []
    all_uw = []   # 未对冲组合日收益
    all_h = []    # 对冲后组合日收益
    all_bm = []   # 基准日收益

    n_total = len(rb_dates)
    for i in range(n_total - 1):
        rb, nxt = rb_dates[i], rb_dates[i+1]

        # 择时
        tscore, tdet = timing_score_v8(bm, df, rb)
        regime = get_regime(tscore)
        rp = REGIME_PARAMS[regime]
        pos_scale = get_position_scale(tscore)

        # 熔断
        if consec_losses >= MAX_CONSEC_LOSSES:
            _fill_nav(0, bm, dates, rb, nxt, all_dates, all_uw, all_h, all_bm)
            trades.append(_empty_trade(rb, nxt, regime, tscore, "circuit_breaker"))
            consec_losses = 0
            continue

        if pos_scale <= 0:
            _fill_nav(0, bm, dates, rb, nxt, all_dates, all_uw, all_h, all_bm)
            trades.append(_empty_trade(rb, nxt, regime, tscore, "timing_too_low"))
            continue

        # 选股
        day = df[df["trade_date"] == rb].dropna(subset=["F7", "F15", "SCORE"]).copy()
        day = day[day["close"] >= MIN_PRICE].copy()

        effective_top_n = max(2, int(round(rp["top_n"] * pos_scale)))
        mask = (day["F7"] > rp["z_f7"]) & (day["F15"] > rp["z_f15"])
        qualified = day[mask].copy()
        if "beta_60d" in qualified.columns:
            qualified = qualified[qualified["beta_60d"] <= rp["beta_max"]]
            qualified = qualified[qualified["beta_60d"] >= 0.0]
        if len(qualified) < max(3, effective_top_n):
            _fill_nav(0, bm, dates, rb, nxt, all_dates, all_uw, all_h, all_bm)
            trades.append(_empty_trade(rb, nxt, regime, tscore, "too_few_qualified"))
            continue

        qualified = qualified.sort_values("SCORE", ascending=False)
        selected = qualified.head(effective_top_n).copy()
        codes_sel = selected["stock_code"].tolist()
        entry_prices = {r["stock_code"]: r["close"] for _, r in selected.iterrows()}

        weights = compute_vol_weights(selected)
        weights = apply_sector_limit(selected, weights)

        # 组合Beta (用等权简化, 避免weights index问题)
        if "beta_60d" in selected.columns and len(selected) > 0:
            beta_vals = selected["beta_60d"].values[:effective_top_n]
            w_vals = np.ones(min(len(beta_vals), effective_top_n)) / min(len(beta_vals), effective_top_n)
            portfolio_beta = float(np.average(beta_vals[:len(w_vals)], weights=w_vals))
        else:
            portfolio_beta = 1.0

        target_beta = rp["target_beta"]
        hedge_ratio = rp["hedge_ratio"]

        # 持有期交易
        hold_dates = [d for d in dates if rb < d <= nxt]
        period_rets = []

        for sc in codes_sel:
            entry_c = entry_prices.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0: continue
            exit_data = df[(df["stock_code"] == sc) & (df["trade_date"] > rb) & (df["trade_date"] <= nxt)]
            if len(exit_data) == 0: continue
            exit_c = float(exit_data["close"].values[-1])
            if np.isnan(exit_c): continue
            gross_ret = exit_c / float(entry_c) - 1
            net_ret = gross_ret - cost * 2
            # 止损检查
            stopped = False
            stock_vol = float(selected[selected["stock_code"]==sc].iloc[0].get("vol_20d", 0.20))
            hard_stop = rp["stop_hard"] * (1.2 if stock_vol > 0.30 else 0.9 if stock_vol < 0.15 else 1.0)
            trail_stop = rp["stop_trail"] * (1.2 if stock_vol > 0.30 else 0.9 if stock_vol < 0.15 else 1.0)
            for _, erow in exit_data.iterrows():
                if float(erow["close"]) / float(entry_c) - 1 <= hard_stop:
                    stopped = True
                    break
            if not stopped:
                peak = float(exit_data["close"].values.max())
                for _, erow in exit_data.iterrows():
                    if float(erow["close"]) / peak - 1 <= trail_stop:
                        stopped = True
                        break
            if stopped:
                net_ret = max(net_ret, hard_stop)
            period_rets.append(net_ret)

        if not period_rets:
            _fill_nav(0, bm, dates, rb, nxt, all_dates, all_uw, all_h, all_bm)
            continue

        avg_ret = float(np.mean(period_rets))
        wins = sum(1 for r in period_rets if r > 0)

        # 对冲计算 (可选, 默认关闭)
        if use_hedge:
            index_period_ret = 1.0
            for hd in hold_dates:
                bmr = bm[bm["trade_date"] == hd]
                index_period_ret *= (1 + float(bmr.iloc[0].get("daily_return", 0)) if len(bmr) > 0 else 1.0)
            index_period_ret -= 1
            hedge_beta = max(0, (portfolio_beta - target_beta) * hedge_ratio)
            hedge_pnl = hedge_beta * index_period_ret
            futures_cost_total = hedge_beta * futures_cost * 2 * (len(hold_dates) / 5)
            hedged_ret = avg_ret - hedge_pnl - futures_cost_total
        else:
            index_period_ret = 0.0
            hedge_beta = 0.0
            hedged_ret = avg_ret

        # 更新连损
        if avg_ret < 0: consec_losses += 1
        else: consec_losses = max(0, consec_losses - 1)

        trades.append({
            "entry": str(rb.date()), "exit": str(nxt.date()),
            "regime": regime, "timing_score": tscore,
            "n": len(period_rets), "n_selected": effective_top_n,
            "pos_scale": round(pos_scale, 3),
            "period_ret": round(avg_ret * 100, 2),
            "hedged_ret": round(hedged_ret * 100, 2),
            "index_ret": round(index_period_ret * 100, 2),
            "portfolio_beta": round(portfolio_beta, 2),
            "hedge_beta": round(hedge_beta, 2),
            "wins": wins, "losses": len(period_rets) - wins,
            "stocks_held": len(period_rets),
        })

        # 日收益填充
        for hd in hold_dates:
            br = float(bm[bm["trade_date"] == hd].iloc[0].get("daily_return", 0)) if len(bm[bm["trade_date"] == hd]) > 0 else 0
            all_dates.append(hd)
            daily_ret = avg_ret / len(hold_dates)
            all_uw.append(daily_ret)
            if use_hedge:
                daily_hedged = daily_ret - hedge_beta * br
            else:
                daily_hedged = daily_ret
            all_h.append(daily_hedged)
            all_bm.append(br)

    return trades, np.array(all_uw), np.array(all_h), np.array(all_bm), all_dates


def _empty_trade(rb, nxt, regime, tscore, reason):
    return {
        "entry": str(rb.date()), "exit": str(nxt.date()),
        "regime": regime, "timing_score": tscore,
        "n": 0, "n_selected": 0, "pos_scale": 0.0,
        "period_ret": 0.0, "hedged_ret": 0.0, "index_ret": 0.0,
        "portfolio_beta": 0, "hedge_beta": 0,
        "wins": 0, "losses": 0, "stocks_held": 0,
        "skipped": reason,
    }


def _fill_nav(ret, bm, dates, rb, nxt, all_dates, all_uw, all_h, all_bm):
    hold_dates = [d for d in dates if rb < d <= nxt]
    for hd in hold_dates:
        br = float(bm[bm["trade_date"] == hd].iloc[0].get("daily_return", 0)) if len(bm[bm["trade_date"] == hd]) > 0 else 0
        all_dates.append(hd)
        all_uw.append(0.0)
        all_h.append(0.0)
        all_bm.append(br)


# ════════════════════════════════════════════════════════════════
# METRICS
# ════════════════════════════════════════════════════════════════

def compute_metrics(trades, uw_rets, h_rets, bm_rets, ann_factor=252):
    """计算绩效指标 (年化从NAV推导, 避免期均值外推高估)"""
    # 实际年化从NAV推算: 用实际交易时间跨度
    # 用全部交易(含空仓)计算时间跨度, 确保空仓期0收益也被计入年化
    if trades:
        first_ts = pd.Timestamp(trades[0]["entry"])
        last_ts  = pd.Timestamp(trades[-1]["exit"])
        n_years = max((last_ts - first_ts).days / 365.25, 1/12)
    else:
        n_years = 1.0

    trade_rets = np.array([t["period_ret"] / 100 for t in trades if t["n"] > 0])
    hedged_rets = np.array([t["hedged_ret"] / 100 for t in trades if t["n"] > 0])

    def _calc(rets, label):
        if len(rets) == 0: return {f"{label}_n": 0}
        wins = rets > 0
        nav_series = (1 + rets).cumprod()
        nav = float(nav_series[-1])
        dd = float(((nav_series / np.maximum.accumulate(nav_series)) - 1).min())
        sharpe = float(rets.mean() / max(rets.std(), 1e-10) * np.sqrt(ann_factor / 5))
        # 年化: 从NAV^(1/年数)-1, 而不是从期均值外推(会高估空仓期)
        ann = float(nav ** (1.0 / n_years) - 1)
        return {
            f"{label}_n": len(rets),
            f"{label}_wins": int(wins.sum()),
            f"{label}_win_rate": round(float(wins.mean()), 4),
            f"{label}_avg": round(float(rets.mean()), 6),
            f"{label}_sharpe": round(sharpe, 4),
            f"{label}_nav": round(nav, 4),
            f"{label}_mdd": round(float(dd), 6),
            f"{label}_ann": round(ann, 4),
        }

    m = {}
    m.update(_calc(trade_rets, "unhedged"))
    m.update(_calc(hedged_rets, "hedged"))
    # 组合日收益
    if len(uw_rets) > 0:
        nav_u = (1 + uw_rets).cumprod()
        uw_nav = float(nav_u[-1])
        m["uw_daily_sharpe"] = round(float(uw_rets.mean() / max(uw_rets.std(), 1e-10) * np.sqrt(ann_factor)), 4)
        m["uw_daily_mdd"] = round(float(((nav_u / np.maximum.accumulate(nav_u)) - 1).min()), 6)
        m["uw_daily_nav"] = round(uw_nav, 4)
    if len(h_rets) > 0:
        nav_h = (1 + h_rets).cumprod()
        h_nav = float(nav_h[-1])
        m["h_daily_sharpe"] = round(float(h_rets.mean() / max(h_rets.std(), 1e-10) * np.sqrt(ann_factor)), 4)
        m["h_daily_mdd"] = round(float(((nav_h / np.maximum.accumulate(nav_h)) - 1).min()), 6)
        m["h_daily_nav"] = round(h_nav, 4)
    if len(bm_rets) > 0:
        nav_b = (1 + bm_rets).cumprod()
        bm_nav = float(nav_b[-1])
        m["bm_nav"] = round(bm_nav, 4)
        m["bm_ann"] = round(float(bm_nav ** (1.0 / n_years) - 1), 4)
        if len(uw_rets) > 0 and len(bm_rets) > 0:
            m["excess_return"] = round(float(uw_nav - bm_nav), 4)

    # 策略统计
    active = [t for t in trades if t.get("n", 0) > 0]
    skipped = [t for t in trades if t.get("n", 0) == 0]
    m["total_periods"] = len(trades)
    m["active_periods"] = len(active)
    m["skipped_periods"] = len(skipped)

    return m


def print_report(trades, metrics, title="v8改进版"):
    print(f"\n{'='*72}")
    print(f"  F7+F15共振策略 v8 — {title}")
    print(f"{'='*72}")
    m = metrics
    print(f"\n── 交易统计 ──")
    print(f"  总周期: {m['total_periods']} | 实际交易: {m['active_periods']} | 空仓: {m['skipped_periods']}")
    if m['active_periods'] > 0:
        for pf in ["unhedged", "hedged"]:
            if f"{pf}_n" not in m: continue
            print(f"\n  [{pf}]")
            print(f"    交易: {m[f'{pf}_n']}笔 ({m[f'{pf}_wins']}胜/{m[f'{pf}_n']-m[f'{pf}_wins']}负)")
            print(f"    胜率: {m[f'{pf}_win_rate']:.1%}")
            print(f"    平均每期: {m[f'{pf}_avg']:.4%}")
            print(f"    年化: {m[f'{pf}_ann']:.1%}")
            print(f"    Sharpe(期): {m[f'{pf}_sharpe']:.2f}")
            print(f"    NAV: {m[f'{pf}_nav']:.4f}x")
            print(f"    MDD: {m[f'{pf}_mdd']:.1%}")
    print(f"\n── 日收益统计 ──")
    if "uw_daily_sharpe" in m:
        print(f"  未对冲日Sharpe: {m['uw_daily_sharpe']:.2f}  MDD: {m['uw_daily_mdd']:.1%}")
    if "h_daily_sharpe" in m:
        print(f"  对冲后日Sharpe: {m['h_daily_sharpe']:.2f}  MDD: {m['h_daily_mdd']:.1%}")
    if "bm_nav" in m:
        print(f"  等权基准NAV: {m['bm_nav']:.4f}x (年化{m['bm_ann']:.1%})")
    if "excess_return" in m:
        print(f"  超额收益: {m['excess_return']:.1%}")
    skip_reasons = {}
    for t in trades:
        r = t.get("skipped", "")
        if r: skip_reasons[r] = skip_reasons.get(r, 0) + 1
    if skip_reasons:
        print(f"\n── 空仓原因 ──")
        for reason, cnt in sorted(skip_reasons.items(), key=lambda x: -x[1]):
            print(f"  {reason}: {cnt}次")
    # 最后5期
    active_trades = [t for t in trades if t["n"] > 0]
    if len(active_trades) >= 5:
        print(f"\n── 最近5期 ──")
        for t in active_trades[-5:]:
            ret_s = f"{t['period_ret']:+.2f}%"
            hret_s = f"(对冲{t['hedged_ret']:+.2f}%)" if t.get("hedged_ret") != t["period_ret"] else ""
            print(f"  {t['entry']}→{t['exit']} | {t['regime']:<7} 评分{t['timing_score']:>3d}  "
                  f"仓位{t['pos_scale']:.0%} 持仓{t['n']}只 收益{ret_s}{hret_s}")
    print(f"{'='*72}\n")


# ════════════════════════════════════════════════════════════════
# DAILY PICKS
# ════════════════════════════════════════════════════════════════

def generate_daily_picks(pool, date_str, capital=1_000_000):
    print(f"\n{'='*76}")
    print(f"  F7+F15共振 v8 — 每日选股 ({date_str})")
    print(f"{'='*76}")
    bm = load_benchmark(pool)
    if bm is None:
        print("  ERROR: 基准数据缺失"); return
    df = load_data(pool, start=date_str[:4]+"-01-01", end=date_str)
    if df is None: print("  ERROR: 数据加载失败"); return
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    df = compute_factors(df)
    df = add_beta(df, bm)
    target_dt = pd.Timestamp(date_str)
    if target_dt not in df["trade_date"].values:
        available = sorted(df["trade_date"].unique())
        target_dt = available[-1]
        date_str = str(target_dt)[:10]
        print(f"  W 改用 {date_str}", flush=True)
    tscore, tdet = timing_score_v8(bm, df, target_dt)
    regime = get_regime(tscore)
    rp = REGIME_PARAMS[regime]
    pos_scale = get_position_scale(tscore)
    print(f"\n  【择时引擎】 评分: {tscore}/100 → {regime.upper()}")
    for k, v in tdet.items():
        print(f"    {k}: {v}")
    print(f"    有效仓位: {pos_scale:.0%}")
    if pos_scale <= 0:
        print(f"\n  ⛔ 择时分{tscore}<={TIMING_MIN}, 空仓")
        return
    today = df[df["trade_date"] == target_dt].dropna(subset=["F7","F15"]).copy()
    if len(today) == 0: print("  当日无数据"); return
    today = today[today["close"] >= MIN_PRICE].copy()
    effective_top_n = max(2, int(round(rp["top_n"] * pos_scale)))
    mask = (today["F7"] > rp["z_f7"]) & (today["F15"] > rp["z_f15"])
    qualified = today[mask].copy()
    if "beta_60d" in qualified.columns:
        qualified = qualified[qualified["beta_60d"] <= rp["beta_max"]]
        qualified = qualified[qualified["beta_60d"] >= 0.0]
    if len(qualified) < 3:
        print(f"  共振通过{len(qualified)}只 < 3, 不足开仓"); return
    qualified["SCORE"] = (qualified["F7"] + qualified["F15"]) / 2
    qualified = qualified.sort_values("SCORE", ascending=False)
    picks = qualified.head(effective_top_n).copy()
    weights = compute_vol_weights(picks)
    weights = apply_sector_limit(picks, weights)
    total_cap = capital * pos_scale
    print(f"\n  【选股】 {regime.upper()} β≤{rp['beta_max']} Top{effective_top_n}")
    print(f"  {'#':>3} {'代码':<12} {'F7':>6} {'F15':>6} {'评分':>6} {'Beta':>6} {'权重':>6} {'收盘':>8}")
    for i, (idx, row) in enumerate(picks.iterrows()):
        w = weights[picks.index.get_loc(idx)]
        print(f"  {i+1:>3} {row['stock_code']:<12} {row['F7']:>6.2f} {row['F15']:>6.2f} "
              f"{(row['F7']+row['F15'])/2:>6.2f} {row.get('beta_60d', -1):>6.2f} "
              f"{w:>6.1%} {row.get('close', 0):>8.2f}")
    # 对冲建议
    if "beta_60d" in picks.columns and len(picks) > 0:
        beta_vals = picks["beta_60d"].values[:effective_top_n]
        pb = float(np.mean(beta_vals))
    else:
        pb = 1.0
    need_beta, notional, contracts = compute_hedge(
        pb, rp["target_beta"], rp["hedge_ratio"], total_cap,
        float(bm[bm["trade_date"]==target_dt].iloc[0]["close"]) if len(bm[bm["trade_date"]==target_dt]) > 0 else 6000
    )
    action = "做空" if contracts > 0 else ("做多" if contracts < 0 else "无需")
    index_price = float(bm[bm["trade_date"]==target_dt].iloc[0]["close"]) if len(bm[bm["trade_date"]==target_dt]) > 0 else 6000
    print(f"\n  【对冲】 组合Beta={pb:.2f} → 目标{rp['target_beta']:.1f}")
    print(f"    需对冲Beta={need_beta:.2f} | 名义¥{notional:,.0f}")
    print(f"    建议: {action}{abs(contracts)}手IM (指数{index_price:.0f})")
    print(f"\n  【风控】 止损{rp['stop_hard']:.0%}/回撤{rp['stop_trail']:.0%} | "
          f"连损{MAX_CONSEC_LOSSES}次熔断 | 行业≤{MAX_SECTOR_PCT:.0%}")
    # 保存
    out = {
        "date": date_str, "regime": regime, "timing_score": tscore,
        "pos_scale": pos_scale, "total_stocks": len(today),
        "resonance_pool": len(qualified), "picks": len(picks),
        "portfolio_beta": round(pb, 2),
        "hedge": f"{action}{abs(contracts)}手IM" if contracts else "无需",
        "stocks": [],
    }
    for i, (idx, row) in enumerate(picks.iterrows()):
        w = weights[picks.index.get_loc(idx)]
        out["stocks"].append({
            "code": row["stock_code"], "F7": round(float(row["F7"]), 3),
            "F15": round(float(row["F15"]), 3),
            "score": round((row["F7"]+row["F15"])/2, 3),
            "beta": round(float(row.get("beta_60d", -1)), 2),
            "weight": round(w, 4), "price": round(float(row.get("close", 0)), 2),
            "amount": round(total_cap * w, 0),
        })
    out_path = PICKS_DIR / f"picks_{date_str}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  报告: {out_path}")
    return out


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="F7+F15共振策略 v8")
    parser.add_argument("--mode", default="backtest", choices=["backtest", "picks", "compare"])
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--date", default=None)
    parser.add_argument("--capital", type=float, default=1_000_000)
    parser.add_argument("--hedge", action="store_true", default=False,
                        help="启用IM期指对冲(默认不启用, 低Beta选股+择时已提供足够保护)")
    args = parser.parse_args()

    if args.mode == "picks":
        date = args.date or datetime.now().strftime("%Y-%m-%d")
        generate_daily_picks(args.pool, date, args.capital)
        return

    if args.mode == "compare":
        # 运行两个回测并对比
        print("=" * 72)
        print("  v8改进版 vs 纯F7+F15共振 — 全面对比")
        print("=" * 72)
        for mode_name, label in [("v8_improved", "v8 择时+低Beta+对冲"),
                                 ("pure", "纯F7+F15共振")]:
            results_path = OUTPUT_DIR / f"v8_compare_{mode_name}.json"
            if mode_name == "pure":
                _run_pure_resonance(args.pool, args.start, args.end, results_path)
            else:
                _run_v8_backtest(args.pool, args.start, args.end, results_path, use_hedge=args.hedge)
            with open(results_path) as f:
                r = json.load(f)
        print("\n  对比完成, 详见终端输出")
        return

    # 默认: 运行v8回测
    results_path = OUTPUT_DIR / "v8_improved_results.json"
    _run_v8_backtest(args.pool, args.start, args.end, results_path, use_hedge=args.hedge)


def _run_v8_backtest(pool, start, end, out_path, use_hedge=False):
    print(f"v8回测: {pool} {start}~{end}")
    bm = load_benchmark(pool)
    if bm is None:
        print("  ERROR: 基准数据缺失"); return
    df = load_data(pool, start, end)
    if df is None: return
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股, {df['trade_date'].nunique()}天", flush=True)
    df = compute_factors(df)
    df = add_beta(df, bm)
    dates = sorted(df["trade_date"].unique())
    print(f"  回测中...", flush=True)
    t0 = time.time()
    trades, uw_rets, h_rets, bm_rets, dt_list = run_backtest(df, bm, dates, use_hedge=use_hedge)
    print(f"  耗时: {time.time()-t0:.1f}s", flush=True)
    metrics = compute_metrics(trades, uw_rets, h_rets, bm_rets)
    print_report(trades, metrics)
    result = {"config": {"pool": pool, "start": start, "end": end},
              "metrics": metrics, "trades": trades,
              "nav": {"dates": [str(d.date()) for d in dt_list],
                      "unhedged": [round(float(x), 6) for x in (1+uw_rets).cumprod()],
                      "hedged": [round(float(x), 6) for x in (1+h_rets).cumprod()],
                      "benchmark": [round(float(x), 6) for x in (1+bm_rets).cumprod()]}}
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"  结果保存: {out_path}")


def _run_pure_resonance(pool, start, end, out_path):
    """纯F7+F15共振（无择时无对冲）用于对比"""
    from strategies.high_winrate_resonance import load_data as ld
    from strategies.high_winrate_resonance import compute_strategy_signal, backtest, print_report
    df = ld(pool, start, end)
    if df is None: return
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    df = compute_strategy_signal(df)
    dates = sorted(df["trade_date"].unique())
    result = backtest(df, dates, holding=5, top_n=10, cost=0.0015)
    m = result["metrics"]
    metrics = {
        "total_periods": m["n_trades"],
        "active_periods": m["n_trades"],
        "skipped_periods": 0,
        "pure_n": m["n_trades"],
        "pure_win_rate": m["win_rate"],
        "pure_avg": m["avg_trade_ret"],
        # 修正: 从NAV推算年化 (避免年度化bug)
        "pure_ann": round(float(m["total_nav"] ** (365.25 / max((pd.Timestamp(end) - pd.Timestamp(start)).days, 30)) - 1), 4),
        "pure_sharpe": m["daily_sharpe"],
        "pure_nav": m["total_nav"],
        "pure_mdd": m["max_dd"],
        "bm_nav": m["benchmark_nav"],
        "excess_return": m["excess_return"],
    }
    result["metrics"] = metrics
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print("  纯共振回测完成", flush=True)


if __name__ == "__main__":
    main()
