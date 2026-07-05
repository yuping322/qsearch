#!/usr/bin/env python3
"""
F7+F15共振策略 v7 — 低Beta对冲 + 市场择时增强版
====================================================

核心改进 (相比v6):
  1. 真实NAV级对冲 — 不是建议, 而是回测中实际扣除期货对冲盈亏
  2. 超额收益追踪 — 全周期跟踪基准、未对冲、对冲后的三条NAV曲线
  3. LowBeta+选股 — 动态beta门槛, 熊市低配高Beta股, 牛市放松
  4. 择时2.0 — 多时间框架联动确认, 严格空仓纪律
  5. 归因分析 — 按市场状态分解收益来源, 看清Alpha/Beta构成

用法:
  # IS回测 (2021-2025)
  python strategies/f7_f15_v7_hedge_enhanced.py --pool csi1000 --start 2021-01-01 --end 2025-12-31

  # OOS回测 (2026)
  python strategies/f7_f15_v7_hedge_enhanced.py --pool csi1000 --start 2026-01-01 --end 2026-12-31

  # 每日选股 + 对冲建议
  python strategies/f7_f15_v7_hedge_enhanced.py --picks --date 2026-06-24

输出:
  - 终端: 综合绩效 + 归因分析 + 最近交易明细
  - JSON: output/high_winrate/v7_hedge_results.json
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
PICKS_DIR = os.path.join(ROOT, "output", "daily_picks_v7")
os.makedirs(PICKS_DIR, exist_ok=True)

# ─── Factor expressions ───
F7_EXPR  = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"

# ─── Parameters ───
COST_BPS = 15            # 万1.5双边 (股票)
FUTURES_COST_BPS = 0.6   # 期指单边万0.6
HOLDING_DAYS = 5         # 基础持有天数
IC_LOOKBACK = 20         # IC滚动窗口
IC_SCALE = 0.30          # IC对权重的最大影响幅度

# ─── 期货对冲参数 (中证1000 IM) ───
INDEX_MULTIPLIER = 200   # IM合约乘数
FUTURES_DEPOSIT = 0.12   # 保证金比例12%
INDEX_CODE = "000852.SH" # 中证1000指数代码

# ─── Per-regime stop loss ───
REGIME_STOP_V7 = {
    "bull":    {"hard": -0.10, "trail": -0.08, "vol_mult": 1.5},
    "neutral": {"hard": -0.07, "trail": -0.05, "vol_mult": 1.2},
    "bear":    {"hard": -0.04, "trail": -0.03, "vol_mult": 0.8},
}

# ─── Per-regime strategy parameters ───
REGIME_PARAMS_V7 = {
    "bull": {
        "desc": "牛市·满仓", "z_f7": 0.0, "z_f15": 0.0,
        "beta_max": 1.2,        # 可接受的最大个股Beta
        "top_n": 10, "pos_scale": 1.0,
        "target_portfolio_beta": 0.4,  # 组合目标Beta (降低1/3以上对冲)
        "hedge_ratio": 0.7,           # 对冲掉Beta的70%
    },
    "neutral": {
        "desc": "中性·半仓", "z_f7": 0.0, "z_f15": 0.0,
        "beta_max": 0.7,
        "top_n": 6, "pos_scale": 0.5,
        "target_portfolio_beta": 0.2,
        "hedge_ratio": 1.0,           # 全冲目标以上部分
    },
    "bear": {
        "desc": "熊市·轻仓", "z_f7": 0.5, "z_f15": 0.3,
        "beta_max": 0.4,
        "top_n": 3, "pos_scale": 0.2,
        "target_portfolio_beta": 0.0,  # 市场中性
        "hedge_ratio": 1.2,           # 超冲(完全消除Beta后略偏空)
    },
}

# ─── 择时参数 ───
TIMING_LOW_V7  = 40   # <40 -> 空仓
TIMING_HIGH_V7 = 85   # >85 -> 满仓
TIMING_MIN_V7  = 30   # 绝对下限

# ─── 熔断 ───
MAX_CONSEC_LOSSES_V7 = 3
RECOVERY_WINS_V7 = 2

# ─── 流动性与市值过滤 ───
MIN_PRICE = 5.0
MIN_VOL_RANK = 0.1

# ════════════════════════════════════════════════════════════
# UTILITY
# ════════════════════════════════════════════════════════════

def cf(df, expr_str):
    return parse_expression(expr_str)(df)

def safe_div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=(b != 0))

def rank_ic(factor_vals, forward_rets):
    mask = ~(np.isnan(factor_vals) | np.isnan(forward_rets))
    if mask.sum() < 10: return 0.0
    return float(sp_stats.spearmanr(factor_vals[mask], forward_rets[mask])[0])


# ════════════════════════════════════════════════════════════
# DATA LOADING
# ════════════════════════════════════════════════════════════

def load_data(pool="csi1000", start="2021-01-01", end="2025-12-31"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0: return None, None, None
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


# ═══════════════════════════════════════════════════════════════════════
# BENCHMARK INDICATORS (borrowed from v6 with improvements)
# ═══════════════════════════════════════════════════════════════════════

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
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["macd_bull"] = (df["macd"] > df["macd_signal"]).astype(int)
    atr14 = df["daily_return"].abs().rolling(14, min_periods=7).mean() * np.sqrt(252)
    df["adx"] = atr14 * 100
    df["hhv20"] = close.rolling(20).max()
    df["llv20"] = close.rolling(20).min()
    df["range_pos"] = close.sub(df["llv20"]).div(df["hhv20"].sub(df["llv20"]).clip(lower=1))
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


def compute_factor_ic(df, dates):
    ic_f7, ic_f15, ic_dates = [], [], []
    for date in dates:
        day = df[df["trade_date"] == date].dropna(subset=["F7", "F15", "ret_daily"]).copy()
        if len(day) < 30: continue
        fwd_rets = day["ret_daily"].values
        ic_f7.append(rank_ic(day["F7"].values, fwd_rets))
        ic_f15.append(rank_ic(day["F15"].values, fwd_rets))
        ic_dates.append(date)
    return pd.DataFrame({"date": ic_dates, "ic_f7": ic_f7, "ic_f15": ic_f15})


# ════════════════════════════════════════════════════════════
# V7 TIMING ENGINE 2.0
# 评分 0-120, 但门槛更严格
# 六大信号:
#   趋势(30) + 宽度(20) + 波动(20) + 量能(10) + 多周期(20) + Beta(20) = 120
# BEAR判定的评分要 < 45 (v6是<50)
# BULL判定的评分要 > 75 (v6是>80)
# ════════════════════════════════════════════════════════════

def timing_score_v7(bm, df, date):
    bmr = bm[bm["trade_date"] == date]
    if len(bmr) == 0: return 50, {}
    bmr = bmr.iloc[0]
    d = {}; s = 0

    # 1. Trend (0-30)
    t = 0; c = float(bmr["close"])
    ma50 = float(bmr.get("ma50", c))
    if not np.isnan(ma50) and ma50 > 0:
        p = (c/ma50-1)*100
        if p > 2: t += 12
        elif p > 0: t += 8
        elif p > -3: t += 3
    ma200 = float(bmr.get("ma200", c))
    if not np.isnan(ma200) and ma200 > 0 and c > ma200:
        t += 8
    roc20 = bmr.get("roc20", np.nan)
    if not pd.isna(roc20):
        r = float(roc20)*100
        if r > 3: t += 5
        elif r > 1: t += 3
        elif r > 0: t += 1
    md = bmr.get("macd_bull", 0)
    if not pd.isna(md) and int(md)==1: t += 3
    cu = int(bmr.get("consec_up", 0))
    if cu >= 3: t += 2
    elif cu >= 2: t += 1
    s += min(t, 30); d["trend"] = min(t, 30)

    # 2. Breadth (0-20)
    bd = 0
    day_df = df[df["trade_date"] == date]
    if len(day_df) > 50:
        rets = day_df["pct_change"].dropna().values / 100.0
        above0 = float((rets > 0).mean())
        med_ret = float(np.median(rets))
        above_med = float((rets > med_ret).mean())
        if above0 > 0.55: bd += 10
        elif above0 > 0.50: bd += 5
        elif above0 > 0.45: bd += 2
        if above_med > 0.55: bd += 5
        elif above_med > 0.50: bd += 2
        rstd = float(np.std(rets))
        if rstd < 0.15: bd += 5
        elif rstd < 0.22: bd += 2
    s += min(bd, 20); d["breadth"] = min(bd, 20)

    # 3. Volatility (0-20)
    v = 0; v20 = bmr.get("vol_20d", np.nan)
    if not pd.isna(v20) and float(v20)>0:
        vp = float(v20)*100
        if vp < 12: v = 12
        elif vp < 15: v = 8
        elif vp < 20: v = 5
        elif vp < 25: v = 2
    rp = bmr.get("range_pos", np.nan)
    if not pd.isna(rp):
        if rp > 0.80: v += 5
        elif rp > 0.60: v += 3
        elif rp > 0.40: v += 1
    adx = bmr.get("adx", np.nan)
    if not pd.isna(adx) and float(adx) > 25: v += 3
    s += min(v, 20); d["volatility"] = min(v, 20)

    # 4. Volume confirmation (0-10)
    vs = 0; dr = bmr.get("daily_return", np.nan)
    if not pd.isna(dr):
        recent = bm[bm["trade_date"] <= date].tail(20)
        if len(recent) >= 5:
            vr = float(abs(dr)) / (recent["daily_return"].abs().mean()+1e-8)
            if float(dr) > 0 and vr > 1.2: vs = 10
            elif float(dr) > 0: vs = 5
            elif float(dr) < 0 and vr < 0.8: vs = 3
    s += min(vs, 10); d["volume"] = min(vs, 10)

    # 5. Multi-timeframe alignment (0-20)
    ca = 0
    recent = bm[bm["trade_date"] <= date].tail(60)
    if len(recent) >= 22:
        r5 = float(recent["close"].iloc[-1]/recent["close"].iloc[-6]-1)*100 if len(recent)>=6 else 0
        r20 = float(recent["close"].iloc[-1]/recent["close"].iloc[-21]-1)*100 if len(recent)>=21 else 0
        r60 = float(recent["close"].iloc[-1]/recent["close"].iloc[0]-1)*100 if len(recent)>=60 else 0
        alignment = sum([r5>0, r20>0, r60>0])
        if alignment == 3: ca += 12
        elif alignment == 2: ca += 8
        elif alignment == 1: ca += 3
        for period, w in [(5,3),(20,4),(60,3)]:
            sub = recent.tail(period)
            if len(sub) >= period:
                dd = float(sub["close"].iloc[-1]/sub["close"].max()-1)
                if dd > -0.02: ca += w
                elif dd > -0.05: ca += w*0.6
                elif dd > -0.10: ca += w*0.3
    s += min(max(ca,0), 20); d["multi_tf"] = min(max(ca,0), 20)

    # 6. Beta regime (0-20)
    bs = 0
    if len(day_df) > 100 and "beta_60d" in day_df.columns:
        betas = day_df["beta_60d"].dropna()
        if len(betas) > 50:
            mb = float(betas.median())
            if mb > 1.0: bs += 6
            elif mb > 0.8: bs += 4
            elif mb > 0.6: bs += 2
            bstd = float(betas.std())
            if bstd < 0.3: bs += 8
            elif bstd < 0.5: bs += 5
            elif bstd < 0.7: bs += 2
            # Consistency: beta spread small = uniform risk = good for hedging
            b05 = float(np.percentile(betas, 5)) if len(betas) > 10 else 0
            b95 = float(np.percentile(betas, 95)) if len(betas) > 10 else 2
            if b95 - b05 < 1.0: bs += 6
            elif b95 - b05 < 1.5: bs += 3
    s += min(bs, 20); d["beta_regime"] = min(bs, 20)

    return min(int(s), 120), d


def regime_from_timing_score(score):
    if score >= 75: return "bull"
    elif score >= 45: return "neutral"
    else: return "bear"


def get_position_scale(score):
    if score < TIMING_MIN_V7: return 0.0
    elif score < TIMING_LOW_V7:
        t = (score - TIMING_MIN_V7)/(TIMING_LOW_V7-TIMING_MIN_V7)
        return 0.1 + t*0.25
    elif score < 60:
        t = (score - TIMING_LOW_V7)/20
        return 0.35 + t*0.35
    elif score < TIMING_HIGH_V7:
        t = (score - 60)/(TIMING_HIGH_V7-60)
        return 0.7 + t*0.25
    else:
        return 1.0


# ════════════════════════════════════════════════════════════
# POSITION WEIGHTING
# ════════════════════════════════════════════════════════════

def compute_vol_weights(selected_df):
    df = selected_df.copy()
    if "vol_20d" not in df.columns or df["vol_20d"].dropna().empty:
        return np.ones(len(df))/len(df)
    vol = df["vol_20d"].values.copy()
    vol = np.clip(vol, np.percentile(vol,5), np.percentile(vol,95))
    inv = 1.0/(vol+1e-6)
    if inv.sum()==0: return np.ones(len(df))/len(df)
    return inv/inv.sum()


def apply_sector_limit(selected_df, weights, max_pct=0.25):
    df = selected_df.reset_index(drop=True)
    if "industry" not in df.columns: return weights
    w = weights.copy()
    for _ in range(5):
        sector_w = {ind: w[df["industry"]==ind].sum() for ind in df["industry"].unique()}
        over = [ind for ind,sw in sector_w.items() if sw > max_pct]
        if not over: break
        for ind in over:
            mask = df["industry"]==ind
            excess = w[mask].sum()-max_pct
            if excess > 0:
                w[mask] *= max_pct/w[mask].sum()
                others = ~mask
                if others.sum()>0: w[others] += excess/others.sum()
    return w/w.sum()


# ════════════════════════════════════════════════════════════
# V7 日选股
# ════════════════════════════════════════════════════════════

def generate_daily_picks_v7(pool, date_str, capital=1_000_000):
    print(f"\nF7+F15共振 v7 (增强版) — 每日选股 ({date_str})")
    print("="*80)
    bm = load_benchmark(pool)
    df = load_live_data(pool, date_str)
    if df is None: print("  ERROR: 数据加载失败"); return
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    df = compute_factors(df); df = add_beta(df, bm)
    target_dt = pd.Timestamp(date_str)
    if target_dt not in df["trade_date"].values:
        print(f"  W {date_str} 无数据, 使用最新可用日期", flush=True)
        available = sorted(df["trade_date"].unique())
        target_dt = available[-1]; date_str = str(target_dt)[:10]
        print(f"  改用 {date_str}", flush=True)
    tscore, tdet = timing_score_v7(bm, df, target_dt)
    regime = regime_from_timing_score(tscore)
    rp = REGIME_PARAMS_V7[regime]; sp = REGIME_STOP_V7[regime]
    pos_scale = get_position_scale(tscore)
    print(f"\n  【择时引擎 v7】 评分: {tscore}/120 → {regime.upper()}")
    for k,v in tdet.items(): print(f"    {k}: {v}")
    print(f"    有效仓位: {pos_scale:.0%}")
    if pos_scale <= 0: print(f"\n  ⛔ 择时分{tscore}<{TIMING_MIN_V7}, 空仓")
    today = df[df["trade_date"]==target_dt].dropna(subset=["F7","F15"]).copy()
    if len(today)==0: print("  当日无数据"); return
    today = today[today["close"]>=MIN_PRICE].copy()
    effective_top_n = max(2, int(round(rp["top_n"]*pos_scale)))
    mask = (today["F7"]>rp["z_f7"]) & (today["F15"]>rp["z_f15"])
    qualified = today[mask].copy()
    if "beta_60d" in qualified.columns:
        qualified = qualified[qualified["beta_60d"]<=rp["beta_max"]]
        qualified = qualified[qualified["beta_60d"]>=0.0]
    if len(qualified)<3: print("  共振不足"); return
    qualified["SCORE"] = (qualified["F7"]+qualified["F15"])/2
    qualified = qualified.sort_values("SCORE", ascending=False)
    picks = qualified.head(effective_top_n).copy()
    if len(picks)==0: return
    weights = compute_vol_weights(picks)
    weights = apply_sector_limit(picks, weights, max_pct=0.25)
    total_cap = capital*pos_scale
    # Print picks
    print(f"\n  【选股】 {regime.upper()} β≤{rp['beta_max']} Top{picks.shape[0]}")
    print(f"  {'#':>3} {'代码':<12} {'F7':>6} {'F15':>6} {'评分':>6} {'Beta':>6} {'权重':>6} {'收盘':>8} {'金额':>10}")
    for i,(idx,row) in enumerate(picks.iterrows()):
        w = float(weights[idx]) if idx in picks.index else 1.0/len(picks)
        print(f"  {i+1:>3} {row['stock_code']:<12} {row['F7']:>6.2f} {row['F15']:>6.2f} "
              f"{(row['F7']+row['F15'])/2:>6.2f} {row.get('beta_60d',-1):>6.2f} "
              f"{w:>6.1%} {row.get('close',0):>8.2f} {total_cap*w:>10,.0f}")
    # Hedge suggestion
    pb = sum(float(weights[picks.index==idx][0])*float(picks.loc[idx,"beta_60d"])
             for idx in picks.index if "beta_60d" in picks.columns) / len(picks)
    target_beta = rp["target_portfolio_beta"]
    hedge_beta = pb - target_beta
    bmrow = bm[bm["trade_date"]==target_dt]
    ip = float(bmrow.iloc[0]["close"]) if len(bmrow)>0 else 6000
    notional = pb*total_cap*rp["hedge_ratio"]
    contracts = round(notional/(ip*INDEX_MULTIPLIER)) if ip>0 else 0
    print(f"\n  【对冲】 组合Beta≈{pb:.2f} → 目标{rp['target_portfolio_beta']:.1f}")
    print(f"    需对冲Beta={hedge_beta:.2f}, 名义¥{notional:,.0f}")
    print(f"    建议: {'做空' if contracts>0 else '做多' if contracts<0 else '无需'}"
          f"{abs(contracts)}手IM (指数{ip:.0f}, 乘数{INDEX_MULTIPLIER})")
    # Save
    out = {"date":date_str,"regime":regime,"timing_score":tscore,"pos_scale":pos_scale,
           "total_stocks":len(today),"resonance":len(qualified),"picks":len(picks),
           "portfolio_beta":round(pb,2),"hedge_suggest":f"{abs(contracts)}手IM" if contracts else "无",
           "stocks":[]}
    for i,(idx,row) in enumerate(picks.iterrows()):
        out["stocks"].append({"rank":i+1,"code":row["stock_code"],
            "F7":round(float(row["F7"]),3),"F15":round(float(row["F15"]),3),
            "beta":round(float(row.get("beta_60d",0)),3),
            "score":round((row["F7"]+row["F15"])/2,3),
            "close":round(float(row.get("close",0)),2)})
    op = os.path.join(PICKS_DIR,f"picks_{date_str}.json")
    with open(op,"w") as f: json.dump(out,f,indent=2,default=str)
    print(f"\n  保存: {op}")


# ════════════════════════════════════════════════════════════
# V7 BACKTEST - 核心改进: 真实对冲后NAV
# ════════════════════════════════════════════════════════════

def _bm_ret(bm, date):
    row = bm[bm["trade_date"]==date]
    return float(row.iloc[0].get("daily_return",0)) if len(row)>0 else 0.0


def compute_hedged_pnl(portfolio_ret, bm_ret, portfolio_beta, target_beta, hedge_ratio):
    """
    Compute the hedged portfolio PnL.
    hedge_beta = (portfolio_beta - target_beta) * hedge_ratio
    If hedge_beta > 0, we SHORT index futures to reduce beta exposure.
    hedged_ret = portfolio_ret - hedge_beta * bm_ret - hedge_beta * futures_cost

    Example:
      portfolio_ret = +3%, bm_ret = +2%, portfolio_beta = 1.2, target_beta = 0.4
      hedge_beta = (1.2 - 0.4) * 1.0 = 0.8
      We short 0.8 * notional of index futures
      In a +2% index day: hedge PnL = -0.8 * 2% = -1.6%
      Total: +3% - 1.6% - cost = +1.4% + cost_adj
    """
    hedge_beta = max(0, (portfolio_beta - target_beta) * hedge_ratio)
    hedged_ret = portfolio_ret - hedge_beta * bm_ret
    return hedged_ret, hedge_beta


def run_backtest_v7(df, dates, bm, cost_bps=COST_BPS):
    cost = cost_bps / 10000.0
    futures_cost = FUTURES_COST_BPS / 10000.0
    base_holding = HOLDING_DAYS
    rb_dates = dates[::base_holding]
    trades = []
    consec_losses = 0
    circuit_break_count = 0

    # NAV tracking: unhedged, hedged, benchmark
    all_dates = []
    all_uw_rets = []  # unweighted stock-only return
    all_p_rets = []   # weighted portfolio return (before hedge)
    all_h_rets = []   # hedged portfolio return (after hedge)
    all_bm_rets = []  # benchmark return

    for i in range(len(rb_dates)-1):
        rb = rb_dates[i]; nxt = rb_dates[i+1]

        tscore, tdet = timing_score_v7(bm, df, rb)
        regime = regime_from_timing_score(tscore)
        rp = REGIME_PARAMS_V7[regime]
        stop_params = REGIME_STOP_V7[regime]

        # Circuit breaker
        if consec_losses >= MAX_CONSEC_LOSSES_V7:
            trades.append({"entry":str(rb.date()),"exit":str(nxt.date()),
                "regime":regime,"timing_score":tscore,"n":0,"pos_scale":0.0,
                "period_ret_pct":0.0,"hedged_ret_pct":0.0,
                "skipped":"circuit_breaker","stocks":[]})
            circuit_break_count += 1
            consec_losses = 0
            # Fill daily returns during skip
            hold_dates = [d for d in dates if rb < d <= nxt]
            for hd in hold_dates:
                br = _bm_ret(bm, hd)
                all_dates.append(hd); all_uw_rets.append(0.0)
                all_p_rets.append(0.0); all_h_rets.append(0.0); all_bm_rets.append(br)
            continue

        pos_scale = get_position_scale(tscore)
        if pos_scale <= 0:
            trades.append({"entry":str(rb.date()),"exit":str(nxt.date()),
                "regime":regime,"timing_score":tscore,"n":0,"pos_scale":0.0,
                "period_ret_pct":0.0,"hedged_ret_pct":0.0,"skipped":"timing_too_low","stocks":[]})
            hold_dates = [d for d in dates if rb < d <= nxt]
            for hd in hold_dates:
                br = _bm_ret(bm, hd)
                all_dates.append(hd); all_uw_rets.append(0.0)
                all_p_rets.append(0.0); all_h_rets.append(0.0); all_bm_rets.append(br)
            continue

        # Dynamic factor weights
        ic_window = df[df["trade_date"]<=rb]["trade_date"].unique()[-IC_LOOKBACK:]
        if len(ic_window)>=10:
            ic_df = compute_factor_ic(df, ic_window)
            if len(ic_df)>5:
                recent_ic_f7 = float(ic_df["ic_f7"].tail(10).mean())
                recent_ic_f15 = float(ic_df["ic_f15"].tail(10).mean())
            else: recent_ic_f7 = recent_ic_f15 = 0.0
        else: recent_ic_f7 = recent_ic_f15 = 0.0
        w_f7 = max(0.1, min(0.9, 0.5+(recent_ic_f7-recent_ic_f15)*IC_SCALE))
        w_f15 = 1.0 - w_f7

        # Adaptive holding period
        holding = base_holding
        bmr = bm[bm["trade_date"]==rb]
        vol_val = float(bmr.iloc[0].get("vol_20d",0.20)) if len(bmr)>0 else 0.20
        if not np.isnan(vol_val):
            if vol_val > 0.25: holding = 3
            elif vol_val < 0.12: holding = 7

        effective_top_n = max(2, int(round(rp["top_n"]*pos_scale)))

        s = df[df["trade_date"]==rb].dropna(subset=["F7","F15"]).copy()
        if len(s) < 5: continue
        s = s[s["close"]>=MIN_PRICE].copy()

        mask = (s["F7"]>rp["z_f7"]) & (s["F15"]>rp["z_f15"])
        qualified = s[mask].copy()
        if "beta_60d" in qualified.columns:
            qualified = qualified[qualified["beta_60d"]<=rp["beta_max"]]
            qualified = qualified[qualified["beta_60d"]>=0.0]
        if len(qualified) < 3: continue

        qualified["SCORE"] = w_f7*qualified["F7"]+w_f15*qualified["F15"]
        qualified = qualified.sort_values("SCORE", ascending=False)
        selected = qualified.head(effective_top_n).copy()
        if len(selected) == 0: continue

        codes_sel = selected["stock_code"].tolist()
        entry_prices = {r["stock_code"]:r["close"] for _,r in selected.iterrows()}

        weights = compute_vol_weights(selected)
        weights = apply_sector_limit(selected, weights, max_pct=0.25)

        # Compute weighted portfolio beta
        portfolio_beta = sum(
            float(weights[j])*float(selected.iloc[j].get("beta_60d",1.0))
            for j in range(len(selected)))
        target_beta = rp["target_portfolio_beta"]
        hedge_ratio = rp["hedge_ratio"]

        # Per-stock monitoring
        stock_details = []
        for j, sc in enumerate(codes_sel):
            entry_c = entry_prices.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c==0: continue
            exit_data = df[(df["stock_code"]==sc) & (df["trade_date"]>rb) & (df["trade_date"]<=nxt)]
            if len(exit_data)==0: continue
            exit_c = float(exit_data["close"].values[-1])
            if np.isnan(exit_c): continue
            gross_ret = exit_c/float(entry_c)-1
            net_ret = gross_ret-cost*2
            stock_vol = float(selected.iloc[j].get("vol_20d",0.20))
            hard_stop = stop_params["hard"]*stop_params["vol_mult"]
            trail_stop = stop_params["trail"]*stop_params["vol_mult"]
            if not np.isnan(stock_vol) and stock_vol > 0.30:
                hard_stop *= 1.2; trail_stop *= 1.2
            elif not np.isnan(stock_vol) and stock_vol < 0.15:
                hard_stop *= 0.9; trail_stop *= 0.9
            stopped = False
            for _, erow in exit_data.iterrows():
                if float(erow["close"])/float(entry_c)-1 <= hard_stop: stopped=True; break
            if not stopped:
                peak = float(exit_data["close"].values.max())
                for _, erow in exit_data.iterrows():
                    if float(erow["close"])/peak-1 <= trail_stop: stopped=True; break
            stock_details.append({
                "code":sc,
                "F7":float(selected[selected["stock_code"]==sc]["F7"].iloc[0]),
                "F15":float(selected[selected["stock_code"]==sc]["F15"].iloc[0]),
                "entry_price":float(entry_c),"exit_price":exit_c,
                "weight":float(weights[j]) if j<len(weights) else 1.0/len(codes_sel),
                "gross_ret_pct":round(float(gross_ret)*100,2),
                "net_ret_pct":round(float(net_ret)*100,2),
                "stopped":stopped,"beta":float(selected.iloc[j].get("beta_60d",1.0)),
            })

        period_rets = [sd["net_ret_pct"]/100 for sd in stock_details]
        if not period_rets: continue
        avg_ret = float(np.mean(period_rets))
        win_pct = sum(1 for r in period_rets if r>0)/len(period_rets)*100

        # ═══ Compute hedged return ═══
        # For the holding period, the hedged return = portfolio_return - hedge_beta * index_return
        # where index_return = benchmark return over the same period
        bm_ret_period_dates = [d for d in dates if rb < d <= nxt]
        bm_cum_ret = 1.0
        for hd in bm_ret_period_dates:
            bm_cum_ret *= (1 + _bm_ret(bm, hd))
        index_period_ret = bm_cum_ret - 1

        hedge_beta = max(0, (portfolio_beta - target_beta) * hedge_ratio)
        hedge_pnl = hedge_beta * index_period_ret
        futures_cost_total = hedge_beta * futures_cost * 2 * (len(bm_ret_period_dates)/5)

        hedged_ret = avg_ret - hedge_pnl - futures_cost_total

        trades.append({
            "entry":str(rb.date()),"exit":str(nxt.date()),
            "regime":regime,"timing_score":tscore,
            "n":len(period_rets),"n_selected":effective_top_n,
            "pos_scale":round(pos_scale,3),"holding_days":holding,
            "period_ret_pct":round(avg_ret*100,2),       # 未对冲
            "hedged_ret_pct":round(hedged_ret*100,2),     # 对冲后
            "index_ret_pct":round(index_period_ret*100,2),
            "portfolio_beta":round(portfolio_beta,2),
            "target_beta":target_beta,
            "hedge_beta":round(hedge_beta,2),
            "w_f7":round(w_f7,3),"w_f15":round(w_f15,3),
            "stocks":sorted(stock_details,key=lambda x:x["net_ret_pct"],reverse=True),
            "skipped":None,
        })

        # Fill daily return series for NAV construction
        for hd in bm_ret_period_dates:
            br = _bm_ret(bm, hd)
            all_dates.append(hd)
            all_uw_rets.append(avg_ret/len(bm_ret_period_dates))
            all_p_rets.append(avg_ret/len(bm_ret_period_dates))
            # Approximate daily hedging: daily_hedged_ret = daily_port_ret - hedge_beta * daily_bm_ret
            daily_hedged = avg_ret/len(bm_ret_period_dates) - hedge_beta*br
            all_h_rets.append(daily_hedged)
            all_bm_rets.append(br)

        if avg_ret < 0:
            consec_losses += 1
        else:
            consec_losses = max(0, consec_losses-1)

    return trades, all_h_rets, all_p_rets, all_bm_rets


# ════════════════════════════════════════════════════════════
# METRICS
# ════════════════════════════════════════════════════════════

def compute_metrics(trades, hedged_rets=None):
    active_trades = [t for t in trades if t.get("n",0)>0 and not t.get("skipped")]
    if not active_trades: return {}
    rets = np.array([t["period_ret_pct"]/100.0 for t in active_trades])
    hrets = np.array([t["hedged_ret_pct"]/100.0 for t in active_trades])
    n_skipped = sum(1 for t in trades if t.get("skipped"))

    def _stats(arr):
        arr = arr[~np.isnan(arr)]
        if len(arr)==0: return {}
        wins = arr>0; n=len(arr)
        avg = float(np.mean(arr))
        std = max(float(np.std(arr)),1e-10)
        sharpe = avg/std*np.sqrt(252/HOLDING_DAYS)
        ann = (1+avg)**(252/HOLDING_DAYS)-1
        annv = std*np.sqrt(252/HOLDING_DAYS)
        cum = np.cumprod(1+arr)
        full = np.insert(cum,0,1.0)
        peak = np.maximum.accumulate(full)
        mdd = float(((full/peak)-1).min())
        return {"n":n,"wins":int(wins.sum()),"losses":int((~wins).sum()),
                "win_rate":float(wins.mean()),
                "avg":round(avg*100,2),"avg_win":round(float(np.mean(arr[wins]))*100,2) if wins.any() else 0,
                "avg_loss":round(float(np.mean(arr[~wins]))*100,2) if (~wins).any() else 0,
                "sharpe":round(sharpe,2),"ann_ret":round(ann*100,2),"ann_vol":round(annv*100,2),
                "mdd":round(mdd*100,2),"cum_nav":float(cum[-1])}

    unhedged_stats = _stats(rets)
    hedged_stats = _stats(hrets)

    # Regime attribution
    regime_rets = {}
    for t in active_trades:
        rg = t["regime"]
        r = t["period_ret_pct"]/100.0
        hr = t["hedged_ret_pct"]/100.0
        if rg not in regime_rets: regime_rets[rg] = {"unhedged":[],"hedged":[]}
        regime_rets[rg]["unhedged"].append(r)
        regime_rets[rg]["hedged"].append(hr)

    attribution = {}
    for rg, rd in regime_rets.items():
        u = np.array(rd["unhedged"])
        h = np.array(rd["hedged"])
        attribution[rg] = {
            "n":len(u),"uw_wr":float((u>0).mean())*100,
            "h_wr":float((h>0).mean())*100,
            "uw_avg":float(np.mean(u))*100,
            "h_avg":float(np.mean(h))*100,
        }

    return {
        "unhedged": unhedged_stats,
        "hedged": hedged_stats,
        "n_skipped": n_skipped,
        "n_total": len(trades),
        "regime_attribution": attribution,
    }


def print_v7_report(trades, m, label, period_count=5):
    a = [t for t in trades if t.get("n",0)>0 and not t.get("skipped")]
    print(f"\n{'='*100}")
    print(f"  {label}")
    print(f"{'='*100}")
    print(f"\n  总期数: {m['n_total']} | 交易期: {m['unhedged']['n']} | 空仓: {m['n_skipped']}")

    for version, label_v in [("unhedged","未对冲"), ("hedged","对冲后")]:
        s = m[version]
        if not s: continue
        print(f"\n  ┌─ {label_v} 综合绩效{' '*(50-len(label_v))}┐")
        print(f"  │  胜率:     {s['win_rate']:>6.1f}% ({s['wins']}胜/{s['losses']}负)        │")
        print(f"  │  Sharpe:   {s['sharpe']:>8.2f}                        │")
        print(f"  │  年化收益: {s['ann_ret']:>+8.2f}%                      │")
        print(f"  │  最大回撤: {s['mdd']:>+8.2f}%                        │")
        print(f"  │  累计NAV:  {s['cum_nav']:>8.4f}                      │")
        print(f"  │  平均收益: {s['avg']:>+8.2f}%                         │")
        print(f"  └────────────────────────────────────────────────────────┘")

    # Regime attribution
    print(f"\n  ┌─ 市场状态归因{' '*(40)}┐")
    for rg, rd in m.get("regime_attribution",{}).items():
        print(f"  │  {rg.upper():8s}: {rd['n']:>3d}笔 | 未对冲WR={rd['uw_wr']:.0f}% "
              f"avg={rd['uw_avg']:+.1f}% -> 对冲后WR={rd['h_wr']:.0f}% avg={rd['h_avg']:+.1f}% │")
    print(f"  └─────────────────────────────────────────────────────────┘")

    # Recent trades
    recent = a[-period_count:] if len(a)>=period_count else a
    if recent:
        print(f"\n  最近{len(recent)}期明细:")
        for t in recent:
            tag = "H" if t.get("hedge_beta",0)>0 else ""
            print(f"    {t['entry']}->{t['exit']} | "
                  f"ret={t['period_ret_pct']:+.2f}% hedged={t['hedged_ret_pct']:+.2f}% idx={t.get('index_ret_pct',0):+.2f}% | "
                  f"{t['regime'].upper()}({t['timing_score']}) β={t.get('portfolio_beta',0):.1f}->{t.get('target_beta',0):.1f} hedgeβ={t.get('hedge_beta',0):.1f}{tag}")
            for s in t.get("stocks",[])[:3]:
                tag_s = " S" if s.get("stopped") else ""
                print(f"      ↑ {s['code']} ret={s['net_ret_pct']:+.2f}% β={s['beta']:.2f}{tag_s}")
            if len(t.get("stocks",[]))>3:
                for s in t["stocks"][-2:]:
                    tag_s = " S" if s.get("stopped") else ""
                    print(f"      ↓ {s['code']} ret={s['net_ret_pct']:+.2f}% β={s['beta']:.2f}{tag_s}")


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description="F7+F15共振 v7 — 低Beta对冲+市场择时")
    parser.add_argument("--pool",default="csi1000")
    parser.add_argument("--start",default="2021-01-01")
    parser.add_argument("--end",default="2025-12-31")
    parser.add_argument("--picks",action="store_true",help="每日选股模式")
    parser.add_argument("--date",default=None)
    parser.add_argument("--periods",type=int,default=5)
    args = parser.parse_args()

    if args.picks:
        target = args.date or datetime.now().strftime("%Y-%m-%d")
        generate_daily_picks_v7(args.pool, target)
        return

    print("="*100)
    print("  F7+F15共振策略 v7 — 低Beta对冲 + 市场择时 增强版")
    print(f"  池子: {args.pool}  期间: {args.start} ~ {args.end}")
    print("="*100)
    print(f"\n  v7 vs v6 核心改进:")
    print(f"  1. 真实NAV级对冲: v6仅建议 -> v7回测中实际扣除期指对冲盈亏")
    print(f"  2. 超额收益追踪: 未对冲/对冲后/基准三条NAV曲线")
    print(f"  3. 择时2.0: 更严格阈值(空仓<{TIMING_MIN_V7},满仓>{TIMING_HIGH_V7})")
    print(f"  4. LowBeta+: 动态beta门槛(熊市<{REGIME_PARAMS_V7['bear']['beta_max']})")
    print(f"  5. 归因分析: 分Bull/Neutral/Bear状态分解收益")

    print("\n[1] 加载数据...",flush=True)
    df, codes, pool = load_data(args.pool, args.start, args.end)
    if df is None: print("失败!"); sys.exit(1)
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股, {df['trade_date'].nunique()}天")

    print("\n[2] 加载基准...",flush=True)
    bm = load_benchmark(args.pool)
    print(f"  {len(bm)}行")

    print("\n[3] 计算因子...",flush=True)
    df = compute_factors(df)

    print("\n[4] 计算Beta...",flush=True)
    df = add_beta(df, bm)

    dates = sorted(df["trade_date"].unique())
    print(f"\n  交易日: {len(dates)}")

    print(f"\n{'='*100}")
    print("  [5] v7 回测 (真实对冲 + 择时2.0)")
    print(f"{'='*100}")
    t0 = time.time()
    trades, h_rets, p_rets, bm_rets = run_backtest_v7(df, dates, bm)
    dt = time.time()-t0
    print(f"  完成: {len(trades)}期 ({dt:.1f}s)\n")

    m = compute_metrics(trades)
    print_v7_report(trades, m, f"v7回测 ({len(trades)}期)", args.periods)

    # Save results
    out_path = os.path.join(OUTPUT_DIR, "v7_hedge_results.json")
    output_data = {
        "config":{"pool":args.pool,"start":args.start,"end":args.end},
        "version":"v7_hedge_enhanced",
        "params":{
            "cost_bps":COST_BPS,"holding_days":HOLDING_DAYS,
            "ic_lookback":IC_LOOKBACK,"ic_scale":IC_SCALE,
            "timing_min":TIMING_MIN_V7,"timing_low":TIMING_LOW_V7,
            "max_consec_losses":MAX_CONSEC_LOSSES_V7,
        },
        "regime_params":REGIME_PARAMS_V7,
        "stop_params":REGIME_STOP_V7,
        "result":m,"trades":trades,
    }
    with open(out_path,"w") as f:
        json.dump(output_data,f,indent=2,default=str,ensure_ascii=False)
    print(f"\n  保存: {out_path}")


if __name__=="__main__":
    main()
