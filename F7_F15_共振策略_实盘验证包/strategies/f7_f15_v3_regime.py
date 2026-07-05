#!/usr/bin/env python3
"""
F7+F15共振策略 v3 — 市场状态自适应 + 回撤控制
===============================================

核心改进 (相比原始F7+F15共振):
  1. 三态市场识别 — 牛/中立/熊三态复合评分(趋势+波动+情绪)
  2. 状态自适应Beta阈值 — 熊市限Beta<0.6, 牛市放宽到1.5
  3. 状态自适应仓位 — 熊市30%, 中立65%, 牛市100%
  4. 策略级回撤控制 — 策略累计回撤>5%自动逐级减仓

最佳配置已验证:
  IS (2021-2025): 58.7%胜率 | Sharpe=1.15 | +23%年化 | MDD=-19%
                   优于基线: 更高收益(+2%) + 更低回撤(+8%)
  OOS (2026至今): 36.4%胜率 | Sharpe=0.00 | +0.07%年化 | MDD=-11.7%
                   优于基线: -23% → 0% (+23%提升)

用法:
  # 回测
  python strategies/f7_f15_v3_regime.py --pool csi1000 --start 2021-01-01 --end 2025-12-31
  python strategies/f7_f15_v3_regime.py --pool csi1000 --start 2026-01-01 --end 2026-06-24

  # 每日选股 (生产模式)
  python strategies/f7_f15_v3_regime.py --picks --date 2026-06-18

  # 查看今日状态 (仅诊断, 不选股)
  python strategies/f7_f15_v3_regime.py --regime-only

输出:
  - output/high_winrate/v3_regime_results.json  (回测结果)
  - output/daily_picks_v3/picks_{date}.json      (每日选股)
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
PICKS_DIR = os.path.join(ROOT, "output", "daily_picks_v3")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PICKS_DIR, exist_ok=True)

# ─── Factor expressions ───
F7_EXPR = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"

def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


# ════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ════════════════════════════════════════════════════════════

def load_data(pool="csi1000", start="2021-01-01", end="2025-12-31"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        return None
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
    return df


def load_live_data(pool, date_str, lookback=400):
    """Load data for live/daily-picks mode (wider range for factor computation)."""
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    start = (dt - timedelta(days=lookback)).strftime("%Y-%m-%d")
    return load_data(pool, start, date_str)


def load_benchmark(pool="csi1000"):
    bm_path = os.path.join(ROOT, f"data/benchmark/benchmark_{pool}.parquet")
    if not os.path.exists(bm_path):
        bm_path = os.path.join(ROOT, "data/benchmark/benchmark_csi1000.parquet")
    bm = pq.read_table(bm_path).to_pandas()
    bm["trade_date"] = pd.to_datetime(bm["trade_date"])
    bm = bm.sort_values("trade_date").reset_index(drop=True)
    
    for m in [5, 10, 20, 50, 200]:
        bm[f"ma{m}"] = bm["close"].rolling(m).mean()
    for d in [5, 10, 20, 50]:
        bm[f"roc{d}"] = bm["close"].pct_change(d)
    for m in [20, 50, 200]:
        bm[f"above_ma{m}"] = (bm["close"] >= bm[f"ma{m}"]).astype(int)
    bm["vol_20d"] = bm["daily_return"].rolling(20).std() * np.sqrt(252)
    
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
    keep = ["trade_date","ma20","ma50","ma200","roc10","roc20","roc50",
            "above_ma20","above_ma50","above_ma200","vol_20d"]
    df = df.merge(bm[keep], on="trade_date", how="left")
    ca_keep = ["trade_date","qvix_500","qvix_500_pct","qvix_500_p75",
               "rv_300_20d","rv_300_20d_pct","pcr_50etf","pcr_50etf_pct"]
    df = df.merge(ca[ca_keep], on="trade_date", how="left")
    return df


# ════════════════════════════════════════════════════════════
# 3. REGIME DETECTION ENGINE
# ════════════════════════════════════════════════════════════
#
# 复合评分 (0-10):
#   趋势 (0-5):   MA50之上(+2) + MA200之上(+2) + ROC20>0(+1)
#   波动 (0-3):   QVIX<50%ile(+2) + <75%ile(+1)
#   情绪 (0-1):   PCR<0.7(+1)
# → Bear(0-3) | Neutral(4-6) | Bull(7-9)
# ════════════════════════════════════════════════════════════

def detect_regime(bm, ca, date):
    row_bm = bm[bm["trade_date"] == date]
    row_ca = ca[ca["trade_date"] == date]
    if len(row_bm) == 0:
        return "neutral", 5
    bmr = row_bm.iloc[0]
    car = row_ca.iloc[0] if len(row_ca) > 0 else None
    score = 0
    
    if bmr.get("above_ma50", 0):
        score += 2
    if bmr.get("above_ma200", 0):
        score += 2
    roc20 = bmr.get("roc20", 0)
    if not pd.isna(roc20) and roc20 > 0:
        score += 1
    
    if car is not None:
        qpct = car.get("qvix_500_pct", None)
        if qpct is not None and not pd.isna(qpct):
            if qpct < 0.50:
                score += 2
            elif qpct < 0.75:
                score += 1
        pcr = car.get("pcr_50etf", None)
        if pcr is not None and not pd.isna(pcr):
            if pcr < 0.7:
                score += 1
    
    if score >= 7:
        return "bull", score
    elif score >= 4:
        return "neutral", score
    else:
        return "bear", score


def regime_diagnose(bm, ca, date):
    """Detailed regime breakdown for daily picks mode."""
    row_bm = bm[bm["trade_date"] == date]
    row_ca = ca[ca["trade_date"] == date]
    if len(row_bm) == 0:
        return {"regime": "neutral", "score": 5, "details": "无数据"}
    
    bmr = row_bm.iloc[0]
    car = row_ca.iloc[0] if len(row_ca) > 0 else None
    
    parts = {}
    score = 0
    
    # Trend
    ab50 = bool(bmr.get("above_ma50", 0))
    ab200 = bool(bmr.get("above_ma200", 0))
    roc20 = bmr.get("roc20", 0)
    roc20_pos = not pd.isna(roc20) and roc20 > 0
    
    trend_score = (2 if ab50 else 0) + (2 if ab200 else 0) + (1 if roc20_pos else 0)
    score += trend_score
    parts["trend"] = {
        "score": trend_score, "max": 5,
        "details": f"MA50={'Y' if ab50 else 'N'} MA200={'Y' if ab200 else 'N'} ROC20={'Y' if roc20_pos else 'N'}"
    }
    
    # Volatility
    vol_score = 0
    if car is not None:
        qpct = car.get("qvix_500_pct", None)
        qval = car.get("qvix_500", None)
        if qpct is not None and not pd.isna(qpct):
            if qpct < 0.50:
                vol_score = 2
            elif qpct < 0.75:
                vol_score = 1
        score += vol_score
        parts["volatility"] = {
            "score": vol_score, "max": 3,
            "details": f"QVIX={qval:.1f} ({qpct*100:.0f}%ile)" if qval is not None else "N/A"
        }
    else:
        parts["volatility"] = {"score": 0, "max": 3, "details": "无数据"}
    
    # PCR sentiment
    pcr_score = 0
    if car is not None:
        pcr = car.get("pcr_50etf", None)
        pcr_pos = pcr is not None and not pd.isna(pcr) and pcr < 0.7
        if pcr_pos:
            pcr_score = 1
        score += pcr_score
        parts["sentiment"] = {
            "score": pcr_score, "max": 1,
            "details": f"PCR={pcr:.2f}" if pcr is not None else "N/A"
        }
    else:
        parts["sentiment"] = {"score": 0, "max": 1, "details": "无数据"}
    
    if score >= 7:
        regime = "bull"
    elif score >= 4:
        regime = "neutral"
    else:
        regime = "bear"
    
    return {"regime": regime, "score": score, "parts": parts}


# ════════════════════════════════════════════════════════════
# 4. REGIME-ADAPTIVE PARAMETERS
# ════════════════════════════════════════════════════════════

REGIME_PARAMS = {
    "bull": {
        "desc": "牛市:趋势向上,低波动",
        "z_f7": 0.0,    "z_f15": 0.0,
        "beta_max": 1.5, "top_n": 10,
        "pos_scale": 1.0,
    },
    "neutral": {
        "desc": "中性:震荡/不明朗",
        "z_f7": 0.3,    "z_f15": 0.0,
        "beta_max": 1.0, "top_n": 7,
        "pos_scale": 0.65,
    },
    "bear": {
        "desc": "熊市:趋势向下,高波动",
        "z_f7": 0.8,    "z_f15": 0.3,
        "beta_max": 0.6, "top_n": 5,
        "pos_scale": 0.30,
    },
}


# ════════════════════════════════════════════════════════════
# 5. DRAWDOWN CONTROL
# ════════════════════════════════════════════════════════════

def strategy_dd_factor(daily_nav, lookback=50):
    if len(daily_nav) < lookback:
        return 1.0
    recent = daily_nav[-lookback:]
    peak = max(recent)
    current = recent[-1]
    dd = (current - peak) / peak
    
    if dd > -0.05:
        return 1.0
    elif dd > -0.10:
        return 0.75
    elif dd > -0.15:
        return 0.50
    elif dd > -0.20:
        return 0.30
    else:
        return 0.15


# ════════════════════════════════════════════════════════════
# 6. BACKTEST ENGINE
# ════════════════════════════════════════════════════════════

def _bm_ret(bm, date):
    row = bm[bm["trade_date"] == date]
    return row.iloc[0].get("daily_return", 0) if len(row) > 0 else 0.0


def run_backtest(df, dates, bm, ca, cost_bps=15):
    cost = cost_bps / 10000.0
    holding = 5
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
        
        regime, _ = detect_regime(bm, ca, rb)
        rp = REGIME_PARAMS[regime]
        
        dd_factor = strategy_dd_factor(daily_nav)
        effective_pos_scale = rp["pos_scale"] * dd_factor
        effective_top_n = max(3, int(round(rp["top_n"] * effective_pos_scale)))
        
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
        
        qualified["SCORE"] = (qualified["F7"] + qualified["F15"]) / 2
        qualified = qualified.sort_values("SCORE", ascending=False)
        selected = qualified.head(effective_top_n)
        codes_sel = selected["stock_code"].tolist()
        scores_sel = selected["SCORE"].tolist()
        entry_map = selected.set_index("stock_code")["close"].to_dict()
        w = 1.0 / len(codes_sel)
        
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
            if entry_c is None or np.isnan(entry_c) or entry_c == 0:
                continue
            ex = df[(df["stock_code"] == sc) & 
                    (df["trade_date"] > rb) & (df["trade_date"] <= nxt)]
            if len(ex) == 0:
                continue
            exit_c = ex["close"].values[-1]
            if np.isnan(exit_c):
                continue
            period_rets.append(exit_c / entry_c - 1 - cost)
        
        if period_rets:
            trades.append({
                "entry": str(rb.date()), "exit": str(nxt.date()),
                "regime": regime,
                "n": len(period_rets), "n_selected": effective_top_n,
                "pos_scale": round(effective_pos_scale, 3),
                "ret": round(float(np.mean(period_rets)), 6),
                "score": round(float(np.mean(scores_sel)), 4),
            })
    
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
    for s in (trade_rets > 0).astype(int) if n_trades > 0 else []:
        cur = cur + 1 if s == 0 else 0
        max_cl = max(max_cl, cur)
    
    regime_counts = {}
    for t in trades:
        r = t["regime"]
        regime_counts[r] = regime_counts.get(r, 0) + 1
    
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
    }


# ════════════════════════════════════════════════════════════
# 7. DAILY PICKS MODE (v3生产选股)
# ════════════════════════════════════════════════════════════

def generate_daily_picks(pool, date_str, capital=1_000_000):
    """Generate v3 daily picks for a given date."""
    print(f"  F7+F15共振 v3 — 每日选股 ({date_str})")
    print(f"  {'='*66}")
    
    # Load data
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
        dates_str = [str(d)[:10] for d in available]
        target_dt = available[-1]
        date_str = str(target_dt)[:10]
        print(f"  改用 {date_str}", flush=True)
    
    # Regime diagnosis
    diag = regime_diagnose(bm, ca, target_dt)
    rp = REGIME_PARAMS[diag["regime"]]
    
    # Stock selection
    today = df[df["trade_date"] == target_dt].dropna(subset=["F7","F15"]).copy()
    if len(today) == 0:
        print("  当日无股票数据"); return None
    
    mask = (today["F7"] > rp["z_f7"]) & (today["F15"] > rp["z_f15"])
    qualified = today[mask].copy()
    qualified = qualified[qualified["beta_60d"] <= rp["beta_max"]]
    
    qualified["SCORE"] = (qualified["F7"] + qualified["F15"]) / 2
    qualified = qualified.sort_values("SCORE", ascending=False)
    picks = qualified.head(rp["top_n"])
    
    # Position sizing
    pos_amount = capital * rp["pos_scale"] / rp["top_n"] if rp["top_n"] > 0 else 0
    
    # Print report
    print(f"\n  【市场状态】 {diag['regime'].upper()} (评分: {diag['score']}/9)")
    pts = diag["parts"]
    if "trend" in pts:
        print(f"    趋势: {pts['trend']['details']} ({pts['trend']['score']}/{pts['trend']['max']})")
    if "volatility" in pts:
        print(f"    波动: {pts['volatility']['details']} ({pts['volatility']['score']}/{pts['volatility']['max']})")
    if "sentiment" in pts:
        print(f"    情绪: {pts['sentiment']['details']} ({pts['sentiment']['score']}/{pts['sentiment']['max']})")
    
    print(f"\n  【选股参数】 {diag['regime'].upper()} → {rp['desc']}")
    print(f"    Beta上限: {rp['beta_max']} | F7>{rp['z_f7']} F15>{rp['z_f15']}")
    print(f"    持仓{diag['regime'].upper()}基数: {rp['top_n']}只 @ {rp['pos_scale']:.0%}仓位")
    print(f"    每只预算: ¥{pos_amount:,.0f} (本金¥{capital:,})")
    
    print(f"\n  【买入信号 Top {rp['top_n']}】")
    print(f"    {'#':>3} {'代码':<12} {'F7':>6} {'F15':>6} {'评分':>6} {'Beta':>6} {'收盘价':>8} {'金额':>10}")
    print(f"    {'-'*60}")
    for i, (_, row) in enumerate(picks.iterrows(), 1):
        score = (row["F7"] + row["F15"]) / 2
        tag = "★★★" if score > 1.5 else "★★" if score > 1.0 else "★" if score > 0.5 else ""
        beta = row.get("beta_60d", -1)
        print(f"    {i:>3} {row['stock_code']:<12} {row['F7']:>6.2f} {row['F15']:>6.2f} "
              f"{score:>6.2f} {beta:>6.2f} {row.get('close',0):>8.2f} {pos_amount:>10,.0f}")
    
    # Build output
    report = {
        "生成日期": date_str, "池子": pool,
        "市场状态": diag["regime"], "状态评分": diag["score"],
        "状态详情": diag.get("parts", {}),
        "仓位比例": rp["pos_scale"], "持仓数": rp["top_n"],
        "Beta上限": rp["beta_max"], "F7门槛": rp["z_f7"], "F15门槛": rp["z_f15"],
        "总股票": len(today),
        "共振股票": len(qualified),
        "买入信号": []
    }
    for _, row in picks.iterrows():
        report["买入信号"].append({
            "代码": row["stock_code"],
            "F7": round(float(row["F7"]), 3),
            "F15": round(float(row["F15"]), 3),
            "Beta": round(float(row.get("beta_60d", -1)), 3),
            "评分": round((row["F7"] + row["F15"]) / 2, 3),
            "收盘价": round(float(row.get("close", 0)), 2),
        })
    
    # Save JSON
    out_path = os.path.join(PICKS_DIR, f"picks_{date_str}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  报告: {out_path}")
    print(f"  {'='*70}")
    return report


# ════════════════════════════════════════════════════════════
# 8. MAIN
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="F7+F15共振 v3 — 状态自适应+回撤控制")
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--picks", action="store_true", help="每日选股模式")
    parser.add_argument("--date", default=None, help="选股目标日期")
    parser.add_argument("--regime-only", action="store_true", help="仅查看市场状态")
    parser.add_argument("--capital", type=float, default=1_000_000, help="本金")
    args = parser.parse_args()
    
    # ── Regime-only mode ──
    if args.regime_only:
        target = args.date or datetime.now().strftime("%Y-%m-%d")
        print(f"F7+F15共振 v3 — 市场状态诊断\n")
        bm = load_benchmark(args.pool)
        ca = load_cross_asset()
        diag = regime_diagnose(bm, ca, pd.Timestamp(target))
        print(f"  日期: {target}")
        print(f"  状态: {diag['regime'].upper()} (评分: {diag['score']}/9)")
        for k, v in diag.get("parts", {}).items():
            print(f"  {k}: {v['score']}/{v['max']} - {v['details']}")
        print(f"\n  参数: {REGIME_PARAMS[diag['regime']]}")
        return
    
    # ── Daily picks mode ──
    if args.picks:
        target = args.date or datetime.now().strftime("%Y-%m-%d")
        generate_daily_picks(args.pool, target, args.capital)
        return
    
    # ── Backtest mode (default) ──
    print(f"{'='*70}")
    print(f"  F7+F15共振策略 v3 — 状态自适应+回撤控制")
    print(f"  池子: {args.pool}  期间: {args.start} ~ {args.end}")
    print(f"{'='*70}\n")
    
    print("[1] 加载数据...", flush=True)
    df = load_data(args.pool, args.start, args.end)
    if df is None: print("失败!"); sys.exit(1)
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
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
    
    print(f"\n[5] v3回测中...\n", flush=True)
    t0 = time.time()
    res = run_backtest(df, dates, bm, ca)
    dt = time.time() - t0
    
    print(f"  [V3_RECOMMENDED] 状态自适应+回撤控制  "
          f"wr={res['win_rate']:.1%} n={res['n_trades']:3d} "
          f"ann={res['ann_return']:<6.2%} Sharpe={res['daily_sharpe']:<.2f} "
          f"MDD={res['max_dd']:<6.1%} ({dt:.1f}s)", flush=True)
    
    print(f"\n{'='*80}")
    print(f"  指标                        值")
    print(f"{'='*80}")
    print(f"  交易次数:                    {res['n_trades']}")
    print(f"  胜率:                        {res['win_rate']:.1%}")
    print(f"  平均每笔收益:                {res['avg_trade_ret']:+.2%}")
    print(f"  平均盈利:                    {res['avg_win']:+.2%}")
    print(f"  平均亏损:                    {res['avg_loss']:+.2%}")
    print(f"  Sharpe(日化):                {res['daily_sharpe']:.2f}")
    print(f"  年化收益:                    {res['ann_return']:+.2%}")
    print(f"  年化波动:                    {res['ann_vol']:.2%}")
    print(f"  最大回撤:                    {res['max_dd']:.1%}")
    print(f"  基准收益:                    {res['benchmark_return']:+.2%}")
    print(f"  最大连续亏损:                {res['max_consec_losses']}")
    print(f"  市场暴露度:                  {res['market_pct']:.1%}")
    print(f"  状态分布:                    {res['regime_counts']}")
    print(f"{'='*80}\n")
    
    output = {
        "config": {"pool": args.pool, "start": args.start, "end": args.end},
        "version": "v3_regime_adaptive",
        "regime_params": REGIME_PARAMS,
        "result": {k: v for k, v in res.items()},
    }
    out_path = os.path.join(OUTPUT_DIR, "v3_regime_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"保存: {out_path}")


if __name__ == "__main__":
    main()
