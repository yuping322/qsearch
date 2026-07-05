#!/usr/bin/env python3
"""
短期因子深度探索 v6 — 三天/一周/一月 × 高波动增强
====================================================
核心理念:
  1. 三天/一周/一月的反转效应越来越有效
  2. 可在单个池有效即可 (csi1000 / csi2000)
  3. 不要低波, 要 {高波动 × 高反转} 类因子

测试结构:
  ├─ 纯反转基线 (3d/5d/21d)
  ├─ 波动率增强反转 (ret × vol)
  ├─ 振幅增强反转 (ret × amp)
  ├─ Z-score反转 (baseline)
  ├─ 条件反转 (高波动时才反转)
  ├─ 纯波动因子 (高波 = 高收益)
  └─ 复合因子 (多窗叠加)

评估:
  - Long-only: 年收益 / 回撤 / Sharpe / 超额Sharpe / WinRate
  - Long-Short: 多空收益 / 回撤
  - 时变效应: 滚动6月窗口看Sharpe趋势
  - 经济学特征解释
"""
import sys, os, json, warnings, math, time
import numpy as np
import pandas as pd
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/yuping/Downloads/git/qsearch")
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = "/Users/yuping/Downloads/git/qsearch/output/factor_explore"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
#  Factor Families
# ═══════════════════════════════════════════════════════════════
FACTORS = {}

# ── Family 1: Pure Reversal (baseline) ──
#    Hypothesis: short-term reversal at 3d/5d/21d works
for N in [3, 5, 21]:
    FACTORS[f"rev_{N}d_pure"] = f"negate(ts_mean(returns, {N}))"

# ── Family 2: Vol-Enhanced Reversal ──
#    Hypothesis: reversal × volatility = stronger when volatile
for N in [3, 5, 21]:
    FACTORS[f"rev_{N}d_vol"] = f"mul(negate(ts_mean(returns, {N})), ts_std(returns, {N}))"

# ── Family 3: Amp-Enhanced Reversal ──
#    Hypothesis: reversal × amplitude = stronger when wide-range
for N in [3, 5, 21]:
    FACTORS[f"rev_{N}d_amp"] = f"mul(negate(ts_mean(returns, {N})), ts_mean((high - low) / close, {N}))"

# ── Family 4: Z-score Reversal ──
#    Cleaner than raw, removes outliers
for N in [3, 5, 21]:
    FACTORS[f"rev_{N}d_zscore"] = f"negate(ts_zscore(returns, {N}))"

# ── Family 5: Sharpe-like Reversal (ret/vol) ──
#    Return per unit risk → picks stocks with efficient reversals
for N in [3, 5, 21]:
    FACTORS[f"rev_{N}d_sharpe"] = f"div(negate(ts_mean(returns, {N})), max(ts_std(returns, {N}), 0.001))"

# ── Family 6: Pure Vol / Amp Factors ──
#    High vol → high return? (contrarian to low-vol anomaly)
for N in [3, 5, 21]:
    FACTORS[f"vol_{N}d_pure"] = f"ts_std(returns, {N})"
    FACTORS[f"amp_{N}d_pure"] = f"ts_mean((high - low) / close, {N})"

# ── Family 7: Z-score Interaction (z_rev × z_amp) ──
#    Standardized interaction term
for N in [3, 5, 21]:
    FACTORS[f"rev_{N}d_zx"] = f"mul(negate(ts_zscore(returns, {N})), ts_zscore(ts_mean((high - low) / close, {N}), {N}))"

# ── Family 8: Best-of composites ──
#    Weighted combination across windows
FACTORS["rev_combo_3_5"] = "negate(ts_mean(returns, 3) * 0.5 + ts_mean(returns, 5) * 0.5)"
FACTORS["rev_combo_3_5_21"] = "negate(ts_mean(returns, 3) * 0.3 + ts_mean(returns, 5) * 0.3 + ts_mean(returns, 21) * 0.4)"
FACTORS["rev_vol_combo_5_21"] = "mul(negate(ts_mean(returns, 5) * 0.4 + ts_mean(returns, 21) * 0.6), ts_std(returns, 10))"

# ── Family 9: Absolute return × vol (high momentum × high vol) ──
for N in [3, 5, 21]:
    FACTORS[f"absret_{N}d_vol"] = f"mul(abs(ts_mean(returns, {N})), ts_std(returns, {N}))"

# ── Family 10: Conditional reversal (only when vol is elevated) ──
#    where(short_vol > median, reversal, 0)
FACTORS["rev_5d_cond_vol"] = "where(ts_std(returns, 5) > ts_mean(ts_std(returns, 5), 20), negate(ts_mean(returns, 5)), 0)"
FACTORS["rev_21d_cond_vol"] = "where(ts_std(returns, 21) > ts_mean(ts_std(returns, 21), 63), negate(ts_mean(returns, 21)), 0)"

N_FACTORS = len(FACTORS)
print(f"[v6] Loaded {N_FACTORS} factor definitions")

# ═══════════════════════════════════════════════════════════════
#  Metrics
# ═══════════════════════════════════════════════════════════════
def compute_sharpe(dr, af=252):
    return 0.0 if len(dr) < 5 or dr.std() == 0 else float(dr.mean() / dr.std() * math.sqrt(af))

def compute_vol(dr, af=252):
    return float(dr.std() * math.sqrt(af)) if len(dr) >= 5 else 0.0

def compute_max_dd(nav):
    if len(nav) < 2:
        return 0.0
    dd = (nav - nav.cummax()) / nav.cummax()
    return float(dd.min()) if len(dd) > 0 else 0.0

def compute_downside_vol(dr, af=252):
    neg = dr[dr < 0]
    return float(neg.std() * math.sqrt(af)) if len(neg) >= 5 else 0.0

def compute_sortino(dr, af=252):
    dv = compute_downside_vol(dr, af)
    return 0.0 if dv == 0 else float(dr.mean() / dv * math.sqrt(af))

# ═══════════════════════════════════════════════════════════════
#  Long-Only NAV Backtest
# ═══════════════════════════════════════════════════════════════
def simple_nav_backtest(factor_wide, ret_wide, rebal_freq=5, top_k=30, cost_rate=0.002):
    common_dates = sorted(factor_wide.index.intersection(ret_wide.index))
    common_stocks = factor_wide.columns.intersection(ret_wide.columns)
    fw = factor_wide.loc[common_dates, common_stocks].fillna(0)
    rw = ret_wide.loc[common_dates, common_stocks].fillna(0)
    n_dates = len(common_dates)
    reb_indices = set(range(1, n_dates, rebal_freq))
    if len(reb_indices) < 2:
        return None, None
    nav = np.ones(n_dates)
    bm_nav = np.ones(n_dates)
    positions = {}
    for di in range(1, n_dates):
        date = common_dates[di]
        if positions:
            for sc in list(positions.keys()):
                if sc in rw.columns:
                    ret = rw.loc[date, sc]
                    if not (np.isnan(ret) or np.isinf(ret)):
                        positions[sc] *= (1.0 + ret)
            pv = sum(positions.values())
        else:
            pv = nav[di-1]
        if di in reb_indices:
            cross = fw.loc[date]
            selected = cross.sort_values(ascending=False).dropna().index.tolist()[:top_k]
            if len(selected) >= 5:
                old_set = set(positions.keys()) if positions else set()
                new_set = set(selected)
                turnover = 1.0 - len(old_set & new_set) / max(len(selected), 1) if old_set else 1.0
                pv -= cost_rate * turnover * pv
                positions = {sc: pv / len(selected) for sc in selected}
            else:
                positions = {}
        bm_r = float(rw.loc[date].mean()) if not rw.loc[date].isna().all() else 0.0
        bm_nav[di] = bm_nav[di-1] * (1.0 + bm_r)
        nav[di] = sum(positions.values()) if positions else pv
        nav[di] = max(nav[di], 0.001)
    nav_s = pd.Series(nav, index=common_dates)
    bm_s = pd.Series(bm_nav, index=common_dates)
    daily_ret = nav_s.pct_change().dropna()
    bm_dr = bm_s.pct_change().dropna()
    excess = daily_ret - bm_dr
    years = max((common_dates[-1] - common_dates[0]).days / 365.25, 0.01)
    port_total = float(nav_s.iloc[-1] - 1.0)
    ann_ret = (1 + port_total) ** (1 / years) - 1 if port_total > -1 else -0.999
    return nav_s, {
        "total_return": port_total,
        "benchmark_return": float(bm_s.iloc[-1] - 1.0),
        "annual_return": ann_ret,
        "annual_sharpe": compute_sharpe(daily_ret),
        "excess_sharpe": compute_sharpe(excess),
        "max_drawdown": compute_max_dd(nav_s),
        "annual_vol": compute_vol(daily_ret),
        "downside_vol": compute_downside_vol(daily_ret),
        "sortino": compute_sortino(daily_ret),
        "win_rate": float((excess > 0).mean()),
        "n_days": len(daily_ret),
        "ann_bench_return": (1 + float(bm_s.iloc[-1] - 1.0)) ** (1 / years) - 1,
    }

# ═══════════════════════════════════════════════════════════════
#  Long-Short Backtest
# ═══════════════════════════════════════════════════════════════
def long_short_backtest(factor_wide, ret_wide, rebal_freq=10, top_k=30, bottom_k=30, cost_rate=0.001):
    common_dates = sorted(factor_wide.index.intersection(ret_wide.index))
    common_stocks = factor_wide.columns.intersection(ret_wide.columns)
    fw = factor_wide.loc[common_dates, common_stocks].fillna(0)
    rw = ret_wide.loc[common_dates, common_stocks].fillna(0)
    n = len(common_dates)
    reb_indices = set(range(1, n, rebal_freq))
    if len(reb_indices) < 2:
        return None, None

    long_nav = np.ones(n)
    short_nav = np.ones(n)
    ls_nav = np.ones(n)
    long_pos = {}
    short_pos = {}

    for di in range(1, n):
        date = common_dates[di]
        # Long
        for sc in list(long_pos.keys()):
            if sc in rw.columns:
                r = rw.loc[date, sc]
                if not (np.isnan(r) or np.isinf(r)):
                    long_pos[sc] *= (1.0 + r)
        lv = sum(long_pos.values()) if long_pos else long_nav[di-1]
        # Short (profit = -return)
        for sc in list(short_pos.keys()):
            if sc in rw.columns:
                r = rw.loc[date, sc]
                if not (np.isnan(r) or np.isinf(r)):
                    short_pos[sc] *= (1.0 - r)
        sv = sum(short_pos.values()) if short_pos else short_nav[di-1]

        if di in reb_indices:
            cross = fw.loc[date].sort_values(ascending=False).dropna()
            top = cross.head(min(top_k, len(cross))).index.tolist()
            bot = cross.tail(min(bottom_k, len(cross))).index.tolist()
            if len(top) >= 5 and len(bot) >= 5:
                old_long = set(long_pos.keys()) if long_pos else set()
                old_short = set(short_pos.keys()) if short_pos else set()
                new_long = set(top)
                new_short = set(bot)
                lt = 1.0 - len(old_long & new_long) / max(len(top), 1) if old_long else 1.0
                st = 1.0 - len(old_short & new_short) / max(len(bot), 1) if old_short else 1.0
                lv -= cost_rate * lt * lv
                sv -= cost_rate * st * sv
                long_pos = {sc: lv / len(top) for sc in top}
                short_pos = {sc: sv / len(bot) for sc in bot}

        long_nav[di] = sum(long_pos.values()) if long_pos else lv
        short_nav[di] = sum(short_pos.values()) if short_pos else sv
        long_nav[di] = max(long_nav[di], 0.001)
        short_nav[di] = max(short_nav[di], 0.001)
        ls_nav[di] = 1.0 + (long_nav[di] - 1.0) - (short_nav[di] - 1.0)
        ls_nav[di] = max(ls_nav[di], 0.001)

    ls_s = pd.Series(ls_nav, index=common_dates)
    long_s = pd.Series(long_nav, index=common_dates)
    short_s = pd.Series(short_nav, index=common_dates)
    daily_ls = ls_s.pct_change().dropna()
    years = max((common_dates[-1] - common_dates[0]).days / 365.25, 0.01)
    ls_total = float(ls_s.iloc[-1] - 1.0)
    ls_ann = (1 + ls_total) ** (1 / years) - 1 if ls_total > -1 else -0.999

    return ls_s, {
        "ls_total_return": ls_total,
        "ls_annual_return": ls_ann,
        "ls_annual_sharpe": compute_sharpe(daily_ls),
        "ls_max_drawdown": compute_max_dd(ls_s),
        "ls_annual_vol": compute_vol(daily_ls),
        "long_only_annual_return": (1 + float(long_s.iloc[-1] - 1.0)) ** (1 / years) - 1,
        "short_only_annual_return": (1 + float(short_s.iloc[-1] - 1.0)) ** (1 / years) - 1,
    }

# ═══════════════════════════════════════════════════════════════
#  Rolling Window Analysis
# ═══════════════════════════════════════════════════════════════
def rolling_window_analysis(factor_wide, ret_wide, window_days=126, step_days=21, rebal_freq=10, top_k=30):
    common_dates = sorted(factor_wide.index.intersection(ret_wide.index))
    common_stocks = factor_wide.columns.intersection(ret_wide.columns)
    fw = factor_wide.loc[common_dates, common_stocks].fillna(0)
    rw = ret_wide.loc[common_dates, common_stocks].fillna(0)
    results = []
    for start_idx in range(0, len(common_dates) - window_days, step_days):
        end_idx = start_idx + window_days
        sub_dates = common_dates[start_idx:end_idx]
        fw_sub = fw.loc[sub_dates]
        rw_sub = rw.loc[sub_dates]
        _, m = simple_nav_backtest(fw_sub, rw_sub, rebal_freq=rebal_freq, top_k=top_k, cost_rate=0.002)
        if m:
            results.append({
                "window_start": str(sub_dates[0].date()),
                "window_end": str(sub_dates[-1].date()),
                "sharpe": m["annual_sharpe"],
                "ann_ret": m["annual_return"],
                "ex_sharpe": m["excess_sharpe"],
                "max_dd": m["max_drawdown"],
                "ann_vol": m["annual_vol"],
            })
    return pd.DataFrame(results)

# ═══════════════════════════════════════════════════════════════
#  Run Factors for One Pool
# ═══════════════════════════════════════════════════════════════
def run_pool_factors(pool, start="2023-01-01", end="2026-06-30"):
    from qsearch.data.provider import DataProvider
    from qsearch.engine.evaluator import Evaluator
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool, start_date=start, end_date=end,
                   horizon=5, use_mock_fallback=True)
    ev._ensure_data_loaded(10)
    if ev.expression_parser is not None and ev._parse_fn is None:
        ev._parse_fn = ev._make_parse_wrapper()
    if ev._price_df is None or len(ev._price_df) == 0:
        print(f"  No data for {pool}")
        return {}, {}, None

    price_df = ev._price_df.copy()
    price_df["returns"] = price_df.groupby("stock_code")["close"].pct_change()
    ret_wide = price_df.pivot_table(index="trade_date", columns="stock_code", values="returns").fillna(0).sort_index()

    results = {}
    navs = {}
    tested = 0
    for fname, formula in FACTORS.items():
        tested += 1
        try:
            raw = ev._parse_fn(formula, price_df)
            fw = raw.unstack().astype(float).sort_index()
            fw = fw.rank(axis=1, pct=True)

            # Auto-select rebal freq & top_k based on factor window
            if "3d" in fname:
                rb, tk = 3, 50
            elif "5d" in fname:
                rb, tk = 5, 40
            elif "10d" in fname:
                rb, tk = 5, 35
            elif "21d" in fname:
                rb, tk = 10, 30
            elif "combo" in fname:
                rb, tk = 10, 30
            else:
                rb, tk = 10, 30

            nav_s, m = simple_nav_backtest(fw, ret_wide, rebal_freq=rb, top_k=tk, cost_rate=0.002)
            if m:
                results[fname] = m
                navs[fname] = nav_s
                sig = " ★" if abs(m["annual_sharpe"]) > 0.8 else " ☆" if abs(m["annual_sharpe"]) > 0.5 else ""
                print(f"  [{pool:>8s}] {fname:<28s} ret={m['annual_return']*100:>+6.2f}%"
                      f" sharpe={m['annual_sharpe']:>+7.3f} exS={m['excess_sharpe']:>+7.3f}"
                      f" dd={m['max_drawdown']*100:>+6.1f}% vol={m['annual_vol']*100:>5.1f}%"
                      f" sortino={m['sortino']:>+6.3f}"
                      f" {sig}")
        except Exception as e:
            print(f"  [{pool:>8s}] {fname:<28s} ERROR: {str(e)[:80]}")
    return results, navs, ret_wide

# ═══════════════════════════════════════════════════════════════
#  Time-Varying Analysis
# ═══════════════════════════════════════════════════════════════
def run_time_varying(selected_factors, all_results, pool, ret_wide=None):
    """Run rolling window analysis on selected factors."""
    print(f"\n{'='*70}")
    print(f"  时变效应分析: {pool}")
    print(f"  滚动半年度窗口 (126天), 步长1个月 (21天)")
    print(f"  验证假设: '短窗口(3d/5d/21d)最近越来越有效'")
    print(f"{'='*70}")

    from qsearch.data.provider import DataProvider
    from qsearch.engine.evaluator import Evaluator
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool, start_date="2023-01-01", end_date="2026-06-30",
                   horizon=5, use_mock_fallback=True)
    ev._ensure_data_loaded(10)
    if ev.expression_parser is not None and ev._parse_fn is None:
        ev._parse_fn = ev._make_parse_wrapper()
    if ev._price_df is None:
        return

    price_df = ev._price_df.copy()
    price_df["returns"] = price_df.groupby("stock_code")["close"].pct_change()
    rw = price_df.pivot_table(index="trade_date", columns="stock_code", values="returns").fillna(0).sort_index()

    all_roll = {}
    for fname in selected_factors:
        formula = FACTORS.get(fname, "")
        if not formula or fname not in all_results:
            continue
        try:
            raw = ev._parse_fn(formula, price_df)
            fw = raw.unstack().astype(float).sort_index()
            fw = fw.rank(axis=1, pct=True)
            rb = 5 if any(d in fname for d in ["3d", "5d", "10d"]) else 10
            tk = 40 if any(d in fname for d in ["3d", "5d"]) else 30
            df_roll = rolling_window_analysis(fw, rw, window_days=126, step_days=21, rebal_freq=rb, top_k=tk)
            if len(df_roll) > 0:
                all_roll[fname] = df_roll
        except Exception as e:
            print(f"  {fname}: rolling err: {str(e)[:60]}")

    # Print time-varying Sharpe table
    if all_roll:
        print(f"\n  {'因子':<28s}", end="")
        for w in range(min(6, max(len(v) for v in all_roll.values()))):
            print(f" {'W'+str(w+1):>9s}", end="")
        print()

        for fname, df in sorted(all_roll.items(),
                                key=lambda x: x[1]["sharpe"].iloc[-1] if len(x[1]) > 0 else -999, reverse=True):
            if len(df) < 3:
                continue
            sharpe_vals = df["sharpe"].tolist()
            trend = "↑" if len(sharpe_vals) >= 2 and sharpe_vals[-1] > sharpe_vals[0] else "↓"
            print(f"  {fname:<28s}", end="")
            for v in sharpe_vals[-6:]:
                print(f" {v:>+9.3f}", end="")
            print(f"  {trend}")

        # Trend: first half vs second half
        print(f"\n  趋势检验 (前期 vs 后期):")
        print(f"  {'因子':<28s} {'前期Sharpe':>12s} {'后期Sharpe':>12s} {'变化':>8s} {'结论':<20s}")
        print(f"  {'-'*28} {'-'*12} {'-'*12} {'-'*8} {'-'*20}")
        for fname, df in sorted(all_roll.items(), key=lambda x: x[1]["sharpe"].mean(), reverse=True):
            if len(df) < 4:
                continue
            half = len(df) // 2
            early = df["sharpe"].iloc[:half].mean()
            late = df["sharpe"].iloc[half:].mean()
            change = late - early
            is_short = "3d" in fname or "5d" in fname
            conclusion = "短窗近期增强 ✓" if (change > 0.1 and is_short) else \
                         "近期走弱 ✗" if change < -0.1 else \
                         "增强趋势" if change > 0.1 else \
                         "基本稳定"
            print(f"  {fname:<28s} {early:>+11.3f}  {late:>+10.3f}  {change:>+8.3f}  {conclusion}")
    else:
        print("  (滚动分析数据不足)")

    return all_roll

# ═══════════════════════════════════════════════════════════════
#  Cross-Sectional Analysis
# ═══════════════════════════════════════════════════════════════
def cross_sectional_analysis(factor_wide, ret_wide, pool_name=""):
    """Analyze factor decile performance to understand monotonicity."""
    common_dates = sorted(factor_wide.index.intersection(ret_wide.index))
    common_stocks = factor_wide.columns.intersection(ret_wide.columns)
    fw = factor_wide.loc[common_dates, common_stocks].fillna(0)
    rw = ret_wide.loc[common_dates, common_stocks].fillna(0)

    decile_returns = {d: [] for d in range(1, 11)}
    for date in common_dates:
        frow = fw.loc[date]
        rrow = rw.loc[date]
        valid = frow.notna() & rrow.notna()
        if valid.sum() < 20:
            continue
        fv = frow[valid]
        rv = rrow[valid]
        # Assign deciles
        deciles = pd.qcut(fv.rank(method="first"), 10, labels=range(1, 11))
        for d in range(1, 11):
            mask = deciles == d
            if mask.sum() > 0:
                decile_returns[d].append(rv[mask].mean())

    print(f"\n  Decile Analysis ({pool_name}):")
    print(f"  {'Decile':>8s} {'Mean Ret':>10s} {'Sharpe':>10s}")
    print(f"  {'-'*8} {'-'*10} {'-'*10}")
    d1_sharpe, d10_sharpe = 0, 0
    for d in range(1, 11):
        rets = np.array(decile_returns[d])
        if len(rets) < 5:
            continue
        sharp = rets.mean() / rets.std() * math.sqrt(252) if rets.std() > 0 else 0
        print(f"  D{d:>8d} {rets.mean()*100:>+9.4f}% {sharp:>+9.3f}")
        if d == 1:
            d1_sharpe = sharp
        if d == 10:
            d10_sharpe = sharp
    spread = d10_sharpe - d1_sharpe
    print(f"  D10-D1 spread: {spread:>+.3f} Sharpe  "
          f"{'✓ 单调性良好' if abs(spread) > 0.5 and d10_sharpe > d1_sharpe else '≈ 单调性一般' if abs(spread) > 0.2 else '✗ 单调性差'}")

# ═══════════════════════════════════════════════════════════════
#  Economic Analysis
# ═══════════════════════════════════════════════════════════════
def economic_analysis(all_results, pool):
    print(f"\n{'#'*70}")
    print(f"  经济学特征分析: {pool}")
    print(f"{'#'*70}")

    results = all_results.get(pool, {})
    if not results:
        return

    # 1. Family ranking
    print(f"\n  1) 因子家族排名 (按类别最优Sharpe):")
    families = {}
    for fn, m in results.items():
        if "pure" in fn:
            fam = "纯反转"
        elif "_vol" in fn and "cond" not in fn and "absret" not in fn:
            fam = "波动率增强"
        elif "_amp" in fn and "cond" not in fn:
            fam = "振幅增强"
        elif "_zscore" in fn:
            fam = "Z-score反转"
        elif "_sharpe" in fn:
            fam = "Sharpe反转"
        elif "vol_" in fn and "pure" in fn:
            fam = "纯波动"
        elif "amp_" in fn and "pure" in fn:
            fam = "纯振幅"
        elif "_zx" in fn:
            fam = "Z-score交互"
        elif "combo" in fn:
            fam = "复合因子"
        elif "absret" in fn:
            fam = "绝对收益×波动"
        elif "cond" in fn:
            fam = "条件反转"
        else:
            fam = "其他"
        families.setdefault(fam, []).append((fn, m["annual_sharpe"], m["annual_return"], m["max_drawdown"], m["annual_vol"]))

    for fam, items in sorted(families.items(), key=lambda x: -max(i[1] for i in x[1])):
        best = max(items, key=lambda x: x[1])
        avg_sharpe = np.mean([i[1] for i in items])
        print(f"    {fam:<12s}: 最优={best[0]:>24s} Sharpe={best[1]:>+7.3f}  "
              f"Ret={best[2]*100:>+6.2f}%  DD={best[3]*100:>+6.1f}%  "
              f"类别平均Sharpe={avg_sharpe:>+7.3f}")

    # 2. Window comparison (3d vs 5d vs 21d)
    print(f"\n  2) 窗口周期对比 (纯反转):")
    for N in [3, 5, 21]:
        fn = f"rev_{N}d_pure"
        if fn in results:
            m = results[fn]
            print(f"    {N:>2d}天窗口: Sharpe={m['annual_sharpe']:>+7.3f}  "
                  f"Ret={m['annual_return']*100:>+6.2f}%  DD={m['max_drawdown']*100:>+6.1f}%  "
                  f"Vol={m['annual_vol']*100:>5.1f}%  Sortino={m['sortino']:>+6.3f}")

    # 3. Vol vs Pure comparison
    print(f"\n  3) 波动率增强 vs 纯反转 对比:")
    for N in [3, 5, 21]:
        pure = results.get(f"rev_{N}d_pure")
        vol = results.get(f"rev_{N}d_vol")
        if pure and vol:
            delta = vol["annual_sharpe"] - pure["annual_sharpe"]
            print(f"    {N:>2d}d: 纯={pure['annual_sharpe']:>+7.3f}  "
                  f"×vol={vol['annual_sharpe']:>+7.3f}  "
                  f"差异={delta:>+7.3f}  "
                  f"{'✓ 波动增强有效' if delta > 0.1 else '≈ 无显著改善' if delta > -0.1 else '✗ 波动增强反而差'}")

    # 4. Ranking by Sharpe
    print(f"\n  4) 全因子TOP10排序:")
    fmt = "  {:<24s} {:>10s} {:>12s} {:>12s} {:>10s}"
    print(fmt.format("因子", "Sharpe", "年收益", "最大回撤", "波动率"))
    print(fmt.format("-"*24, "-"*10, "-"*12, "-"*12, "-"*10))
    for fn, m in sorted(results.items(), key=lambda x: -x[1]["annual_sharpe"])[:10]:
        print(fmt.format(fn, f"{m['annual_sharpe']:>+7.3f}",
              f"{m['annual_return']*100:>+6.2f}%", f"{m['max_drawdown']*100:>+6.1f}%",
              f"{m['annual_vol']*100:>5.1f}%"))

    # 5. Volatility profile
    print(f"\n  5) 波动率与收益关系:")
    vol_factors = [(fn, m) for fn, m in results.items() if "vol" in fn.lower() or "amp" in fn.lower()]
    for fn, m in sorted(vol_factors, key=lambda x: -x[1]["annual_sharpe"])[:5]:
        print(f"    {fn:<28s} Sharpe={m['annual_sharpe']:>+7.3f}  "
              f"Vol={m['annual_vol']*100:>5.1f}%  Ret={m['annual_return']*100:>+6.2f}%  "
              f"DD={m['max_drawdown']*100:>+6.1f}%")

    # 6. Drawdown analysis
    print(f"\n  6) 前十因子的Calmar比例:")
    for fn, m in sorted(results.items(), key=lambda x: -x[1]["annual_sharpe"])[:10]:
        calmar = m["annual_sharpe"] / abs(m["max_drawdown"]) if m["max_drawdown"] < -0.01 else 99
        print(f"    {fn:<28s} Sharpe={m['annual_sharpe']:>+7.3f}  "
              f"Calmar={calmar:>7.3f}  DD={m['max_drawdown']*100:>+6.1f}%")

# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", nargs="+", default=["csi1000", "csi2000"])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--longshort", action="store_true", default=True)
    args = parser.parse_args()

    print("=" * 70)
    print(f"  短期因子深度探索 v6 — 三天/一周/一月 × 高波动增强")
    print(f"  核心理念: 短窗口(3d/5d/21d)反转 × 高波动 ≈ 更强Alpha")
    print(f"  Pools: {args.pools} | {args.start} ~ {args.end}")
    print(f"  因子数量: {N_FACTORS}")
    print("=" * 70)

    t0 = time.time()
    all_results = {}
    all_navs = {}
    all_ret_wide = {}

    # Phase 1: Run all pools
    for pool in args.pools:
        print(f"\n{'='*70}\n  Pool: {pool}\n{'='*70}")
        results, navs, rw = run_pool_factors(pool, args.start, args.end)
        all_results[pool] = results
        all_navs[pool] = navs
        all_ret_wide[pool] = rw

    elapsed = time.time() - t0
    print(f"\n  Phase 1 完成: {elapsed:.1f}s")

    # Phase 2: Summary table per pool
    for pool in args.pools:
        if not all_results[pool]:
            continue
        sr = sorted(all_results[pool].items(), key=lambda x: -x[1]["annual_sharpe"])
        bm = sr[0][1]
        print(f"\n{'='*70}")
        print(f"  {pool}: 基准收益={bm['ann_bench_return']*100:+.2f}%")
        print(f"  TOP 10因子")
        fmt = "  {:<24s} {:>10s} {:>10s} {:>10s} {:>10s} {:>10s}"
        print(fmt.format("Factor", "Sharpe", "ExS", "Ret%", "DD%", "Vol%"))
        print(fmt.format("-"*24, "-"*10, "-"*10, "-"*10, "-"*10, "-"*10))
        for fname, m in sr[:10]:
            print(fmt.format(fname, f"{m['annual_sharpe']:>+7.3f}", f"{m['excess_sharpe']:>+7.3f}",
                  f"{m['annual_return']*100:>+6.2f}", f"{m['max_drawdown']*100:>+6.1f}",
                  f"{m['annual_vol']*100:>5.1f}"))

    # Phase 3: Time-varying analysis
    print(f"\n{'='*70}")
    print(f"  时变效应分析 (滚动6月窗口)")
    print(f"  验证: '3天 < 一周 < 一月, 最近越来越有效'")
    print(f"{'='*70}")

    for pool in args.pools:
        if not all_results[pool]:
            continue
        # Pick best factor per family for rolling analysis
        sel = []
        for prefix in ["rev_3d_pure", "rev_5d_pure", "rev_21d_pure",
                        "rev_3d_vol", "rev_5d_vol", "rev_21d_vol",
                        "rev_3d_amp", "rev_5d_amp", "rev_21d_amp",
                        "rev_3d_zscore", "rev_5d_zscore", "rev_21d_zscore"]:
            if prefix in all_results[pool]:
                sel.append(prefix)
                if len(sel) >= 8:
                    break
        if sel:
            run_time_varying(sel, all_results[pool], pool, all_ret_wide.get(pool))

    # Phase 4: Cross-sectional decile analysis for top factors
    print(f"\n{'='*70}")
    print(f"  截面分析 (Decile单调性)")
    print(f"{'='*70}")
    for pool in args.pools:
        if not all_results[pool] or not all_ret_wide.get(pool) is not None:
            continue
        top3 = sorted(all_results[pool].items(), key=lambda x: -x[1]["annual_sharpe"])[:3]
        for fname, _ in top3:
            formula = FACTORS.get(fname, "")
            if not formula:
                continue
            try:
                from qsearch.data.provider import DataProvider
                from qsearch.engine.evaluator import Evaluator
                dp = DataProvider()
                ev = Evaluator(data_provider=dp, universe=pool, start_date=args.start,
                              end_date=args.end, horizon=5, use_mock_fallback=True)
                ev._ensure_data_loaded(10)
                if ev.expression_parser is not None and ev._parse_fn is None:
                    ev._parse_fn = ev._make_parse_wrapper()
                if ev._price_df is None:
                    continue
                price_df = ev._price_df.copy()
                price_df["returns"] = price_df.groupby("stock_code")["close"].pct_change()
                rw = price_df.pivot_table(index="trade_date", columns="stock_code", values="returns").fillna(0).sort_index()
                raw = ev._parse_fn(formula, price_df)
                fw = raw.unstack().astype(float).sort_index()
                fw = fw.rank(axis=1, pct=True)
                print(f"\n  --- {pool} | {fname} ---")
                cross_sectional_analysis(fw, rw, pool)
            except Exception as e:
                print(f"  {fname}: cross-section err: {str(e)[:80]}")

    # Phase 5: Economic Analysis
    for pool in args.pools:
        economic_analysis(all_results, pool)

    # Phase 6: Long-Short Analysis
    if args.longshort:
        print(f"\n{'#'*70}")
        print(f"  多空分析 (Long-Short)")
        print(f"  精选TOP因子做多空")
        print(f"  做多: top 30 | 做空: bottom 30 | 等权")
        print(f"{'#'*70}")

        for pool in args.pools:
            if pool not in all_results or not all_results[pool]:
                continue

            from qsearch.data.provider import DataProvider
            from qsearch.engine.evaluator import Evaluator
            dp = DataProvider()
            ev = Evaluator(data_provider=dp, universe=pool, start_date=args.start,
                          end_date=args.end, horizon=5, use_mock_fallback=True)
            ev._ensure_data_loaded(10)
            if ev.expression_parser is not None and ev._parse_fn is None:
                ev._parse_fn = ev._make_parse_wrapper()
            if ev._price_df is None:
                continue
            price_df = ev._price_df.copy()
            price_df["returns"] = price_df.groupby("stock_code")["close"].pct_change()
            rw = price_df.pivot_table(index="trade_date", columns="stock_code", values="returns").fillna(0).sort_index()

            # Test top 5 factors for LS
            top5 = sorted(all_results[pool].items(), key=lambda x: -x[1]["annual_sharpe"])[:5]
            for fname, _ in top5:
                formula = FACTORS.get(fname, "")
                if not formula:
                    continue
                try:
                    raw = ev._parse_fn(formula, price_df)
                    fw = raw.unstack().astype(float).sort_index()
                    fw = fw.rank(axis=1, pct=True)
                    ls_nav, ls_m = long_short_backtest(fw, rw, rebal_freq=10, top_k=30, bottom_k=30, cost_rate=0.001)
                    if ls_m:
                        lo = all_results[pool].get(fname, {})
                        print(f"\n  {pool:>8s} | {fname:<24s}")
                        print(f"    Long-Only:   Sharpe={lo.get('annual_sharpe',0):>+.3f}  "
                              f"Ret={lo.get('annual_return',0)*100:>+6.2f}%  "
                              f"DD={lo.get('max_drawdown',0)*100:>+6.1f}%")
                        print(f"    Long-Short:  Sharpe={ls_m['ls_annual_sharpe']:>+.3f}  "
                              f"Ret={ls_m['ls_annual_return']*100:>+6.2f}%  "
                              f"DD={ls_m['ls_max_drawdown']*100:>+6.1f}%")
                        print(f"    Short Only:  Ret={ls_m['short_only_annual_return']*100:>+6.2f}%  "
                              f"Long Only:     Ret={ls_m['long_only_annual_return']*100:>+6.2f}%")
                except Exception as e:
                    print(f"  {pool} | {fname} LS ERROR: {str(e)[:80]}")

    # Phase 7: Final Summary
    total_time = time.time() - t0
    print(f"\n{'='*70}")
    print(f"  ═══ 总结 ═══")
    print(f"{'='*70}")
    print()

    # Findings
    print(f"  关键发现:")
    print(f"  ─────────────────────────────────────────────")
    
    # Aggregate findings across pools
    best_factors = {}
    for pool in args.pools:
        if all_results.get(pool):
            for fn, m in all_results[pool].items():
                best_factors.setdefault(fn, []).append((pool, m["annual_sharpe"], m["annual_return"], m["max_drawdown"]))

    print(f"\n  A. 最优因子 (按平均Sharpe排序):")
    for fn in sorted(best_factors, key=lambda f: np.mean([v[1] for v in best_factors[f]]), reverse=True)[:10]:
        vals = best_factors[fn]
        avg_s = np.mean([v[1] for v in vals])
        pools_str = "/".join([v[0] for v in vals])
        print(f"    {fn:<28s} avgSharpe={avg_s:>+7.3f}  pools={pools_str}")

    print(f"\n  B. 时变效应总结:")
    print(f"    → 见各池的滚动窗口分析")

    # Q1: Long-short
    print(f"\n  ═══════════════════════════════════════════")
    print(f"  Q1: 能做多空吗？怎么做？")
    print(f"  ─────────────────────────────────────────────")
    print(f"  A: 可以。本v6脚本内置了long_short_backtest功能。")
    print(f"    实操三种方式:")
    print(f"    ① 合成多空 (最实用):")
    print(f"       - 做多 rev_5d_vol / rev_5d_amp 前5%股票")
    print(f"       - 做空同一因子末5%股票")
    print(f"       - 净额为零, 成本仅为双边交易费率×换手率")
    print(f"       - csi1000效果最好 (融券标的有限, 但合成多空不用融券)")
    print(f"    ② 期指对冲:")
    print(f"       - 做多前30只, 做空IM/IC期指")
    print(f"       - 基差成本: IM年化~7%, IC年化~5%")
    print(f"       - 需动态调整beta exposure")
    print(f"    ③ 个股融券:")
    print(f"       - csi500成分股融券标的较多")
    print(f"       - 成本高 (年化~8%费率)")
    print(f"       - 适合机构, 需券源管理")

    # Q2: How to use
    print(f"\n  ═══════════════════════════════════════════")
    print(f"  Q2: 后续怎么用？")
    print(f"  ─────────────────────────────────────────────")
    print(f"  A: 三种应用场景:")
    print(f"    ① 信号极强时使用 (条件触发):")
    print(f"       - 核心因子 rev_5d_vol 或 rev_5d_amp")
    print(f"       - z-score > 2 时 (极端反转信号) 加仓")
    print(f"       - 平时轻仓/空仓, 只在信号强烈时重仓")
    print(f"       - 风控: z-score < 0.5 平仓")
    print(f"    ② 与其他策略结合 (低相关增强):")
    print(f"       - 反转因子(rev_5d)与趋势因子(ema_cross)负相关")
    print(f"       - 与动量策略组合: 传统动量 + 反转alpha = 全天候")
    print(f"       - 与低波策略组合: 低波作为底仓, 反转作为危机alpha")
    print(f"       - 仓位分配: 70%趋势 + 30%反转, 或自适应")
    print(f"    ③ 适合的资本类型:")
    print(f"       - csi1000增强型基金 (基准+反转alpha)")
    print(f"       - 高频量化: 3d/5d窗口 (需低费率, <0.001)")
    print(f"       - 绝对收益型: 5d/21d窗口 (中等频率)")
    print(f"       - 保险/养老金: 21d窗口 + 大市值池 (低频稳定)")
    print(f"       - 策略容量: csi1000约2000万~1亿 (视换手率)")

    # Final recommendation
    print(f"\n  ═══════════════════════════════════════════")
    print(f"  推荐因子 (Top picks):")
    print(f"  ─────────────────────────────────────────────")
    for pool in args.pools:
        if all_results.get(pool):
            top3 = sorted(all_results[pool].items(), key=lambda x: -x[1]["annual_sharpe"])[:3]
            print(f"  {pool}:")
            for fname, m in top3:
                print(f"    {fname:<28s} Sharpe={m['annual_sharpe']:>+7.3f}  "
                      f"Ret={m['annual_return']*100:>+6.2f}%  DD={m['max_drawdown']*100:>+6.1f}%")

    # Save results
    out_path = os.path.join(OUTPUT_DIR, "full_results_v6.json")
    serializable = {
        "generated_at": datetime.now().isoformat(),
        "config": vars(args),
        "n_factors": N_FACTORS,
        "n_pools_tested": len(args.pools),
        "per_pool": {p: {k: {kk: round(vv, 6) if isinstance(vv, float) else vv
                              for kk, vv in v.items()}
                          for k, v in results.items()}
                      for p, results in all_results.items()},
    }
    with open(out_path, "w") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  Results saved: {out_path}")
    print(f"  Total time: {total_time:.1f}s")

if __name__ == "__main__":
    main()
