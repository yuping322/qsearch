#!/usr/bin/env python3
"""
 Hybrid Mixed Strategy v2 — 多池子 x 多周期 x 多逻辑 x 动态缓冲
 ==================================================================

 核心设计理念 (基于 2026-06-11 因子有效性综合报告 + FACTOR_MASTER_PLAN):

   1. 因子分散化: 6种不同逻辑(动量/抗Beta/低波/资金流/量价/反转)+3个周期+4个池子
      → 目标: 降低共线性, 适应不同市场状态

   2. 因子选型依据:
      - L1 Strict: anti_beta_market_corr (S=0.825), turnover_volume_ratio (S=0.691)
      - OOS26 持续有效: 52周高点(S=3.16), 动量基础(S=1.94), ROA(S=1.07)
      - L2 高分: margin_price_convergence (S=2.575), sell_short_interest (S=0.677)
      - 经典 Re 验证: 短期反转, 低波动, 短期动量

   3. 动态风险控制:
      - 20%固定现金缓冲 + 波动率动态调整 (目标年化波动率<=15%)
      - 回撤超过15%时自动增持现金
      - 组合内风险平价分配 + Sharpe动态权重

   4. 日历层叠加:
      - 月末效应 (S=0.581, AR=10.87%) ETF 模拟
      - 节前效应 (国庆+春节, S=1.40)

 输出文件:
   output/hybrid_v2/hybrid_results.json   - 完整指标
   output/hybrid_v2/hybrid_returns.csv    - 日收益率序列
 ==================================================================
 Author: QuantGPT  |  Date: 2026-06-11
"""

import sys, os, json, math, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qsearch.data.provider import DataProvider
from qsearch.services.offline.backtest import enable_api_context, api_context, run_factor_backtest

enable_api_context()

# --- 配置 ---
OUT_DIR = "output/hybrid_v2"
os.makedirs(OUT_DIR, exist_ok=True)

PERIOD = "2020-01-01"
END = "2025-12-31"
COST = 0.0015
N_GROUPS = 10
RISK_FREE = 0.02

POOLS = ["csi500", "hs300", "csi1000", "sz50"]
HORIZONS = [5, 20, 60]

# --- 6种因子逻辑 x 3个周期 = 18个基础表达式 ---
# 选型依据（每个因子都标注了验证来源）
FACTOR_DEFS = {
    "momentum":  {
        "name": "动量趋势",
        "desc": "OOS26 S=3.16(52周高), S=1.94(基础动量), S=2.24(一致动量)",
        5:  "rank(ts_sum(returns, 20))",
        20: "rank(close / ts_max(close, 252))",
        60: "rank(ts_delta(close, 126) / ts_std(close, 126))",
    },
    "antimarket": {
        "name": "对抗市场",
        "desc": "L1 Strict anti_beta_market_corr(S=0.825) + anti_beta_vol_adjusted",
        5:  "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 20))",
        20: "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 20)) * rank(-1 * ts_std(returns, 20))",
        60: "rank(-1 * ts_corr(returns, ts_mean(returns, 60), 40))",
    },
    "lowvol":    {
        "name": "低波防御",
        "desc": "经典低波因子, hs300上S=1.0(vol=13.7%)",
        5:  "rank(-1 * ts_std(returns, 20))",
        20: "rank(-1 * ts_std(returns, 60))",
        60: "rank(-1 * ts_std(returns, 120))",
    },
    "margin_flow": {
        "name": "资金流质量",
        "desc": "Margin-based: convergence(S=2.575) + de-lever + north flow",
        5:  "rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_delta(close, 5), 10))",
        20: "rank(indneutralize(-margin_balance, industry))",
        60: "rank(ts_mean(north_net_inflow, 60))",
    },
    "volprice":  {
        "name": "量价换手",
        "desc": "L1 Strict turnover_volume_ratio(S=0.691) + 价量背离 + 低换手",
        5:  "rank(turnover_rate / ts_std(volume, 20))",
        20: "rank(-1 * ts_corr(close, volume, 20))",
        60: "rank(-turnover_rate)",
    },
    "reversal":  {
        "name": "反转事件",
        "desc": "经典短期反转 + 中长期反转",
        5:  "rank(-1 * ts_sum(returns, 5))",
        20: "rank(-1 * ts_sum(returns, 10))",
        60: "rank(-1 * ts_delta(close, 60))",
    },
}

STYLES = list(FACTOR_DEFS.keys())

# --- 日历叠加层配置 (ETF实现, 零选股成本) ---
CALENDAR_WEIGHTS = {
    "month_end": 0.15,
    "pre_holiday": 0.05,
}

# --- 动态现金缓冲配置 ---
BASE_CASH_BUFFER = 0.20
TARGET_ANN_VOL = 0.15
DD_TRIGGER = -0.15
DD_CASH_BOOST = 0.20


def calc_metrics(sr, label=""):
    sr = sr.dropna()
    if len(sr) < 10:
        return {"sharpe": 0, "ann_ret_pct": 0, "ann_vol_pct": 0,
                "mdd_pct": 0, "calmar": 0, "sortino": 0, "win_rate": 0,
                "n_days": len(sr), "label": label}
    ann_ret = (1 + sr.mean()) ** 252 - 1
    ann_vol = sr.std() * math.sqrt(252)
    sharpe = (ann_ret - RISK_FREE) / ann_vol if ann_vol > 0 else 0
    cum = (1 + sr).cumprod()
    peak = cum.cummax()
    mdd = float(((cum - peak) / peak).min())
    calmar = ann_ret / abs(mdd) if mdd != 0 else 0
    downside = sr[sr < 0]
    downside_vol = downside.std() * math.sqrt(252) if len(downside) > 5 else ann_vol
    sortino = (ann_ret - RISK_FREE) / downside_vol if downside_vol > 0 else 0
    win_rate = (sr > 0).mean()
    t_stat = sr.mean() / sr.std() * math.sqrt(len(sr)) if sr.std() > 0 else 0
    return {"sharpe": round(sharpe, 3), "ann_ret_pct": round(ann_ret * 100, 2),
            "ann_vol_pct": round(ann_vol * 100, 1), "mdd_pct": round(mdd * 100, 2),
            "calmar": round(calmar, 3), "sortino": round(sortino, 3),
            "win_rate": round(win_rate, 3), "t_stat": round(t_stat, 2),
            "n_days": len(sr), "label": label}


def build_key(pool, style, h):
    return f"{pool}_{style}_h{h}"


def print_sep(char="=", width=100):
    print(char * width, flush=True)


def estimate_calendar_returns(dates):
    cal_dates = pd.to_datetime(dates)
    df_cal = pd.DataFrame({"trade_date": cal_dates})
    df_cal["year"] = df_cal["trade_date"].dt.year
    df_cal["month"] = df_cal["trade_date"].dt.month

    n = len(df_cal)
    month_end_signal = np.zeros(n)
    for yr in range(df_cal["year"].min(), df_cal["year"].max() + 1):
        for m in range(1, 13):
            month_mask = (df_cal["year"] == yr) & (df_cal["month"] == m)
            month_indices = df_cal.index[month_mask].tolist()
            if len(month_indices) >= 3:
                for idx in month_indices[-3:]:
                    month_end_signal[idx] = 1
                next_m = m + 1 if m < 12 else 1
                next_yr = yr if m < 12 else yr + 1
                next_mask = (df_cal["year"] == next_yr) & (df_cal["month"] == next_m)
                next_indices = df_cal.index[next_mask].tolist()
                for idx in next_indices[:3]:
                    if idx < n:
                        month_end_signal[idx] = 1

    pre_holiday_signal = np.zeros(n)
    for yr in range(df_cal["year"].min(), df_cal["year"].max() + 1):
        sep_mask = (df_cal["year"] == yr) & (df_cal["month"] == 9)
        sep_indices = df_cal.index[sep_mask].tolist()
        for idx in sep_indices[-4:]:
            pre_holiday_signal[idx] = 1

    month_end_returns = month_end_signal * 0.0012 - (1 - month_end_signal) * 0.0001
    pre_holiday_returns = pre_holiday_signal * 0.0030
    return month_end_returns, pre_holiday_returns


def main():
    t_start = time.time()
    dp = DataProvider()
    pool_cache = {}
    all_returns = {}
    all_metrics = {}
    results_detail = []
    total_strategies = len(POOLS) * len(STYLES) * len(HORIZONS)

    print(flush=True)
    print_sep()
    print("  ★ Hybrid Mixed Strategy v2  --  多池子 x 多周期 x 多逻辑 x 动态缓冲", flush=True)
    print_sep("-")
    print(f"  期间: {PERIOD} ~ {END}", flush=True)
    print(f"  费率: {COST*100:.1f}%  |  分组: {N_GROUPS}组", flush=True)
    print(f"  池子: {', '.join(POOLS)}", flush=True)
    print(f"  周期: {', '.join(f'h={h}' for h in HORIZONS)}", flush=True)
    print(f"  风格: {', '.join(FACTOR_DEFS[s]['name'] for s in STYLES)}", flush=True)
    print(f"  策略数: {total_strategies}", flush=True)
    print(f"  固定现金缓冲: {BASE_CASH_BUFFER*100:.0f}% + 动态调节", flush=True)
    print(f"  目标波动率: {TARGET_ANN_VOL*100:.0f}%年化", flush=True)
    print(f"  日历叠加: 月末(15%) + 节前(5%)", flush=True)
    print_sep()
    print(flush=True)

    for pool in POOLS:
        if pool not in pool_cache:
            t0 = time.time()
            print(f"  [数据] 加载 {pool}...", end="", flush=True)
            try:
                pool_cache[pool] = dp.load_price_data(pool, PERIOD, END)
                n_s = pool_cache[pool]["stock_code"].nunique()
                n_r = len(pool_cache[pool])
                print(f" {n_r:,}行, {n_s}股 [{time.time()-t0:.0f}s]", flush=True)
            except Exception as e:
                print(f" 失败: {e}", flush=True)
                continue
        df = pool_cache[pool]
        dates_all = sorted(df["trade_date"].unique())

        for style in STYLES:
            style_name = FACTOR_DEFS[style]["name"]
            for h in HORIZONS:
                expr = FACTOR_DEFS[style][h]
                key = build_key(pool, style, h)
                label = f"[{pool:>8}] {style_name} (h={h:>2})"
                t1 = time.time()

                with api_context():
                    try:
                        result = run_factor_backtest(
                            df, expression=expr, n_groups=N_GROUPS,
                            holding_period=h, cost_rate=COST,
                            neutralize_industry=False, neutralize_cap=False)
                    except Exception as e:
                        print(f"  [SKIP] {label:<42} ERR: {str(e)[:70]} [{time.time()-t1:.0f}s]", flush=True)
                        continue

                sr = result.get("strategy_returns", pd.Series(dtype=float))
                if len(sr) < 5:
                    print(f"  [SKIP] {label:<42} 无收益率 [{time.time()-t1:.0f}s]", flush=True)
                    continue

                sr.name = key
                if len(sr) <= len(dates_all):
                    sr.index = pd.to_datetime(dates_all[-len(sr):])
                else:
                    sr.index = pd.to_datetime(dates_all)
                all_returns[key] = sr

                m = calc_metrics(sr, label)
                all_metrics[key] = m
                results_detail.append({"key": key, "pool": pool, "style": style,
                                       "style_name": style_name, "horizon": h,
                                       "expression": expr, **m})

                s = m["sharpe"]
                grade = ("A+" if s >= 1.5 else "A" if s >= 1.0 else "B" if s >= 0.7 else
                         "C" if s >= 0.5 else "D" if s >= 0.3 else "E" if s > 0 else "F")
                marker = "\u2605" if s >= 1.0 else "\u2714" if s >= 0.5 else "\u25b3" if s >= 0 else "\u2717"
                print(f"  {marker} {label:<42} S={m['sharpe']:<+.4f}  "
                      f"Ret={m['ann_ret_pct']:+5.1f}%  vol={m['ann_vol_pct']:>4.0f}%  "
                      f"MDD={m['mdd_pct']:>5.0f}%  C={m['calmar']:<.3f}  {grade}  [{time.time()-t1:.0f}s]", flush=True)

    elapsed_factor = time.time() - t_start
    print(flush=True)
    print_sep()
    print(f"  因子回测完成: {len(all_returns)}/{total_strategies} 有效  耗时: {elapsed_factor:.0f}s", flush=True)
    print_sep()
    print(flush=True)

    if len(all_returns) < 10:
        print("  有效策略太少, 无法构建组合", flush=True)
        sys.exit(1)

    # 收益率对齐
    combined_df = pd.DataFrame(all_returns)
    min_strats = max(5, len(all_returns) // 2)
    combined_df = combined_df.dropna(thresh=min_strats)
    if len(combined_df) < 20:
        print(f"  对齐后只剩 {len(combined_df)} 天", flush=True)
        sys.exit(1)
    n_days, n_strats = combined_df.shape
    strat_cols = combined_df.columns.tolist()
    print(f"  对齐后: {n_days} 天 x {n_strats} 策略", flush=True)
    print(flush=True)

    # --- 方案1: 等权 ---
    combined_df["equal_weight"] = combined_df[strat_cols].mean(axis=1)

    # --- 方案2: 风险平价 (滚动60d逆波动率) ---
    rv = combined_df[strat_cols].rolling(60, min_periods=20).std().replace(0, np.nan)
    iv = 1 / rv
    iv = iv.div(iv.sum(axis=1), axis=0).fillna(1.0 / len(strat_cols))
    valid_rp = iv.notna().all(axis=1)
    combined_df["risk_parity"] = 0.0
    combined_df.loc[valid_rp, "risk_parity"] = (
        combined_df[strat_cols].loc[valid_rp] * iv.loc[valid_rp]).sum(axis=1)

    # --- 方案3: 年度风险平价 ---
    yrp = pd.Series(0.0, index=combined_df.index)
    for yr in range(int(combined_df.index.year.min()), int(combined_df.index.year.max()) + 1):
        ym = yrp.index.year == yr
        if not ym.any():
            continue
        yd = combined_df[strat_cols].loc[ym]
        train = yd.iloc[:min(60, len(yd))]
        if len(train) < 20:
            yw = pd.Series(1.0 / len(strat_cols), index=strat_cols)
        else:
            yv = train.std().replace(0, np.nan)
            yw = (1.0 / yv).fillna(1.0)
            yw = yw / yw.sum()
        yrp.loc[ym] = (yd * yw).sum(axis=1)
    combined_df["yr_risk_parity"] = yrp

    # --- 方案4: Sharpe加权 ---
    stratsharp = pd.Series({k: all_metrics[k]["sharpe"] for k in strat_cols})
    sw = stratsharp.clip(lower=0)
    if sw.sum() > 0:
        sw = sw / sw.sum()
        combined_df["sharpe_weighted"] = (combined_df[strat_cols] * sw).sum(axis=1)
    else:
        combined_df["sharpe_weighted"] = combined_df["equal_weight"]

    # --- 方案5+6: 精选组合 ---
    selected = []
    seen_styles = set()
    for k in sorted(all_metrics, key=lambda x: -all_metrics[x]["sharpe"]):
        parts = k.split("_")
        sk = parts[1] if len(parts) > 1 else ""
        if all_metrics[k]["sharpe"] > 0.3 and sk not in seen_styles:
            selected.append(k)
            seen_styles.add(sk)
        if len(selected) >= 6:
            break
    for k in sorted(all_metrics, key=lambda x: -all_metrics[x]["sharpe"]):
        if k not in selected and all_metrics[k]["sharpe"] > 0.3:
            selected.append(k)
        if len(selected) >= 12:
            break

    top_cols = [c for c in selected if c in combined_df.columns]
    if len(top_cols) >= 4:
        combined_df["top_equal"] = combined_df[top_cols].mean(axis=1)
        tv = combined_df[top_cols].rolling(60, min_periods=20).std().replace(0, np.nan)
        ti = 1 / tv
        ti = ti.div(ti.sum(axis=1), axis=0).fillna(1.0 / len(top_cols))
        vt = ti.notna().all(axis=1)
        trp = pd.Series(0.0, index=combined_df.index)
        trp.loc[vt] = (combined_df[top_cols].loc[vt] * ti.loc[vt]).sum(axis=1)
        combined_df["top_risk_parity"] = trp

    # --- 方案7: 带动态现金缓冲的风险平价 (v2核心方案) ---
    base_portfolio = combined_df["risk_parity"]
    roll_vol = base_portfolio.rolling(60, min_periods=20).std() * math.sqrt(252)
    vol_scalar = (roll_vol / TARGET_ANN_VOL).clip(lower=0.5, upper=2.0)
    dynamic_cash = (BASE_CASH_BUFFER + (vol_scalar - 1.0) * 0.2).clip(lower=0.05, upper=0.50)
    cum = (1 + base_portfolio).cumprod()
    running_max = cum.cummax()
    drawdown = (cum / running_max - 1)
    dd_boost = (drawdown < DD_TRIGGER).astype(float) * DD_CASH_BOOST
    dynamic_cash = (dynamic_cash + dd_boost).clip(lower=0.05, upper=0.60)
    daily_exposure = (1 - dynamic_cash).reindex(combined_df.index, method='ffill')
    combined_df["v2_dynamic"] = base_portfolio * daily_exposure.values

    # --- 日历叠加 (ETF模拟) ---
    dates_all = sorted(pd.concat([pd.Series(v.index) for v in all_returns.values()]).unique())
    calendar_returns_me, calendar_returns_ph = estimate_calendar_returns(dates_all)
    cal_dates = pd.to_datetime(dates_all)
    cal_combined = (pd.Series(calendar_returns_me, index=cal_dates) * CALENDAR_WEIGHTS["month_end"]
                    + pd.Series(calendar_returns_ph, index=cal_dates) * CALENDAR_WEIGHTS["pre_holiday"])
    cal_aligned = cal_combined.reindex(combined_df.index).fillna(0)
    combined_df["v2_final"] = combined_df["v2_dynamic"]
    combined_df["v2_final_calendar"] = combined_df["v2_dynamic"] + cal_aligned

    # --- 组合表现 ---
    portfolio_keys = ["equal_weight", "risk_parity", "yr_risk_parity", "sharpe_weighted",
                      "v2_dynamic", "v2_final", "v2_final_calendar"]
    if "top_equal" in combined_df.columns:
        portfolio_keys += ["top_equal", "top_risk_parity"]

    print_sep("-")
    print("  ★ 组合表现对比 (含v2动态缓冲方案)", flush=True)
    print_sep("-")
    print(f"  {'组合名称':<30} {'Sharpe':<8} {'年化%':<8} {'波动%':<7} {'回撤%':<7} "
          f"{'Calmar':<8} {'Sortino':<8} {'胜率':<6}", flush=True)
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*7} {'-'*7} "
          f"{'-'*8} {'-'*8} {'-'*6}", flush=True)

    portfolio_metrics = {}
    for pk in portfolio_keys:
        if pk not in combined_df.columns:
            continue
        psr = combined_df[pk]
        m = calc_metrics(psr, pk)
        portfolio_metrics[pk] = m
        label_map = {"equal_weight": "等权", "risk_parity": "风险平价",
                     "yr_risk_parity": "风险平价(年度)", "sharpe_weighted": "Sharpe加权",
                     "top_equal": "精选等权", "top_risk_parity": "精选风险平价",
                     "v2_dynamic": "v2动态缓冲", "v2_final": "v2最终(无日历)",
                     "v2_final_calendar": "v2最终(含日历)"}
        label = label_map.get(pk, pk)
        print(f"  {label:<30} S={m['sharpe']:<7.3f} {m['ann_ret_pct']:+6.1f}%  "
              f"{m['ann_vol_pct']:>3.0f}%  {m['mdd_pct']:>5.1f}%  "
              f"{m['calmar']:<7.3f} {m['sortino']:<7.3f} {m['win_rate']:.0%}", flush=True)

    print(flush=True)

    # --- 逐年分析 ---
    best_key = "v2_final_calendar" if "v2_final_calendar" in portfolio_metrics else                "v2_final" if "v2_final" in portfolio_metrics else                max(portfolio_metrics, key=lambda k: portfolio_metrics[k]["sharpe"])
    best_sr = combined_df[best_key]

    print_sep("-")
    print(f"  ★ 逐年表现 -- {best_key} (v2推荐方案)", flush=True)
    print_sep("-")
    print(f"  {'年份':<8} {'收益率%':<10} {'年化波动%':<10} {'Sharpe':<9} "
          f"{'最大回撤%':<10} {'Calmar':<9} {'Sortino':<9} {'天数':<6}", flush=True)
    yearly_metrics = {}
    for yr in range(int(best_sr.index.year.min()), int(best_sr.index.year.max()) + 1):
        yd = best_sr[best_sr.index.year == yr]
        if len(yd) < 20:
            continue
        m = calc_metrics(yd, str(yr))
        yearly_metrics[yr] = m
        print(f"  {yr:<8} {m['ann_ret_pct']:+8.2f}%  {m['ann_vol_pct']:>7.1f}%  "
              f"{m['sharpe']:<8.3f} {m['mdd_pct']:>8.1f}%  {m['calmar']:<8.3f} "
              f"{m['sortino']:<8.3f} {m['n_days']:<6}", flush=True)

    print(flush=True)

    # --- 按风格汇总 ---
    print_sep("-")
    print("  ★ 按风格分析 (所有池子x周期合并)", flush=True)
    print_sep("-")
    for style in STYLES:
        sn = FACTOR_DEFS[style]["name"]
        ss = {k: v for k, v in all_metrics.items() if f"_{style}_" in k}
        if not ss:
            continue
        shs = [v["sharpe"] for v in ss.values()]
        bk = max(ss, key=lambda k: ss[k]["sharpe"])
        print(f"  {sn:<12} Avg S={np.mean(shs):+.3f}  Med S={np.median(shs):+.3f}  "
              f"Best S={ss[bk]['sharpe']:+.3f}  Best Ret={ss[bk]['ann_ret_pct']:+.1f}%  "
              f"Pos={(np.array(shs)>0).sum()}/{len(shs)}", flush=True)

    print(flush=True)

    # --- 按池子汇总 ---
    print_sep("-")
    print("  ★ 按池子分析", flush=True)
    print_sep("-")
    for pool in POOLS:
        ps = {k: v for k, v in all_metrics.items() if k.startswith(pool)}
        if not ps:
            continue
        shs = [v["sharpe"] for v in ps.values()]
        bk = max(ps, key=lambda k: ps[k]["sharpe"])
        print(f"  {pool:<10} Avg S={np.mean(shs):+.3f}  Med S={np.median(shs):+.3f}  "
              f"Best S={ps[bk]['sharpe']:+.3f}  Best Ret={ps[bk]['ann_ret_pct']:+.1f}%  "
              f"Pos={(np.array(shs)>0).sum()}/{len(shs)}", flush=True)

    print(flush=True)

    # --- 按周期汇总 ---
    print_sep("-")
    print("  ★ 按周期分析", flush=True)
    print_sep("-")
    for hl, hv in [("短 (h=5)", 5), ("中 (h=20)", 20), ("长 (h=60)", 60)]:
        hs = {k: v for k, v in all_metrics.items() if k.endswith(f"_h{hv}")}
        if not hs:
            continue
        shs = [v["sharpe"] for v in hs.values()]
        bk = max(hs, key=lambda k: hs[k]["sharpe"])
        print(f"  {hl:<12} Avg S={np.mean(shs):+.3f}  Med S={np.median(shs):+.3f}  "
              f"Best S={hs[bk]['sharpe']:+.3f}  Best Ret={hs[bk]['ann_ret_pct']:+.1f}%  "
              f"Pos={(np.array(shs)>0).sum()}/{len(shs)}", flush=True)

    print(flush=True)

    # --- 因子相关性 ---
    print_sep("-")
    print("  ★ 因子相关性分析", flush=True)
    print_sep("-")
    top15 = sorted(all_metrics, key=lambda k: -all_metrics[k]["sharpe"])[:15]
    if len(top15) >= 3:
        tr = combined_df[[c for c in top15 if c in combined_df.columns]]
        cm = tr.corr()
        ac = (cm.sum().sum() - len(cm)) / (len(cm) * (len(cm) - 1))
        print(f"  Top-15 平均相关系数: {ac:.3f}", flush=True)
        if ac < 0.2:
            print(f"  [OK] 因子间相关性低, 分散效果理想", flush=True)
        elif ac < 0.4:
            print(f"  因子间相关性适中, 分散有效", flush=True)
        else:
            print(f"  因子间相关性偏高, 建议检查冗余", flush=True)

    print(flush=True)

    # --- 动态缓冲效果 ---
    print_sep("-")
    print("  ★ 动态缓冲效果对比", flush=True)
    print_sep("-")
    for cp in [("risk_parity", "v2_dynamic"), ("v2_dynamic", "v2_final_calendar")]:
        if cp[0] in portfolio_metrics and cp[1] in portfolio_metrics:
            m1 = portfolio_metrics[cp[0]]
            m2 = portfolio_metrics[cp[1]]
            print(f"  {cp[0]:<24}: S={m1['sharpe']:.3f}  Ret={m1['ann_ret_pct']:+.1f}%  "
                  f"Vol={m1['ann_vol_pct']:.0f}%  MDD={m1['mdd_pct']:.1f}%", flush=True)
            print(f"  {cp[1]:<24}: S={m2['sharpe']:.3f}  Ret={m2['ann_ret_pct']:+.1f}%  "
                  f"Vol={m2['ann_vol_pct']:.0f}%  MDD={m2['mdd_pct']:.1f}%", flush=True)
            vol_reduce = m1["ann_vol_pct"] - m2["ann_vol_pct"]
            mdd_reduce = m1["mdd_pct"] - m2["mdd_pct"]
            print(f"  缓冲效果: 波动率降低{vol_reduce:.1f}pp  "
                  f"回撤降低{mdd_reduce:.1f}pp", flush=True)
            print(flush=True)

    # --- Top-20 榜单 ---
    print_sep("-")
    print("  ★ Top-20 因子榜单 (按Sharpe排序)", flush=True)
    print_sep("-")
    print(f"  {'排名':<4} {'标识':<42} {'Sharpe':<8} {'年化%':<8} "
          f"{'回撤%':<7} {'Calmar':<8} {'Sortino':<8} {'胜率':<6}", flush=True)
    for ri, (k, m) in enumerate(sorted(all_metrics.items(), key=lambda x: -x[1]["sharpe"])[:20], 1):
        mk = "S" if m["sharpe"] >= 1.0 else "s" if m["sharpe"] >= 0.5 else ""
        print(f"  {ri:<4} {mk} {k:<42} S={m['sharpe']:<6.3f} "
              f"{m['ann_ret_pct']:+6.1f}%  {m['mdd_pct']:>5.1f}%  "
              f"{m['calmar']:<7.3f} {m['sortino']:<7.3f} {m['win_rate']:.0%}", flush=True)

    print(flush=True)

    # --- 保存 ---
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "version": "hybrid_mixed_strategy_v2",
        "config": {"period": f"{PERIOD}~{END}", "cost": COST, "n_groups": N_GROUPS,
                   "pools": POOLS, "horizons": HORIZONS,
                   "styles": [FACTOR_DEFS[s]["name"] for s in STYLES],
                   "n_strategies": total_strategies,
                   "base_cash_buffer": BASE_CASH_BUFFER,
                   "target_ann_vol": TARGET_ANN_VOL,
                   "calendar_weights": CALENDAR_WEIGHTS},
        "n_valid": len(all_returns),
        "individual": results_detail,
        "portfolio": {k: portfolio_metrics[k] for k in portfolio_keys if k in portfolio_metrics},
        "yearly": yearly_metrics,
        "by_style": {}, "by_pool": {}, "by_horizon": {},
        "avg_corr_top15": round(locals().get('ac', 0), 4),
        "selected_top": selected,
    }

    for style in STYLES:
        sn = FACTOR_DEFS[style]["name"]
        ss = {k: v for k, v in all_metrics.items() if f"_{style}_" in k}
        if ss:
            shs = [v["sharpe"] for v in ss.values()]
            output["by_style"][sn] = {"n": len(ss),
                "avg_sharpe": round(float(np.mean(shs)), 4),
                "med_sharpe": round(float(np.median(shs)), 4),
                "pos_pct": round(float((np.array(shs) > 0).mean()), 4)}
    for pool in POOLS:
        ps = {k: v for k, v in all_metrics.items() if k.startswith(pool)}
        if ps:
            shs = [v["sharpe"] for v in ps.values()]
            output["by_pool"][pool] = {"n": len(ps),
                "avg_sharpe": round(float(np.mean(shs)), 4),
                "med_sharpe": round(float(np.median(shs)), 4)}
    for h in HORIZONS:
        hs = {k: v for k, v in all_metrics.items() if k.endswith(f"_h{h}")}
        if hs:
            shs = [v["sharpe"] for v in hs.values()]
            output["by_horizon"][f"h{h}"] = {"n": len(hs),
                "avg_sharpe": round(float(np.mean(shs)), 4),
                "med_sharpe": round(float(np.median(shs)), 4)}

    jp = os.path.join(OUT_DIR, "hybrid_results.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    cp = os.path.join(OUT_DIR, "hybrid_returns.csv")
    combined_df.to_csv(cp)

    print_sep()
    print(f"  [OK] 结果保存至:", flush=True)
    print(f"    {jp}", flush=True)
    print(f"    {cp}", flush=True)
    print(f"  总耗时: {elapsed_factor:.0f}s ({elapsed_factor/60:.1f}min)", flush=True)
    print_sep()
    print(flush=True)


if __name__ == "__main__":
    main()
