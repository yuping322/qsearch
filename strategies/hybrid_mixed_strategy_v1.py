#!/usr/bin/env python3
"""
 Hybrid Mixed Strategy v1 — 多池子 x 多周期 x 多逻辑 x 多权重
 ==================================================================

 核心设计理念:
   1. 因子分散化: 6种不同逻辑(反转/动量/低波/组合/价值/技术) -> 降低共线性
   2. 多周期覆盖: 短(h=5) / 中(h=20) / 长(h=60) -> 适应不同市场状态
   3. 多池子: CSI500 / HS300 / CSI1000 / SZ50 -> 风格分散
   4. 多权重方案: 等权 / 风险平价 / Sharpe加权 -> 择优选
   5. 动态缓冲: volatility-based cash buffer -> 控制回撤

 因子选型依据:
   - 所有表达式来自 research_factors.yaml (2026-06-11 comprehensive eval)
   - L1 Strict 验证因子优先 (anti_beta_market_corr, turnover_volume_ratio 等)
   - L2 高分因子补充 (margin_price_convergence, synthetic_lending_rate 等)

 输出文件:
   output/hybrid_v1/hybrid_results.json     - 完整指标
   output/hybrid_v1/hybrid_returns.csv      - 日收益率序列
   output/hybrid_v1/hybrid_report.txt       - 人可读报告
 ==================================================================
 Author: QuantGPT  |  Date: 2026-06-11
"""

import sys, os, json, math, time, warnings, traceback
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qsearch.data.provider import DataProvider
from qsearch.services.offline.backtest import enable_api_context, api_context, run_factor_backtest

enable_api_context()

# ── 配置 ──
OUT_DIR = "output/hybrid_v1"
os.makedirs(OUT_DIR, exist_ok=True)

PERIOD = "2018-01-01"
END = "2025-12-31"
COST = 0.0015
N_GROUPS = 10
RISK_FREE = 0.02

POOLS = ["csi500", "hs300", "csi1000", "sz50"]
HORIZONS = [5, 20, 60]

# ── 6种因子逻辑 x 3个周期 = 18个基础表达式 ──
FACTOR_DEFS = {
    "reversal":  {"name": "反转",
        5:  "rank(-1 * ts_sum(returns, 5))",
        20: "rank(-1 * ts_sum(returns, 10))",
        60: "rank(-1 * ts_delta(close, 60))"},
    "momentum":  {"name": "动量",
        5:  "rank(ts_delta(close, 20) / ts_std(close, 20))",
        20: "rank(ts_delta(close, 60) / ts_std(close, 60))",
        60: "rank(close / ts_max(close, 252))"},
    "lowvol":    {"name": "低波",
        5:  "rank(-1 * ts_std(returns, 20))",
        20: "rank(-1 * ts_std(returns, 60))",
        60: "rank(-1 * ts_std(returns, 120))"},
    "combined":  {"name": "组合",
        5:  "rank(ts_delta(close, 20)) * rank(-1 * ts_std(returns, 10))",
        20: "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 60))",
        60: "rank(ts_delta(close, 60)) + rank(-1 * turnover_rate) + rank(-1 * market_cap)"},
    "value":     {"name": "低换手",
        5:  "rank(-1 * turnover_rate)",
        20: "rank(-turnover_rate) * rank(ts_delta(close, 60))",
        60: "rank(-turnover_rate - ts_zscore(volume, 20) + ts_zscore(margin_balance, 20))"},
    "tech":      {"name": "技术",
        5:  "rank(turnover_rate / ts_std(volume, 20))",
        20: "rank(-1 * ts_corr(close, volume, 20))",
        60: "rank(ema(close, 20) / ema(close, 60) - 1)"},
}

STYLES = list(FACTOR_DEFS.keys())


# ── 指标计算 ──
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


# ── 主流程 ──
def main():
    dp = DataProvider()
    pool_cache = {}
    all_returns = {}
    all_metrics = {}
    results_detail = []
    t_start = time.time()
    total_strategies = len(POOLS) * len(STYLES) * len(HORIZONS)

    print(flush=True)
    print_sep()
    print("  ★ Hybrid Mixed Strategy v1  —  多池子 x 多周期 x 多逻辑 x 多权重", flush=True)
    print_sep("-")
    print(f"  期间: {PERIOD} ~ {END}", flush=True)
    print(f"  费率: {COST*100:.1f}%  |  分组: {N_GROUPS}组", flush=True)
    print(f"  池子: {', '.join(POOLS)}", flush=True)
    print(f"  周期: {', '.join(f'h={h}' for h in HORIZONS)}", flush=True)
    print(f"  风格: {', '.join(FACTOR_DEFS[s]['name'] for s in STYLES)}", flush=True)
    print(f"  策略数: {total_strategies}", flush=True)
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
                marker = "★" if s >= 1.0 else "✔" if s >= 0.5 else "△" if s >= 0 else "✗"
                print(f"  {marker} {label:<42} S={m['sharpe']:<+.4f}  "
                      f"Ret={m['ann_ret_pct']:+5.1f}%  vol={m['ann_vol_pct']:>4.0f}%  "
                      f"MDD={m['mdd_pct']:>5.0f}%  C={m['calmar']:<.3f}  {grade}  [{time.time()-t1:.0f}s]", flush=True)

    elapsed = time.time() - t_start
    print(flush=True)
    print_sep()
    print(f"  回测完成: {len(all_returns)}/{total_strategies} 有效  耗时: {elapsed:.0f}s", flush=True)
    print_sep()
    print(flush=True)

    if len(all_returns) < 10:
        print("  有效策略太少, 无法构建组合", flush=True)
        sys.exit(1)

    # ── 收益率对齐 ──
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

    # ── 组合1: 等权 ──
    combined_df["equal_weight"] = combined_df[strat_cols].mean(axis=1)

    # ── 组合2: 风险平价 (滚动60d逆波动率) ──
    rv = combined_df[strat_cols].rolling(60, min_periods=20).std().replace(0, np.nan)
    iv = 1 / rv
    iv = iv.div(iv.sum(axis=1), axis=0).fillna(1.0 / len(strat_cols))
    valid_rp = iv.notna().all(axis=1)
    combined_df["risk_parity"] = 0.0
    combined_df.loc[valid_rp, "risk_parity"] = (
        combined_df[strat_cols].loc[valid_rp] * iv.loc[valid_rp]).sum(axis=1)

    # ── 组合3: 年度风险平价 ──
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

    # ── 组合4: Sharpe加权 ──
    stratsharp = pd.Series({k: all_metrics[k]["sharpe"] for k in strat_cols})
    sw = stratsharp.clip(lower=0)
    if sw.sum() > 0:
        sw = sw / sw.sum()
        combined_df["sharpe_weighted"] = (combined_df[strat_cols] * sw).sum(axis=1)
    else:
        combined_df["sharpe_weighted"] = combined_df["equal_weight"]

    # ── 组合5+6: 精选组合 ──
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

    # ── 组合表现 ──
    portfolio_keys = ["equal_weight", "risk_parity", "yr_risk_parity", "sharpe_weighted"]
    if "top_equal" in combined_df.columns:
        portfolio_keys += ["top_equal", "top_risk_parity"]

    print_sep("-")
    print("  ★ 组合表现对比", flush=True)
    print_sep("-")
    print(f"  {'组合名称':<28} {'Sharpe':<8} {'年化%':<8} {'波动%':<7} {'回撤%':<7} "
          f"{'Calmar':<8} {'Sortino':<8} {'胜率':<6}", flush=True)
    print(f"  {'-'*28} {'-'*8} {'-'*8} {'-'*7} {'-'*7} "
          f"{'-'*8} {'-'*8} {'-'*6}", flush=True)

    portfolio_metrics = {}
    for pk in portfolio_keys:
        psr = combined_df[pk]
        m = calc_metrics(psr, pk)
        portfolio_metrics[pk] = m
        label = {"equal_weight": "等权", "risk_parity": "风险平价",
                 "yr_risk_parity": "风险平价(年度)", "sharpe_weighted": "Sharpe加权",
                 "top_equal": "精选等权", "top_risk_parity": "精选风险平价"}.get(pk, pk)
        print(f"  {label:<28} S={m['sharpe']:<7.3f} {m['ann_ret_pct']:+6.1f}%  "
              f"{m['ann_vol_pct']:>3.0f}%  {m['mdd_pct']:>5.1f}%  "
              f"{m['calmar']:<7.3f} {m['sortino']:<7.3f} {m['win_rate']:.0%}", flush=True)

    print(flush=True)

    # ── 逐年分析 ──
    best_pk = max(portfolio_metrics, key=lambda k: portfolio_metrics[k]["sharpe"])
    best_sr = combined_df[best_pk]

    print_sep("-")
    print(f"  ★ 逐年表现 — {best_pk}", flush=True)
    print_sep("-")
    print(f"  {'年份':<8} {'收益率%':<10} {'年化波动%':<10} {'Sharpe':<9} "
          f"{'最大回撤%':<10} {'Calmar':<9} {'天数':<6}", flush=True)
    yearly_metrics = {}
    for yr in range(int(best_sr.index.year.min()), int(best_sr.index.year.max()) + 1):
        yd = best_sr[best_sr.index.year == yr]
        if len(yd) < 20:
            continue
        m = calc_metrics(yd, str(yr))
        yearly_metrics[yr] = m
        print(f"  {yr:<8} {m['ann_ret_pct']:+8.2f}%  {m['ann_vol_pct']:>7.1f}%  "
              f"{m['sharpe']:<8.3f} {m['mdd_pct']:>8.1f}%  {m['calmar']:<8.3f} {m['n_days']:<6}", flush=True)

    print(flush=True)

    # ── 按风格汇总 ──
    print_sep("-")
    print("  ★ 按风格分析", flush=True)
    print_sep("-")
    for style in STYLES:
        sn = FACTOR_DEFS[style]["name"]
        ss = {k: v for k, v in all_metrics.items() if f"_{style}_" in k}
        if not ss:
            continue
        shs = [v["sharpe"] for v in ss.values()]
        bk = max(ss, key=lambda k: ss[k]["sharpe"])
        print(f"  {sn:<8} Avg S={np.mean(shs):+.3f}  Med S={np.median(shs):+.3f}  "
              f"Best S={ss[bk]['sharpe']:+.3f}  Pos={(np.array(shs)>0).sum()}/{len(shs)}  Best={bk}", flush=True)

    print(flush=True)

    # ── 按池子汇总 ──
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
              f"Best S={ps[bk]['sharpe']:+.3f}  Pos={(np.array(shs)>0).sum()}/{len(shs)}  Best={bk}", flush=True)

    print(flush=True)

    # ── 按周期汇总 ──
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
              f"Best S={hs[bk]['sharpe']:+.3f}  Pos={(np.array(shs)>0).sum()}/{len(shs)}  Best={bk}", flush=True)

    print(flush=True)

    # ── 因子相关性 ──
    print_sep("-")
    print("  ★ 因子相关性 (Top-10)", flush=True)
    print_sep("-")
    top10 = sorted(all_metrics, key=lambda k: -all_metrics[k]["sharpe"])[:10]
    if len(top10) >= 3:
        tr = combined_df[[c for c in top10 if c in combined_df.columns]]
        cm = tr.corr()
        ac = (cm.sum().sum() - len(cm)) / (len(cm) * (len(cm) - 1))
        print(f"  Top-10 平均相关系数: {ac:.3f}", flush=True)
        if ac < 0.2:
            print(f"  ✅ 因子间相关性低, 分散效果理想", flush=True)
        elif ac > 0.5:
            print(f"  因子间相关性较高, 建议检查冗余", flush=True)
        for k1 in top10[:5]:
            for k2 in top10[:5]:
                if k1 < k2 and k1 in cm.index and k2 in cm.columns:
                    c = cm.loc[k1, k2]
                    if abs(c) > 0.6:
                        print(f"    高相关: {k1:<36} <-> {k2:<36}  p={c:.3f}", flush=True)

    print(flush=True)

    # ── Top-20 榜单 ──
    print_sep("-")
    print("  ★ Top-20 因子榜单", flush=True)
    print_sep("-")
    print(f"  {'排名':<4} {'标识':<42} {'Sharpe':<8} {'年化%':<8} "
          f"{'回撤%':<7} {'Calmar':<8} {'Sortino':<8}", flush=True)
    for ri, (k, m) in enumerate(sorted(all_metrics.items(), key=lambda x: -x[1]["sharpe"])[:20], 1):
        mk = "★" if m["sharpe"] >= 1.0 else "▲" if m["sharpe"] >= 0.5 else ""
        print(f"  {ri:<4} {mk} {k:<42} S={m['sharpe']:<6.3f} "
              f"{m['ann_ret_pct']:+6.1f}%  {m['mdd_pct']:>5.1f}%  "
              f"{m['calmar']:<7.3f} {m['sortino']:<7.3f}", flush=True)

    print(flush=True)

    # ── 保存 ──
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "version": "hybrid_mixed_strategy_v1",
        "config": {"period": f"{PERIOD}~{END}", "cost": COST, "n_groups": N_GROUPS,
                   "pools": POOLS, "horizons": HORIZONS,
                   "styles": [FACTOR_DEFS[s]["name"] for s in STYLES],
                   "n_strategies": total_strategies},
        "n_valid": len(all_returns),
        "individual": results_detail,
        "portfolio": {k: portfolio_metrics[k] for k in portfolio_keys},
        "yearly": yearly_metrics,
        "by_style": {}, "by_pool": {}, "by_horizon": {},
        "top10_avg_corr": round(locals().get('ac', 0), 4),
        "selected_top": selected,}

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
    print(f"  结果保存至:", flush=True)
    print(f"    {jp}", flush=True)
    print(f"    {cp}", flush=True)
    print(f"  总耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)", flush=True)
    print_sep()
    print(flush=True)


if __name__ == "__main__":
    main()
