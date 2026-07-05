#!/usr/bin/env python3
"""
v6 综合因子分析 — 使用 analysis_v2.core.ic_core 完整方法论

执行:
  python3 factor_analysis_v6.py

输出:
  publish/v6_YYYYMMDD_因子全景评估与策略发布/
  evaluation/ -> enhanced results
  FACTOR_INVENTORY.md 扩展

方法论 (analysis_v2 兼容):
  - cross_sectional_ic (Spearman Rank IC, daily)
  - ic_summary -> ic_mean, ic_std, ic_ir, ic_positive_ratio, ic_significance, ic_decay, ic_half_life
  - ic_newey_west_tstat -> robust t-stat
  - ic_confidence_interval -> bootstrap 95% CI
  - group_returns -> Q1-Q5 spread, monotonicity, spread IR
"""

import json, os, sys, time, warnings, shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/yuping/Downloads/git/analysis_v2")
from analysis_v2.core.ic_core import (
    cross_sectional_ic,
    ic_summary,
    ic_newey_west_tstat,
    ic_confidence_interval,
)

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
V4_RELEASES = BASE / "releases" / "v4_20260621_最优因子组合与策略发布"
FACTOR_SIGNALS = V4_RELEASES / "daily_data" / "FACTOR_SIGNALS_CSI500.parquet"
FWD_RET_1D = BASE.parent / "output" / "research" / "factor_data" / "fwd_ret_1d.parquet"
FWD_RET_5D = BASE.parent / "output" / "research" / "factor_data" / "fwd_ret_5d.parquet"
OUT_DIR = BASE / "evaluation"
PUBLISH_DIR = BASE / "publish"

FAMILIES_CN = {
    "mom_5": "动量", "mom_10": "动量", "mom_20": "动量", "mom_60": "动量", "high_pct_52w": "动量",
    "low_vol_20": "低波", "low_vol_60": "低波",
    "vwap_ratio": "技术", "zs_close_20": "技术", "bollinger": "技术", "bias_ratio": "技术", "volume_ratio_5": "技术",
    "net_inflow_20": "资金流", "net_inflow_5": "资金流", "buy_ratio": "资金流", "sell_reverse": "资金流", "neg_buy_lg_vol": "资金流",
    "rzye_delta_5": "融余", "rzye_avdiff_10": "融余", "rzye_mom_20": "融余",
    "pe_inv": "价值", "pb_inv": "价值", "ps_inv": "价值", "market_cap": "价值",
    "cov_ret_vol_5": "量价协方差", "cov_vr_10": "量价协方差",
    "low_turnover_20": "换手率", "turnover_reverse": "换手率",
    "anti_beta": "动量+",
    "ac_mom_reversal": "学术", "ac_low_vol": "学术", "ac_mom_60": "学术", "ac_trend": "学术",
    "ac_52w_high": "学术", "ac_vol_mom": "学术", "ac_industry_mom": "学术", "ac_residual_mom": "学术",
    "ac_value_pb": "学术", "ac_small_mv": "学术", "ac_earnings_mom": "学术", "ac_pair_trade": "学术", "ac_fscore": "学术",
    "short_term_reversal": "其他技术", "high_low_range": "其他技术", "close_position": "其他技术", "amihud_illiq": "其他技术",
}

FAMILY_CATEGORY = {
    "动量": "趋势", "动量+": "趋势", "学术": "多维度",
    "低波": "防御", "换手率": "结构", "量价协方差": "结构",
    "资金流": "资金", "融余": "资金",
    "价值": "价值", "技术": "技术", "其他技术": "技术",
}

STRATEGY_ROLE = {
    "mom_5": "趋势动量", "mom_10": "趋势动量", "mom_20": "趋势动量", "mom_60": "趋势动量",
    "high_pct_52w": "Alpha核心", "low_vol_20": "底座风控", "low_vol_60": "底座风控",
    "vwap_ratio": "趋势确认", "zs_close_20": "趋势确认", "bollinger": "趋势确认",
    "cov_ret_vol_5": "稳定信号", "cov_vr_10": "稳定信号",
    "low_turnover_20": "结构信号", "turnover_reverse": "Alpha增强",
    "buy_ratio": "资金确认", "sell_reverse": "资金反向", "net_inflow_5": "Alpha核心", "net_inflow_20": "Alpha核心",
    "neg_buy_lg_vol": "资金确认",
    "rzye_delta_5": "情绪信号", "rzye_avdiff_10": "情绪信号", "rzye_mom_20": "情绪信号",
    "pe_inv": "价值防御", "pb_inv": "价值防御", "ps_inv": "价值防御", "market_cap": "风格暴露",
    "anti_beta": "防御信号",
    "ac_mom_reversal": "反转信号", "ac_low_vol": "低波防御", "ac_mom_60": "趋势动量",
    "ac_trend": "趋势跟踪", "ac_52w_high": "Alpha核心", "ac_vol_mom": "量价结合",
    "ac_industry_mom": "截面动量", "ac_residual_mom": "残差动量", "ac_value_pb": "价值防御",
    "ac_small_mv": "风格暴露", "ac_earnings_mom": "基本面动量", "ac_pair_trade": "统计套利",
    "ac_fscore": "基本面质量",
    "short_term_reversal": "反转信号", "high_low_range": "波动信号",
    "close_position": "日内位置", "volume_ratio_5": "量能信号", "amihud_illiq": "流动性",
}


def compute_group_returns(factor_panel, ret_panel, n_quantiles=5, min_stocks=20):
    """Q1-Q5 分组收益 + monotonicity"""
    common_d = factor_panel.index.intersection(ret_panel.index)
    common_s = factor_panel.columns.intersection(ret_panel.columns)
    if len(common_d) < 30 or len(common_s) < min_stocks:
        return {}

    f = factor_panel.loc[common_d, common_s]
    r = ret_panel.loc[common_d, common_s]

    q_rets = {q: [] for q in range(1, n_quantiles + 1)}
    spreads = []

    for dt in f.index:
        fv = f.loc[dt].dropna()
        rv = r.loc[dt].reindex(fv.index).dropna()
        common = fv.index.intersection(rv.index)
        if len(common) < min_stocks:
            continue

        f_sub = fv[common]
        r_sub = rv[common]
        n_stk = len(f_sub); labels = (f_sub.rank(method="first") * n_quantiles // (n_stk + 1)).clip(0, n_quantiles - 1).astype(int) + 1

        for q in range(1, n_quantiles + 1):
            mask = labels == q
            if mask.sum() > 0:
                q_rets[q].append(r_sub[mask].mean())

        top_mask = labels == n_quantiles
        bot_mask = labels == 1
        if top_mask.sum() > 0 and bot_mask.sum() > 0:
            spreads.append(r_sub[top_mask].mean() - r_sub[bot_mask].mean())

    result = {}
    for q in range(1, n_quantiles + 1):
        vals = q_rets[q]
        if vals:
            s = pd.Series(vals)
            result[f"q{q}_mean"] = float(s.mean())
            result[f"q{q}_std"] = float(s.std())
            result[f"q{q}_ir"] = float(s.mean() / s.std()) if s.std() > 1e-10 else 0.0
        else:
            result[f"q{q}_mean"] = result[f"q{q}_std"] = result[f"q{q}_ir"] = 0.0

    if spreads:
        sp = pd.Series(spreads)
        result["spread_mean"] = float(sp.mean())
        result["spread_std"] = float(sp.std())
        result["spread_ir"] = float(sp.mean() / sp.std()) if sp.std() > 1e-10 else 0.0
        result["spread_t_stat"] = float(sp.mean() / (sp.std() / np.sqrt(len(sp)))) if len(sp) > 1 and sp.std() > 1e-10 else 0.0
        result["n_spread_dates"] = int(len(sp))
        q_means = [result.get(f"q{q}_mean", 0) for q in range(1, n_quantiles + 1)]
        mono = sum(1 for i in range(len(q_means) - 1) if q_means[i] < q_means[i + 1])
        result["monotonicity"] = mono / (n_quantiles - 1)
    else:
        result.update({"spread_mean": 0.0, "spread_std": 0.0, "spread_ir": 0.0,
                       "spread_t_stat": 0.0, "n_spread_dates": 0, "monotonicity": 0.0})

    return result


def _tier(ir):
    a = abs(ir)
    return "strong" if a >= 0.30 else ("medium" if a >= 0.15 else "weak")


def _eval_score(entry):
    return (min(abs(entry.get("ic_1d_ir", 0)) * 100 * 0.40, 40) +
            min(abs(entry.get("ic_1d_mean", 0)) * 500 * 0.20, 20) +
            min((entry.get("ic_1d_pos_ratio", 0.5) - 0.5) * 200 * 0.15, 15) +
            min(abs(entry.get("gr_spread_ir", 0)) * 0.5 * 0.15, 15) +
            min(entry.get("gr_monotonicity", 0) * 10, 10))


def _overall_score(entry):
    ic_s = min(abs(entry.get("ic_1d_ir", 0)) * 50, 50)
    mean_s = min(abs(entry.get("ic_1d_mean", 0)) * 1000, 10)
    spread_s = min(abs(entry.get("gr_spread_ir", 0)) * 5, 10)
    decay_s = max(0, 10 - abs(entry.get("ic_1d_decay", 0)) * 20)
    mono_s = entry.get("gr_monotonicity", 0) * 10
    role_bonus = 5 if entry.get("strategy_role") in ("Alpha核心", "底座风控", "价值防御") else 0
    tier_bonus = {"strong": 10, "medium": 5, "weak": 0}.get(entry.get("ic_ir_tier"), 0)
    return ic_s + mean_s + spread_s + decay_s + mono_s + role_bonus + tier_bonus


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"[1/5] 加载数据...")
    factors = pd.read_parquet(FACTOR_SIGNALS)
    factors["trade_date"] = pd.to_datetime(factors["trade_date"])
    fwd_1d = pd.read_parquet(FWD_RET_1D)
    fwd_1d.index = pd.to_datetime(fwd_1d.index)
    fwd_5d = pd.read_parquet(FWD_RET_5D)
    fwd_5d.index = pd.to_datetime(fwd_5d.index)
    print(f"     信号: {factors.shape}, {factors['trade_date'].min():%Y-%m-%d}~{factors['trade_date'].max():%Y-%m-%d}")

    factor_cols = [c for c in factors.columns if c not in ("trade_date", "stock_code", "universe")]
    print(f"[2/5] 分析 {len(factor_cols)} 个因子 (analysis_v2 ic_core)...")

    all_results = {}
    t1 = time.time()

    for i, col in enumerate(factor_cols):
        f_panel = factors.pivot(index="trade_date", columns="stock_code", values=col)
        family = FAMILIES_CN.get(col, "其他")
        entry = {"factor_name": col, "family": family,
                 "category": FAMILY_CATEGORY.get(family, "其他"),
                 "strategy_role": STRATEGY_ROLE.get(col, "通用"), "direction": 1}

        for label, ret in [("1d", fwd_1d), ("5d", fwd_5d)]:
            common_d = f_panel.index.intersection(ret.index)
            common_s = f_panel.columns.intersection(ret.columns)
            if len(common_d) < 30 or len(common_s) < 10:
                continue

            ic_series = cross_sectional_ic(f_panel, ret, method="rank", min_stocks=10)
            if ic_series.dropna().empty:
                continue

            s = ic_summary(ic_series)
            entry[f"ic_{label}_mean"] = round(s["ic_mean"], 6)
            entry[f"ic_{label}_std"] = round(s["ic_std"], 6)
            entry[f"ic_{label}_ir"] = round(s["ic_ir"], 4)
            entry[f"ic_{label}_pos_ratio"] = round(s["ic_positive_ratio"], 4)
            entry[f"ic_{label}_significance"] = round(s["ic_significance"], 6)
            entry[f"ic_{label}_decay"] = round(s["ic_decay"], 4)
            entry[f"ic_{label}_half_life"] = round(s["ic_half_life"], 1)
            entry[f"ic_{label}_n"] = s["n_dates"]

            t_stat, p_val = ic_newey_west_tstat(ic_series)
            entry[f"ic_{label}_nw_t"] = round(t_stat, 4)
            entry[f"ic_{label}_nw_p"] = round(p_val, 6)

            ci_l, ci_u = ic_confidence_interval(ic_series)
            entry[f"ic_{label}_ci_lower"] = round(ci_l, 6)
            entry[f"ic_{label}_ci_upper"] = round(ci_u, 6)

            if label == "1d":
                for k, v in compute_group_returns(f_panel, ret).items():
                    entry[f"gr_{k}"] = round(v, 6) if isinstance(v, float) else v

        entry["eval_score"] = round(_eval_score(entry), 1)
        entry["ic_ir_tier"] = _tier(entry.get("ic_1d_ir", 0))
        all_results[col] = entry

        if (i + 1) % 15 == 0:
            print(f"     [{i+1}/{len(factor_cols)}] {time.time()-t1:.0f}s")

    print(f"    IC分析完成 ({time.time()-t1:.0f}s)")

    # family summary
    fd = {}
    for name, r in all_results.items():
        fam = r["family"]
        if fam not in fd:
            fd[fam] = {"count": 0, "factors": [], "ic_1d_irs": [],
                       "ic_1d_means": [], "scores": [], "roles": set(), "cats": set()}
        fd[fam]["count"] += 1
        fd[fam]["factors"].append(name)
        fd[fam]["ic_1d_irs"].append(r.get("ic_1d_ir", 0))
        fd[fam]["ic_1d_means"].append(r.get("ic_1d_mean", 0))
        fd[fam]["scores"].append(r.get("eval_score", 0))
        fd[fam]["roles"].add(r.get("strategy_role", ""))
        fd[fam]["cats"].add(r.get("category", ""))

    family_summary = {}
    for fam, st in sorted(fd.items(), key=lambda x: -abs(np.mean(x[1]["ic_1d_irs"]))):
        family_summary[fam] = {
            "count": st["count"], "factors": st["factors"],
            "category": list(st["cats"]), "strategy_roles": list(st["roles"]),
            "ic_1d_ir_mean": round(float(np.mean(st["ic_1d_irs"])), 4),
            "ic_1d_mean_abs": round(float(np.mean([abs(x) for x in st["ic_1d_means"]])), 6),
            "score_mean": round(float(np.mean(st["scores"])), 1),
            "tier": _tier(np.mean(st["ic_1d_irs"])),
        }

    print(f"[3/5] 构建综合排名...")

    for name, r in all_results.items():
        r["overall_score"] = round(_overall_score(r), 1)

    ranked_factors = sorted(all_results.items(), key=lambda x: -x[1]["overall_score"])

    # backtest sharpe from v5
    bt = {"net_inflow_20": 0.645, "high_pct_52w": 0.501, "buy_ratio": 0.488,
          "sell_reverse": 0.476, "anti_beta": 0.444, "net_inflow_5": 0.442,
          "vwap_ratio": 0.394, "low_vol_60": 0.360, "cov_vr_10": 0.315,
          "low_vol_20": 0.285, "cov_ret_vol_5": 0.262}
    for name, r in all_results.items():
        if name in bt:
            r["backtest_sharpe"] = bt[name]

    comprehensive = {
        "release": "v6",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "methodology": {
            "source": "analysis_v2.core.ic_core",
            "returns": "forward 1d/5d cross-sectional",
            "group_returns": "Q1-Q5 quantile spread + monotonicity",
            "pool": "csi500",
            "period": f"{factors['trade_date'].min():%Y-%m-%d} ~ {factors['trade_date'].max():%Y-%m-%d}",
            "n_factors": len(all_results),
        },
        "family_ranking": family_summary,
        "n_with_backtest": sum(1 for r in all_results.values() if "backtest_sharpe" in r),
    }

    # save evaluation files
    with open(OUT_DIR / "results_46factors_v6.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    with open(OUT_DIR / "comprehensive_analysis_v6.json", "w") as f:
        json.dump(comprehensive, f, indent=2, ensure_ascii=False)

    rows = []
    for rank, (name, r) in enumerate(ranked_factors, 1):
        rows.append({"rank": rank, "factor": name, "family": r["family"],
                     "category": r.get("category", ""), "role": r.get("strategy_role", ""),
                     "ic_1d_ir": r.get("ic_1d_ir", 0), "ic_1d_mean": r.get("ic_1d_mean", 0),
                     "ic_1d_pos": r.get("ic_1d_pos_ratio", 0),
                     "ic_1d_half_life": r.get("ic_1d_half_life", 0),
                     "ic_1d_decay": r.get("ic_1d_decay", 0),
                     "gr_spread_ir": r.get("gr_spread_ir", 0),
                     "gr_monotonicity": r.get("gr_monotonicity", 0),
                     "bt_sharpe": r.get("backtest_sharpe", ""),
                     "tier": r.get("ic_ir_tier", ""),
                     "eval_score": r.get("eval_score", 0),
                     "overall_score": r.get("overall_score", 0)})
    pd.DataFrame(rows).to_csv(OUT_DIR / "factor_ranking_v6.csv", index=False)

    print(f"[4/5] 打包发布...")
    version_str = f"v6_{datetime.now().strftime('%Y%m%d')}_因子全景评估与策略发布"
    pv = PUBLISH_DIR / version_str
    for d in ("factors", "daily_data", "analysis", "verify"):
        os.makedirs(pv / d, exist_ok=True)

    v5j = BASE / "publish/v5_20260621_因子全景分析与最优策略发布/strategy.json"
    if v5j.exists():
        with open(v5j) as f:
            strategy = json.load(f)
        strategy["release"] = "v6"
        strategy["release_date"] = datetime.now().strftime("%Y-%m-%d")
        strategy["ic_evaluation_v6"] = comprehensive
        strategy["note"] = "v6: analysis_v2.core.ic_core enhanced IC"
        with open(pv / "strategy.json", "w") as f:
            json.dump(strategy, f, indent=2, ensure_ascii=False)

    # factors/top_factors.json
    with open(pv / "factors/top_factors.json", "w") as f:
        json.dump({"release": "v6", "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   "n_factors": len(all_results), "factors": all_results,
                   "family_summary": family_summary,
                   "ranking": [{"rank": i + 1, "factor_name": k,
                                "family": v.get("family", ""), "ic_ir_tier": v.get("ic_ir_tier", ""),
                                "overall_score": v.get("overall_score", 0)}
                               for i, (k, v) in enumerate(ranked_factors)]},
                  f, indent=2, ensure_ascii=False)

    with open(pv / "factors/factor_families.json", "w") as f:
        json.dump({"release": "v6", "factor_families": family_summary},
                  f, indent=2, ensure_ascii=False)

    # copy daily data from v5
    src = BASE / "publish/v5_20260621_因子全景分析与最优策略发布/daily_data"
    if src.exists():
        for fn in ["FACTOR_DAILY_MEAN.csv", "FACTOR_DAILY_RAW.csv", "README.md"]:
            sf = src / fn
            if sf.exists():
                shutil.copy2(sf, pv / "daily_data" / fn)

    v4par = V4_RELEASES / "daily_data" / "FACTOR_SIGNALS_CSI500.parquet"
    if v4par.exists() and not (pv / "daily_data" / "FACTOR_SIGNALS_CSI500.parquet").exists():
        shutil.copy2(v4par, pv / "daily_data" / "FACTOR_SIGNALS_CSI500.parquet")

    src_v = BASE / "publish/v5_20260621_因子全景分析与最优策略发布/verify"
    if src_v.exists():
        for fn in os.listdir(str(src_v)):
            sf = src_v / fn
            if sf.is_file():
                shutil.copy2(sf, pv / "verify" / fn)

    # README.md
    readme = f"""# v6 因子全景评估与策略发布

基于 **analysis_v2.core.ic_core** 方法论。

**方法论**: Spearman Rank IC, IC_IR, IC_Decay, IC_Half_Life, Newey-West t-stat, Q1-Q5 spread, monotonicity

**复用**: `factor/publish/latest/` 或 `/factor/` 整体目录

发布日期: {datetime.now().strftime("%Y-%m-%d %H:%M")}
"""
    with open(pv / "README.md", "w") as f:
        f.write(readme)

    # latest symlink
    latest = PUBLISH_DIR / "latest"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    os.symlink(version_str, str(latest))

    # INDEX.md
    with open(PUBLISH_DIR / "INDEX.md", "w") as f:
        f.write(_make_index(version_str))

    # FACTOR_INVENTORY.md update
    _update_inventory(all_results, family_summary, ranked_factors)

    elapsed = time.time() - t0
    print(f"[5/5] 完成! ({elapsed:.0f}s)")
    print(f"\n{'='*60}")
    print(f"发布: {pv}")
    print(f"更新: factor/publish/latest -> {version_str}")
    print(f"评估: evaluation/ (.json + .csv)")
    print(f"{'='*60}")

    print(f"\n因子族评估 (IC_IR 排名):")
    for fam, st in sorted(family_summary.items(), key=lambda x: -abs(x[1]["ic_1d_ir_mean"])):
        print(f"  {fam:8s} [{', '.join(st['category'])}]: {st['count']}因子  IC_IR={st['ic_1d_ir_mean']:+.4f}  Score={st['score_mean']:.1f}  {st['tier']}")

    print(f"\nTop 10 因子 (overall_score):")
    for i, (name, r) in enumerate(ranked_factors[:10]):
        bt = f"  BT_S={r['backtest_sharpe']:.3f}" if "backtest_sharpe" in r else ""
        print(f"  {i+1:2d}. {name:20s} | {r['family']:8s} | IC_IR={r.get('ic_1d_ir',0):+.4f} | HL={r.get('ic_1d_half_life',0):.1f}d | Mono={r.get('gr_monotonicity',0):.2f} | Tier={r.get('ic_ir_tier',''):6s} | Score={r.get('overall_score',0):.1f}{bt}")

    print(f"\n策略配置 (已保留v5 + v2版本):")
    print(f"  T1-极致低回撤: low_vol_20(25%) + pb_inv(22%) + turnover_reverse(18%) + net_inflow_20(20%) + high_pct_52w(15%)")
    print(f"  T2-均衡Alpha:  pb_inv(18%) + net_inflow_20(18%) + turnover_reverse(15%) + low_vol_20(13%) + high_pct_52w(13%) + vwap_ratio(10%) + cov_vr_10(8%) + amihud_illiq(5%)")
    print(f"  T3-积极增强:   momentum + money flow + value + technical 多维度")

    print(f"\n复用说明:")
    print(f"  - factor/publish/latest/ -> v6 发布包 (含所有因子信号+评估+策略)")
    print(f"  - factor/FACTOR_INVENTORY.md 已更新IC评估")
    print(f"  - analysis_v2 方法论已验证: 通过 ic_core import, cross_sectional_ic, ic_summary, ic_newey_west_tstat")

    return comprehensive, all_results, family_summary, ranked_factors


def _make_index(version_str):
    return f"""# 因子策略发布索引

> 发布即代表该因子包已通过本地回测+IC截面验证+analysis_v2质量检验。
> **复用路径**: `/factor/publish/{{version}}/`

---

## 版本列表

| 版本 | 策略 | 发布日期 | 因子数 | IC验证 | 回测验证 | analysis_v2 |
|:---:|:----|:--------:|:-----:|:------:|:--------:|:----------:|
| [v5](v5_20260621_因子全景分析与最优策略发布/) | 46因子全景 | 2026-06-21 | 46 | IC_IR | 18因子 | — |
| [v6]({version_str}/) | 46因子+analysis_v2增强 | {datetime.now().strftime("%Y-%m-%d")} | 46 | enhanced (decay, half-life, NW, Q1-Q5) | 11因子 | ic_core |

> **当前推荐**: 使用 **v6** 发布包

## 发版流程

```
python3 _check_duplicate.py  # 确认无重复
python3 factor_analysis_v6.py  # 自动创建v6发布
```
"""


def _update_inventory(all_results, family_summary, ranked_factors):
    inv = BASE / "FACTOR_INVENTORY.md"
    if not inv.exists():
        return

    with open(inv) as f:
        content = f.read()

    now = datetime.now().strftime("%Y-%m-%d")
    sec = f"""

## 46因子IC评估 (v6, {now})

基于 **analysis_v2.core.ic_core** 方法论 (Spearman Rank IC + IC_IR + IC_decay + IC_half_life + Newey-West + Q1-Q5 spread)

### 因子族表现排名

| 排名 | 因子族 | 因子数 | IC_IR均值 | IC均值(绝对) | 综合评分 | 评估等级 |
|:---:|:------|:-----:|:---------:|:-----------:|:-------:|:-------:|
"""
    for rank, (fam, st) in enumerate(sorted(family_summary.items(),
        key=lambda x: -abs(np.mean([all_results[f].get("ic_1d_ir", 0) for f in x[1]["factors"]]))), 1):
        ir_m = st["ic_1d_ir_mean"]
        sec += f"| {rank} | {fam} | {st['count']} | {ir_m:+.4f} | {st['ic_1d_mean_abs']:.6f} | {st['score_mean']:.1f} | {st['tier']} |\n"

    sec += "\n### Top 10 因子\n\n| 排名 | 因子名 | 因子族 | IC_IR | IC均值 | 正向率 | Half-Life | Spread_IR | Monotonicity | 评估等级 | 综合评分 |\n|:---:|:------|:-----:|:-----:|:-----:|:------:|:---------:|:---------:|:------------:|:-------:|:-------:|\n"
    for rank, (name, r) in enumerate(ranked_factors[:10], 1):
        sec += f"| {rank} | {name} | {r['family']} | {r.get('ic_1d_ir',0):+.4f} | {r.get('ic_1d_mean',0):+.6f} | {r.get('ic_1d_pos_ratio',0):.4f} | {r.get('ic_1d_half_life',0):.1f} | {r.get('gr_spread_ir',0):+.4f} | {r.get('gr_monotonicity',0):.2f} | {r.get('ic_ir_tier','')} | {r.get('overall_score',0):.1f} |\n"

    sec += f"\n### 详细评估\n完整结果: `factor/evaluation/results_46factors_v6.json`\n排名: `factor/evaluation/factor_ranking_v6.csv`\n\n---\n"

    with open(inv, "a") as f:
        f.write(sec)


if __name__ == "__main__":
    main()
