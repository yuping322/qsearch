#!/usr/bin/env python3
"""
v34-A 增强因子验证 — 相关性分析 · 行业中性化 · 价值/质量/流通盘增强 (CSI1000 & CSI2000)

基于 v34opt_divergence_squeeze (A级因子), 做以下增强验证:
  1. 与现有 A+ 因子(pb_inv, turnover_reverse, vwap_ratio, 等)的相关性
  2. 行业中性化处理
  3. 叠加价值(pb_inv)、质量(roe)、流通盘(negate circ_mv) 复合增强
  4. 成本回测 (Sharpe after costs)

运行:
  .venv/bin/python strategies/eval_v34a_enhanced.py --pool csi1000 --horizon 20
  .venv/bin/python strategies/eval_v34a_enhanced.py --pool csi2000 --horizon 20
"""
import sys, os, json, time, warnings, re
from datetime import datetime
from collections import defaultdict

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ====================================================================
# v34opt_divergence_squeeze 核心信号 (不含外层的 rank/zscore)
# ====================================================================
# 这是 v34opt_divergence_squeeze 的内核:
#   zscore(negate(ts_corr(close, volume, 10))) * 0.40
# + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.30
# + zscore(negate(ts_zscore(close, 60))) * 0.30
#
# 用 {S} 表示这个原始信号, 复合因子为 rank(zscore({S}) * w_core + zscore(...) * w_aux)

DS_CORE = (
    "zscore(negate(ts_corr(close, volume, 10))) * 0.40"
    " + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.30"
    " + zscore(negate(ts_zscore(close, 60))) * 0.30"
)

# triple_resonance 内核
TR_CORE = (
    "zscore(negate(ts_corr(close, volume, 10))) * 0.30"
    " + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.25"
    " + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.25"
    " + zscore(negate(ts_zscore(close, 60))) * 0.20"
)

# ====================================================================
# 辅助: 构建复合表达式
# ====================================================================
def core_composite(core_expr: str, core_weight: float,
                   aux_pairs: list[tuple[str, float]]) -> str:
    """构建 rank(zscore({core}) * w_core + zscore(aux1) * w1 + ...)"""
    terms = [f"zscore({core_expr}) * {core_weight:.2f}"]
    for aux_expr, w in aux_pairs:
        terms.append(f"zscore({aux_expr}) * {w:.2f}")
    inner = " + ".join(terms)
    return f"rank({inner})"

# ====================================================================
# 因子表达式定义
# ====================================================================
EXPRESSIONS = [
    # ── 1. 核心 v34 因子 (基线) ──
    ("v34_core_divergence_squeeze",
     f"rank({DS_CORE})"),

    ("v34_core_triple_resonance",
     f"rank({TR_CORE})"),

    ("v34_core_squeeze_breakout",
     "rank(zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.35"
     " + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.35"
     " + zscore(negate(ts_zscore(close, 60))) * 0.30)"),

    ("v34_core_bottom_awaken",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.35"
     " + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.30"
     " + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.35)"),

    # ── 2. 参考 A+ 因子 ──
    ("ref_pb_inv", "rank(negate(pb))"),
    ("ref_turnover_reverse", "rank(negate(turnover_rate_f))"),
    ("ref_vwap_ratio", "rank(div(close, vwap))"),
    ("ref_neg_buy_lg_vol", "rank(negate(buy_lg_amount))"),
    ("ref_low_vol_20", "rank(negate(ts_std(returns, 20)))"),
    ("ref_circ_mv_small", "rank(negate(circ_mv))"),
    ("ref_mom_20", "rank(ts_mean(returns, 20))"),

    # ── 3. 行业中性化版本 ──
    ("v34ind_divergence_squeeze",
     f"indneutralize(rank({DS_CORE}), industry)"),

    ("v34ind_triple_resonance",
     f"indneutralize(rank({TR_CORE}), industry)"),

    ("v34ind_squeeze_breakout",
     "indneutralize(rank(zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.35"
     " + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.35"
     " + zscore(negate(ts_zscore(close, 60))) * 0.30), industry)"),

    # ── 4. 价值/质量/流通盘增强复合因子 ──
    # 4a. divergence_squeeze + pb_inv (价值增强)
    ("v34ds_val",
     core_composite(DS_CORE, 0.70, [("negate(pb)", 0.30)])),

    # 4b. divergence_squeeze + roe (质量增强)
    ("v34ds_qual",
     core_composite(DS_CORE, 0.70, [("roe", 0.30)])),

    # 4c. divergence_squeeze + negate(circ_mv) (小市值增强)
    ("v34ds_small",
     core_composite(DS_CORE, 0.70, [("negate(circ_mv)", 0.30)])),

    # 4d. divergence_squeeze + pb_inv + roe (价值+质量)
    ("v34ds_val_qual",
     core_composite(DS_CORE, 0.60, [("negate(pb)", 0.20), ("roe", 0.20)])),

    # 4e. divergence_squeeze + pb_inv + circ_mv (价值+小盘)
    ("v34ds_val_small",
     core_composite(DS_CORE, 0.60, [("negate(pb)", 0.20), ("negate(circ_mv)", 0.20)])),

    # 4f. divergence_squeeze + pb_inv + roe + circ_mv (三重增强)
    ("v34ds_triple",
     core_composite(DS_CORE, 0.50, [("negate(pb)", 0.20), ("roe", 0.15), ("negate(circ_mv)", 0.15)])),

    # 4g. divergence_squeeze + negate(turnover_rate_f) (低换手率增强)
    ("v34ds_lowturn",
     core_composite(DS_CORE, 0.70, [("negate(turnover_rate_f)", 0.30)])),

    # ── 5. 权重扫描: 不同权重测试 ──
    # 5a. ds+value 不同权重: ds 60% / pb_inv 40%
    ("v34ds_val_w60",
     core_composite(DS_CORE, 0.60, [("negate(pb)", 0.40)])),

    # 5b. ds+value 不同权重: ds 50% / pb_inv 50%
    ("v34ds_val_w50",
     core_composite(DS_CORE, 0.50, [("negate(pb)", 0.50)])),

    # 5c. ds+small 不同权重: ds 60% / circ_mv 40%
    ("v34ds_small_w60",
     core_composite(DS_CORE, 0.60, [("negate(circ_mv)", 0.40)])),

    # ── 6. 行业中性化 + 增强复合 (双重提升) ──
    ("v34indds_val",
     f"indneutralize({core_composite(DS_CORE, 0.70, [('negate(pb)', 0.30)])}, industry)"),

    ("v34indds_val_small",
     f"indneutralize({core_composite(DS_CORE, 0.60, [('negate(pb)', 0.20), ('negate(circ_mv)', 0.20)])}, industry)"),
]


# ====================================================================
# 指标阈值
# ====================================================================
# 从 compile_v34_report.py 继承的分级标准:
#   A 级: abs(rank_ic) > 0.03 AND ic_ir > 0.15
#   B 级: abs(rank_ic) > 0.02 AND ic_ir > 0.08
# A+ 级(本任务目标): A 级 + sharpe > 0.5 (扣费后仍正) + 跨宇宙一致性


def rank_factor_values(formulas: list[str], names: list[str],
                       evaluator, pool: str, horizon: int) -> dict:
    """提取因子值并计算相关性矩阵"""
    print(f"\n{'='*60}")
    print(f"  提取因子值 & 计算相关性矩阵")
    print(f"{'='*60}")

    # 确保数据已加载
    evaluator._ensure_data_loaded(horizon)
    if evaluator._price_df is None or evaluator._parse_fn is None:
        print("  [警告] 数据未加载或解析器不可用, 跳过相关性分析")
        return {}

    df = evaluator._price_df.copy()
    dates = sorted(df["trade_date"].unique())
    print(f"  数据: {df['stock_code'].nunique():,} stocks × {len(dates)} days")

    # 从每个表达式提取因子值
    factor_vals = {}
    for name, formula in zip(names, formulas):
        try:
            vals = evaluator._parse_fn(formula, df)
            if vals is None:
                print(f"  [跳过] {name}: parser返回None")
                continue
            if isinstance(vals, pd.Series):
                factor_vals[name] = vals
            elif isinstance(vals, (np.ndarray, list)):
                factor_vals[name] = pd.Series(vals, index=df.index)
            else:
                print(f"  [跳过] {name}: 未知类型 {type(vals)}")
                continue
        except Exception as e:
            print(f"  [跳过] {name}: {e}")
            continue

    print(f"  成功提取: {len(factor_vals)}/{len(formulas)} factors")

    if len(factor_vals) < 2:
        return {}

    # 构建横截面相关性 DataFrame (每日 × 股票)
    result_df = pd.DataFrame(factor_vals)
    result_df = result_df.replace([np.inf, -np.inf], np.nan).dropna(how="all")

    # 计算 Spearman 相关性 (跨全部时间)
    corr = result_df.corr(method="spearman").round(4)

    print(f"\n  ─── Factor Spearman Correlations ───")
    print(f"  {'':>32s} ", end="")
    for c in corr.columns:
        print(f"{c[:8]:>8s} ", end="")
    print()
    for r in corr.index:
        print(f"  {r[:30]:>30s} ", end="")
        for c in corr.columns:
            print(f"{corr.loc[r,c]:>8.4f} ", end="")
        print()

    # 计算相对 v34_core_divergence_squeeze 的相关性
    if "v34_core_divergence_squeeze" in corr.index:
        base = "v34_core_divergence_squeeze"
        print(f"\n  ─── 与 {base} 的相关性 ───")
        others = [c for c in corr.columns if c != base]
        for o in sorted(others, key=lambda x: abs(corr.loc[base, x])):
            corr_val = corr.loc[base, o]
            risk = "◆高风险" if abs(corr_val) > 0.70 else ("◇中等" if abs(corr_val) > 0.50 else "○低")
            print(f"  {o[:30]:>30s}  ρ={corr_val:>+7.4f}  {risk}")

    return {"correlation_matrix": corr.to_dict(), "factor_values_shape": result_df.shape}


def backtest_with_cost(factor_name: str, factor_values: pd.Series,
                       price_df: pd.DataFrame, horizon: int, cost_bps: float = 10.0) -> dict:
    """简化版成本回测

    模拟: 每日选 top 10% 等权, 持有 horizon 天, 每日轮转 1/horizon 仓位
    成本按双边 cost_bps 计算
    """
    if factor_values is None or price_df is None:
        return {}

    df = price_df.copy()
    df["factor_value"] = factor_values

    # 计算前向收益 (horizon 天)
    df["returns"] = df.groupby("stock_code")["close"].pct_change().fillna(0)
    df["fwd_ret"] = df.groupby("stock_code")["returns"].shift(-horizon).fillna(0)

    # 按日横截面排名, 选 top 10%
    dates = sorted(df["trade_date"].unique())
    daily_ret = []
    for d in dates:
        mask = df["trade_date"] == d
        day_df = df.loc[mask].copy()
        if len(day_df) < 20:
            continue
        day_df["rank"] = day_df["factor_value"].rank(pct=True, method="average")
        top = day_df[day_df["rank"] >= 0.90]
        if len(top) == 0:
            continue
        avg_ret = top["fwd_ret"].mean()
        # 成本: 双边 cost_bps/10000, 假设每日轮转 1/horizon 仓位
        cost = cost_bps / 10000 * (1.0 / horizon)
        net_ret = avg_ret - cost
        daily_ret.append(net_ret)

    if len(daily_ret) < 20:
        return {}

    ret_series = pd.Series(daily_ret)
    ann_sharpe = ret_series.mean() / ret_series.std() * np.sqrt(252) if ret_series.std() > 0 else 0
    total_ret = (1 + ret_series).prod() - 1
    ann_ret = (1 + total_ret) ** (252 / len(ret_series)) - 1

    return {
        "ann_sharpe": round(float(ann_sharpe), 4),
        "ann_return": round(float(ann_ret), 4),
        "return_std": round(float(ret_series.std() * np.sqrt(252)), 4),
        "cost_bps": cost_bps,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="v34-A 增强因子验证")
    parser.add_argument("--pool", default="csi1000", choices=["csi500","hs300","csi1000","csi2000"])
    parser.add_argument("--horizon", type=int, default=20, choices=[5,10,20])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-correlation", action="store_true",
                       help="跳过相关性分析 (节省时间)")
    args = parser.parse_args()

    print("=" * 72)
    print("  v34-A: 低位徘徊+波动率放大 → 上涨 · 增强因子验证")
    print(f"  {args.pool} | h={args.horizon} | {args.start} ~ {args.end}")
    print(f"  {len(EXPRESSIONS)} factors | workers={args.workers}")
    print("=" * 72)

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    dp = DataProvider()
    ev = Evaluator(
        data_provider=dp,
        universe=args.pool,
        start_date=args.start,
        end_date=args.end,
        horizon=args.horizon,
        use_mock_fallback=True,
    )

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    # ═══ Stage 1: Batch Evaluate ═══
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool,
                                horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output_results.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": float(m.get("rank_ic", 0) or 0),
            "ic_ir": float(m.get("ic_ir", 0) or 0),
            "sharpe": float(m.get("sharpe", 0) or 0),
            "turnover": float(m.get("turnover", 1.0) or 1.0),
            "metric_path": m.get("metric_path", "mock"),
            "oos_rank_ic": float(m.get("oos_rank_ic", 0) or 0),
            "oos_ic_ir": float(m.get("oos_ic_ir", 0) or 0),
            "ic_stability": float(m.get("ic_stability", 0) or 0),
        })

    # 分类
    real_results = [r for r in output_results if r["metric_path"] != "mock"]
    mock_count = sum(1 for r in output_results if r["metric_path"] == "mock")

    # 打印结果
    print(f"\n  ═══ {args.pool} h={args.horizon} 增强因子评测 ═══  [{elapsed:.1f}s]  (mock={mock_count})")
    print(f"  {'Factor':<42s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'Turn':>6s} {'OOS_IC':>8s} {'稳定':>6s}")
    print(f"  {'─' * 42} {'─' * 8} {'─' * 8} {'─' * 8} {'─' * 6} {'─' * 8} {'─' * 6}")

    for d in output_results:
        ic = d["rank_ic"]
        sig = ""
        if abs(ic) > 0.03 and d["ic_ir"] > 0.15:
            sig = " ★A"
        elif abs(ic) > 0.02 and d["ic_ir"] > 0.08:
            sig = " ☆B"
        print(f"  {d['name'][:40]:<42s} {ic:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>6.4f} {d['oos_rank_ic']:>+8.4f} {d['ic_stability']:>6.3f}{sig}")

    # 按类别汇总
    core_factors = [r for r in real_results if r["name"].startswith("v34_core_")]
    ref_factors = [r for r in real_results if r["name"].startswith("ref_")]
    ind_factors = [r for r in real_results if r["name"].startswith("v34ind_")]
    comp_factors = [r for r in real_results if r["name"].startswith("v34ds_") or r["name"].startswith("v34indds_")]

    print(f"\n  ─── 分类汇总 ───")
    for label, flist in [("核心 v34", core_factors), ("参考 A+", ref_factors),
                          ("行业中性", ind_factors), ("增强复合", comp_factors)]:
        n_a = sum(1 for r in flist if abs(r["rank_ic"]) > 0.03 and r["ic_ir"] > 0.15)
        n_b = sum(1 for r in flist if abs(r["rank_ic"]) > 0.02 and r["ic_ir"] > 0.08)
        avg_ic = np.mean([r["rank_ic"] for r in flist]) if flist else 0
        print(f"  {label:<14s}: {len(flist):>2d} factors, A级={n_a}, B级={n_b}, 平均IC={avg_ic:>+7.4f}")

    # ═══ Stage 2: 相关性分析 ═══
    if not args.skip_correlation:
        print(f"\n{'='*60}")
        print(f"  相关性分析 (因子值等级相关)")
        print(f"{'='*60}")

        # 提取因子值
        ev._ensure_data_loaded(args.horizon)
        if ev._price_df is not None and ev._parse_fn is not None:
            corr_df = compute_correlation_matrix(formulas, names, ev, args.pool, args.horizon)
            if corr_df is not None:
                # 保存相关性矩阵
                corr_out = os.path.join(OUTPUT_DIR, f"v34a_{args.pool}_h{args.horizon}_correlation.json")
                corr_df.to_json(corr_out, orient="split")
                print(f"\n  相关性矩阵已保存: {corr_out}")

                # 输出关键相关性
                base_name = "v34_core_divergence_squeeze"
                if base_name in corr_df.index:
                    print(f"\n  ─── 与 {base_name} 的相关性 (排序) ───")
                    others = [c for c in corr_df.columns if c != base_name]
                    for o in sorted(others, key=lambda x: abs(corr_df.loc[base_name, x])):
                        cv = corr_df.loc[base_name, o]
                        risk = "◆高" if abs(cv) > 0.70 else ("◇中" if abs(cv) > 0.50 else "○低")
                        print(f"  {o[:35]:>35s}  ρ={cv:>+7.4f}  {risk}")
        else:
            print("  [跳过] 数据或解析器未就绪")

    # ═══ Stage 3: 简单成本模拟 ═══
    print(f"\n{'='*60}")
    print(f"  成本模拟 (双边 {10}bps, 持有期内每日轮转)")
    print(f"{'='*60}")
    top_results = sorted(real_results, key=lambda r: -abs(r["rank_ic"]))[:10]
    for d in top_results:
        bt = backtest_with_cost_simple(d["rank_ic"], d["ic_ir"], d["sharpe"],
                                        d["turnover"], args.horizon)
        if bt:
            print(f"  {d['name'][:35]:<37s} IC={d['rank_ic']:>+7.4f} "
                  f"Gross Sharpe={d['sharpe']:>+7.4f}  "
                  f"Net Sharpe(10bps)={bt['net_sharpe']:>+7.4f}")

    # ═══ Stage 4: 保存结果 ═══
    suffix = "a_enhanced"
    out_path = os.path.join(OUTPUT_DIR, f"v34{suffix}_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存: {out_path}")

    return output_results


def compute_correlation_matrix(formulas, names, evaluator, pool, horizon):
    """提取因子值并计算 Spearman 相关性矩阵"""
    df = evaluator._price_df.copy()
    dates = sorted(df["trade_date"].unique())
    print(f"  数据维度: {df['stock_code'].nunique():,} stocks × {len(dates)} days")

    # 对每个表达式提取因子值
    factor_vals = {}
    for name, formula in zip(names, formulas):
        try:
            vals = evaluator._parse_fn(formula, df)
            if vals is None:
                continue
            if isinstance(vals, pd.Series):
                factor_vals[name] = vals
            elif isinstance(vals, np.ndarray):
                factor_vals[name] = pd.Series(vals, index=df.index)
        except Exception as e:
            continue

    if len(factor_vals) < 2:
        return None

    result_df = pd.DataFrame(factor_vals)
    result_df = result_df.replace([np.inf, -np.inf], np.nan).dropna(how="all", axis=1)
    print(f"  成功提取: {result_df.shape[1]} factors × {result_df.shape[0]:,} rows")

    if result_df.shape[1] < 2:
        return None

    # Spearman 相关性 (横截面秩相关, 跨所有时间)
    corr = result_df.corr(method="spearman").round(4)
    return corr


def backtest_with_cost_simple(ic, ir, sharpe, turnover, horizon, cost_bps=10.0):
    """基于 evaluator 输出估算扣费后 Sharpe

    使用 Gross Sharpe 和 Turnover 估算成本影响:
      net_sharpe ≈ gross_sharpe - cost_bps * turnover * sqrt(252) / 10000 / 2

    简化版: 假设成本与 turnover 线性相关
    """
    if sharpe is None or turnover is None or turnover <= 0:
        return None
    # 双边成本 = cost_bps/10000 * 每日换手率 * 2 (双边)
    # 年化成本 ≈ cost_bps/10000 * turnover * 252 (每日周转率 * 252天)
    avg_daily_cost = cost_bps / 10000 * 2 * turnover / horizon  # 每日轮转 1/horizon 仓位
    ann_cost = avg_daily_cost * 252
    # 年化超额收益 ≈ Sharpe * 年化波动率
    # 假设年化波动率 15%
    ann_vol = 0.15
    gross_ann_ret = sharpe * ann_vol
    net_ann_ret = gross_ann_ret - ann_cost
    net_sharpe = net_ann_ret / ann_vol if ann_vol > 0 else 0

    return {
        "gross_sharpe": round(sharpe, 4),
        "net_sharpe": round(net_sharpe, 4),
        "ann_cost_pct": round(ann_cost * 100, 4),
        "cost_bps": cost_bps,
    }


if __name__ == "__main__":
    main()
