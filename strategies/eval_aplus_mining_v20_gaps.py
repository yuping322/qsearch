#!/usr/bin/env python3
"""A+ Factor Mining v20 — 六大空白方向挖掘 (6 Untapped Factor Directions).

覆盖:
  1. 跨算子组合: decay_linear + ts_corr + indneutralize
  2. 尾部风险/偏度峰度: ts_skew / ts_kurt
  3. 换手率结构: turnover_rate 多周期差分
  4. 估值动量: pe/pb 变化率
  5. 截面时序交叉: group_rank / group_zscore
  6. 时序动量截面化: ts_argmax / ts_argmin
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================================
# 表达式列表 (name, expression)
# =========================================================================
EXPRESSIONS = [
    # =====================================================================
    # Direction 1: 跨算子组合 — decay_linear + ts_corr + indneutralize
    # 现有因子池中 decay_linear 和 indneutralize 从未同时出现
    # =====================================================================
    ("d1_decay_corr_cv_20_5",          "rank(decay_linear(ts_corr(close, volume, 20), 5))"),
    ("d1_indneu_decay_corr_ra_10_10",  "indneutralize(decay_linear(ts_corr(returns, amount, 10), 10), industry)"),
    ("d1_decay_corr_std20_turn_10_5",  "rank(decay_linear(ts_corr(ts_std(returns, 20), turnover_rate, 10), 5))"),
    ("d1_indneu_decay_corr_ca_20_5",   "indneutralize(rank(decay_linear(ts_corr(close, amount, 20), 5)), industry)"),
    ("d1_decay_corr_rt_turn_10_10",    "rank(decay_linear(ts_corr(returns, turnover_rate, 10), 10))"),
    ("d1_indneu_decay_corr_ct_20_5",   "indneutralize(rank(decay_linear(ts_corr(close, turnover_rate, 20), 5)), industry)"),
    ("d1_decay_corr_amt_vol_10_5",     "rank(decay_linear(ts_corr(amount, volume, 10), 5))"),

    # =====================================================================
    # Direction 2: 尾部风险 / skew-kurt 方向
    # 学术上有负偏度溢价（左尾风险补偿），因子池中几乎空白
    # =====================================================================
    ("d2_neg_skew_ret_60",             "rank(negate(ts_skew(returns, 60)))"),
    ("d2_kurt_ret_20",                 "rank(ts_kurt(returns, 20))"),
    ("d2_skew_volume_20",              "rank(ts_skew(volume, 20))"),
    ("d2_indneu_neg_skew_ret_40",      "indneutralize(rank(negate(ts_skew(returns, 40))), industry)"),
    ("d2_std_ret_60",                  "rank(ts_std(returns, 60))"),
    ("d2_zscore_ret_20",               "rank(ts_zscore(returns, 20))"),
    ("d2_av_diff_ret_20",              "rank(ts_av_diff(returns, 20))"),
    ("d2_neg_kurt_ret_60",             "rank(negate(ts_kurt(returns, 60)))"),

    # =====================================================================
    # Direction 3: 换手率结构 — turnover_rate 多周期差分
    # amount/volume 大量使用，但 turnover_rate 几乎没被挖过
    # =====================================================================
    ("d3_delta_turn_20",               "rank(ts_delta(turnover_rate, 20))"),
    ("d3_neg_corr_ret_dturn5_10",      "rank(negate(ts_corr(returns, ts_delta(turnover_rate, 5), 10)))"),
    ("d3_std_turn_10",                 "rank(ts_std(turnover_rate, 10))"),
    ("d3_indneu_neg_decay_turn_10",    "indneutralize(rank(negate(ts_decay_linear(turnover_rate, 10))), industry)"),
    ("d3_delta_turn_5",                "rank(ts_delta(turnover_rate, 5))"),
    ("d3_zscore_turn_20",              "rank(ts_zscore(turnover_rate, 20))"),
    ("d3_neg_corr_ret_turn_10",        "rank(negate(ts_corr(returns, turnover_rate, 10)))"),
    ("d3_indneu_decay_turn_20",        "indneutralize(rank(negate(ts_decay_linear(turnover_rate, 20))), industry)"),

    # =====================================================================
    # Direction 4: 估值动量 — pe/pb 变化率而非截面绝对值
    # value 族 13 个簇全是 rank(pb)/rank(pe) 等静态值
    # =====================================================================
    ("d4_neg_delta_pe_60",             "rank(negate(ts_delta(pe, 60)))"),
    ("d4_corr_delta_pe_eps_20_10",     "rank(ts_corr(ts_delta(pe, 20), ts_delta(eps, 20), 10))"),
    ("d4_delta_pb_20_r_mean_60",       "rank(ts_delta(pb, 20) / ts_mean(pb, 60))"),
    ("d4_indneu_neg_delta_pe_20",      "indneutralize(rank(negate(ts_delta(pe, 20))), industry)"),
    ("d4_neg_delta_pb_60",             "rank(negate(ts_delta(pb, 60)))"),
    ("d4_corr_delta_pb_roe_20_10",     "rank(ts_corr(ts_delta(pb, 20), ts_delta(roe, 20), 10))"),
    ("d4_delta_pe_20_r_mean_60",       "rank(ts_delta(pe, 20) / ts_mean(pe, 60))"),
    ("d4_indneu_neg_delta_pb_40",      "indneutralize(rank(negate(ts_delta(pb, 40))), industry)"),

    # =====================================================================
    # Direction 5: 截面时序交叉 — group_rank / group_zscore
    # operators.py 中已有但无人使用（现有仅来自外源因子）
    # =====================================================================
    ("d5_grp_rank_std_ret_20_ind",     "group_rank(ts_std(returns, 20), industry)"),
    ("d5_grp_zscore_d_amt_10_ind",     "group_zscore(ts_delta(amount, 10), industry)"),
    ("d5_grp_rank_corr_ca_20_sec",     "group_rank(ts_corr(close, amount, 20), sector)"),
    ("d5_grp_zscore_d_turn_10_ind",    "group_zscore(ts_delta(turnover_rate, 10), industry)"),
    ("d5_grp_rank_neg_ret_mom_ind",    "group_rank(negate(ts_delta(close, 20)), industry)"),
    ("d5_grp_zscore_neg_pe_ind",       "group_zscore(negate(pe), industry)"),
    ("d5_grp_rank_decay_corr_sec",     "group_rank(decay_linear(ts_corr(close, volume, 20), 5), sector)"),
    ("d5_grp_zscore_neg_pb_ind",       "group_zscore(negate(pb), industry)"),

    # =====================================================================
    # Direction 6: 时序动量截面化 — ts_argmax / ts_argmin
    # 新高/新低有持续的截面预测能力，因子池中几乎没有
    # =====================================================================
    ("d6_argmax_close_60",             "rank(ts_argmax(close, 60))"),
    ("d6_argmin_close_60",             "rank(ts_argmin(close, 60))"),
    ("d6_argmax_d_close_20_10",        "rank(ts_argmax(ts_delta(close, 20), 10))"),
    ("d6_argmax_v_sub_argmin_v_20",    "rank(ts_argmax(volume, 20) - ts_argmin(volume, 20))"),
    ("d6_argmax_ret_60",               "rank(ts_argmax(returns, 60))"),
    ("d6_argmin_ret_60",               "rank(ts_argmin(returns, 60))"),
    ("d6_argmax_d_amt_20_10",          "rank(ts_argmax(ts_delta(amount, 20), 10))"),
    ("d6_argmax_close_120",            "rank(ts_argmax(close, 120))"),
    ("d6_argmin_vol_60",               "rank(ts_argmin(volume, 60))"),
    ("d6_argmax_ret_sub_amin_ret_40",  "rank(ts_argmax(returns, 40) - ts_argmin(returns, 40))"),
    ("d6_argmax_vol_20",               "rank(ts_argmax(volume, 20))"),
    ("d6_argmin_close_120",            "rank(ts_argmin(close, 120))"),
]


def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{'='*65}")
    print(f"  V20 六大空白方向挖掘 — {pool} h={horizon}")
    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output_results.append({
            "name": names[i], "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        })
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v20_gaps_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pool": pool, "horizon": horizon,
            "n_factors": len(output_results), "results": output_results
        }, f, indent=2, ensure_ascii=False)

    # =====================================================================
    # 报告部分：按方向分组展示
    # =====================================================================
    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    full_pass = sum(1 for d in output_results if d["metric_path"] in ("full", "ic_approx") and abs(d["rank_ic"]) >= 0.02)
    strong = sum(1 for d in output_results if d["metric_path"] in ("full", "ic_approx") and abs(d["rank_ic"]) >= 0.10)
    tier1 = sum(1 for d in output_results if d["metric_path"] in ("full", "ic_approx") and abs(d["rank_ic"]) >= 0.15)
    print(f"\n  整体概况: |IC|>=0.02: {full_pass}  |IC|>=0.10: {strong}  |IC|>=0.15: {tier1}  "
          f"(mock: {sum(1 for d in output_results if d['metric_path']=='mock')})")

    # 按方向分组
    dirs = {
        "D1-跨算子组合": [d for d in output_results if d["name"].startswith("d1_")],
        "D2-偏度峰度": [d for d in output_results if d["name"].startswith("d2_")],
        "D3-换手率结构": [d for d in output_results if d["name"].startswith("d3_")],
        "D4-估值动量": [d for d in output_results if d["name"].startswith("d4_")],
        "D5-截面时序交叉": [d for d in output_results if d["name"].startswith("d5_")],
        "D6-时序动量": [d for d in output_results if d["name"].startswith("d6_")],
    }
    for dname, factors in dirs.items():
        valid = [d for d in factors if d["metric_path"] in ("full", "ic_approx")]
        if not valid:
            print(f"\n  [{dname}] 全部为 mock（可能算子不受支持）")
            continue
        valid.sort(key=lambda r: -abs(r["rank_ic"]))
        top_ic = max(abs(d["rank_ic"]) for d in valid)
        print(f"\n  [{dname}] 有效 {len(valid)}/{len(factors)}  |IC|_max={top_ic:.4f}")
        for d in valid[:5]:
            print(f"    {d['name'][:30]:<30s} IC={d['rank_ic']:+.4f} IR={d['ic_ir']:+.3f} S={d['sharpe']:+.3f}")

    # 输出 Top 15 全量排序
    print(f"\n  {'='*65}")
    print(f"  Top 15 因子 (全量):")
    for i, d in enumerate(output_results[:15]):
        print(f"  {i+1:2d}. {d['name'][:30]:<30s} IC={d['rank_ic']:+.4f} IR={d['ic_ir']:+.3f} S={d['sharpe']:+.3f} [{d['metric_path']}]")

    print(f"\n  已保存: {out_path}")
    return output_results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--pool2", default=None)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_pool(args.pool, args.horizon, args.workers)
    if args.pool2:
        run_pool(args.pool2, args.horizon, args.workers)

if __name__ == "__main__":
    main()
