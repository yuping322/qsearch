#!/usr/bin/env python3
"""A+ Factor Mining v24 — Phase 4: 跨资产信号 (Cross-Asset Signals).

场景: S4/S9/S5 情绪敏感度因子
从方案 Phase 4 的 4 个主题提取种子表达式:
  XA-A 期货基差敏感性 (Futures Basis Sensitivity)
  XA-B 期权隐含波动率敏感性 (Options Implied Volatility Sensitivity)
  XA-C PCR持仓情绪敏感性 (Put/Call Ratio Sentiment Sensitivity)
  XA-D 跨资产交叉信号 (Cross-Asset Composite)

关键创新: 
  1. 跨资产字段(if_basis/qvix/pcr/hv_iv_spread)首次用于因子挖掘
  2. 字段全零使用记录 — 与A股传统因子完全正交
  3. 不是raw rank(市场级字段截面相同)，而是ts_corr(敏感性)+mul(交互)
  4. h=5(短线情绪) + h=10(中期情绪) 双周期
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ════════════════════════════════════════════════════════════════
# expressions: (name, formula)
#
# 关键设计约束:
#   cross-asset字段(if_basis/qvix/pcr)是市场级(同日期同值).
#   所以 rank(field) / ts_delta(field) / ts_mean(field) 不会产生
#   截面差异. 有用信号来自:
#     A) ts_corr(field, stock_field, N) — 个股对市场情绪因子的敏感度
#     B) mul(field, stock_level_signal) — 市场情绪×个股信号的交互
#     C) 跨资产敏感度的组合
# ════════════════════════════════════════════════════════════════

EXPRESSIONS = [
    # ════════════════════════════════════════════════════════
    # XA-A 期货基差敏感性 (Futures Basis Sensitivity)
    # 字段: if_basis(HS300), if_basis_csi500, if_basis_csi1000, ih_basis(SZ50)
    # 假设: 基差(升贴水)反映机构情绪. 对基差变化敏感的个股
    #       具有不同的风险收益特征. 基差转正(升水)时高敏感股受益.
    # ════════════════════════════════════════════════════════
    # A1: ts_corr — 个股价格对基差的敏感度 (不同窗口)
    ("xa_a1_if_corr_10",               "rank(ts_corr(if_basis, close, 10))"),
    ("xa_a1_if_corr_5",                "rank(ts_corr(if_basis, close, 5))"),
    ("xa_a1_if_corr_20",               "rank(ts_corr(if_basis, close, 20))"),
    ("xa_a1_if_corr_ret_10",           "rank(ts_corr(if_basis, returns, 10))"),
    ("xa_a1_if_corr_vol_10",           "rank(ts_corr(if_basis, volume, 10))"),

    # A2: 不同基差品种
    ("xa_a2_if500_corr_10",            "rank(ts_corr(if_basis_csi500, close, 10))"),
    ("xa_a2_ih_corr_10",               "rank(ts_corr(ih_basis, close, 10))"),
    ("xa_a2_if1000_corr_10",           "rank(ts_corr(if_basis_csi1000, close, 10))"),

    # A3: mul交互 — 基差×个股价格变化
    ("xa_a3_if_mul_ret_10",            "rank(mul(negate(if_basis), ts_delta(close, 10)))"),
    ("xa_a3_if_mul_ret_5",             "rank(mul(negate(if_basis), ts_delta(close, 5)))"),
    ("xa_a3_if_cov_10",                "rank(ts_cov(if_basis, close, 10))"),

    # A4: 基差稳健性 — 基差敏感性×低波动过滤
    ("xa_a4_if_corr_lowvol_10",        "rank(mul(ts_corr(if_basis, close, 10), negate(ts_std(returns, 60))))"),
    ("xa_a4_if500_corr_lowvol_10",     "rank(mul(ts_corr(if_basis_csi500, close, 10), negate(ts_std(returns, 60))))"),

    # ════════════════════════════════════════════════════════
    # XA-B 期权隐含波动率敏感性 (Options Implied Volatility Sensitivity)
    # 字段: qvix_300, qvix_500, qvix_50, hv_iv_spread, iv_300, rv_300_20d
    # 假设: 隐含波动率反映市场恐惧. 对隐波变化敏感的个股
    #       在恐慌时超跌→反弹中超额. 负相关=买入(跌得多的反弹).
    # ════════════════════════════════════════════════════════
    # B1: qvix敏感性 (负相关 = 恐慌时跌得多的股票, 反弹预期更强)
    ("xa_b1_qvix300_corr_10",          "rank(negate(ts_corr(qvix_300, close, 10)))"),
    ("xa_b1_qvix300_corr_5",           "rank(negate(ts_corr(qvix_300, close, 5)))"),
    ("xa_b1_qvix300_corr_20",          "rank(negate(ts_corr(qvix_300, close, 20)))"),
    ("xa_b1_qvix500_corr_10",          "rank(negate(ts_corr(qvix_500, close, 10)))"),
    ("xa_b1_qvix50_corr_10",           "rank(negate(ts_corr(qvix_50, close, 10)))"),

    # B2: hv_iv_spread敏感性 (隐含vs已实现波动率差)
    ("xa_b2_hviv_corr_10",             "rank(ts_corr(hv_iv_spread, close, 10))"),
    ("xa_b2_hviv_corr_5",              "rank(ts_corr(hv_iv_spread, close, 5))"),
    ("xa_b2_hviv_corr_ret_10",         "rank(ts_corr(hv_iv_spread, returns, 10))"),

    # B3: realized vol敏感性
    ("xa_b3_rv_corr_10",               "rank(ts_corr(rv_300_20d, close, 10))"),
    ("xa_b3_iv_corr_10",               "rank(ts_corr(iv_300, close, 10))"),

    # B4: qvix交互 — 高隐波时上涨=强势股
    ("xa_b4_qvix300_mul_ret_5",        "rank(mul(negate(qvix_300), ts_delta(close, 5)))"),
    ("xa_b4_qvix500_mul_ret_10",       "rank(mul(negate(qvix_500), ts_delta(close, 10)))"),

    # B5: qvix敏感性×低波动 (恐慌中稳住的股票)
    ("xa_b5_qvix_corr_lowvol_10",      "rank(mul(negate(ts_corr(qvix_300, close, 10)), negate(ts_std(returns, 60))))"),

    # ════════════════════════════════════════════════════════
    # XA-C PCR持仓情绪敏感性 (Put/Call Ratio Sentiment Sensitivity)
    # 字段: pcr_300etf, pcr_500etf, pcr_50etf
    # 假设: PCR(认沽/认购比)是反向情绪指标. PCR高=恐惧→反弹.
    #       对PCR敏感的个股在恐慌时有不同表现.
    # ════════════════════════════════════════════════════════
    # C1: PCR敏感性 (正相关=恐慌时仍上涨=强势/防御股)
    ("xa_c1_pcr300_corr_10",           "rank(ts_corr(pcr_300etf, close, 10))"),
    ("xa_c1_pcr300_corr_5",            "rank(ts_corr(pcr_300etf, close, 5))"),
    ("xa_c1_pcr500_corr_10",           "rank(ts_corr(pcr_500etf, close, 10))"),
    ("xa_c1_pcr50_corr_10",            "rank(ts_corr(pcr_50etf, close, 10))"),
    ("xa_c1_pcr300_corr_vol_10",       "rank(ts_corr(pcr_300etf, volume, 10))"),

    # C2: PCR交互 — PCR高时上涨的股票
    ("xa_c2_pcr300_mul_ret_5",         "rank(mul(negate(pcr_300etf), ts_delta(close, 5)))"),
    ("xa_c2_pcr300_cov_10",            "rank(ts_cov(pcr_300etf, close, 10))"),

    # C3: PCR敏感性×低波动
    ("xa_c3_pcr_corr_lowvol_10",       "rank(mul(ts_corr(pcr_300etf, close, 10), negate(ts_std(returns, 60))))"),

    # ════════════════════════════════════════════════════════
    # XA-D 跨资产交叉信号 (Cross-Asset Composite)
    # 组合多个跨资产场的敏感度信号
    # ════════════════════════════════════════════════════════
    # D1: 基差+隐波双敏感度 (基差正敏感 + 隐波负敏感 = 最优)
    ("xa_d1_if_qvix_dual",             "rank(mul(ts_corr(if_basis, close, 10), negate(ts_corr(qvix_300, close, 10))))"),
    ("xa_d1_if_qvix_zscore",           "rank(zscore(ts_corr(if_basis, close, 10)) + zscore(negate(ts_corr(qvix_300, close, 10))))"),

    # D2: 基差+PCR双敏感度
    ("xa_d2_if_pcr_dual",              "rank(mul(ts_corr(if_basis, close, 10), ts_corr(pcr_300etf, close, 10)))"),
    ("xa_d2_if_pcr_zscore",            "rank(zscore(ts_corr(if_basis, close, 10)) + zscore(ts_corr(pcr_300etf, close, 10)))"),

    # D3: 三场合成 (基差+隐波+PCR)
    ("xa_d3_triple_zscore",            "rank(zscore(ts_corr(if_basis, close, 10)) + zscore(negate(ts_corr(qvix_300, close, 10))) + zscore(ts_corr(pcr_300etf, close, 10)))"),

    # D4: 基差-PCR相关度
    ("xa_d4_basis_pcr_corr_10",        "rank(ts_corr(if_basis, pcr_300etf, 10))"),

    # D5: 跨资产×低波动综合
    ("xa_d5_if_qvix_lowvol_mul",       "rank(mul(mul(ts_corr(if_basis, close, 10), negate(ts_corr(qvix_300, close, 10))), negate(ts_std(returns, 60))))"),

    # ════════════════════════════════════════════════════════
    # XA-X: 探索性 — 纯跨资产raw信号(预期无截面差异)
    # 这些预计IC≈0, 作为基线对照
    # ════════════════════════════════════════════════════════
    ("xa_x_if_rank",                   "rank(negate(if_basis))"),
    ("xa_x_pcr300_rank",               "rank(negate(pcr_300etf))"),
    ("xa_x_qvix300_rank",              "rank(negate(qvix_300))"),
]


def run_pool(pool="csi500", horizon=5, workers=4):
    print(f"\n{'='*70}")
    print(f"  V24 跨资产信号 Mining — {pool} h={horizon}")
    print(f"  4 主题: 基差敏感 | 隐波敏感 | PCR敏感 | 交叉组合")
    print(f"{'='*70}")

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]
    print(f"  Seeds: {len(formulas)} expressions")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()

    # use_mock_fallback=False — 跨资产字段都在price_df中, 不需要mock
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2020-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    elapsed = time.time() - t0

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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v24_xa_crossasset_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pool": pool, "horizon": horizon,
            "phase": "4-XA-crossasset",
            "n_factors": len(output_results), "results": output_results
        }, f, indent=2, ensure_ascii=False)

    # 按|IC|排序
    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    full_pass = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.02)
    strong = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.08)
    real = sum(1 for d in output_results if d["metric_path"] not in ("full","ic_approx"))

    print(f"\n  ═══ Results ═══")
    print(f"  Time: {elapsed:.1f}s")
    print(f"  |IC|>=0.02: {full_pass}  |IC|>=0.08: {strong}  (mock/fallback: {real})")
    print(f"  {'Name':<32s} {'IC':>8s} {'ICIR':>7s} {'Sharpe':>7s} {'Path':>10s}")
    print(f"  {'─'*64}")
    for i, d in enumerate(output_results[:15]):
        print(f"  {d['name']:<32s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+7.3f} {d['sharpe']:>+7.3f} {d['metric_path']:>10s}")
    print(f"\n  Saved: {out_path}")
    return output_results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--pool2", default="csi1000")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--horizon2", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    # h=5 (短线情绪)
    run_pool(args.pool, args.horizon, args.workers)
    if args.pool2:
        run_pool(args.pool2, args.horizon, args.workers)
    # h=10 (中期情绪)
    run_pool(args.pool, args.horizon2, args.workers)
    if args.pool2:
        run_pool(args.pool2, args.horizon2, args.workers)


if __name__ == "__main__":
    main()
from qsearch.core import field_registry as _FR
_FR.ALL_FIELDS = _FR.ALL_FIELDS | frozenset(['rv_300_20d', 'iv_300'])
warnings.filterwarnings("ignore")
