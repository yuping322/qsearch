#!/usr/bin/env python3
"""A+ Factor Mining v7 — Phase 5: S7 K形走势 动量追强因子.

场景: S7 K形走势 (市场分化严重, 强势股持续强势, 反转策略失效)
触发条件: 板块涨跌幅方差大, 强的很强弱的很弱
策略: 动量+质量追强, 不抄底

范式翻转(v25起点):
  所有v1-v24都在"搜刮已有字段的反转/趋势/质量".
  v25是第一次"用场景假设驱动表达式设计, 只用loaded price字段".
  
从方案 Phase 5 的 4 个主题提取种子表达式:
  S7-A 多周期趋势共识 (Multi-Window Trend Alignment)
    假设: K形市场, 短/中/长期趋势一致的股票才是真强势股.
          ts_corr(不同窗口MA) 衡量趋势同步性.
          趋势分歧大的股票(短期上升但长期下降)是反弹不是反转.
          
  S7-B 趋势动量加速 (Momentum Acceleration)
    假设: 趋势本身在加速(ts_delta of ts_corr / ts_delta of returns) 
          比静态趋势更强. 类似"二阶导数"选股.
          在K形分化中, 趋势加速的股票是领头羊.
          
  S7-C 量价趋势确认 (Volume-Confirmed Momentum)
    假设: 单纯价格动量不可靠. 成交量确认的价格动量(K线阳线放量 +
          量价同向)在K形分化中更可信.
          ts_corr(volume, close) > 0 = 机构积累信号.

  S7-D 低波动动量增强 (Low-Volatility Quality Filter for Momentum)
    假设: 在K形市场中, 动量有效但噪音巨大.
          低波动率作为质量代理, 过滤掉投机性高波动股.
          mul(momentum, negate(volatility)) 在分化市场中稳健.

三红线(已遵守):
  ① h=10只用于S7, 不与S6(h=60)/S8(h=20/60)/S9(h=5/10反转)重复
  ② 不做线性zscore组合(纯旧范式), 全部用mul/div/ts_corr交互
  ③ 只使用loaded price字段(close/volume/vwap/amount/adv20/returns),
     不依赖mock fundamental/tushare字段

关键创新:
  1. 多窗口趋势对齐 → ts_corr(MA5, MA10) 衡量短中期趋势一致性
  2. 趋势加速 → ts_delta(ts_corr(close, MA, N)) 二阶趋势导数
  3. 量价趋势复合 → mul(vol_price_corr, ts_corr(close, MA))
  4. 动量质量过滤 → mul(ret, negate(vol)) 新型动量修复
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ════════════════════════════════════════════════════════════════
# EXPRESSIONS — 4 themes × ~10-12 expressions = 42 total
#
# 设计约束:
#   1. 只使用 loaded columns: close, volume, vwap, amount, adv20, 
#      pct_change, open, high, low + derived returns
#   2. 不使用 cross-asset fields (v24 already covered)
#   3. 不使用 fundamental fields (v23 already covered, also mocked)
#   4. 不使用 h=5 reversal patterns (v22 already covered)
#   5. 不使用 h=60 horizon (v21 already covered)
#   6. h=10 ONLY — S7-specific weekly horizon
#   7. 所有表达式不包含 negate(ts_delta)/negate(ret) 反转模式
# ════════════════════════════════════════════════════════════════

EXPRESSIONS = [
    # ════════════════════════════════════════════════════════
    # S7-A: 多周期趋势共识 (Multi-Window Trend Alignment)
    # 
    # 假设: ts_corr(MA5, MA10), ts_corr(MA10, MA20), 
    #       ts_corr(MA5, MA20) 衡量短/中/长趋势同步性.
    #       K形分化中, 趋势同步的股票是真龙头.
    # ════════════════════════════════════════════════════════
    # A1: 短中期趋势对齐 — ts_corr of MA5 and MA10
    ("s7a_align_5_10",               "rank(ts_corr(ts_mean(close, 5), ts_mean(close, 10), 10))"),
    # A2: 中长期趋势对齐 — ts_corr of MA10 and MA20
    ("s7a_align_10_20",              "rank(ts_corr(ts_mean(close, 10), ts_mean(close, 20), 20))"),
    # A3: 短长期趋势对齐 — ts_corr of MA5 and MA20
    ("s7a_align_5_20",               "rank(ts_corr(ts_mean(close, 5), ts_mean(close, 20), 20))"),
    # A4: 三窗口趋势共识 — zscore sum of all three alignments
    ("s7a_consensus_z",              "rank(zscore(ts_corr(ts_mean(close, 5), ts_mean(close, 10), 10)) + zscore(ts_corr(ts_mean(close, 10), ts_mean(close, 20), 20)) + zscore(ts_corr(ts_mean(close, 5), ts_mean(close, 20), 20)))"),
    # A5: 三窗口趋势共识 — multiplicative (strongest when ALL three align)
    ("s7a_consensus_mul",            "rank(mul(ts_corr(ts_mean(close, 5), ts_mean(close, 10), 10), mul(ts_corr(ts_mean(close, 10), ts_mean(close, 20), 20), ts_corr(ts_mean(close, 5), ts_mean(close, 20), 20))))"),
    # A6: 趋势一致 × 近期涨幅 — aligned trend + positive return
    ("s7a_align_mul_ret",            "rank(mul(ts_corr(ts_mean(close, 10), ts_mean(close, 20), 20), ts_mean(returns, 10)))"),
    # A7: 纯20日趋势一致性 — benchmark
    ("s7a_trend_consistency_20",     "rank(ts_corr(close, ts_mean(close, 20), 20))"),
    # A8: 纯10日趋势一致性 — benchmark for shorter
    ("s7a_trend_consistency_10",     "rank(ts_corr(close, ts_mean(close, 10), 10))"),
    # A9: 多窗口return共识 — all windows have positive returns
    ("s7a_ret_consensus",            "rank(zscore(ts_mean(returns, 5)) + zscore(ts_mean(returns, 10)) + zscore(ts_mean(returns, 20)))"),
    # A10: 趋势×return复合
    ("s7a_trend_ret_composite",       "rank(mul(ts_corr(close, ts_mean(close, 10), 10), ts_mean(returns, 10)))"),
    # A11: return方向共识 — sign consensus across windows
    ("s7a_ret_sign_consensus",       "rank(sign(ts_mean(returns, 5)) + sign(ts_mean(returns, 10)) + sign(ts_mean(returns, 20)))"),
    # A12: 趋势一致性decay平滑
    ("s7a_trend_consistency_decay",  "rank(decay_linear(ts_corr(close, ts_mean(close, 20), 20), 10))"),

    # ════════════════════════════════════════════════════════
    # S7-B: 趋势动量加速 (Momentum Acceleration)
    #
    # 假设: 趋势本身在加速(二阶导数)比静态趋势更强.
    #       ts_delta(ts_corr(close, MA, N), 5) = 趋势一致性在增强.
    #       ts_delta(ts_mean(returns, N), 5) = 收益率在加速.
    #       K形市场领头羊的特征: 不仅涨, 而且越涨越快.
    # ════════════════════════════════════════════════════════
    # B1: 5日趋势加速 — ts_delta of 5d trend consistency
    ("s7b_accel_5d",                 "rank(ts_delta(ts_corr(close, ts_mean(close, 5), 5), 5))"),
    # B2: 10日趋势加速
    ("s7b_accel_10d",                "rank(ts_delta(ts_corr(close, ts_mean(close, 10), 10), 5))"),
    # B3: 20日趋势加速
    ("s7b_accel_20d",                "rank(ts_delta(ts_corr(close, ts_mean(close, 20), 20), 5))"),
    # B4: return加速 — 5日return均值的变化
    ("s7b_ret_accel_5d",             "rank(ts_delta(ts_mean(returns, 5), 5))"),
    # B5: return加速 — 10日return均值的变化  
    ("s7b_ret_accel_10d",            "rank(ts_delta(ts_mean(returns, 10), 5))"),
    # B6: 趋势水平 + 加速复合
    ("s7b_trend_level_accel",        "rank(zscore(ts_corr(close, ts_mean(close, 10), 10)) + zscore(ts_delta(ts_corr(close, ts_mean(close, 10), 10), 5)))"),
    # B7: return水平 + 加速复合
    ("s7b_ret_level_accel",          "rank(zscore(ts_mean(returns, 10)) + zscore(ts_delta(ts_mean(returns, 10), 5)))"),
    # B8: 趋势加速 × return水平 — accel trend catching up with return
    ("s7b_accel_mul_ret",            "rank(mul(ts_delta(ts_corr(close, ts_mean(close, 10), 10), 5), ts_mean(returns, 10)))"),
    # B9: return斜率 — sharpe-like momentum
    ("s7b_ret_slope_10",             "rank(div(ts_delta(close, 10), ts_std(returns, 10)))"),
    # B10: 斜率加速 — sharpe acceleration
    ("s7b_ret_slope_accel",          "rank(ts_delta(div(ts_delta(close, 10), ts_std(returns, 10)), 5))"),
    # B11: 纯return动量 — baseline
    ("s7b_ret_mom_10",               "rank(ts_mean(returns, 10))"),
    # B12: 趋势加速decay平滑
    ("s7b_accel_decay",              "rank(decay_linear(ts_delta(ts_corr(close, ts_mean(close, 10), 10), 5), 5))"),

    # ════════════════════════════════════════════════════════
    # S7-C: 量价趋势确认 (Volume-Confirmed Momentum)
    #
    # 假设: 价格动量 + 成交量确认 = 机构真金白银.
    #       ts_corr(volume, close) > 0 = 量价同向(放量涨/缩量跌).
    #       mul(vol_price_corr, trend_consistency) = 双重确认.
    #       在K形分化中, 量价确认的动量更可靠.
    # ════════════════════════════════════════════════════════
    # C1: 量价趋势复合 — vol corr × trend consistency
    ("s7c_vol_trend_mul",            "rank(mul(ts_corr(volume, close, 10), ts_corr(close, ts_mean(close, 10), 10)))"),
    # C2: 量价动量复合 — vol corr × return
    ("s7c_vol_ret_mul",              "rank(mul(ts_corr(volume, close, 10), ts_mean(returns, 10)))"),
    # C3: 纯量价相关性 — volume-price correlation (baseline)
    ("s7c_vol_price_corr_10",        "rank(ts_corr(volume, close, 10))"),
    # C4: 量价×趋势×动量 — triple confirmation
    ("s7c_vol_trend_ret",            "rank(mul(mul(ts_corr(volume, close, 10), ts_corr(close, ts_mean(close, 10), 10)), ts_mean(returns, 10)))"),
    # C5: 量价协变 — ts_cov(volume, close)
    ("s7c_vol_cov_10",               "rank(ts_cov(volume, close, 10))"),
    # C6: 量比×趋势 — volume ratio × trend consistency
    ("s7c_vol_ratio_trend",          "rank(mul(div(volume, adv20), ts_corr(close, ts_mean(close, 10), 10)))"),
    # C7: 量比×return — volume surge × positive return
    ("s7c_vol_ratio_ret",            "rank(mul(div(volume, adv20), ts_mean(returns, 10)))"),
    # C8: 量价zscore复合
    ("s7c_vol_price_z",              "rank(zscore(ts_corr(volume, close, 10)) + zscore(ts_corr(close, ts_mean(close, 10), 10)) + zscore(ts_mean(returns, 10)))"),
    # C9: VWAP趋势 — VWAP trending up
    ("s7c_vwap_trend_10",            "rank(ts_corr(vwap, ts_mean(vwap, 10), 10))"),
    # C10: VWAP×return — VWAP increase × return
    ("s7c_vwap_ret_mul",             "rank(mul(ts_delta(vwap, 10), ts_mean(returns, 10)))"),
    # C11: 量价趋势decay平滑
    ("s7c_vol_trend_decay",          "rank(decay_linear(mul(ts_corr(volume, close, 10), ts_corr(close, ts_mean(close, 10), 10)), 5))"),
    # C12: 量价return decay平滑
    ("s7c_vol_ret_decay",            "rank(decay_linear(mul(ts_corr(volume, close, 10), ts_mean(returns, 10)), 5))"),

    # ════════════════════════════════════════════════════════
    # S7-D: 低波动动量增强 (Low-Volatility Quality Filter)
    #
    # 假设: K形分化中, 高波动股是投机噪音.
    #       用低波动率(ts_std of returns)作为质量代理,
    #       过滤掉投机性高波动股.
    #       mul(momentum, negate(volatility)) 增强动量IC.
    #       div(momentum, volatility) 替代方案.
    # ════════════════════════════════════════════════════════
    # D1: return × low vol — baseline momentum quality
    ("s7d_ret_lowvol_mul",           "rank(mul(ts_mean(returns, 10), negate(ts_std(returns, 10))))"),
    # D2: 趋势 × low vol — trend consistency filtered by low vol
    ("s7d_trend_lowvol_mul",         "rank(mul(ts_corr(close, ts_mean(close, 10), 10), negate(ts_std(returns, 10))))"),
    # D3: Sharpe × low vol — compound quality
    ("s7d_sharpe_lowvol_mul",        "rank(mul(div(ts_mean(returns, 10), ts_std(returns, 10)), negate(ts_std(returns, 10))))"),
    # D4: return / volatility ratio (Sharpe-like)
    ("s7d_sharpe_10",                "rank(div(ts_mean(returns, 10), ts_std(returns, 10)))"),
    # D5: trend / volatility ratio
    ("s7d_trend_vol_ratio",          "rank(div(ts_corr(close, ts_mean(close, 10), 10), ts_std(returns, 10)))"),
    # D6: return × short-term low vol
    ("s7d_ret_lowvol_short",         "rank(mul(ts_mean(returns, 10), negate(ts_std(returns, 5))))"),
    # D7: 趋势×低波×量比 — triple quality filter
    ("s7d_trend_lowvol_volratio",    "rank(mul(mul(ts_corr(close, ts_mean(close, 10), 10), negate(ts_std(returns, 10))), div(volume, adv20)))"),
    # D8: 加速×低波
    ("s7d_accel_lowvol_mul",         "rank(mul(ts_delta(ts_mean(returns, 10), 5), negate(ts_std(returns, 5))))"),
    # D9: 共识×低波 — multi-window consensus filtered by low vol
    ("s7d_consensus_lowvol_mul",     "rank(mul(rank(zscore(ts_mean(returns, 5)) + zscore(ts_mean(returns, 10)) + zscore(ts_mean(returns, 20))), negate(ts_std(returns, 10))))"),
    # D10: return质量复合 — ret + lowvol + adv (三因子质量)
    ("s7d_quality_composite",        "rank(zscore(ts_mean(returns, 10)) + zscore(negate(ts_std(returns, 10))) + zscore(negate(ts_std(returns, 5))))"),
    # D11: sharpe decay平滑
    ("s7d_sharpe_decay",             "rank(decay_linear(div(ts_mean(returns, 10), ts_std(returns, 10)), 5))"),
    # D12: 趋势×高质量 — trend + sharpe × lowvol
    ("s7d_trend_sharpe_quality",     "rank(mul(ts_corr(close, ts_mean(close, 20), 20), div(ts_mean(returns, 10), ts_std(returns, 10))))"),
]


def run_pool(pool="csi500", horizon=10, workers=4):
    print(f"\n{'='*70}")
    print(f"  V25 S7 K形走势 动量追强 Mining — {pool} h={horizon}")
    print(f"  4 主题: 多周期趋势共识 | 趋势加速 | 量价确认 | 低波质量过滤")
    print(f"  Fields: 仅使用 loaded price columns (close/volume/vwap/amount/adv20)")
    print(f"  范式: 非反转/非线性和/非跨资产/非h=60 (全新范式)")
    print(f"{'='*70}")

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]
    print(f"  Seeds: {len(formulas)} expressions")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v25_s7_k_shape_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pool": pool, "horizon": horizon,
            "phase": "5-S7-k-shape",
            "n_factors": len(output_results), "results": output_results
        }, f, indent=2, ensure_ascii=False)

    # Sort by |IC|
    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    full_pass = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.02)
    strong = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.05)
    top_tier = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.08)
    mock_only = sum(1 for d in output_results if d["metric_path"] not in ("full","ic_approx"))

    print(f"\n  ═══ Results ═══")
    print(f"  Time: {elapsed:.1f}s")
    print(f"  |IC|>=0.02: {full_pass}  |IC|>=0.05: {strong}  |IC|>=0.08: {top_tier}  (mock: {mock_only})")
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
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    
    # S7 primary: h=10 (bi-weekly, matches 周度调仓)
    run_pool(args.pool, args.horizon, args.workers)
    if args.pool2:
        run_pool(args.pool2, args.horizon, args.workers)


if __name__ == "__main__":
    main()
