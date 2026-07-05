#!/usr/bin/env python3
"""
v34-A 增强因子验证 v2 — 去掉不可用字段, 聚焦可用增强器

基于 v34opt_divergence_squeeze, 测试可用增强器:
  1. 小市值 (negate circ_mv)
  2. 低换手 (negate turnover_rate_f)
  3. 大资金流出 (negate buy_lg_amount) — 最佳参考因子
  4. 价值 (negate pb) — 部分可用
  5. 低波动 (negate ts_std returns 20) — 作为质量代理
  6. 组合增强 (circ_mv + turnover + buy_lg)
  7. 与现有参考因子的相关性分析

运行:
  .venv/bin/python strategies/eval_v34a_enhanced_v2.py --pool csi1000
  .venv/bin/python strategies/eval_v34a_enhanced_v2.py --pool csi2000
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ====================================================================
# v34opt_divergence_squeeze 核心信号 (不含外层 rank)
# ====================================================================
DS_CORE = (
    "zscore(negate(ts_corr(close, volume, 10))) * 0.40"
    " + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.30"
    " + zscore(negate(ts_zscore(close, 60))) * 0.30"
)

def composite(core: str, core_w: float, aux: list[tuple[str, float]]) -> str:
    """rank(zscore(core)*core_w + zscore(aux1)*w1 + ...)"""
    terms = [f"zscore({core}) * {core_w:.2f}"]
    for expr, w in aux:
        terms.append(f"zscore({expr}) * {w:.2f}")
    return "rank(" + " + ".join(terms) + ")"

# ====================================================================
# 因子表达式 (仅使用已验证可用的字段)
# ====================================================================
EXPRESSIONS = [
    # ── 基线 v34 因子 ──
    ("v34_base_divergence_squeeze", f"rank({DS_CORE})"),
    ("v34_base_triple_resonance",
     "rank(zscore(negate(ts_corr(close, volume, 10))) * 0.30"
     " + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.25"  # bug fix: need ts_mean(. ..)
     " + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.25"
     " + zscore(negate(ts_zscore(close, 60))) * 0.20)"),

    # ── 参考 A+ 因子 ──
    ("ref_neg_buy_lg_vol", "rank(negate(buy_lg_amount))"),
    ("ref_turnover_reverse", "rank(negate(turnover_rate_f))"),
    ("ref_circ_mv_small", "rank(negate(circ_mv))"),
    ("ref_low_vol_20", "rank(negate(ts_std(returns, 20)))"),
    ("ref_mom_20", "rank(ts_mean(returns, 20))"),
    ("ref_pb_inv", "rank(negate(pb))"),
    ("ref_vwap_ratio", "rank(div(close, vwap))"),

    # ── 小市值增强复合 ──
    ("a_ds_small_60", composite(DS_CORE, 0.60, [("negate(circ_mv)", 0.40)])),
    ("a_ds_small_70", composite(DS_CORE, 0.70, [("negate(circ_mv)", 0.30)])),

    # ── 低换手增强复合 ──
    ("a_ds_lowturn_70", composite(DS_CORE, 0.70, [("negate(turnover_rate_f)", 0.30)])),
    ("a_ds_lowturn_60", composite(DS_CORE, 0.60, [("negate(turnover_rate_f)", 0.40)])),

    # ── 大资金流出增强复合 ──
    ("a_ds_negbuy_70", composite(DS_CORE, 0.70, [("negate(buy_lg_amount)", 0.30)])),
    ("a_ds_negbuy_60", composite(DS_CORE, 0.60, [("negate(buy_lg_amount)", 0.40)])),

    # ── 价值增强复合 (pb可用, 但权重调低) ──
    ("a_ds_val_80", composite(DS_CORE, 0.80, [("negate(pb)", 0.20)])),
    ("a_ds_val_70", composite(DS_CORE, 0.70, [("negate(pb)", 0.30)])),

    # ── 低波动代理质量增强复合 ──
    ("a_ds_lowvol_70", composite(DS_CORE, 0.70, [("negate(ts_std(returns, 20))", 0.30)])),

    # ── 双增强复合 (double) ──
    ("a_ds_small_lowturn",
     composite(DS_CORE, 0.60, [("negate(circ_mv)", 0.20), ("negate(turnover_rate_f)", 0.20)])),
    ("a_ds_small_negbuy",
     composite(DS_CORE, 0.60, [("negate(circ_mv)", 0.20), ("negate(buy_lg_amount)", 0.20)])),
    ("a_ds_lowturn_negbuy",
     composite(DS_CORE, 0.60, [("negate(turnover_rate_f)", 0.20), ("negate(buy_lg_amount)", 0.20)])),

    # ── 三重增强复合 (triple) ──
    ("a_ds_small_lowturn_negbuy",
     composite(DS_CORE, 0.55, [("negate(circ_mv)", 0.15), ("negate(turnover_rate_f)", 0.15), ("negate(buy_lg_amount)", 0.15)])),
    ("a_ds_val_small_lowturn",
     composite(DS_CORE, 0.55, [("negate(pb)", 0.15), ("negate(circ_mv)", 0.15), ("negate(turnover_rate_f)", 0.15)])),
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000", choices=["csi500","hs300","csi1000","csi2000"])
    parser.add_argument("--horizon", type=int, default=20, choices=[5,10,20])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    print("=" * 72)
    print("  v34-A2: 低位徘徊+波动率放大 → 上涨 · 增强因子验证")
    print(f"  {args.pool} | h={args.horizon} | {args.start} ~ {args.end}")
    print(f"  {len(EXPRESSIONS)} factors | workers={args.workers}")
    print("=" * 72)

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool,
                                horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output_results.append({
            "name": names[i], "expression": formulas[i],
            "rank_ic": float(m.get("rank_ic", 0) or 0),
            "ic_ir": float(m.get("ic_ir", 0) or 0),
            "sharpe": float(m.get("sharpe", 0) or 0),
            "turnover": float(m.get("turnover", 1.0) or 1.0),
            "metric_path": m.get("metric_path", "mock"),
        })

    real_results = [r for r in output_results if r["metric_path"] != "mock"]
    mock_count = sum(1 for r in output_results if r["metric_path"] == "mock")

    # 按类别分组
    categories = {
        "基线 v34": lambda n: n.startswith("v34_base_"),
        "参考 A+": lambda n: n.startswith("ref_"),
        "小市值增强": lambda n: n.startswith("a_ds_small_"),
        "低换手增强": lambda n: n.startswith("a_ds_lowturn_"),
        "大资金流出": lambda n: n.startswith("a_ds_negbuy_"),
        "价值增强": lambda n: n.startswith("a_ds_val_"),
        "低波动增强": lambda n: n.startswith("a_ds_lowvol_"),
        "双/三重增强": lambda n: "a_ds_" in n and sum(n.startswith(p) for p in ["a_ds_small_l","a_ds_small_n","a_ds_lowturn_n","a_ds_small_lowturn_","a_ds_val_"])>0,
    }

    # 打印 header
    print(f"\n  ═══ {args.pool} h={args.horizon} 增强因子评测 ═══  [{elapsed:.1f}s]  (mock={mock_count})")
    print(f"  {'Factor':<38s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'Turn':>6s}")
    print(f"  {'─'*38} {'─'*8} {'─'*8} {'─'*8} {'─'*6}")

    for d in output_results:
        ic = d["rank_ic"]
        sig = ""
        if abs(ic) > 0.03 and d["ic_ir"] > 0.15:
            sig = " ★A"
        elif abs(ic) > 0.02 and d["ic_ir"] > 0.08:
            sig = " ☆B"
        mark = "*" if d["metric_path"] == "mock" else " "
        print(f"  {d['name'][:36]:<38s} {ic:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>6.4f}{sig}{mark}")

    # 按分类汇总
    print(f"\n  ─── 分类汇总 (真实数据) ───")
    cat_results = {}
    for cat_name, pred in categories.items():
        flist = [r for r in real_results if pred(r["name"])]
        if not flist:
            continue
        n_a = sum(1 for r in flist if abs(r["rank_ic"]) > 0.03 and r["ic_ir"] > 0.15)
        avg_ic = np.mean([r["rank_ic"] for r in flist]) if flist else 0
        avg_sharpe = np.mean([r["sharpe"] for r in flist]) if flist else 0
        best = max(flist, key=lambda r: abs(r["rank_ic"]))
        cat_results[cat_name] = flist
        print(f"  {cat_name:<14s}: {len(flist):>2d} factors, A级={n_a}, "
              f"平均IC={avg_ic:>+7.4f}, 平均Sharpe={avg_sharpe:>+7.4f}, "
              f"最佳= {best['name'][:25]} IC={best['rank_ic']:>+7.4f}")

    # TOP 10
    ranked = sorted(real_results, key=lambda r: -abs(r["rank_ic"]))[:10]
    print(f"\n  ─── TOP 10 因子 ───")
    print(f"  {'Factor':<36s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'Turn':>6s}")
    print(f"  {'─'*36} {'─'*8} {'─'*8} {'─'*8} {'─'*6}")
    for d in ranked:
        print(f"  {d['name'][:34]:<36s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>6.4f}")

    # 存结果
    out_path = os.path.join(OUTPUT_DIR, f"v34a2_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args), "n_factors": len(output_results),
            "results": output_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存: {out_path}")

if __name__ == "__main__":
    main()
