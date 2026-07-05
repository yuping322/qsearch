#!/usr/bin/env python3
"""
v7 Comprehensive Factor Evaluation — analysis_v2.evaluation framework

Runs the full Evaluator pipeline for all 46 factors:
  - QualityGate (IC, group returns, stability, capacity)
  - FDRController (Benjamini-Hochberg correction)
  - FactorScorer (comprehensive scoring)
  - FactorCorrelation (pairwise + ENB)
  - Strategy recommendations

Usage:
  python3 factor_analysis_v7.py

Output:
  publish/v7_YYYYMMDD_.../
  evaluation/v7_*/
"""

from __future__ import annotations

import json, os, sys, time, warnings, shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/yuping/Downloads/git/analysis_v2")

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.evaluation.core import Evaluator
from analysis_v2.evaluation.fdr import FDRController
from analysis_v2.evaluation.factor_correlation import (
    compute_factor_correlation,
    effective_number_of_bets,
)

warnings.filterwarnings("ignore")

# Paths
BASE = Path(__file__).resolve().parent
V6_PUBLISH = BASE / "publish" / "v6_20260623_因子全景评估与策略发布"
FACTOR_SIGNALS = V6_PUBLISH / "daily_data" / "FACTOR_SIGNALS_CSI500.parquet"
STOCK_DAILY_DIR = MARKET_DATA_DIR / "daily" / "stock_daily"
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


def load_close_panel(start_date: str, end_date: str) -> pd.DataFrame:
    """Load close prices from partitioned stock_daily parquet."""
    dates = pd.date_range(start_date, end_date, freq="B")
    all_rows = []
    for d in dates:
        part_dir = STOCK_DAILY_DIR / f"date={d.strftime('%Y-%m-%d')}"
        files = list(part_dir.glob("*.parquet"))
        if not files:
            continue
        df = pd.read_parquet(files[0])
        df["trade_date"] = d
        all_rows.append(df)
    panel = pd.concat(all_rows, ignore_index=True)
    panel = panel.pivot(index="trade_date", columns="symbol", values="close")
    panel = panel.sort_index().sort_index(axis=1)
    return panel


def load_factor_panels(parquet_path: Path, factor_names: list[str]) -> dict[str, pd.DataFrame]:
    """Load factor signals from parquet and convert to daily panels."""
    df = pd.read_parquet(parquet_path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    panels = {}
    for fname in factor_names:
        if fname not in df.columns:
            continue
        panel = df.pivot(index="trade_date", columns="stock_code", values=fname)
        panel = panel.sort_index().sort_index(axis=1)
        panels[fname] = panel
    return panels


def main():
    t0 = time.time()
    today = datetime.now().strftime("%Y%m%d")
    print("=" * 65)
    print(f"  v7 Comprehensive Factor Evaluation - {today}")
    print("  Framework: analysis_v2.evaluation.Evaluator")
    print("=" * 65)

    # 1. Load factor signals
    factor_names = sorted(FAMILIES_CN.keys())
    print(f"\n[1/7] Loading {len(factor_names)} factor signals...")
    panels = load_factor_panels(FACTOR_SIGNALS, factor_names)
    k = list(panels.keys())[0]
    print(f"  -> {len(panels)} panels, e.g. {k}: shape {panels[k].shape}")

    # 2. Load close prices
    print(f"\n[2/7] Loading close prices...")
    close_panel = load_close_panel("2021-01-04", "2026-06-18")
    print(f"  -> {close_panel.shape}, {close_panel.index.min().date()} ~ {close_panel.index.max().date()}")

    # 3. Initialize Evaluator
    print(f"\n[3/7] Initializing Evaluator...")
    evaluator = Evaluator(
        config={"quality_gate": {"ic_periods": [1, 5, 10, 20]}},
        output_dir=str(OUT_DIR / f"v7_{today}_comprehensive"),
    )
    fdr_ctrl = FDRController({"alpha": 0.05})
    print(f"  -> Evaluator ready (auto-scores via QualityGate + FactorScorer)")
    print(f"  -> FDRController ready (alpha=0.05)")

    # 4. Evaluate each factor
    n_total = len(panels)
    print(f"\n[4/7] Evaluating {n_total} factors...")
    all_results: dict[str, dict] = {}
    eval_errors = []

    for i, (fname, fpanel) in enumerate(panels.items(), 1):
        print(f"  [{i:2d}/{n_total}] {fname:20s} {FAMILIES_CN.get(fname,'?'):6s} ...", end=" ", flush=True)
        try:
            common_dates = fpanel.index.intersection(close_panel.index)
            ev_result = evaluator.evaluate(
                factor_data=fpanel.loc[common_dates],
                close_data=close_panel.loc[common_dates],
                factor_name=fname,
                periods=[1, 5, 10, 20],
            )

            qg = ev_result.quality_gate
            ic = qg.ic_analysis
            grp = qg.group_analysis
            stb = qg.stability_analysis
            cap = qg.capacity_analysis

            entry = {
                "factor_name": fname,
                "family": FAMILIES_CN.get(fname, "?"),
                "status": qg.status,
                "qg_score": round(qg.score, 1),
                "score": round(ev_result.score.total_score, 1) if ev_result.score else 0,
                "grade": ev_result.score.grade if ev_result.score else "?",
                "ic_mean": round(ic.ic_mean, 6),
                "ic_std": round(ic.ic_std, 6),
                "ic_ir": round(ic.ic_ir, 4),
                "ic_pos_ratio": round(ic.ic_positive_ratio, 4),
                "ic_significance": round(ic.ic_significance, 6),
                "ic_nw_p_value": round(ic.ic_nw_p_value, 6) if ic.ic_nw_p_value else 1.0,
                "ic_decay": round(ic.ic_decay, 4),
                "ic_half_life": round(ic.ic_half_life, 2),
                "spread_return": round(grp.spread_return, 6) if grp.spread_return else 0,
                "annualized_spread": round(grp.annualized_spread, 6) if grp.annualized_spread else 0,
                "monotonicity": round(grp.monotonicity, 4) if grp.monotonicity else 0,
                "rolling_ic_mean": round(stb.rolling_ic_mean, 4) if stb.rolling_ic_mean else 0,
                "rolling_ic_std": round(stb.rolling_ic_std, 6) if stb.rolling_ic_std else 0,
                "turnover_ratio": round(stb.turnover_ratio, 4) if stb.turnover_ratio else 0,
                "coverage_ratio": round(cap.coverage_ratio, 4) if cap.coverage_ratio else 0,
            }
            all_results[fname] = entry
            print(f"score={entry['score']:5.1f} grade={entry['grade']}")
        except Exception as e:
            print(f"ERROR: {e}")
            eval_errors.append((fname, str(e)))
            import traceback; traceback.print_exc()

    if eval_errors:
        print(f"\n  W {len(eval_errors)} errors:")
        for n, e in eval_errors[:5]:
            print(f"    {n}: {e}")
    if not all_results:
        print("No results. Exiting.")
        sys.exit(1)

    scores_df = pd.DataFrame(list(all_results.values()))
    scores_df = scores_df.sort_values("score", ascending=False).reset_index(drop=True)

    # 5. FDR
    print(f"\n[5/7] FDR ({len(all_results)} factors)...")
    pvals = [row["ic_nw_p_value"] for _, row in scores_df.iterrows()
             if 0 < row["ic_nw_p_value"] < 1]
    n_rej = 0
    if len(pvals) >= 10:
        fdr_result = fdr_ctrl.correct_multiple_testing(pvals)
        n_rej = fdr_result.num_rejected
        print(f"  -> alpha=0.05, {n_rej}/{len(pvals)} rejected ({fdr_result.method})")
    else:
        print(f"  -> Too few p-values ({len(pvals)}), skipping")

    # 6. Correlation
    print(f"\n[6/7] Factor correlation...")
    corr_factors = [f for f in [
        "pb_inv", "pe_inv", "ps_inv", "low_vol_20", "low_vol_60",
        "vwap_ratio", "mom_10", "high_pct_52w", "turnover_reverse",
        "buy_ratio", "sell_reverse", "net_inflow_5", "net_inflow_20",
        "rzye_delta_5", "rzye_avdiff_10", "anti_beta",
        "ac_mom_reversal", "ac_value_pb", "ac_fscore",
        "cov_ret_vol_5", "low_turnover_20", "short_term_reversal",
        "high_low_range", "amihud_illiq",
    ] if f in panels]
    enb = 0
    try:
        corr_result = compute_factor_correlation(
            {f: panels[f].iloc[:, :50] for f in corr_factors},
            method="spearman",
        )
        enb = effective_number_of_bets(corr_result.correlation_matrix)
        print(f"  -> ENB: {enb:.1f} / {len(corr_factors)} factors")

        mat = corr_result.correlation_matrix
        high_pairs = []
        for i in range(len(corr_factors)):
            for j in range(i + 1, len(corr_factors)):
                c = mat.iloc[i, j]
                if abs(c) > 0.85:
                    high_pairs.append((corr_factors[i], corr_factors[j], round(c, 3)))
        if high_pairs:
            print(f"  -> |r|>0.85: {len(high_pairs)} pairs")
            for a, b, r in sorted(high_pairs, key=lambda x: -abs(x[2]))[:10]:
                print(f"     {a:20s} <-> {b:20s} r={r:.3f}")
    except Exception as e:
        print(f"  -> Failed: {e}")

    # 7. Results
    print(f"\n[7/7] Summary")
    print(f"\n  {'':4s} {'Factor':20s} {'Family':8s} {'Score':>6s} {'IC':>8s} {'IR':>7s} {'PosR':>6s} {'Monot':>6s} {'Grade':>6s}")
    print(f"  {'':4s} {'-'*20} {'-'*8} {'-'*6} {'-'*8} {'-'*7} {'-'*6} {'-'*6} {'-'*6}")
    for i in range(min(len(scores_df), 10)):
        r = scores_df.iloc[i]
        print(f"  {i+1:2d}. {r['factor_name']:20s} {r['family']:8s} "
              f"{r['score']:6.1f} {r['ic_mean']:8.4f} {r['ic_ir']:7.3f} "
              f"{r['ic_pos_ratio']:6.3f} {r['monotonicity']:6.2f} {r['grade']:>6s}")

    # Family ranking
    fam_scores = scores_df.groupby("family").agg(
        n=("score", "count"), avg=("score", "mean"), best=("score", "max")
    ).sort_values("avg", ascending=False)
    print(f"\n  Family ranking:")
    for fam, row in fam_scores.iterrows():
        print(f"    {fam:8s} | n={int(row['n']):2d} | avg={row['avg']:5.1f} | best={row['best']:5.1f}")

    # Strategy recommendations
    strategies = [
        {"name": "S1_价值低波防御",
         "factors": ["pb_inv", "ps_inv", "low_vol_20", "vwap_ratio"],
         "weights": [0.30, 0.20, 0.30, 0.20],
         "desc": "价值+低波+VWAP, 防御型"},
        {"name": "S2_多源Alpha",
         "factors": ["pb_inv", "turnover_reverse", "low_vol_60", "net_inflow_5", "vwap_ratio"],
         "weights": [0.20]*5,
         "desc": "价值+换手率反转+低波+资金流"},
        {"name": "S3_低波资金流",
         "factors": ["low_vol_20", "low_vol_60", "net_inflow_20", "turnover_reverse"],
         "weights": [0.30, 0.20, 0.25, 0.25],
         "desc": "双低波+资金流+换手率反转"},
        {"name": "S4_价值趋势",
         "factors": ["pb_inv", "high_pct_52w", "vwap_ratio", "mom_10"],
         "weights": [0.30, 0.30, 0.25, 0.15],
         "desc": "价值+52周新高+VWAP+动量"},
        {"name": "S5_学术精选",
         "factors": ["ac_value_pb", "ac_low_vol", "ac_52w_high", "ac_mom_reversal", "ac_fscore"],
         "weights": [0.25, 0.25, 0.25, 0.15, 0.10],
         "desc": "学术优选: 价值+低波+新高+反转"},
    ]

    # Publish
    version_str = f"v7_{today}_因子全景评估与策略发布_analysis_v2框架"
    publish_path = PUBLISH_DIR / version_str
    publish_path.mkdir(parents=True, exist_ok=True)

    (publish_path / "daily_data").mkdir(parents=True, exist_ok=True)
    for f in ["FACTOR_SIGNALS_CSI500.parquet", "FACTOR_DAILY_RAW.csv", "FACTOR_DAILY_MEAN.csv"]:
        src = V6_PUBLISH / "daily_data" / f
        if src.exists():
            shutil.copy2(src, publish_path / "daily_data" / f)
    if (V6_PUBLISH / "factors").exists():
        shutil.copytree(V6_PUBLISH / "factors", publish_path / "factors", dirs_exist_ok=True)
    if (V6_PUBLISH / "verify").exists():
        shutil.copytree(V6_PUBLISH / "verify", publish_path / "verify", dirs_exist_ok=True)

    # strategy.json
    strategy_data = {
        "release": "v7",
        "release_date": today,
        "pool": "csi500",
        "period": "2021-01 ~ 2026-06",
        "framework": "analysis_v2.evaluation.Evaluator",
        "n_factors": len(all_results),
        "fdr_rejected": n_rej,
        "enb": round(enb, 1),
        "factor_scores": [{k: (round(v, 6) if isinstance(v, float) else v)
                          for k, v in row.items()}
                         for _, row in scores_df.iterrows()],
        "strategies": {s["name"]: {
            "description": s["desc"],
            "factors": s["factors"],
            "weights": s["weights"],
        } for s in strategies},
    }
    with open(publish_path / "strategy.json", "w", encoding="utf-8") as f:
        json.dump(strategy_data, f, ensure_ascii=False, indent=2)

    # top_factors.json
    top_data = {
        "release": "v7",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "factors": {row["factor_name"]: {k: (round(v, 6) if isinstance(v, float) else v)
                                          for k, v in row.items()}
                    for _, row in scores_df.head(10).iterrows()},
    }
    (publish_path / "factors" / "top_factors.json").write_text(
        json.dumps(top_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    scores_df.to_csv(publish_path / "factor_ranking.csv", index=False)

    # Evaluation output
    eval_out = OUT_DIR / f"v7_{today}_comprehensive"
    eval_out.mkdir(parents=True, exist_ok=True)
    scores_df.to_csv(eval_out / "factor_ranking_v7.csv", index=False)

    comprehensive = {
        "release": "v7",
        "n_factors": len(all_results),
        "enb": round(enb, 2),
        "fdr_rejected": n_rej,
        "avg_score": round(float(scores_df["score"].mean()), 1),
        "top5": [{"name": row["factor_name"], "score": row["score"]}
                 for _, row in scores_df.head(5).iterrows()],
        "family_performance": {
            fam: {"n": int(row["n"]), "avg": round(float(row["avg"]), 1)}
            for fam, row in fam_scores.iterrows()
        },
    }
    (eval_out / "comprehensive_analysis_v7.json").write_text(
        json.dumps(comprehensive, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    shutil.copy(eval_out / "comprehensive_analysis_v7.json", publish_path / "comprehensive_analysis.json")

    # Symlink
    latest_link = PUBLISH_DIR / "latest"
    if latest_link.exists() or latest_link.is_symlink():
        latest_link.unlink()
    os.symlink(version_str, latest_link, target_is_directory=True)

    # INDEX.md
    (PUBLISH_DIR / "INDEX.md").write_text(
        f"# Factor Strategy Publish Index\n\n"
        f"| Version | Date | Factors | Framework |\n"
        f"|:-------:|:----:|:------:|:----------|\n"
        f"| [v7]({version_str}/) | {today} | {len(all_results)} | evaluator.Evaluator |\n"
        f"| [v6](v6_20260623_因子全景评估与策略发布/) | 2026-06-23 | 46 | ic_core |\n"
        f"| [v5](v5_20260621_因子全景分析与最优策略发布/) | 2026-06-21 | 46 | local |\n\n"
        f"**Current**: v7\n"
    )

    elapsed = time.time() - t0
    print(f"\n{'=' * 65}")
    print(f"  v7 Complete - {elapsed:.0f}s")
    print(f"  Publish: {publish_path}")
    print(f"  Eval:    {eval_out}")
    print(f"\n  Top 5:")
    for i, row in scores_df.head(5).iterrows():
        print(f"    {i+1}. {row['factor_name']:20s} | score={row['score']:5.1f} | "
              f"IC={row['ic_mean']:.4f} | IR={row['ic_ir']:.3f}")
    print(f"  FDR: {n_rej}/{len(pvals) if pvals else 0} rejected")
    print(f"  ENB: {enb:.1f}")


if __name__ == "__main__":
    main()
