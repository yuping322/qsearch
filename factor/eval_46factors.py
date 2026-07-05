#!/usr/bin/env python3
"""
46因子截面IC/IR评估脚本

使用analysis_v2的核心方法论计算:
- 截面Spearman Rank IC (1d, 5d)
- IR = mean(IC) / std(IC)
- IC胜率
- 分组收益差 (Spread Return, Top10% - Bottom10%)

数据源:
- FACTOR_SIGNALS_CSI500.parquet (v4发布): 46因子截面归一化信号
- fwd_ret_1d/5d.parquet (研究数据): 前向收益

输出: evaluation/results_46factors.json
"""

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

# ── 路径 ─────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent
RELEASES = BASE / "releases"
V4 = RELEASES / "v4_20260621_最优因子组合与策略发布"
FACTOR_SIGNALS = V4 / "daily_data" / "FACTOR_SIGNALS_CSI500.parquet"
FWD_RET_1D = BASE.parent / "output" / "research" / "factor_data" / "fwd_ret_1d.parquet"
FWD_RET_5D = BASE.parent / "output" / "research" / "factor_data" / "fwd_ret_5d.parquet"
OUT_DIR = BASE / "evaluation"
OUT_JSON = OUT_DIR / "results_46factors.json"

FAMILIES = {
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


def load_data():
    """加载因子信号和前向收益数据"""
    print("[1/4] 加载因子信号...")
    factors = pd.read_parquet(FACTOR_SIGNALS)
    factors["trade_date"] = pd.to_datetime(factors["trade_date"])
    print(f"     形状: {factors.shape}, 日期: {factors['trade_date'].min():%Y-%m-%d}~{factors['trade_date'].max():%Y-%m-%d}")

    print("[2/4] 加载前向收益...")
    fwd_1d = pd.read_parquet(FWD_RET_1D)
    fwd_1d.index = pd.to_datetime(fwd_1d.index)
    fwd_5d = pd.read_parquet(FWD_RET_5D)
    fwd_5d.index = pd.to_datetime(fwd_5d.index)
    print(f"     fwd_1d: {fwd_1d.shape} ({fwd_1d.index.min():%Y-%m-%d}~{fwd_1d.index.max():%Y-%m-%d})")

    return factors, fwd_1d, fwd_5d


def compute_ic(factor_panel, ret_panel):
    """计算每日截面Spearman Rank IC"""
    common_stocks = factor_panel.columns.intersection(ret_panel.columns)
    common_dates = factor_panel.index.intersection(ret_panel.index)

    if len(common_dates) < 30 or len(common_stocks) < 10:
        return None

    f = factor_panel.loc[common_dates, common_stocks]
    r = ret_panel.loc[common_dates, common_stocks]

    ic_series = {}
    for date in common_dates:
        f_vals = f.loc[date].dropna()
        r_vals = r.loc[date].dropna()
        common = f_vals.index.intersection(r_vals.index)
        if len(common) < 10:
            continue
        ic_series[date] = spearmanr(f_vals[common], r_vals[common])[0]

    ic = pd.Series(ic_series).dropna()
    if len(ic) < 30:
        return None

    return ic


def compute_spread(factor_panel, ret_panel, n_groups=10):
    """计算分组收益差 (Top组 - Bottom组)"""
    common_stocks = factor_panel.columns.intersection(ret_panel.columns)
    common_dates = factor_panel.index.intersection(ret_panel.index)

    if len(common_dates) < 30 or len(common_stocks) < 20:
        return None

    f = factor_panel.loc[common_dates, common_stocks]
    r = ret_panel.loc[common_dates, common_stocks]

    spreads = {}
    for date in common_dates:
        f_vals = f.loc[date].dropna()
        r_vals = r.loc[date].dropna()
        common = f_vals.index.intersection(r_vals.index)
        if len(common) < 20:
            continue

        # 分组
        f_sub = f_vals[common]
        r_sub = r_vals[common]

        # 按因子值排序
        sorted_idx = f_sub.sort_values().index
        n = len(sorted_idx)
        group_size = n // n_groups

        top_idx = sorted_idx[-group_size:] if group_size > 0 else sorted_idx[-1:]
        bot_idx = sorted_idx[:group_size] if group_size > 0 else sorted_idx[:1]

        spread = r_sub[top_idx].mean() - r_sub[bot_idx].mean()
        spreads[date] = spread

    spread_series = pd.Series(spreads).dropna()
    if len(spread_series) < 20:
        return None

    return spread_series


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    factors, fwd_1d, fwd_5d = load_data()

    # 因子列 (排除元数据列)
    factor_cols = [c for c in factors.columns if c not in ("trade_date", "stock_code", "universe")]
    print(f"[3/4] 发现 {len(factor_cols)} 个因子, 开始评估...")

    results = {}
    t0 = time.time()

    for i, col in enumerate(factor_cols):
        # 每次读一个因子，避免大内存峰值
        f_panel = factors.pivot(index="trade_date", columns="stock_code", values=col)

        # 计算 IC_1d
        ic_1d = compute_ic(f_panel, fwd_1d)
        ic_5d = compute_ic(f_panel, fwd_5d)

        # 计算 Spread_1d
        sp_1d = compute_spread(f_panel, fwd_1d)
        sp_5d = compute_spread(f_panel, fwd_5d)

        entry = {"family": FAMILIES.get(col, "其他"), "direction": 1}

        if ic_1d is not None:
            entry["ic_1d_mean"] = round(float(ic_1d.mean()), 6)
            entry["ic_1d_std"] = round(float(ic_1d.std()), 6)
            entry["ic_1d_ir"] = round(float(ic_1d.mean() / ic_1d.std()), 4) if ic_1d.std() > 1e-8 else 0.0
            entry["ic_1d_winrate"] = round(float((ic_1d > 0).mean()), 4)
            entry["ic_1d_n"] = int(len(ic_1d))

        if ic_5d is not None:
            entry["ic_5d_mean"] = round(float(ic_5d.mean()), 6)
            entry["ic_5d_std"] = round(float(ic_5d.std()), 6)
            entry["ic_5d_ir"] = round(float(ic_5d.mean() / ic_5d.std()), 4) if ic_5d.std() > 1e-8 else 0.0
            entry["ic_5d_winrate"] = round(float((ic_5d > 0).mean()), 4)
            entry["ic_5d_n"] = int(len(ic_5d))

        if sp_1d is not None:
            entry["spread_1d_mean"] = round(float(sp_1d.mean()), 6)
            entry["spread_1d_ir"] = round(float(sp_1d.mean() / sp_1d.std()), 4) if sp_1d.std() > 1e-8 else 0.0

        if sp_5d is not None:
            entry["spread_5d_mean"] = round(float(sp_5d.mean()), 6)
            entry["spread_5d_ir"] = round(float(sp_5d.mean() / sp_5d.std()), 4) if sp_5d.std() > 1e-8 else 0.0

        results[col] = entry

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            print(f"     [{i+1}/{len(factor_cols)}] ({elapsed:.0f}s)")

    # ── 汇总统计 ──
    elapsed = time.time() - t0
    print(f"[4/4] 评估完成 ({elapsed:.0f}s), 开始汇总...")

    summary = {
        "evaluation_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_factors": len(results),
        "factor_pool": "csi500",
        "period": f"{factors['trade_date'].min():%Y-%m-%d} ~ {factors['trade_date'].max():%Y-%m-%d}",
        "method": "Cross-sectional Spearman Rank IC (daily) + Spread Return (Top10% - Bottom10%)",
        "reference": "analysis_v2 evaluation framework compatible",
    }

    # 按 IC_1d_IR 排名
    ranked = sorted(results.items(), key=lambda x: abs(x[1].get("ic_1d_ir", 0)), reverse=True)

    # 打分 (0-100): IC_1d_IR 0.0=0, 0.5=50, 1.0+=100
    def calc_score(f):
        ir1 = abs(f.get("ic_1d_ir", 0))
        ir5 = abs(f.get("ic_5d_ir", 0))
        wr1 = abs(f.get("ic_1d_winrate", 0.5) - 0.5) * 2  # 0.5→0, 1.0→1, 0.0→1
        base = min(ir1 * 100, 100) * 0.5 + min(ir5 * 50, 100) * 0.3 + wr1 * 100 * 0.2
        return round(base, 1)

    # 按族统计
    family_stats = {}
    for name, r in results.items():
        fam = r.get("family", "其他")
        if fam not in family_stats:
            family_stats[fam] = {"count": 0, "factors": [], "ic_1d_irs": [], "scores": []}
        family_stats[fam]["count"] += 1
        family_stats[fam]["factors"].append(name)
        family_stats[fam]["ic_1d_irs"].append(r.get("ic_1d_ir", 0))
        sc = calc_score(r)
        r["score"] = sc
        family_stats[fam]["scores"].append(sc)

    for fam, st in family_stats.items():
        st["ic_1d_ir_mean"] = round(float(np.mean(st["ic_1d_irs"])), 4)
        st["score_mean"] = round(float(np.mean(st["scores"])), 1)
        st.pop("ic_1d_irs")
        st.pop("scores")

    # 写入
    output = {
        "summary": summary,
        "family_stats": family_stats,
        "factors": results,
        "ranking_by_ic_ir": [
            {"rank": i + 1, "name": name, "ic_1d_ir": results[name].get("ic_1d_ir", 0),
             "ic_5d_ir": results[name].get("ic_5d_ir", 0),
             "score": results[name].get("score", 0),
             "family": results[name].get("family", "")}
            for i, (name, _) in enumerate(ranked)
        ],
    }

    with open(OUT_JSON, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # 打印汇总
    print(f"\n{'='*60}")
    print(f"评估完成 → {OUT_JSON}")
    print(f"{'='*60}")
    print(f"因子总数: {len(results)}")
    print(f"数据范围: {summary['period']}")
    print(f"\n因子族表现:")
    for fam, st in sorted(family_stats.items(), key=lambda x: x[1]["score_mean"], reverse=True):
        print(f"  {fam:12s}: {st['count']}个因子  IC_IR={st['ic_1d_ir_mean']:.4f}  Score={st['score_mean']:.1f}")
    print(f"\nTop 10 因子 (by IC_1d_IR):")
    for r in output["ranking_by_ic_ir"][:10]:
        print(f"  {r['rank']:2d}. {r['name']:20s} ({r['family']:6s})  "
              f"IC_1d_IR={r['ic_1d_ir']:.4f}  IC_5d_IR={r['ic_5d_ir']:.4f}  Score={r['score']:.1f}")

    return output


if __name__ == "__main__":
    main()
