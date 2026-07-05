#!/usr/bin/env python3
"""bt_generate_factor_data.py — 生成跨9分支最优因子数据

输出: data/factors/ 下的 daily 因子数据文件
- factor_panel_{pool}_{date_range}.parquet: 完整因子面板
- factor_signals_{pool}_{date_range}.csv: 复合信号摘要

覆盖: 最近5年 (2020-06 ~ 2026-06)
因子: 9个跨分支最优因子 + 6种复合信号

依赖: v11 compute_cross_branch_factors + v6 数据加载
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from strategies.bt_cross_branch_best_v6 import (
    load_universe, load_panel, BASE_DIR, DATA_STOCKS, DATA_MF, DATA_DB, POOL
)
from strategies.bt_cross_branch_best_v11 import (
    RANK_COL_MAP, BRANCH_FACTORS, FACTOR_SHARPE,
    compute_cross_branch_factors, compute_cb_signal,
    IC2_S_N, IC3_N, TOP4_N, F7_50_WEIGHTS, EW_N
)

DATA_CA = os.path.join(BASE_DIR, "data", "cross_asset")
FACTOR_DIR = os.path.join(BASE_DIR, "output", "research", "factors")
os.makedirs(FACTOR_DIR, exist_ok=True)

END_DATE = "2026-06-18"

# 复合信号方案定义
SCHEME_CONFIGS = {
    "ew_equal":    {"weights": EW_N,        "desc": "9因子等权"},
    "ic2_strong":  {"weights": IC2_S_N,     "desc": "IC^2加权(Sharpe>0.3)"},
    "ic3_extreme": {"weights": IC3_N,       "desc": "IC^3极端加权"},
    "top4_ic2":    {"weights": TOP4_N,      "desc": "Top4 IC^2加权"},
    "f7_50pct":    {"weights": F7_50_WEIGHTS,"desc": "F7 50%+F15 25%+F12 15%+CA 10%"},
    "f7_ma200":    {"weights": F7_50_WEIGHTS,"desc": "F7 50%+MA200", "use_ma200": True},
    "ic2_ma200":   {"weights": IC2_S_N,     "desc": "IC^2+MA200", "use_ma200": True},
}


def load_benchmark():
    path = os.path.join(BASE_DIR, "data", "benchmark", "benchmark_zz500.parquet")
    df = pd.read_parquet(path)
    df = df.sort_values("trade_date").reset_index(drop=True)
    df["ma200"] = df["close"].rolling(200, min_periods=100).mean()
    df["above_ma200"] = df["close"] >= df["ma200"]
    return df[["trade_date","close","ma200","above_ma200"]]


def main():
    t0 = time.time()
    print("=" * 80)
    print("  跨9分支最优因子数据生成")
    print(f"  Pool: {POOL}")
    print(f"  输出: {FACTOR_DIR}/")
    print("=" * 80)

    # 数据加载
    print("[1/5] Loading universe...", flush=True)
    u = load_universe(POOL)
    print(f"  {len(u)} codes")

    print("[2/5] Loading stock data (2019-01 ~ 2026-06)...", flush=True)
    p, _ = load_panel(u, DATA_STOCKS,
                      cols=["stock_code","trade_date","open","high","low","close","volume","amount"])
    p = p[(p["trade_date"] >= "2019-01-01") & (p["trade_date"] <= END_DATE)]
    print(f"  {len(p):,} rows")

    print("[3/5] Merging MoneyFlow + daily_basic...", flush=True)
    mf, _ = load_panel(u, DATA_MF, cols=["stock_code","trade_date","buy_lg_vol","sell_lg_vol"])
    db, _ = load_panel(u, DATA_DB, cols=["stock_code","trade_date","pe","turnover_rate_f",
                                         "pe_ttm","pb","total_mv","circ_mv"])
    p = p.merge(mf, on=["stock_code","trade_date"], how="left")
    p = p.merge(db, on=["stock_code","trade_date"], how="left")
    print(f"  {len(p):,} rows")

    # 因子计算
    print("[4/5] Computing 9 cross-branch factors...", flush=True)
    ca = pd.read_parquet(os.path.join(DATA_CA, "cross_asset.parquet"))
    ca = ca[ca["trade_date"] >= "2019-01-01"].copy()
    fn = compute_cross_branch_factors(p, ca)
    print(f"  {len(fn)} factors computed")

    # 复合信号
    print("[5/5] Computing composite signals...", flush=True)
    bm = load_benchmark()
    ma200_map = dict(zip(bm["trade_date"], bm["above_ma200"]))

    for sk, sc in SCHEME_CONFIGS.items():
        sig = compute_cb_signal(p, sc["weights"])
        p[f"sig_{sk}"] = sig
        p[f"rsig_{sk}"] = p.groupby("trade_date")[f"sig_{sk}"].rank(pct=True)
        if sc.get("use_ma200"):
            above_arr = p["trade_date"].map(ma200_map).fillna(True).values
            p[f"ma200_{sk}"] = above_arr.astype(int)
        print(f"  {sk:<15s} -> {sc['desc']}")

    # 输出列定义
    rank_cols = [v for v in RANK_COL_MAP.values() if v in p.columns]
    raw_cols = ["F7_raw","F15_raw","F3_raw","F10_anti_beta_raw","L1_raw"]
    raw_cols = [c for c in raw_cols if c in p.columns]
    sig_cols = [f"sig_{sk}" for sk in SCHEME_CONFIGS]
    rsig_cols = [f"rsig_{sk}" for sk in SCHEME_CONFIGS]
    ma200_cols = [f"ma200_{sk}" for sk in SCHEME_CONFIGS if SCHEME_CONFIGS[sk].get("use_ma200")]
    extra_cols = ["pe","pe_ttm","pb","total_mv","circ_mv","turnover_rate_f"]
    extra_cols = [c for c in extra_cols if c in p.columns]

    out_cols = (["stock_code","trade_date","close","volume","amount",
                 "buy_lg_vol","sell_lg_vol"]
                + rank_cols + raw_cols
                + sig_cols + rsig_cols + ma200_cols
                + extra_cols)
    out_cols = [c for c in out_cols if c in p.columns]

    # 日期过滤: 最近5年 (2021-06 ~ 2026-06)
    factor_start = "2021-06-01"
    result = p[p["trade_date"] >= factor_start][out_cols].copy()
    result = result.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    print(f"  Factor panel: {len(result):,} rows, {len(out_cols)} columns")

    # 保存
    date_tag = f"{factor_start[:7]}_{END_DATE[:7]}"
    pool_tag = POOL

    # 1. 完整因子面板 (parquet)
    panel_path = os.path.join(FACTOR_DIR, f"factor_panel_{pool_tag}_{date_tag}.parquet")
    result.to_parquet(panel_path, index=False)
    print(f"    -> {panel_path}")
    print(f"     {len(result):,} 行 x {len(result.columns)} 列")
    print(f"     日期: {result['trade_date'].min()} ~ {result['trade_date'].max()}")

    # 2. 因子摘要 (CSV)
    summary_cols = rank_cols + sig_cols
    summary = result.groupby("trade_date")[summary_cols].mean().reset_index()
    summary.columns = ["trade_date"] + [f"avg_{c}" for c in summary_cols]
    summary_path = os.path.join(FACTOR_DIR, f"factor_summary_{pool_tag}_{date_tag}.csv")
    summary.to_csv(summary_path, index=False, float_format="%.4f")
    print(f"    -> {summary_path}")

    # 3. 因子相关性
    corr = result[rank_cols + sig_cols].corr()
    corr_path = os.path.join(FACTOR_DIR, f"factor_corr_{pool_tag}_{date_tag}.csv")
    corr.to_csv(corr_path, float_format="%.4f")
    print(f"    -> {corr_path}")

    # 4. 覆盖率统计
    coverage = {}
    for c in rank_cols + sig_cols:
        nan_pct = result[c].isna().mean() * 100
        coverage[c] = f"{100-nan_pct:.1f}%"
    cov_df = pd.DataFrame([coverage])
    cov_path = os.path.join(FACTOR_DIR, f"factor_coverage_{pool_tag}_{date_tag}.csv")
    cov_df.to_csv(cov_path, index=False, float_format="%.4f")
    print(f"    -> {cov_path}")

    # 5. 元数据
    meta = {
        "strategy": "generate_factor_data",
        "pool": POOL,
        "date_range": f"{factor_start} ~ {END_DATE}",
        "n_stocks": len(u),
        "n_rows": len(result),
        "n_factors": len(rank_cols),
        "n_schemes": len(SCHEME_CONFIGS),
        "factor_names": {k: v for k, v in RANK_COL_MAP.items()},
        "scheme_configs": {k: {"desc": v["desc"], "use_ma200": v.get("use_ma200",False)}
                          for k, v in SCHEME_CONFIGS.items()},
        "output_files": {
            "panel": "factor_panel_" + pool_tag + "_" + date_tag + ".parquet",
            "summary": "factor_summary_" + pool_tag + "_" + date_tag + ".csv",
            "correlation": "factor_corr_" + pool_tag + "_" + date_tag + ".csv",
            "coverage": "factor_coverage_" + pool_tag + "_" + date_tag + ".csv",
        },
        "generated_at": datetime.now().isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    meta_path = os.path.join(FACTOR_DIR, f"factor_meta_{pool_tag}_{date_tag}.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    print(f"    -> {meta_path}")

    print(f"  耗时: {time.time()-t0:.1f}s")
    print("  [DONE]")

if __name__ == "__main__":
   main()
