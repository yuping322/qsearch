#!/usr/bin/env python3
"""生成最近五年的天级别因子数据文件 (基于 v20 六大空白方向).

在可用数据字段范围内(max: close/open/high/low/volume/amount/vwap/adv20/pct_change/returns
及跨资产衍生字段)实现六大方向的因子表达式。

输出: output/factor_data/v20/{factor_name}.parquet
  每文件包含 trade_date, stock_code, value 三列
  以及 output/factor_data/v20/_manifest.csv 汇总清单
"""
import sys, os, json, time, warnings, argparse
from datetime import datetime
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qsearch.data.provider import DataProvider
from qsearch.lib.expression import parse_expression
import pandas as pd
import numpy as np

OUTPUT_BASE = Path(__file__).resolve().parents[1] / "output" / "factor_data" / "v20"
UNIVERSE = "csi500"
START_DATE = "2021-01-01"
END_DATE = "2026-06-18"

# =====================================================================
# 因子表达式清单 — 根据可用数据字段裁剪
# 可用字段: close, open, high, low, volume, amount, vwap, adv20,
#           pct_change, returns, if_basis, hv_iv_spread, qvix_*, pcr_*
# 不可用: turnover_rate, pe, pb, eps, roe, industry, sector 等
# =====================================================================
FACTORS = [
    # =================================================================
    # D1: 跨算子组合 — decay_linear + ts_corr (+ rank)
    # 原 v20 中 indneutralize 需要 industry 故移除；turnover_rate→amount 替换
    # =================================================================
    ("d1_decay_corr_cv_20_5",          "rank(decay_linear(ts_corr(close, volume, 20), 5))", "价量相关性衰减"),
    ("d1_decay_corr_ra_10_10",         "rank(decay_linear(ts_corr(returns, amount, 10), 10))", "收益-金额相关性衰减"),
    ("d1_decay_corr_std_amt_10_5",     "rank(decay_linear(ts_corr(ts_std(returns, 20), amount, 10), 5))", "波动-金额相关性衰减"),
    ("d1_decay_corr_ca_20_5",          "rank(decay_linear(ts_corr(close, amount, 20), 5))", "价额相关性衰减"),
    ("d1_decay_corr_rv_10_10",         "rank(decay_linear(ts_corr(returns, volume, 10), 10))", "收益-量相关性衰减"),
    ("d1_decay_corr_av_10_5",          "rank(decay_linear(ts_corr(amount, volume, 10), 5))", "金额-量相关性衰减"),
    ("d1_decay_corr_std_rv_5_5",       "rank(decay_linear(ts_corr(ts_std(returns, 5), volume, 10), 5))", "短期波动-量相关性衰减"),
    ("d1_decay_corr_ret_vw_10_5",      "rank(decay_linear(ts_corr(returns, vwap, 10), 5))", "收益-VWAP相关性衰减"),

    # =================================================================
    # D2: 尾部风险/偏度峰度 — skew / kurt
    # 全部基于可用字段
    # =================================================================
    ("d2_neg_skew_ret_60",             "rank(negate(ts_skew(returns, 60)))", "负偏度溢价(60日收益偏度)"),
    ("d2_kurt_ret_20",                 "rank(ts_kurt(returns, 20))", "高峰度溢价(20日收益峰度)"),
    ("d2_skew_vol_20",                 "rank(ts_skew(volume, 20))", "成交量偏度变化"),
    ("d2_neg_skew_ret_40",             "rank(negate(ts_skew(returns, 40)))", "负偏度溢价(40日收益偏度)"),
    ("d2_neg_kurt_ret_60",             "rank(negate(ts_kurt(returns, 60)))", "负峰度溢价(60日收益峰度)"),
    ("d2_skew_amt_20",                 "rank(ts_skew(amount, 20))", "成交额偏度"),
    ("d2_neg_skew_amt_20",             "rank(negate(ts_skew(amount, 20)))", "负成交额偏度"),
    ("d2_kurt_amt_20",                 "rank(ts_kurt(amount, 20))", "成交额峰度"),
    ("d2_skew_vw_20",                  "rank(ts_skew(vwap, 20))", "VWAP偏度"),

    # =================================================================
    # D3: 换手率结构 — 替换 turnover_rate 为 amount/volume
    # =================================================================
    ("d3_delta_amt_20",                "rank(ts_delta(amount, 20))", "成交额短期变化(20日)"),
    ("d3_neg_corr_ret_damt5_10",       "rank(negate(ts_corr(returns, ts_delta(amount, 5), 10)))", "收益-成交额变化相关性(负)"),
    ("d3_std_amt_10",                  "rank(ts_std(amount, 10))", "成交额波动性"),
    ("d3_neg_decay_amt_10",            "rank(negate(ts_decay_linear(amount, 10)))", "成交额负衰减"),
    ("d3_delta_amt_5",                 "rank(ts_delta(amount, 5))", "成交额短期变化(5日)"),
    ("d3_zscore_amt_20",               "rank(ts_zscore(amount, 20))", "成交额Z-Score"),
    ("d3_neg_corr_ret_amt_10",         "rank(negate(ts_corr(returns, amount, 10)))", "收益-成交额负相关"),
    ("d3_neg_decay_amt_20",            "rank(negate(ts_decay_linear(amount, 20)))", "成交额负衰减(20日)"),
    ("d3_amt_div_vol",                 "rank(amount / volume)", "均价比(金额/量)"),
    ("d3_delta_amt_div_vol_10",        "rank(ts_delta(amount / volume, 10))", "均价比变化"),

    # =================================================================
    # D4: 估值动量 — 因 pe/pb/eps/roe 不可用, 改为价格变化率/标准化
    # =================================================================
    ("d4_neg_delta_close_60",          "rank(negate(ts_delta(close, 60)))", "价格下降(60日)"),
    ("d4_corr_d_close_d_ret_20_10",    "rank(ts_corr(ts_delta(close, 20), ts_delta(returns, 20), 10))", "价格变化-收益变化相关性"),
    ("d4_delta_close_20_r_mean_60",    "rank(ts_delta(close, 20) / ts_mean(close, 60))", "价格标准化变化率"),
    ("d4_neg_delta_close_20",          "rank(negate(ts_delta(close, 20)))", "价格下降(20日)"),
    ("d4_neg_delta_close_120",         "rank(negate(ts_delta(close, 120)))", "价格下降(120日)"),
    ("d4_mean_ret_20",                 "rank(ts_mean(returns, 20))", "20日均收益"),
    ("d4_corr_close_amt_20",           "rank(ts_corr(close, amount, 20))", "价额相关性"),
    ("d4_neg_delta_vw_20",             "rank(negate(ts_delta(vwap, 20)))", "VWAP下降(20日)"),
    ("d4_delta_vw_20_r_mean_60",       "rank(ts_delta(vwap, 20) / ts_mean(vwap, 60))", "VWAP标准化变化率"),

    # =================================================================
    # D5: 截面时序交叉 — group_rank / group_zscore 基于 volume/amount 分组
    # =================================================================
    ("d5_grp_rank_std_ret_20",         "group_rank(ts_std(returns, 20), volume)", "按体积分组的波动率排名"),
    ("d5_zscore_d_amt_10",             "zscore(ts_delta(amount, 10))", "成交额变化ZScore"),
    ("d5_grp_rank_corr_ca_20",         "group_rank(ts_corr(close, amount, 20), volume)", "按体积分组价额相关性排名"),
    ("d5_zscore_neg_ret",              "zscore(negate(returns))", "负收益ZScore"),
    ("d5_grp_rank_decay_corr_cv_5",    "group_rank(decay_linear(ts_corr(close, volume, 20), 5), amount)", "按金额分组价量相关性衰减"),
    ("d5_zscore_neg_vw",               "zscore(negate(vwap))", "VWAP负ZScore"),

    # =================================================================
    # D6: 时序动量截面化 — ts_argmax / ts_argmin
    # =================================================================
    ("d6_argmax_close_60",             "rank(ts_argmax(close, 60))", "最近创新高(60日)"),
    ("d6_argmin_close_60",             "rank(ts_argmin(close, 60))", "最近创新低(60日)"),
    ("d6_argmax_d_close_20_10",        "rank(ts_argmax(ts_delta(close, 20), 10))", "近期最大涨幅位置"),
    ("d6_argmax_v_sub_argmin_v_20",    "rank(ts_argmax(volume, 20) - ts_argmin(volume, 20))", "成交量位置差"),
    ("d6_argmax_ret_60",               "rank(ts_argmax(returns, 60))", "最近创新高(收益)"),
    ("d6_argmin_ret_60",               "rank(ts_argmin(returns, 60))", "最近创新低(收益)"),
    ("d6_argmax_d_amt_20_10",          "rank(ts_argmax(ts_delta(amount, 20), 10))", "成交额最大涨幅位置"),
    ("d6_argmax_close_120",            "rank(ts_argmax(close, 120))", "最近创新高(120日)"),
    ("d6_argmin_vol_60",               "rank(ts_argmin(volume, 60))", "最近成交新低"),
    ("d6_argmax_ret_sub_amin_ret_40",  "rank(ts_argmax(returns, 40) - ts_argmin(returns, 40))", "收益位置差"),
    ("d6_argmax_vol_20",               "rank(ts_argmax(volume, 20))", "最近新高(量)"),
    ("d6_argmin_close_120",            "rank(ts_argmin(close, 120))", "最近新低(120日)"),
    ("d6_argmax_amt_20",               "rank(ts_argmax(amount, 20))", "成交额新高"),
    ("d6_argmin_amt_20",               "rank(ts_argmin(amount, 20))", "成交额新低"),
]


def main():
    parser = argparse.ArgumentParser(description="生成 v20 六大方向因子数据")
    parser.add_argument("--pool", default=UNIVERSE)
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--end", default=END_DATE)
    parser.add_argument("--output", default=None, help="输出根目录 (默认 output/factor_data/v20)")
    parser.add_argument("--max-factors", type=int, default=0, help="最大因子数 (0=全部)")
    parser.add_argument("--resume", action="store_true", help="跳过已有输出文件的因子")
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else OUTPUT_BASE
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[FactorGen] 输出目录: {output_dir}")

    # ── 1. 加载数据 ────────────────────────────────────────────────
    print(f"[FactorGen] 加载数据: pool={args.pool}, {args.start}~{args.end}")
    dp = DataProvider()
    t0 = time.time()
    df = dp.load_price_data(
        stock_codes=args.pool,
        start_date=args.start,
        end_date=args.end,
    )
    if df.empty:
        print("[FactorGen] 错误: 未加载到任何数据!")
        sys.exit(1)
    print(f"[FactorGen] 数据就绪: {len(df):,} 行, {df['stock_code'].nunique()} 只股票, "
          f"日期 {df['trade_date'].min().date()}~{df['trade_date'].max().date()}, "
          f"耗时 {time.time()-t0:.1f}s")

    # ── 2. 因子计算 ────────────────────────────────────────────────
    selected = FACTORS[:args.max_factors] if args.max_factors > 0 else FACTORS
    # If --resume, skip factors with existing output files
    if args.resume:
        existing = set(f.stem for f in output_dir.glob("*.parquet") if f.stem != "_summary")
        skipped = 0
        filtered = []
        for factor in selected:
            if factor[0] in existing:
                skipped += 1
            else:
                filtered.append(factor)
        if skipped:
            print(f"[FactorGen] --resume: 跳过 {skipped} 个已存在的因子")
        selected = filtered

    summary_rows = []
    n_ok = 0
    n_fail = 0

    print(f"\n[FactorGen] 开始计算 {len(selected)} 个因子...")
    for idx, (name, expr, desc) in enumerate(selected):
        t1 = time.time()
        try:
            fn = parse_expression(expr)
            values = fn(df)
            elapsed = time.time() - t1

            # 检查结果
            if values is None or (isinstance(values, pd.Series) and values.isna().all()):
                raise ValueError("结果全部为空")

            # 构建输出 DataFrame
            if isinstance(values, pd.Series) and isinstance(values.index, pd.MultiIndex):
                out = pd.DataFrame({
                    "trade_date": values.index.get_level_values("trade_date"),
                    "stock_code": values.index.get_level_values("stock_code"),
                    "value": values.values,
                })
            else:
                out = df[["trade_date", "stock_code"]].copy()
                out["value"] = values.values if isinstance(values, pd.Series) else values

            # 去掉全 NaN 的日期行
            out = out.dropna(subset=["value"]).sort_values(["trade_date", "stock_code"])

            # 保存 parquet
            out_path = output_dir / f"{name}.parquet"
            out.to_parquet(out_path, index=False)

            n_vals = len(out)
            n_dates = out["trade_date"].nunique()
            n_stocks = out["stock_code"].nunique()
            val_mean = float(out["value"].mean())
            val_std = float(out["value"].std())

            summary_rows.append({
                "name": name, "expression": expr, "direction": desc,
                "status": "OK", "n_values": n_vals, "n_dates": n_dates,
                "n_stocks": n_stocks, "mean": round(val_mean, 6),
                "std": round(val_std, 6), "elapsed_s": round(elapsed, 2),
                "error": "",
            })
            n_ok += 1
            print(f"  [{idx+1:2d}/{len(selected)}] OK {name:<30s} {n_vals:>7,} values "
                  f"({n_stocks} stocks x {n_dates} dates) "
                  f"u={val_mean:+.4f} s={val_std:.4f} [{elapsed:.1f}s]")
        except Exception as e:
            elapsed = time.time() - t1
            summary_rows.append({
                "name": name, "expression": expr, "direction": desc,
                "status": "FAIL", "n_values": 0, "n_dates": 0,
                "n_stocks": 0, "mean": 0.0, "std": 0.0,
                "elapsed_s": round(elapsed, 2), "error": str(e)[:200],
            })
            n_fail += 1
            print(f"  [{idx+1:2d}/{len(selected)}] FAIL {name:<30s} FAIL: {str(e)[:80]}")

    # ── 3. 保存清单 ────────────────────────────────────────────────
    summary = pd.DataFrame(summary_rows)
    manifest_path = output_dir / "_manifest.csv"
    summary.to_csv(manifest_path, index=False, encoding="utf-8")

    total_time = time.time() - t0
    print(f"\n{'='*65}")
    print(f"  V20 因子数据生成完成")
    print(f"  总耗时: {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"  成功: {n_ok}/{len(selected)}  |  失败: {n_fail}/{len(selected)}")
    print(f"  输出目录: {output_dir}")
    print(f"  清单文件: {manifest_path}")

    if n_ok > 0:
        ok_summary = summary[summary["status"] == "OK"].copy()
        print(f"\n  按方向分组统计:")
        ok_summary["direction_prefix"] = ok_summary["name"].str[:2]
        for prefix in sorted(ok_summary["direction_prefix"].unique()):
            grp = ok_summary[ok_summary["direction_prefix"] == prefix]
            n_factors = len(grp)
            total_rows = grp["n_values"].sum()
            print(f"    {prefix}: {n_factors} 个因子, {total_rows:,} 总行数")

        print(f"\n  文件列表:")
        for _, row in ok_summary.iterrows():
            fsize = (output_dir / f"{row['name']}.parquet").stat().st_size
            print(f"    {row['name']:<30s} {row['n_values']:>7,} values  "
                  f"({fsize/1024:.0f} KB)")


if __name__ == "__main__":
    main()
