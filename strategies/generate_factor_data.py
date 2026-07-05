#!/usr/bin/env python3
"""
生成最近5年天级因子数据 (2021-01-01 ~ 2026-06-30)
跨 CSI500 / HS300 / CSI1000 / CSI2000

因子定义与 multi_universe_2026_eval.py 保持完全一致,
并加入6个新增补充因子 (短反/振幅/日内位置/量比/乖离率/非流动性).

输出:
  output/research/factor_data/
    ├── csi500_factors_5y.parquet
    ├── hs300_factors_5y.parquet
    ├── csi1000_factors_5y.parquet
    ├── csi2000_factors_5y.parquet
    ├── all_stocks_factors_5y.parquet  (合并去重后)
    └── factor_metadata.json
"""

import sys, os, warnings, time, json
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

OUTPUT_DIR = "output/research/factor_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════
# 因子定义
# ══════════════════════════════════════════════════════════════════

FACTORS = []

def reg(name, family, compute_fn, desc=""):
    FACTORS.append({"name": name, "family": family, "compute": compute_fn, "desc": desc})

def safe_rank(series):
    return series.rank(pct=True, method="average")

# ── 1. 动量 (4) ──
reg("mom_5",              "动量",     lambda g: g["returns"].rolling(5).sum().fillna(0))
reg("mom_10",             "动量",     lambda g: g["returns"].rolling(10).sum().fillna(0))
reg("mom_20",             "动量",     lambda g: g["returns"].rolling(20).sum().fillna(0))
reg("mom_60",             "动量",     lambda g: g["returns"].rolling(60).sum().fillna(0))

# ── 2. 低波 (2) ──
reg("low_vol_20",         "低波",     lambda g: -g["returns"].rolling(20).std().fillna(999))
reg("low_vol_60",         "低波",     lambda g: -g["returns"].rolling(60).std().fillna(999))

# ── 3. VWAP/技术 (3) ──
reg("vwap_ratio",         "VWAP",    lambda g: (g["vwap"] / g["close"].replace(0, np.nan)).fillna(1))
reg("zs_close_20",        "技术",     lambda g: ((g["close"] - g["close"].rolling(20).mean()) / g["close"].rolling(20).std().replace(0, np.nan)).fillna(0))
reg("bollinger",          "技术",     lambda g: ((g["close"] - g["close"].rolling(20).mean()) / (g["close"].rolling(20).std()*2).replace(0, np.nan)).fillna(0))

# ── 4. 52周动量 (1) ──
reg("high_pct_52w",       "动量",     lambda g: (g["close"] / g["high"].rolling(252).max().replace(0, np.nan)).fillna(0))

# ── 5. 量价协方差 (2) ──
reg("cov_ret_vol_5",      "量价协方差", lambda g: -g["returns"].rolling(5).corr(g["pct_change"]).fillna(0))
reg("cov_vr_10",          "量价协方差", lambda g: -g["returns"].rolling(10).corr(g.get("volume", g["close"])).fillna(0))

# ── 6. 换手率 (2) ──
reg("low_turnover_20",    "换手率",    lambda g: -g.get("turnover_rate_f", g["volume"]*0).rolling(20).mean().fillna(0))
reg("turnover_reverse",   "换手率",    lambda g: -g.get("turnover_rate_f", g.get("volume", pd.Series(0, index=g.index))*0).fillna(0))

# ── 7. 资金流 (5) ──
reg("buy_ratio",          "资金流",    lambda g: (g["buy_lg_vol"] / (g["buy_lg_vol"] + g["sell_lg_vol"]).replace(0, np.nan)).fillna(0.5))
reg("sell_reverse",       "资金流",    lambda g: -g["sell_lg_vol"].fillna(0))
reg("net_inflow_5",       "资金流",    lambda g: g["net_mf_vol"].fillna(0).rolling(5).mean())
reg("net_inflow_20",      "资金流",    lambda g: g["net_mf_vol"].fillna(0).rolling(20).mean())
reg("neg_buy_lg_vol",     "资金流",    lambda g: -g["buy_lg_vol"].fillna(0))

# ── 8. 两融 (3) ──
reg("rzye_delta_5",       "两融",     lambda g: g["rzye"].ffill().diff(5))
reg("rzye_avdiff_10",     "两融",     lambda g: (g["rzye"].ffill() - g["rzye"].ffill().rolling(10).mean()))
reg("rzye_mom_20",        "两融",     lambda g: g.get("rzye", pd.Series(0, index=g.index)).ffill().diff(20) / (g.get("rzye", pd.Series(1, index=g.index)).ffill().abs().replace(0, np.nan).clip(lower=0.001)))

# ── 9. 价值/市值 (4) ──
reg("pe_inv",             "价值",     lambda g: safe_rank(-g["pe"].fillna(999)))
reg("pb_inv",             "价值",     lambda g: safe_rank(-g["pb"].fillna(999)))
reg("ps_inv",             "价值",     lambda g: safe_rank(-g["ps"].fillna(999)))
reg("market_cap",         "市值",     lambda g: -g.get("total_mv", g.get("circ_mv", g["volume"]*0)).fillna(0))

# ── 10. 抗Beta (1) ──
reg("anti_beta",          "抗Beta",   lambda g: -g["returns"].rolling(60).corr(g["returns"].rolling(20).mean()).fillna(0))

# ── 11. 学术因子 (11 个) ──
reg("ac_mom_reversal",    "学术",     lambda g: -g["returns"].rolling(5).sum().fillna(0))
reg("ac_low_vol",         "学术",     lambda g: -g["returns"].rolling(20).std().fillna(999))
reg("ac_mom_60",          "学术",     lambda g: g["close"].diff(60) / g["close"].rolling(60).std().replace(0, np.nan))
reg("ac_trend",           "学术",     lambda g: g["close"].diff(60) / g["close"].rolling(20).std().replace(0, np.nan))
reg("ac_52w_high",        "学术",     lambda g: g["close"] / g["close"].rolling(252).max().replace(0, np.nan))
reg("ac_vol_mom",         "学术",     lambda g: (g["close"].diff(20) * -g["returns"].rolling(10).std()).fillna(0))
reg("ac_industry_mom",    "学术",     lambda g: g["returns"].rolling(20).mean().fillna(0) * -g["returns"].rolling(5).std().fillna(999))
reg("ac_residual_mom",    "学术",     lambda g: (g["close"].diff(60) - g["close"].diff(60).rolling(60).mean()).fillna(0))
reg("ac_value_pb",        "学术",     lambda g: safe_rank(-g["pb"].fillna(999)))
reg("ac_small_mv",        "学术",     lambda g: -g["total_mv"].fillna(0))
reg("ac_earnings_mom",    "学术",     lambda g: g.get("eps", pd.Series(0, index=g.index)).diff(1).fillna(0) * g["close"].diff(10).fillna(0) / g["close"].replace(0, np.nan))
reg("ac_pair_trade",      "学术",     lambda g: -g["close"].diff(20).fillna(0) * g["returns"].rolling(60).mean().fillna(0))
reg("ac_fscore",          "学术",     lambda g: (
    safe_rank(g.get("roe", pd.Series(0.5, index=g.index)).fillna(0.5))
    + safe_rank(g.get("eps", pd.Series(0, index=g.index)).diff(1).fillna(0))
    + safe_rank(-g["returns"].rolling(5).sum().fillna(0))
))

# ── 12. 新增补充因子 (6) ──
reg("short_term_reversal","反转",     lambda g: -g["returns"].fillna(0))
reg("high_low_range",     "振幅",     lambda g: ((g["high"] - g["low"]) / g["close"].replace(0, np.nan)).fillna(0))
reg("close_position",     "日内",     lambda g: ((g["close"] - g["low"]) / (g["high"] - g["low"] + 1e-10)).fillna(0.5))
reg("volume_ratio_5",     "量比",     lambda g: (g["volume"] / g["volume"].rolling(5).mean().replace(0, np.nan)).fillna(1))
reg("bias_ratio",         "乖离率",   lambda g: ((g["close"] - g["close"].rolling(20).mean()) / g["close"].rolling(20).mean().replace(0, np.nan)).fillna(0))
reg("amihud_illiq",       "非流动性", lambda g: (abs(g["returns"]) / g["volume"].replace(0, np.nan)).fillna(0))

FACTOR_NAMES = [f["name"] for f in FACTORS]
print(f"  ✅ {len(FACTORS)} 个因子已定义")
print(f"     {', '.join(FACTOR_NAMES)}")


# ══════════════════════════════════════════════════════════════════
# 逐因子计算 (带逐股票异常保护)
# ══════════════════════════════════════════════════════════════════

def compute_single_factor(name, compute_fn, df):
    """
    计算单个因子在 df 中所有股票上的值.
    返回 pd.Series, index 与 df 对齐 (same integer index).
    若完全失败则返回 None.
    """
    result = pd.Series(np.full(len(df), np.nan), index=df.index, name=name)
    ok_count = 0
    for code, grp in df.groupby("stock_code"):
        try:
            g = grp.sort_values("trade_date")
            sig = compute_fn(g)
            if sig is not None:
                n = len(sig) if hasattr(sig, "__len__") else len(g)
                vals = sig.values if hasattr(sig, "values") else np.full(n, np.nan)
                result.loc[grp.index] = vals[:len(grp)]
                ok_count += 1
        except Exception:
            pass
    if ok_count == 0:
        return None
    return result


# ══════════════════════════════════════════════════════════════════
# 单宇宙处理
# ══════════════════════════════════════════════════════════════════

def process_universe(universe, data_start="2020-01-01",
                     output_start="2021-01-01", output_end="2026-06-30"):
    t0 = time.time()
    from qsearch.data.provider import DataProvider
    prov = DataProvider()

    print(f"\n{'='*60}")
    print(f"  宇宙: {universe}")
    print(f"  数据加载: {data_start} ~ {output_end}  |  输出: {output_start} ~ {output_end}")
    print(f"{'='*60}")

    # ── 1. 加载价格 ──
    df = prov.load_price_data(universe=universe, start_date=data_start, end_date=output_end)
    if df is None or len(df) == 0:
        print(f"  ❌ 无法加载 {universe}")
        return None
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    df["returns"] = df.groupby("stock_code")["close"].pct_change().fillna(0)
    stock_list = df["stock_code"].unique().tolist()
    print(f"  宇宙规模: {df['stock_code'].nunique()} 股票, {df['trade_date'].nunique()} 交易日")

    # ── 2. Tushare 合并 ──
    try:
        ts = prov.load_all_tushare(["daily_basic", "margin_detail", "moneyflow"],
                                   stock_list, data_start, output_end)
        if ts is not None and len(ts) > 0:
            ts["trade_date"] = pd.to_datetime(ts["trade_date"])
            merge_on = [c for c in ["stock_code", "trade_date"]
                        if c in df.columns and c in ts.columns]
            extra = [c for c in ts.columns if c not in df.columns and c not in merge_on]
            if extra:
                df = df.merge(ts[merge_on + extra], on=merge_on, how="left")
                print(f"  合并 Tushare: {len(extra)} 字段")
    except Exception as e:
        print(f"  ⚠️ Tushare: {e}")

    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # ── 3. 因子计算 ──
    t_factor = time.time()
    factor_cols = {}
    for fi, fdef in enumerate(FACTORS, 1):
        ft0 = time.time()
        ser = compute_single_factor(fdef["name"], fdef["compute"], df)
        if ser is not None:
            factor_cols[fdef["name"]] = ser.fillna(0).values
            elapsed = time.time() - ft0
            n_nan = pd.isna(ser).sum()
            print(f"  [{fi:02d}/{len(FACTORS)}] {fdef['name']:<24} {elapsed:>5.1f}s  "
                  f"(NaN={n_nan:,})")
        else:
            factor_cols[fdef["name"]] = np.zeros(len(df))
            print(f"  [{fi:02d}/{len(FACTORS)}] {fdef['name']:<24} {'— 完全失败':>10}")

    print(f"  因子计算: {time.time()-t_factor:.0f}s")

    # ── 4. 组装输出 ──
    out = pd.DataFrame({
        "trade_date": df["trade_date"],
        "stock_code": df["stock_code"],
        "universe": universe,
    })
    for name in FACTOR_NAMES:
        out[name] = factor_cols[name]

    # 裁切到输出范围
    mask = (out["trade_date"] >= output_start) & (out["trade_date"] <= output_end)
    out = out.loc[mask].reset_index(drop=True)

    # ── 5. 保存单宇宙 ──
    fpath = os.path.join(OUTPUT_DIR, f"{universe}_factors_5y.parquet")
    out.to_parquet(fpath, compression="zstd", index=False)
    size_mb = os.path.getsize(fpath) / 1e6
    print(f"\n  ✅ {universe}: {len(out):,} 行 × {len(out.columns)} 列  ({size_mb:.0f} MB)")
    print(f"     保存到 {fpath}")
    print(f"     总耗时: {time.time()-t0:.0f}s")
    return out


def merge_all_universes():
    """合并所有宇宙并去重."""
    print(f"\n{'='*60}")
    print(f"  合并去重")
    print(f"{'='*60}")

    parts = []
    for u in ["csi500", "hs300", "csi1000", "csi2000"]:
        p = os.path.join(OUTPUT_DIR, f"{u}_factors_5y.parquet")
        if os.path.exists(p):
            df = pd.read_parquet(p)
            parts.append(df)
            print(f"  ✅ {u}: {len(df):,} 行")

    if not parts:
        print("  ❌ 无数据")
        return

    comb = pd.concat(parts, ignore_index=True)
    before = len(comb)
    comb = comb.drop_duplicates(subset=["stock_code", "trade_date"], keep="first")
    comb = comb.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    print(f"  去重: {before:,} → {len(comb):,} (移除 {before-len(comb):,})")

    fpath = os.path.join(OUTPUT_DIR, "all_stocks_factors_5y.parquet")
    comb.to_parquet(fpath, compression="zstd", index=False)
    size_mb = os.path.getsize(fpath) / 1e6
    print(f"\n  ✅ 合并文件: {fpath}")
    print(f"     大小: {size_mb:.0f} MB")
    print(f"     股票: {comb['stock_code'].nunique():,}")
    print(f"     天数: {comb['trade_date'].nunique():,}")
    print(f"     行数: {len(comb):,}")
    print(f"     列数: {len(comb.columns)}")

    # 因子元数据
    meta = {
        "generated_at": datetime.now().isoformat(),
        "n_factors": len(FACTOR_NAMES),
        "n_stocks": int(comb["stock_code"].nunique()),
        "n_dates": int(comb["trade_date"].nunique()),
        "n_rows": len(comb),
        "date_range": [str(comb["trade_date"].min()), str(comb["trade_date"].max())],
        "factors": [{"name": f["name"], "family": f["family"], "desc": f["desc"]}
                    for f in FACTORS],
    }
    meta_path = os.path.join(OUTPUT_DIR, "factor_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"  ✅ 元数据: {meta_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--universes", nargs="+",
                    default=["csi500", "hs300", "csi1000", "csi2000"])
    ap.add_argument("--data-start", default="2020-01-01")
    ap.add_argument("--output-start", default="2021-01-01")
    ap.add_argument("--output-end", default="2026-06-30")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    t_all = time.time()

    if not args.merge_only:
        for u in args.universes:
            process_universe(u, args.data_start, args.output_start, args.output_end)

    merge_all_universes()

    print(f"\n{'='*60}")
    print(f"  全部完成! 总耗时: {time.time()-t_all:.0f}s")
    print(f"  输出目录: {OUTPUT_DIR}/")
    print(f"{'='*60}")
