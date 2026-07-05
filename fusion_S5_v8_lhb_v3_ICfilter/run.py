#!/usr/bin/env python3
"""
运行入口 — S5+v8_best+LHB 三级融合策略 完整Pipeline

流程:
  数据加载 → 因子计算(5因子) → LHB事件信号注入 → IC分析 → 回测 → 报告

用法:
  python run.py                    # 完整回测 (506只CSI500)
  python run.py --quick            # 快速模式 (50只)
  python run.py --start 2025-01-01 # 自定义起始日

输出见 results/
"""
import os, sys, time, warnings
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import config
from factor_engine import compute_all_factors, cross_sectional_zscore
from backtest import run_backtest, print_results

warnings.filterwarnings("ignore")


def load_csi500_universe(data_dir: str) -> list:
    path = os.path.join(data_dir, "universe", "csi500_2026-06.txt")
    codes = [c.strip() for c in open(path).read().strip().split() if c.strip()]
    print(f"  [Universe] CSI500: {len(codes)}只成分股")
    return codes


def load_ohlcv_data(codes: list, data_dir: str,
                    start: str, end: str) -> pd.DataFrame:
    """加载CSI500成分股OHLCV日线"""
    t0 = time.time()
    stk_dir = os.path.join(data_dir, "stocks")
    frames = []

    for code in codes:
        fname = code.replace('.', '_') + '.parquet'
        fpath = os.path.join(stk_dir, fname)
        if not os.path.exists(fpath):
            continue
        try:
            d = pd.read_parquet(fpath)
        except Exception:
            continue
        cols = [c for c in ['trade_date', 'stock_code', 'open', 'high', 'low',
                            'close', 'volume', 'amount', 'pct_change', 'vwap']
                if c in d.columns]
        d = d[cols]
        d["trade_date"] = pd.to_datetime(d["trade_date"])
        frames.append(d)

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    s, e = pd.Timestamp(start), pd.Timestamp(end)
    df = df[(df["trade_date"] >= s) & (df["trade_date"] <= e)].reset_index(drop=True)

    print(f"  [OHLCV] {len(frames)}只, {len(df):,}行, "
          f"{df['trade_date'].nunique()}日, {time.time()-t0:.0f}s")
    return df


def load_moneyflow(codes: list, data_dir: str, df: pd.DataFrame) -> pd.DataFrame:
    """加载资金流 → merge到主DataFrame"""
    t0 = time.time()
    mf_dir = os.path.join(data_dir, "tushare", "moneyflow")
    frames = []

    for code in codes:
        fname = code.replace('.', '_') + '.parquet'
        fpath = os.path.join(mf_dir, fname)
        if not os.path.exists(fpath):
            continue
        try:
            m = pd.read_parquet(fpath,
                                columns=["stock_code", "trade_date",
                                         "buy_lg_vol", "sell_lg_vol"])
        except Exception:
            continue
        m["trade_date"] = pd.to_datetime(m["trade_date"])
        frames.append(m)

    if not frames:
        return df

    mf = pd.concat(frames, ignore_index=True)
    mf = mf[(mf["trade_date"] >= df["trade_date"].min()) &
            (mf["trade_date"] <= df["trade_date"].max())]

    df = df.merge(mf[["trade_date", "stock_code", "buy_lg_vol", "sell_lg_vol"]],
                  on=["trade_date", "stock_code"], how="left")
    cov = df["buy_lg_vol"].notna().mean() * 100
    print(f"  [MF] {len(frames)}只, {len(mf):,}行, merge{cov:.1f}%覆盖率, "
          f"{time.time()-t0:.0f}s")
    return df


def load_lhb(data_dir: str,
             df: pd.DataFrame) -> pd.DataFrame:
    """加载龙虎榜数据 → 生成净买入比率事件信号 → merge

    逻辑:
      - 对每只股票每天的净买额/流通市值比率
      - 多个营业部合并加总
      - 截断异常值 [-5%, +5%]
      - 无事件的股票/日期 → lhb_raw=0 (非NaN)
    
    Returns df with lhb_raw column
    """
    t0 = time.time()
    path = os.path.join(data_dir, "tushare", "lhb_detail", "lhb_detail_full.parquet")
    if not os.path.exists(path):
        print("  [LHB] ⚠ 文件不存在")
        df["lhb_raw"] = 0.0
        return df

    d = pd.read_parquet(path)
    d = d.rename(columns={"上榜日": "trade_date", "代码": "code_raw",
                          "龙虎榜净买额": "net_buy", "流通市值": "market_cap"})
    d["trade_date"] = pd.to_datetime(d["trade_date"])

    # 净买入比率 + 截断
    d["ratio"] = np.where(
        d["market_cap"] > 0, d["net_buy"] / d["market_cap"], 0
    )
    d["ratio"] = d["ratio"].clip(-0.05, 0.05)

    # 代码转换: 002655 → sz.002655
    d["stock_code"] = d["code_raw"].astype(str).str.strip().str.zfill(6).apply(
        lambda c: "sh." + c if c.startswith("6") else "sz." + c
    )

    # 同一天同一只股票 → 取净买入和
    sig = d.groupby(["trade_date", "stock_code"], as_index=False)["ratio"].sum()
    sig["ratio"] = sig["ratio"].clip(-0.05, 0.05)
    sig.rename(columns={"ratio": "lhb_raw"}, inplace=True)

    # Merge到主数据 (左连接, 无事件→NaN)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.merge(sig, on=["trade_date", "stock_code"], how="left")
    df["lhb_raw"] = df["lhb_raw"].fillna(0.0)  # 无事件→信号0

    nz = (df["lhb_raw"] != 0).sum()
    print(f"  [LHB] {len(sig):,}事件信号, merge后{nz:,}非零, "
          f"覆盖率{nz/len(df)*100:.3f}%, {time.time()-t0:.0f}s")
    return df


def run_pipeline(quick: bool = False, start_test: str = "2024-03-01"):
    total_t0 = time.time()
    data_dir = config.DATA_DIR

    # ── 1. 股票池 ──
    codes = load_csi500_universe(data_dir)
    if quick:
        codes = codes[:50]

    # ── 2. OHLCV ──
    df = load_ohlcv_data(codes, data_dir, config.START_DATE, config.END_DATE)

    # ── 3. 资金流 → merge ──
    df = load_moneyflow(codes, data_dir, df)

    # ── 4. 龙虎榜 → merge ──
    df = load_lhb(data_dir, df)

    # ── 5. 计算因子 (5因子: S5层 + v8层) ──
    # LHB层 + 其他因子: compute_all_factors 只算S5+v8
    s5_v8_keys = [k for k in config.FACTOR_KEYS_DEFAULT
                  if config.FACTOR_DEFS[k].get("layer") in ("S5", "v8_best")]
    lhb_keys = [k for k in config.FACTOR_KEYS_DEFAULT
                if config.FACTOR_DEFS[k].get("layer") == "LHB"]

    t0 = time.time()
    mf_df = df if "buy_lg_vol" in df.columns else None
    df = compute_all_factors(df, moneyflow_df=mf_df,
                             lhb_path=None,  # LHB已预merge
                             factor_keys=s5_v8_keys)
    print(f"  [Factor] S5+v8: {time.time()-t0:.1f}s")

    # ── 6. LHB zscore (手动) ──
    if lhb_keys and "lhb_raw" in df.columns:
        df["lhb_zscore"] = df.groupby("trade_date")["lhb_raw"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-10)
        )
        print(f"  [LHB] zscore计算完成")

    # ── 7. 前向收益 ──
    close_grp = df.groupby("stock_code")["close"]
    fwd_price = close_grp.transform(lambda x: x.shift(-config.FWD_HORIZON))
    df[f"fwd_ret_{config.FWD_HORIZON}"] = (fwd_price / df["close"]) - 1.0
    df[f"fwd_ret_{config.FWD_HORIZON}"] = df[
        f"fwd_ret_{config.FWD_HORIZON}"
    ].replace([np.inf, -np.inf], np.nan)

    # ── 8. 回测 ──
    factor_raw_cols = []
    factor_z_cols = []
    for k in config.FACTOR_KEYS_DEFAULT:
        nm = config.FACTOR_DEFS[k]["name"].lower()
        rc, zc = f"{nm}_raw", f"{nm}_zscore"
        if rc in df.columns:
            factor_raw_cols.append(rc)
        if zc in df.columns:
            factor_z_cols.append(zc)

    print(f"\n  [回测] 因子: {len(config.FACTOR_KEYS_DEFAULT)}个")
    print(f"         raw: {factor_raw_cols}")
    print(f"         zsc: {factor_z_cols}")

    results = run_backtest(
        df, config.FACTOR_KEYS_DEFAULT,
        factor_raw_cols, factor_z_cols,
        holding_period=config.FWD_HORIZON,
        base_top_n=config.BASE_TOP_N,
        min_top_n=config.MIN_TOP_N, max_top_n=config.MAX_TOP_N,
        dispersion_adaptive=config.DISPERSION_ADAPTIVE,
        ic_window=config.IC_WINDOW,
        ic_min_periods=config.IC_MIN_PERIODS,
        ic_method=config.IC_METHOD,
        weight_method=config.WEIGHT_METHOD,
        smooth_alpha=config.SMOOTH_ALPHA,
        smooth_enabled=config.SMOOTH_ENABLED,
        cost=config.COST,
        start_test=start_test,
        limit_filter=config.LIMIT_FILTER,
        data_dir=data_dir,
    )

    print_results(results)
    print(f"\n  [总耗时] {time.time()-total_t0:.0f}s")
    print(f"  [结果] → {config.OUTPUT_DIR}")
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="S5+v8_best+LHB 三级融合策略回测"
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--start", type=str, default=config.TEST_START)
    args = parser.parse_args()

    config.print_config()
    results = run_pipeline(quick=args.quick, start_test=args.start)

    if results.get("error"):
        print(f"\n  ❌ 回测失败: {results['error']}")
        sys.exit(1)
    else:
        print(f"\n  ✅ S5+v8_best+LHB 三级融合策略回测完成")


if __name__ == "__main__":
    main()
