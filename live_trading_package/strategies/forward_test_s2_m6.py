#!/usr/bin/env python3
"""
forward_test_s2_m6.py — S2_多源Alpha & M6_积极Alpha 真实历史 forward-test

规则:
  - 股票池: CSI500
  - 持仓: 非重叠 5 个交易日（5日"周"）
  - 入场: 信号日 close_t，选 Top 10% 做多（long-only）；外加 Long-Short 版本（做空 Bottom 10%）
  - 出场: close_{t+5}
  - 成本: 单边 0.15% (买入+卖出共 0.30%)
  - 信号定义（与 _comprehensive_evaluation.py / m6_daily_picks.py 对齐）:
      S2_多源Alpha_long_only  = 0.30*rank(pb_inv) + 0.25*rank(turnover_reverse) + 0.25*rank(high_pct_52w) + 0.20*rank(net_inflow_20)
      S2_多源Alpha_long_short  = S2_long_only(top10%) - S2_short(bottom10%)的对手盘，等额多空
      M6_积极Alpha = 0.30*rank(buy_ratio) + 0.30*rank(high_pct_52w) + 0.20*rank(MF_composite) + 0.20*rank(anti_beta)
        MF_composite = (rank(buy_ratio) + rank(sell_reverse) + rank(net_inflow_5)) / 3

输出:
  1. 控制台: IS / OOS25 / OOS26 三段统计 + 周度日志
  2. results/forward_test_s2_m6_weekly.csv  — 每周收益
  3. results/forward_test_s2_m6_summary.json — 总结指标

运行:
  .venv/bin/python strategies/forward_test_s2_m6.py
"""
import os, sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SIGNALS_PATH = ROOT / "factor" / "releases" / "v7_20260623_因子全景评估与策略发布" / "daily_data" / "FACTOR_SIGNALS_CSI500.parquet"
RET_1D_PATH   = ROOT / "data" / "fwd_ret_1d.parquet"
RET_5D_PATH   = ROOT / "data" / "fwd_ret_5d.parquet"
RET_PANEL_PATH = ROOT / "data" / "returns_panel.parquet"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(exist_ok=True)

COST = 0.0015           # 单边成本
HOLDING = 5             # 5 个交易日
TOP_PCT = 0.10          # Top 10% 多头
BOT_PCT = 0.10          # Bottom 10% 空头（仅 long-short 用）


def cs_rank(s: pd.Series) -> pd.Series:
    return s.groupby(s.index.get_level_values("trade_date")).rank(pct=True)


def cs_zscore(s: pd.Series) -> pd.Series:
    g = s.groupby(s.index.get_level_values("trade_date"))
    return (s - g.transform("mean")) / (g.transform("std") + 1e-10)


def build_signal(df: pd.DataFrame, strategy: str) -> pd.Series:
    """单日截面加权 rank。返回 signal pandas.Series，索引与 df 一致。"""
    if strategy == "S2_long_only":
        f_pb   = cs_rank(df["pb_inv"])
        f_tr   = cs_rank(df["turnover_reverse"])
        f_h52  = cs_rank(df["high_pct_52w"])
        f_mf20 = cs_rank(df["net_inflow_20"])
        sig = 0.30*f_pb + 0.25*f_tr + 0.25*f_h52 + 0.20*f_mf20
    elif strategy == "S2_long_short":
        # 同样的信号，调用方决定用 top10% 和 bottom10%
        f_pb   = cs_rank(df["pb_inv"])
        f_tr   = cs_rank(df["turnover_reverse"])
        f_h52  = cs_rank(df["high_pct_52w"])
        f_mf20 = cs_rank(df["net_inflow_20"])
        sig = 0.30*f_pb + 0.25*f_tr + 0.25*f_h52 + 0.20*f_mf20
    elif strategy == "M6":
        f15 = cs_rank(df["buy_ratio"])
        f7  = cs_rank(df["high_pct_52w"])
        mf_comp = (df["buy_ratio"].groupby(level="trade_date").rank(pct=True)
                   + df["sell_reverse"].groupby(level="trade_date").rank(pct=True)
                   + df["net_inflow_5"].groupby(level="trade_date").rank(pct=True)) / 3.0
        f_mf = cs_rank(mf_comp)
        f10 = cs_rank(df["anti_beta"])
        sig = 0.30*f15 + 0.30*f7 + 0.20*f_mf + 0.20*f10
    else:
        raise ValueError(strategy)
    return sig.groupby(level="trade_date").rank(pct=True)


def forward_test(sig_df: pd.DataFrame, ret5d: pd.DataFrame, strategy: str, period_dates) -> pd.DataFrame:
    """
    sig_df: 含 trade_date/stock_code/signal 列
    ret5d:  含 trade_date/stock_code/fwd_ret (实际 t→t+5 close 收益，未扣费)
    返回每个交易日的 portfolio return（按 entry_date 对齐）
    """
    sig_df = sig_df.merge(ret5d[["trade_date","stock_code","fwd_ret"]],
                          on=["trade_date","stock_code"], how="inner")

    rows = []
    for entry_date in period_dates:
        day = sig_df[sig_df["trade_date"] == entry_date]
        if len(day) < 20:
            continue
        n_top = max(1, int(len(day) * TOP_PCT))
        day_sorted = day.sort_values("signal", ascending=False)

        top = day_sorted.head(n_top)
        long_ret = top["fwd_ret"].mean()

        if strategy == "S2_long_short":
            n_bot = max(1, int(len(day) * BOT_PCT))
            bot = day_sorted.tail(n_bot)
            short_ret = -bot["fwd_ret"].mean()   # 做空对手盘的反向收益
            port_ret = (long_ret + short_ret) / 2.0
        else:
            port_ret = long_ret

        # 减去买卖双边成本（注意 fwd_ret 是单边净收益，再扣卖出端 0.15%）
        port_ret -= COST

        rows.append({"entry_date": entry_date, "ret": port_ret,
                     "n_long": n_top, "n_short": int(strategy == "S2_long_short") * n_top if strategy == "S2_long_short" else 0})

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["cum_ret"] = (1 + out["ret"]).cumprod() - 1
    out["week_id"] = pd.to_datetime(out["entry_date"]).dt.strftime("W%U")
    return out


def stats(period_df: pd.DataFrame) -> dict:
    if period_df.empty or len(period_df) < 2:
        return {"n":0}
    r = period_df["ret"].values
    cum = (1 + r).prod() - 1
    ann = r.mean() * (252 / HOLDING)
    vol = r.std() * np.sqrt(252 / HOLDING)
    sharpe = (ann - 0.02) / vol if vol > 1e-8 else 0
    eq = np.cumprod(1 + r)
    dd = (eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)
    mdd = dd.min()
    win = (r > 0).mean()
    return {
        "n": len(r),
        "ann_ret_pct": round(ann*100, 2),
        "ann_vol_pct": round(vol*100, 2),
        "sharpe": round(sharpe, 3),
        "mdd_pct": round(mdd*100, 2),
        "cum_ret_pct": round(cum*100, 2),
        "win_rate": round(win, 3),
        "best_pct": round(r.max()*100, 2),
        "worst_pct": round(r.min()*100, 2),
    }


def weekly_breakdown(df: pd.DataFrame, year: int) -> pd.DataFrame:
    df = df.copy()
    df["week"] = pd.to_datetime(df["entry_date"]).dt.isocalendar().week
    df = df[df["entry_date"].dt.year == year]
    g = df.groupby("week").agg(
        n=("ret","size"),
        ret=("ret","sum"),
        cum=("cum_ret","last"),
    ).reset_index()
    g["ret_pct"] = (g["ret"]*100).round(2)
    g["cum_pct"] = (g["cum"]*100).round(2)
    return g[["week","n","ret_pct","cum_pct"]]


def main():
    print("="*100)
    print("  S2_多源Alpha & M6_积极Alpha — 真实历史 forward-test")
    print("  股票池: CSI500 | 持仓: 5日 | 单边成本: 0.15%")
    print("="*100)

    if not SIGNALS_PATH.exists():
        sys.exit(f"signals 文件不存在: {SIGNALS_PATH}")

    print("\n[1] 加载因子信号...")
    signals = pd.read_parquet(SIGNALS_PATH)
    print(f"  shape: {signals.shape}, date range: {signals['trade_date'].min()} ~ {signals['trade_date'].max()}")

    # only csi500 universe already filtered
    signals = signals.set_index(["trade_date", "stock_code"]).sort_index()

    print("\n[2] 加载 5 日前瞻收益...")
    ret5d = pd.read_parquet(RET_5D_PATH)
    # fwd_ret 列以百分号存储（5.20 = +5.2%）→ 转换为小数
    ret5d["fwd_ret"] = pd.to_numeric(ret5d["fwd_ret"], errors="coerce") / 100.0
    # 5 日累计涨幅理论上限 ±200%（含停牌恢复等极端值），裁剪避免单期异常拖累
    ret5d["fwd_ret"] = ret5d["fwd_ret"].clip(-2.0, 2.0)
    ret5d = ret5d.dropna(subset=["fwd_ret"])
    print(f"  5d ret rows: {len(ret5d):,}  范围: [{ret5d['fwd_ret'].min():.3f}, {ret5d['fwd_ret'].max():.3f}]")

    # 取 signals 里出现的 stock_code / trade_date 子集，加速
    idx = signals.reset_index()[["trade_date","stock_code"]].drop_duplicates()
    ret5d = ret5d.merge(idx, on=["trade_date","stock_code"], how="inner")
    print(f"  intersected: {len(ret5d):,}")

    # ── 选需要跑的交易日 ──
    trading_dates = sorted(signals.reset_index()["trade_date"].unique())
    print(f"  可信号日数: {len(trading_dates)}")

    # 非重叠 5 日持仓
    entry_dates = trading_dates[::HOLDING]
    print(f"  入场日数（每5日取一日）: {len(entry_dates)}")

    # ── 三段划分 ──
    IS_END = pd.Timestamp("2024-12-31")
    OOS25_END = pd.Timestamp("2025-12-31")
    is_dates  = [d for d in entry_dates if d <= IS_END]
    o25_dates = [d for d in entry_dates if IS_END < d <= OOS25_END]
    o26_dates = [d for d in entry_dates if d > OOS25_END]
    print(f"  IS(2023-24): {len(is_dates)} | OOS25: {len(o25_dates)} | OOS26: {len(o26_dates)}")

    results = {}
    weekly_csv = None
    for strat in ["S2_long_only", "S2_long_short", "M6"]:
        print(f"\n[3] 计算 strategy={strat}...")
        sig = build_signal(signals, strat)
        sig_df = pd.DataFrame({"signal": sig}).reset_index()

        ft = forward_test(sig_df, ret5d, strat, entry_dates)
        if ft.empty:
            print(f"  EMPTY — 跳过")
            continue

        s_full = stats(ft)
        s_is   = stats(ft[ft["entry_date"].dt.year.isin([2023,2024])])
        s_o25  = stats(ft[ft["entry_date"].dt.year == 2025])
        s_o26  = stats(ft[ft["entry_date"].dt.year == 2026])

        results[strat] = {
            "IS_2023_24": s_is,
            "OOS_2025": s_o25,
            "OOS_2026": s_o26,
            "FULL": s_full,
        }
        print(f"\n  {'段':12s} {'N':>4s} {'年化%':>7s} {'Sharpe':>7s} {'MDD%':>7s} {'累计%':>7s} {'胜率':>6s} {'最大涨':>7s} {'最大跌':>7s}")
        for label, key in [("IS 2023-24","IS_2023_24"),("OOS 2025","OOS_2025"),("OOS 2026","OOS_2026"),("FULL","FULL")]:
            s = results[strat][key]
            if s.get("n",0) >= 2:
                print(f"  {label:12s} {s['n']:>4d} {s['ann_ret_pct']:>7.2f} {s['sharpe']:>7.3f} {s['mdd_pct']:>7.2f} {s['cum_ret_pct']:>7.2f} {s['win_rate']:>6.1%} {s['best_pct']:>7.2f} {s['worst_pct']:>7.2f}")
            else:
                print(f"  {label:12s} N<2")

        # 2026 周度细节
        print(f"\n  === 2026 周度（OOS26）===")
        w26 = weekly_breakdown(ft, 2026)
        print(f"  {'周':4s} {'N':>3s} {'ret%':>7s} {'cum%':>7s}")
        for _, r in w26.iterrows():
            print(f"  W{int(r['week']):02d} {int(r['n']):>3d} {r['ret_pct']:>7.2f} {r['cum_pct']:>7.2f}")
        # 是否有连续 5 周回调？— M6 报告显示 W20-W24 在报告里 = -0.99%, -1.07%, -0.28%, -0.46%, -2.53%
        win26 = (w26["ret_pct"] > 0).sum()
        print(f"  W10-W24 胜率: {win26}/{len(w26)} = {win26/len(w26)*100:.0f}% 周均 {w26['ret_pct'].mean():+.2f}%")

        ft["strategy"] = strat
        weekly_csv = ft if weekly_csv is None else pd.concat([weekly_csv, ft], ignore_index=True)

    # ── 输出 ──
    weekly_csv = weekly_csv[["strategy","entry_date","ret","cum_ret","n_long"]]
    weekly_csv.to_csv(OUT_DIR / "forward_test_s2_m6_weekly.csv", index=False)
    with open(OUT_DIR / "forward_test_s2_m6_summary.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[输出] {OUT_DIR/'forward_test_s2_m6_weekly.csv'}")
    print(f"[输出] {OUT_DIR/'forward_test_s2_m6_summary.json'}")

    print("\n" + "="*100)
    print("  最终实盘判断")
    print("="*100)
    for strat in ["S2_long_only","S2_long_short","M6"]:
        if strat not in results: continue
        s = results[strat]
        o26 = s.get("OOS_2026", {})
        if o26.get("n",0) < 2:
            print(f"  {strat:18s}  OOS26 数据不足")
            continue
        verdict = "可实盘" if o26["sharpe"] > 0.7 and o26["mdd_pct"] > -15 else ("小仓试水" if o26["sharpe"] > 0 else "不建议实盘")
        print(f"  {strat:18s}  OOS26 Sharpe={o26['sharpe']:>6.3f}  MDD={o26['mdd_pct']:>6.2f}%  累计={o26['cum_ret_pct']:>6.2f}%  → {verdict}")


if __name__ == "__main__":
    main()