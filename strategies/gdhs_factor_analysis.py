#!/usr/bin/env python3
"""
GDHS 股东户数因子分析 — 轻量级验证 (v2: 批量优化)
======================================================
验证逻辑:
  股东户数减少 = 筹码集中 = 可能的大户/机构吸筹 → 预期上涨

方法:
  1. 取GDHS实际变化日期 (report dates)
  2. 每个变化日, 计算后续5/10/20日收益
  3. 按gdhs_change_pct分组, 看收益差异
  4. 批量读取 (每只股票读一次价格文件, 避免重复)

用法:
  .venv/bin/python strategies/gdhs_factor_analysis.py
  输出: output/gdhs_factor/ 下含分析结果
"""

import sys, os, warnings, json, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "output", "gdhs_factor")
os.makedirs(OUTPUT_DIR, exist_ok=True)
STOCK_DIR = os.path.join(ROOT, "data", "stocks")
GDHS_FILE = os.path.join(ROOT, "data", "tushare", "gdhs_daily_rebuilt.parquet")


def _sc_to_f(sc):
    """'sh.600000' → 'sh_600000'"""
    return sc.replace(".", "_")


def load_gdhs_events(start="2021-01-01", end="2025-12-31"):
    """加载GDHS变化事件 (只取实际有变化的日期)"""
    t0 = time.time()
    print(f"加载GDHS: {start}~{end}...", flush=True)

    gdhs = pd.read_parquet(GDHS_FILE,
        columns=["stock_code", "trade_date", "gdhs_change_pct",
                 "gdhs_count_current", "top10_total_ratio"])
    gdhs["trade_date"] = pd.to_datetime(gdhs["trade_date"])
    gdhs = gdhs[(gdhs["trade_date"] >= start) & (gdhs["trade_date"] <= end)]
    gdhs = gdhs.sort_values(["stock_code", "trade_date"])

    # Mark change dates
    gdhs["changed"] = gdhs.groupby("stock_code")["gdhs_count_current"] \
        .transform(lambda x: x != x.shift(1))

    events = gdhs[gdhs["changed"]].copy()
    print(f"  {len(gdhs):,}行 → {len(events):,}变化事件 "
          f"({events['trade_date'].nunique()}天, {events['stock_code'].nunique()}股) "
          f"[{time.time()-t0:.1f}s]", flush=True)
    return events


def compute_forward_returns_batch(events, horizons=[5, 10, 20]):
    """批量读取股票价格, 计算前向收益"""
    t0 = time.time()
    print(f"计算前向收益 (horizons={horizons})...", flush=True)

    results = []
    total_stocks = events["stock_code"].nunique()
    stock_groups = list(events.groupby("stock_code"))

    for si, (sc, grp) in enumerate(stock_groups):
        if si % 100 == 0:
            print(f"  股票 {si}/{total_stocks} ({si/total_stocks*100:.0f}%)", end="\r", flush=True)

        fcode = _sc_to_f(sc)
        fpath = os.path.join(STOCK_DIR, f"{fcode}.parquet")
        if not os.path.exists(fpath):
            continue

        try:
            stk = pd.read_parquet(fpath, columns=["trade_date", "close"])
        except Exception:
            continue

        stk["trade_date"] = pd.to_datetime(stk["trade_date"])
        stk = stk.sort_values("trade_date").reset_index(drop=True)
        closes = stk["close"].values
        tdates = stk["trade_date"].values
        n = len(closes)

        for _, ev in grp.iterrows():
            dt = ev["trade_date"]
            # Find matching index
            matches = np.where(tdates == dt)[0]
            if len(matches) == 0:
                continue
            idx = matches[0]
            ep = closes[idx]
            if np.isnan(ep) or ep == 0:
                continue

            res = {
                "stock_code": sc,
                "trade_date": dt,
                "gdhs_change_pct": ev["gdhs_change_pct"],
                "gdhs_count_current": ev["gdhs_count_current"],
                "top10_total_ratio": ev["top10_total_ratio"],
            }
            for h in horizons:
                ex = idx + h
                if ex < n:
                    xp = closes[ex]
                    res[f"fwd{h}"] = float(xp / ep - 1) if not np.isnan(xp) else None
                else:
                    res[f"fwd{h}"] = None

            if any(res.get(f"fwd{h}") is not None for h in horizons):
                results.append(res)

    df = pd.DataFrame(results)
    print(f"\n  前向收益: {len(df)}有效事件 "
          f"[{time.time()-t0:.1f}s]", flush=True)

    for h in horizons:
        col = f"fwd{h}"
        if col in df.columns:
            v = df[col].dropna()
            print(f"    Fwd{h}: mean={v.mean()*100:.2f}% "
                  f"median={v.median()*100:.2f}% "
                  f"胜率={(v>0).mean():.1%}", flush=True)

    return df


def analyze_gdhs_signal(df):
    """GDHS因子分析"""
    print("\n" + "=" * 70)
    print("  GDHS 股东户数因子分析")
    print("=" * 70)

    chg = df["gdhs_change_pct"].dropna()
    df = df[df["gdhs_change_pct"].notna()].copy()

    # Deciles
    try:
        df["dec"] = pd.qcut(df["gdhs_change_pct"], 10, labels=False, duplicates="drop")
    except ValueError:
        df["dec"] = pd.qcut(df["gdhs_change_pct"], min(5, df["gdhs_change_pct"].nunique()),
                           labels=False, duplicates="drop")

    print(f"\n── 按gdhs_change_pct十分组 ──")
    hdr = f"  {'Dec':>4} {'N':>6} {'chg均值':>8} {'Fwd5%':>8} {'Fwd10%':>8} {'Fwd20%':>8}"
    print(hdr)
    for d in sorted(df["dec"].dropna().unique()):
        sub = df[df["dec"] == d]
        n = len(sub)
        c = sub["gdhs_change_pct"].mean()
        f5 = sub["fwd5"].dropna().mean() * 100 if "fwd5" in sub else 0
        f10 = sub["fwd10"].dropna().mean() * 100 if "fwd10" in sub else 0
        f20 = sub["fwd20"].dropna().mean() * 100 if "fwd20" in sub else 0
        print(f"  {d:>4} {n:>6} {c:>7.1f}% {f5:>7.2f}% {f10:>7.2f}% {f20:>7.2f}%")

    # Negative vs Positive
    print(f"\n── 负变化 vs 正变化 ──")
    for label, mask in [
        ("GDHS减少(cnt<0)", df["gdhs_change_pct"] < 0),
        ("GDHS增加(cnt>0)", df["gdhs_change_pct"] > 0),
        ("GDHS显著减少(< -10%)", df["gdhs_change_pct"] < -10),
    ]:
        sub = df[mask]
        n = len(sub)
        if n == 0:
            continue
        print(f"  {label}: N={n}")
        for h in [5, 10, 20]:
            col = f"fwd{h}"
            if col not in sub:
                continue
            v = sub[col].dropna()
            if len(v) < 3:
                continue
            print(f"    Fwd{h}: mean={v.mean()*100:.2f}% "
                  f"med={v.median()*100:.2f}% 胜率={(v>0).mean():.1%}")

    # IC
    print(f"\n── Spearman Rank IC ──")
    try:
        from scipy.stats import spearmanr
        for h in [5, 10, 20]:
            col = f"fwd{h}"
            if col not in df or df[col].isna().sum() > len(df) * 0.5:
                continue
            v = df[["gdhs_change_pct", col]].dropna()
            if len(v) < 30:
                continue
            rho, p = spearmanr(v["gdhs_change_pct"], v[col])
            sig = "✓ sig" if p < 0.05 else "~ ns"
            print(f"  GDHS vs Fwd{h}: ρ={rho:.4f} (p={p:.4f}) {sig}")
    except ImportError:
        print("  (需要scipy.stats.spearmanr)")

    # Threshold-based strategy
    print(f"\n── GDHS阈值策略 (买入后持10天) ──")
    for thresh in [-0.5, -1, -2, -5, -10, -20, -50]:
        sig = df[df["gdhs_change_pct"] < thresh]
        n = len(sig)
        if n < 5:
            continue
        for h in [10]:
            col = f"fwd{h}"
            if col not in sig:
                continue
            v = sig[col].dropna()
            if len(v) < 3:
                continue
            print(f"  GDHS < {thresh:>6}%: N={len(v):>5} "
                  f"Fwd{h}: mean={v.mean()*100:>6.2f}% "
                  f"med={v.median()*100:>6.2f}% "
                  f"胜率={(v>0).mean():.1%}")

    return df


def main():
    events = load_gdhs_events(start="2021-01-01", end="2025-12-31")
    df = compute_forward_returns_batch(events, horizons=[5, 10, 20])
    df = analyze_gdhs_signal(df)

    # Save summary
    summary = {
        "n_events": len(df),
        "n_stocks": int(df["stock_code"].nunique()),
        "gdhs_neg_pct": round(float((df["gdhs_change_pct"] < 0).mean()), 4),
    }
    for h in [5, 10, 20]:
        col = f"fwd{h}"
        if col in df.columns:
            v = df[col].dropna()
            summary[f"fwd{h}"] = {
                "n": len(v), "mean": round(float(v.mean()), 6),
                "median": round(float(v.median()), 6),
                "win_rate": round(float((v > 0).mean()), 4),
            }

    out_path = os.path.join(OUTPUT_DIR, "gdhs_factor_analysis.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n结果保存: {out_path}")
    print(f"GDHS中负变化占比: {summary['gdhs_neg_pct']:.1%}")


if __name__ == "__main__":
    main()
