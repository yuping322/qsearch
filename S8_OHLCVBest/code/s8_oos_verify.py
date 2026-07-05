#!/usr/bin/env python3
"""S8_OHLCVBest — OOS验证（非重叠5日持有期, 优化版）"""
import sys, os, json, warnings, time, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
from qsearch.data.provider import DataProvider

t0 = time.time()

print("=" * 60)
print("S8_OHLCVBest — OOS验证（非重叠5日持有期）")
print("=" * 60)

# 1. 加载数据 - 先测一个短周期
print("\n[1/5] 加载2020-2026 CSI500 OHLCV...", flush=True)
dp = DataProvider()
# 分两段加载避免大查询超时
print("  加载2020-2024...", flush=True)
df1 = dp.load_price_data("csi500", "2020-01-01", "2024-12-31")
print(f"  → {len(df1):,} rows", flush=True) if df1 is not None else print("  FAIL")
print("  加载2025-2026...", flush=True)
df2 = dp.load_price_data("csi500", "2025-01-01", "2026-06-22")
print(f"  → {len(df2):,} rows", flush=True) if df2 is not None else print("  FAIL")
df = pd.concat([df1, df2], ignore_index=True)
df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
print(f"  ✅ 总: {len(df):,} rows, {df['stock_code'].nunique()} stocks, {df['trade_date'].nunique()} days")

# 1b. 预计算returns列
df["returns"] = df["pct_change"] / 100.0
t1 = time.time()
print(f"  ⏱  {t1-t0:.1f}s")

# 2. 计算S8信号（优化版 - 逐股票循环，避免昂贵groupby+rolling链）
print("\n[2/5] 计算S8信号...", flush=True)
codes = df["stock_code"].unique()
signal_data = []
pc = 0
for code in codes:
    pc += 1
    if pc % 100 == 0:
        print(f"  → {pc}/{len(codes)} stocks", flush=True)
    mask = df["stock_code"] == code
    sd = df[mask].copy()
    sd = sd.sort_values("trade_date")
    close = sd["close"].values.astype(np.float64)
    high = sd["high"].values.astype(np.float64)
    vwap = sd["vwap"].values.astype(np.float64)
    ret = sd["returns"].values.astype(np.float64)
    n = len(sd)
    f1 = np.zeros(n)
    f2 = np.ones(n)
    f3 = np.zeros(n)
    f4 = np.zeros(n)
    f5 = np.zeros(n)
    sr = pd.Series(close)
    srh = pd.Series(high)
    srret = pd.Series(ret)
    if n > 252:
        h252 = srh.rolling(252, min_periods=60).max().values
        f1 = np.where(h252 > 1e-8, close / h252, 0)
    if n > 20:
        ma20 = sr.rolling(20, min_periods=10).mean().values
        s20 = sr.rolling(20, min_periods=10).std().values
        f3 = np.where(s20 > 1e-8, (close - ma20) / s20, 0)
        v20 = srret.rolling(20, min_periods=10).std().values
        f5 = -np.where(np.isnan(v20), 0, v20)
    f4 = srret.rolling(5, min_periods=3).sum().values
    f4 = np.where(np.isnan(f4), 0, f4)
    f2 = np.where(np.abs(close) > 1e-8, vwap / close, 1.0)
    f2 = np.where(np.isnan(f2), 1.0, f2)
    sd["f1"] = f1
    sd["f2"] = f2
    sd["f3"] = f3
    sd["f4"] = f4
    sd["f5"] = f5
    signal_data.append(sd[["trade_date", "stock_code", "close", "returns", "f1", "f2", "f3", "f4", "f5", "pct_change"]])
df_signals = pd.concat(signal_data, ignore_index=True)
t2 = time.time()
print(f"  ✅ 因子计算完成 ({t2-t1:.1f}s)", flush=True)

# 3. 截面Rank → 综合信号
print("\n[3/5] 计算截面Rank与综合信号 (分批)...", flush=True)
dates = sorted(df_signals["trade_date"].unique())
signal_chunks = []
for i, d in enumerate(dates):
    if i % 200 == 0:
        print(f"  → {i}/{len(dates)} days", flush=True)
    mask = df_signals["trade_date"] == d
    chunk = df_signals[mask].copy()
    if len(chunk) < 20:
        chunk["signal"] = 0.5
        signal_chunks.append(chunk)
        continue
    for col in ["f1", "f2", "f3", "f4", "f5"]:
        chunk[col + "_rk"] = chunk[col].rank(pct=True, na_option="bottom")
    chunk["signal"] = (chunk["f1_rk"] * 0.2 + chunk["f2_rk"] * 0.2 +
                       chunk["f3_rk"] * 0.2 + chunk["f4_rk"] * 0.2 +
                       chunk["f5_rk"] * 0.2).rank(pct=True)
    signal_chunks.append(chunk)
df_signal = pd.concat(signal_chunks, ignore_index=True)
print(f"  ✅ 全信号计算完成")
t3 = time.time()
print(f"  ⏱  {t3-t2:.1f}s")

# 4. 非重叠5日回测
def run_bt(df_sig, label="", top_pct=0.10, holding=5, cost=0.0015):
    dates = sorted(df_sig[df_sig["signal"].notna()]["trade_date"].unique())
    n = len(dates)
    entry_idx = list(range(0, n, holding))
    pnl = []
    progress_step = max(1, len(entry_idx) // 10)
    for idx_n, idx in enumerate(entry_idx):
        if idx + holding > n:
            break
        if label and idx_n % progress_step == 0:
            print(f"  → {label} {idx_n}/{len(entry_idx)} periods", flush=True)
        entry_date = dates[idx]
        exit_date = dates[min(idx + holding, n - 1)]
        day_data = df_sig[df_sig["trade_date"] == entry_date].copy()
        if len(day_data) < 20:
            continue
        day_data = day_data.sort_values("signal", ascending=False)
        top_n = max(1, int(len(day_data) * top_pct))
        buys = day_data.head(top_n)
        rets = []
        for _, row in buys.iterrows():
            stk = row["stock_code"]
            entry_px = row["close"]
            future = df_sig[(df_sig["stock_code"] == stk) & (df_sig["trade_date"] == exit_date)]
            if len(future) == 0:
                continue
            exit_px = future["close"].iloc[0]
            if entry_px > 0 and not np.isnan(entry_px) and exit_px > 0:
                rets.append(exit_px / entry_px - 1 - cost * 2)
        if rets:
            pnl.append(np.mean(rets))
    if len(pnl) < 10:
        return None
    pnl = np.array(pnl)
    total_ret = np.prod(1 + pnl) - 1
    ann_ret = np.mean(pnl) * (252 / holding)
    ann_vol = np.std(pnl, ddof=1) * np.sqrt(252 / holding)
    ann_rf = 0.02
    sharpe = (ann_ret - ann_rf) / ann_vol if ann_vol > 0 else 0
    peak = np.maximum.accumulate(np.cumprod(1 + pnl))
    dd = (np.cumprod(1 + pnl) - peak) / peak
    mdd = abs(dd.min())
    return {
        "sharpe": round(sharpe, 3),
        "annual_ret_pct": round(ann_ret * 100, 2),
        "annual_vol_pct": round(ann_vol * 100, 2),
        "max_dd_pct": round(mdd * 100, 2),
        "calmar": round(ann_ret / mdd, 3) if mdd > 0 else 99,
        "win_rate": round((pnl > 0).mean(), 3),
        "n_periods": len(pnl),
        "n_days": len(pnl) * holding,
        "total_ret_pct": round(total_ret * 100, 2),
    }

print("\n[4/5] 运行全周期回测+IS/OOS...", flush=True)

results = {"strategy": "S8_OOS_VERIFICATION", "pool": "csi500"}

# 4a. 全周期
print("\n  全周期 (2020-2026)...", flush=True)
mask = df_signal["trade_date"] >= "2020-01-01"
m = run_bt(df_signal[mask], "FULL")
if m:
    results["FULL_2020_2026"] = m
    print(f"   → Sharpe={m['sharpe']}, 年化={m['annual_ret_pct']}%, "
          f"总收益={m['total_ret_pct']}%, MDD={m['max_dd_pct']}%")

# 4b. IS (2020-2024)
print("\n  IS (2020-2024)...", flush=True)
mask = (df_signal["trade_date"] >= "2020-01-01") & (df_signal["trade_date"] <= "2024-12-31")
m = run_bt(df_signal[mask], "IS")
if m:
    results["IS_2020_2024"] = m
    print(f"   → Sharpe={m['sharpe']}, 年化={m['annual_ret_pct']}%, "
          f"总收益={m['total_ret_pct']}%, MDD={m['max_dd_pct']}%")

# 4c. OOS2025
print("\n  OOS2025...", flush=True)
mask = (df_signal["trade_date"] >= "2025-01-01") & (df_signal["trade_date"] <= "2025-12-31")
m = run_bt(df_signal[mask], "OOS2025")
if m:
    results["OOS_2025"] = m
    print(f"   → Sharpe={m['sharpe']}, 年化={m['annual_ret_pct']}%, "
          f"总收益={m['total_ret_pct']}%, MDD={m['max_dd_pct']}%")

# 4d. OOS2026
print("\n  OOS2026...", flush=True)
mask = df_signal["trade_date"] >= "2026-01-01"
m = run_bt(df_signal[mask], "OOS2026")
if m:
    results["OOS_2026"] = m
    print(f"   → Sharpe={m['sharpe']}, 年化={m['annual_ret_pct']}%, "
          f"总收益={m['total_ret_pct']}%, MDD={m['max_dd_pct']}%")

# 5. 保存
print("\n[5/5] 保存结果...", flush=True)
out_path = os.path.join(ROOT, "S8_OHLCVBest", "backtest", "s8_oos_verification_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"  ✅ 保存到: {out_path}")

t4 = time.time()
print(f"\n{'='*60}")
print(f"总耗时: {t4-t0:.1f}s")
print(f"{'='*60}")
print("最终结果摘要：")
for k in ["IS_2020_2024", "OOS_2025", "OOS_2026"]:
    if k in results:
        r = results[k]
        print(f"  {k}: S={r['sharpe']}, 年化={r['annual_ret_pct']}%, "
              f"总收益={r['total_ret_pct']}%, MDD={r['max_dd_pct']}%, "
              f"胜率={r['win_rate']}, 期数={r['n_periods']}")
