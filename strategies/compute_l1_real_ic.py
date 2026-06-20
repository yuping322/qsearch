#!/usr/bin/env python3
"""
compute_l1_real_ic.py - L1 因子真实 IC 计算（v2: 修正 rank 为截面 rank）
"""

import argparse
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SCRIPT_DIR)
DATA_STOCKS = os.path.join(PROJ_DIR, "data", "stocks")
DATA_MONEYFLOW = os.path.join(PROJ_DIR, "data", "tushare", "moneyflow")
UNIVERSE_DIR = os.path.join(PROJ_DIR, "data", "universe")
DB_PATH = os.path.join(SCRIPT_DIR, "governor.db")

# ── 时间序列函数（per-stock） ──

def _ts_mean(s, n):
    return s.rolling(int(n), min_periods=1).mean()
def _ts_std(s, n):
    return s.rolling(int(n), min_periods=1).std()
def _ts_sum(s, n):
    return s.rolling(int(n), min_periods=1).sum()
def _ts_delta(s, n):
    return s - s.shift(int(n))
def _ts_rank(s, n):
    n = int(n); out = pd.Series(np.nan, index=s.index); arr = s.values
    for i in range(len(arr)):
        if i < n - 1: continue
        win = arr[i - n + 1: i + 1]
        out.iat[i] = (win < arr[i]).sum() / n
    return out
def _ts_cov(s1, s2, n):
    n = int(n); return s1.rolling(n, min_periods=2).cov(s2.rolling(n, min_periods=2))
def _ts_decay_linear(s, n):
    n = int(n); w = np.arange(1, n + 1, dtype=float); w /= w.sum()
    return s.rolling(n, min_periods=1).apply(lambda x: (x * w[-len(x):]).sum(), raw=True)
def _ts_zscore(s, n):
    m = _ts_mean(s, n); sd = _ts_std(s, n); return (s - m) / (sd + 1e-10)
def _rsi(s, n):
    n = int(n); d = s.diff(); up = d.clip(lower=0); dn = (-d).clip(lower=0)
    ru = up.rolling(n, min_periods=1).mean()
    rd = dn.rolling(n, min_periods=1).mean()
    return 100 - 100 / (1 + ru / (rd + 1e-10))
def _boll_mid(s, n):
    return _ts_mean(s, n)
def _sign_power(x, k):
    return np.sign(x) * np.abs(x) ** float(k)
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x.clip(-50, 50)))
def _tanh(x):
    return np.tanh(x)
def _sqrt(x):
    return np.sqrt(x.clip(lower=0))
def _negate(x):
    return -x
def _sign(x):
    return np.sign(x)
def _log(x):
    return np.log(x.clip(lower=1e-10))
def _abs(x):
    return x.abs()
def _scale(x):
    lo, hi = x.min(), x.max(); return (x - lo) / (hi - lo + 1e-10)
def _exp(x):
    return np.exp(x.clip(-50, 50))
def _rank_cs(s):
    return s.rank(method="average", pct=True)
def _zscore_cs(s):
    return (s - s.mean()) / (s.std() + 1e-10)

# 注意: rank 和 zscore 在 per-stock time-series 阶段不做截面操作。
# 它们会在 compute_factor_ic_series 中拆出表达式，单独在截面应用。
# 这里先提供无操作的桩（不注入 eval）——rank/zscore 被特殊处理

# 表达式函数命名空间（不含 rank/zscore —— 它们被剥离做截面）
_TS_NS = {
    "ts_mean": _ts_mean, "ts_std": _ts_std, "ts_sum": _ts_sum,
    "ts_delta": _ts_delta, "ts_rank": _ts_rank, "ts_cov": _ts_cov,
    "ts_decay_linear": _ts_decay_linear, "ts_zscore": _ts_zscore,
    "rsi": _rsi, "boll_mid": _boll_mid, "sign_power": _sign_power,
    "sigmoid": _sigmoid, "tanh": _tanh, "sqrt": _sqrt, "negate": _negate,
    "sign": _sign, "log": _log, "abs": _abs, "scale": _scale, "exp": _exp,
}


def load_universe(pool, ref_date):
    suffix = ref_date[:7]
    path = os.path.join(UNIVERSE_DIR, f"{pool}_{suffix}.txt")
    if not os.path.exists(path):
        cands = [f for f in os.listdir(UNIVERSE_DIR) if f.startswith(pool + "_") and f.endswith(".txt")]
        if not cands:
            return set()
        cands.sort()
        path = os.path.join(UNIVERSE_DIR, cands[-1])
    codes = set()
    with open(path) as f:
        for line in f:
            code = line.strip()
            if not code:
                continue
            if "." in code:
                codes.add(code)
            elif code.startswith(("6", "9")):
                codes.add("sh." + code)
            else:
                codes.add("sz." + code)
    return codes


def load_pool_prices(pool_codes, start, end):
    frames = []
    for code in sorted(pool_codes):
        mkt, sym = code.split(".")
        path = os.path.join(DATA_STOCKS, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path):
            continue
        df = pd.read_parquet(path, columns=["trade_date", "stock_code", "close", "high", "low", "volume", "amount"])
        df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
        df = df.sort_values("trade_date").reset_index(drop=True)
        df["returns"] = df["close"].pct_change()
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    return full


def attach_moneyflow(prices):
    have_mf = prices.copy()
    mf_rows = []
    for code in have_mf["stock_code"].unique():
        mkt, sym = code.split(".")
        path = os.path.join(DATA_MONEYFLOW, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path):
            continue
        df = pd.read_parquet(path, columns=["trade_date", "stock_code", "buy_lg_amount", "buy_elg_vol"])
        mf_rows.append(df)
    if not mf_rows:
        have_mf["margin_buy_amount"] = np.nan
        return have_mf
    mf = pd.concat(mf_rows, ignore_index=True)
    mf["margin_buy_amount"] = mf["buy_lg_amount"].fillna(0) + mf["buy_elg_vol"].fillna(0) * 50_000
    have_mf = have_mf.merge(
        mf[["trade_date", "stock_code", "margin_buy_amount"]], on=["trade_date", "stock_code"], how="left"
    )
    return have_mf


def compile_ts_expr(expr_str):
    """
    移除 rank()/zscore() 壳，只编译时间序列部分。
    如果最外层是 rank(...) 或 rank(zscore(...))，剥掉它们。
    假设格式: rank(ts_body) 或 rank(zscore(ts_body)) 或直接 ts_body
    """
    s = expr_str.strip()
    # 去掉 rank(...) 壳
    while s.startswith("rank(") and s.endswith(")"):
        s = s[5:-1].strip()
    # 去掉 zscore(...) 壳
    while s.startswith("zscore(") and s.endswith(")"):
        s = s[7:-1].strip()
    code = f"lambda close, high, low, volume, amount, returns, margin_buy_amount: ({s})"
    g = dict(_TS_NS)
    g["pd"] = pd; g["np"] = np
    g["__builtins__"] = {}
    return eval(code, g)


def cross_section_ic(raw_vals, fwd_ret):
    """
    raw_vals: 某截面各股票的原始因子值（未 rank）
    fwd_ret: 对应 forward 20d 收益
    """
    df = pd.DataFrame({"f": raw_vals, "r": fwd_ret}).dropna()
    if len(df) < 10:
        return np.nan
    if df["f"].nunique() < 2 or df["r"].nunique() < 2:
        return np.nan
    # rank IC: 对因子值做截面 rank，再算 Spearman
    df["f_rank"] = df["f"].rank(method="average", pct=True)
    rho, _ = spearmanr(df["f_rank"], df["r"])
    return float(rho) if np.isfinite(rho) else np.nan


def compute_factor_ic_series(price_panel, expr_str, fwd_window=20):
    f = compile_ts_expr(expr_str)
    panel = price_panel.copy()
    # per-stock: 算原始时间序列值
    parts = []
    for code, g in panel.groupby("stock_code", sort=False):
        g = g.sort_values("trade_date").copy()
        try:
            raw = f(
                g["close"], g["high"], g["low"], g["volume"],
                g["amount"], g["returns"],
                g.get("margin_buy_amount", pd.Series(np.nan, index=g.index)),
            )
            g["_raw"] = raw.values if hasattr(raw, "values") else raw
        except Exception as ex:
            g["_raw"] = np.nan
        parts.append(g[["trade_date", "stock_code", "_raw", "close"]])
    fac = pd.concat(parts, ignore_index=True)
    fac = fac.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    fac["fwd_ret"] = fac.groupby("stock_code")["close"].shift(-fwd_window) / fac["close"] - 1.0

    # 逐日截面: raw 值取 rank 然后算 IC
    ics = []
    for d, g in fac.groupby("trade_date"):
        ic = cross_section_ic(g["_raw"], g["fwd_ret"])
        ics.append({"trade_date": d, "ic": ic, "n": g["_raw"].notna().sum()})
    return pd.DataFrame(ics).sort_values("trade_date").reset_index(drop=True)


def aggregate_metrics(ic_series):
    s = ic_series["ic"].dropna()
    zeros = dict.fromkeys([
        "ic_20d", "ic_sharpe_60d", "ic_velocity", "ic_acceleration",
        "ic_win_trend", "regime_alignment", "cusum_stat",
        "decay_slope", "half_life_recent", "conviction_score",
    ], 0.0)
    if len(s) == 0:
        return zeros

    ic_20d = float(s.mean())
    ic_sharpe = float(s.iloc[-60:].mean() / (s.iloc[-60:].std() + 1e-10)) if len(s) >= 60 else float(s.mean() / (s.std() + 1e-10))
    ic_velocity = float(np.polyfit(np.arange(60), s.iloc[-60:].values, 1)[0]) if len(s) >= 60 else 0.0
    ic_acc = float(np.polyfit(np.arange(60), s.iloc[-120:-60].values, 1)[0] - ic_velocity) if len(s) >= 120 else 0.0
    ic_win = float((s.iloc[-60:] > 0).mean()) if len(s) >= 60 else float((s > 0).mean())
    regime = float((s.abs() > 0.01).mean())
    cusum = float((s - s.mean()).cumsum().max() / (s.std() + 1e-10))
    decay = float(np.polyfit(np.arange(40), s.iloc[-40:].values, 1)[0]) if len(s) >= 40 else 0.0
    half_life = 60.0
    if len(s) >= 30:
        sl = s.shift(1).dropna(); sn = s.iloc[1:]
        if len(sl) > 1 and sl.std() > 1e-10:
            rho = float(np.corrcoef(sl, sn)[0, 1])
            if 0 < rho < 1:
                half_life = -np.log(2) / np.log(rho + 1e-10)
    conv = float(ic_20d * np.sqrt(min(len(s), 252)) * (1 if ic_sharpe > 0 else -1))

    return {
        "ic_20d": ic_20d, "ic_sharpe_60d": ic_sharpe,
        "ic_velocity": ic_velocity, "ic_acceleration": ic_acc,
        "ic_win_trend": ic_win, "regime_alignment": regime,
        "cusum_stat": cusum, "decay_slope": decay,
        "half_life_recent": float(half_life), "conviction_score": conv,
    }


def get_l1_factors(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT f.id, f.name, f.style, f.family, f.source_file, f.expression
        FROM factor_definitions f
        JOIN factor_tier ft ON ft.factor_id = f.id
        WHERE ft.tier = 'L1'
        ORDER BY f.id
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lookback-start", default="2023-01-01")
    parser.add_argument("--lookback-end", default="2026-06-12")
    parser.add_argument("--pool", default="hs300")
    parser.add_argument("--fwd", type=int, default=20)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--out-csv", default=None)
    args = parser.parse_args()

    buf_start = (pd.Timestamp(args.lookback_start) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    print(f"[INFO] price panel {buf_start} -> {args.lookback_end}, pool={args.pool}", flush=True)

    pool_codes = load_universe(args.pool, args.lookback_end)
    print(f"[INFO] universe {args.pool}: {len(pool_codes)} stocks", flush=True)

    prices = load_pool_prices(pool_codes, buf_start, args.lookback_end)
    print(f"[INFO] price panel: {len(prices):,} rows, {prices['stock_code'].nunique()} stocks, "
          f"{prices['trade_date'].nunique()} days", flush=True)
    if prices.empty:
        print("[ERROR] empty price panel", file=sys.stderr)
        return

    prices = attach_moneyflow(prices)
    print(f"[INFO] margin_buy_amount coverage: {prices['margin_buy_amount'].notna().mean():.1%}", flush=True)

    factors = get_l1_factors(DB_PATH)
    print(f"[INFO] L1 factors: {len(factors)}", flush=True)

    results = []
    for fac in factors:
        name = fac["name"]
        expr = fac["expression"]
        print(f"\n[FACTOR] {name}: {expr}", flush=True)
        try:
            ic_ser = compute_factor_ic_series(prices, expr, fwd_window=args.fwd)
        except Exception as ex:
            print(f"  [ERROR] {ex}", file=sys.stderr)
            continue

        ic_eval = ic_ser[(ic_ser["trade_date"] >= args.lookback_start) & (ic_ser["trade_date"] <= args.lookback_end)]
        if len(ic_eval) == 0 or ic_eval["ic"].dropna().empty:
            print(f"  [WARN] no IC computed", flush=True)
            continue

        m = aggregate_metrics(ic_eval)
        m["factor_id"] = fac["id"]
        m["name"] = name
        m["style"] = fac["style"]
        m["family"] = fac["family"]
        m["source_file"] = fac["source_file"]
        m["expression"] = expr
        m["pool"] = args.pool
        m["n_days"] = int(ic_eval["ic"].notna().sum())
        m["ic_median"] = float(ic_eval["ic"].median())
        m["ic_std"] = float(ic_eval["ic"].std())
        m["trade_date"] = args.lookback_end
        results.append(m)
        print(f"  IC mean = {m['ic_20d']:+.4f}  Sharpe60 = {m['ic_sharpe_60d']:+.2f}  "
              f"Win = {m['ic_win_trend']:.0%}  Conv = {m['conviction_score']:+.3f}  "
              f"n_days = {m['n_days']}", flush=True)

    if not results:
        print("[WARN] no results", file=sys.stderr)
        return

    df = pd.DataFrame(results)
    cols = [
        "factor_id", "name", "style", "family", "source_file", "expression",
        "pool", "trade_date", "ic_20d", "ic_sharpe_60d", "ic_velocity",
        "ic_acceleration", "ic_win_trend", "regime_alignment", "cusum_stat",
        "decay_slope", "half_life_recent", "conviction_score",
        "n_days", "ic_median", "ic_std",
    ]
    df = df[cols]

    if args.out_csv:
        df.to_csv(args.out_csv, index=False)
        print(f"\n[INFO] CSV -> {args.out_csv}", flush=True)

    print("\n" + df.to_string(index=False), flush=True)

    if args.write:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("DELETE FROM momentum_entries WHERE pool = ?", (args.pool,))
        for _, r in df.iterrows():
            cur.execute("""
                INSERT INTO momentum_entries (
                    factor_expression, pool, trade_date,
                    ic_20d, ic_velocity, ic_acceleration, ic_sharpe_60d,
                    ic_win_trend, regime_alignment, cusum_stat,
                    decay_slope, half_life_recent, conviction_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                r["expression"], r["pool"], r["trade_date"],
                float(r["ic_20d"]), float(r["ic_velocity"]), float(r["ic_acceleration"]),
                float(r["ic_sharpe_60d"]), float(r["ic_win_trend"]), float(r["regime_alignment"]),
                float(r["cusum_stat"]), float(r["decay_slope"]), float(r["half_life_recent"]),
                float(r["conviction_score"]),
            ))
        conn.commit()
        conn.close()
        print(f"\n[INFO] wrote {len(df)} rows to momentum_entries (pool={args.pool})", flush=True)


if __name__ == "__main__":
    main()
