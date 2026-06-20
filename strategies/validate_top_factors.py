#!/usr/bin/env python3
"""validate_top_factors.py — OOS validation of top factor candidates

Loads CSI500 price + auxiliary data, computes each factor's per-stock
time-series signal, then daily cross-sectional rank IC.  Splits results
into IS (2023-2024) vs OOS-2025 vs OOS-2026 and compares with reported IC.

Usage:
    python3 strategies/validate_top_factors.py [--pool csi500] [--fwd 20]
"""

import argparse, os, sys, warnings, json, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SCRIPT_DIR)
DATA_STOCKS = os.path.join(PROJ_DIR, "data", "stocks")
DATA_MONEYFLOW = os.path.join(PROJ_DIR, "data", "tushare", "moneyflow")
DATA_MARGIN = os.path.join(PROJ_DIR, "data", "tushare", "margin_detail")
DATA_DAILY_BASIC = os.path.join(PROJ_DIR, "data", "tushare", "daily_basic")
DATA_FINA = os.path.join(PROJ_DIR, "data", "tushare", "fina_indicator")
UNIVERSE_DIR = os.path.join(PROJ_DIR, "data", "universe")
OUTPUT_DIR = os.path.join(PROJ_DIR, "output", "research")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─── helpers ──────────────────────────────────────────────────

def load_universe(pool, ref_date):
    suffix = ref_date[:7]
    path = os.path.join(UNIVERSE_DIR, f"{pool}_{suffix}.txt")
    if not os.path.exists(path):
        cands = [f for f in os.listdir(UNIVERSE_DIR)
                 if f.startswith(pool + "_") and f.endswith(".txt")]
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


def load_panel(pool_codes, start, end):
    """Load stock prices + vwap + returns for universe."""
    frames = []
    for code in sorted(pool_codes):
        mkt, sym = code.split(".")
        path = os.path.join(DATA_STOCKS, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path):
            continue
        df = pd.read_parquet(path)
        df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
        if df.empty:
            continue
        df = df.sort_values("trade_date").reset_index(drop=True)
        df["returns"] = df["close"].pct_change()
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    return full


def merge_aux(panel):
    """Merge moneyflow, margin, daily_basic, fina_indicator into panel."""
    df = panel.copy()

    # Moneyflow
    mf_rows = []
    for code in df["stock_code"].unique():
        mkt, sym = code.split(".")
        path = os.path.join(DATA_MONEYFLOW, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path):
            continue
        mf_rows.append(pd.read_parquet(path))
    if mf_rows:
        mf = pd.concat(mf_rows, ignore_index=True)
        keep = [c for c in mf.columns if c in ("stock_code", "trade_date",
                "net_mf_vol", "net_mf_amount", "buy_lg_vol", "sell_lg_vol",
                "buy_elg_vol", "sell_elg_vol")]
        df = df.merge(mf[keep], on=["trade_date", "stock_code"], how="left")

    # Margin (rzye)
    mar_rows = []
    for code in df["stock_code"].unique():
        mkt, sym = code.split(".")
        path = os.path.join(DATA_MARGIN, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path):
            continue
        mar_rows.append(pd.read_parquet(path))
    if mar_rows:
        mar = pd.concat(mar_rows, ignore_index=True)
        df = df.merge(mar[["stock_code", "trade_date", "rzye", "rzmre"]],
                      on=["trade_date", "stock_code"], how="left")

    # Daily basic (circ_mv, turnover_rate_f)
    db_rows = []
    for code in df["stock_code"].unique():
        mkt, sym = code.split(".")
        path = os.path.join(DATA_DAILY_BASIC, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path):
            continue
        db_rows.append(pd.read_parquet(path))
    if db_rows:
        db = pd.concat(db_rows, ignore_index=True)
        df = df.merge(db[["stock_code", "trade_date", "circ_mv",
                          "turnover_rate_f"]],
                      on=["trade_date", "stock_code"], how="left")

    # Fina indicator (roe, grossprofit_margin) — quarterly, forward-fill
    fi_rows = []
    for code in df["stock_code"].unique():
        mkt, sym = code.split(".")
        path = os.path.join(DATA_FINA, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path):
            continue
        fi_rows.append(pd.read_parquet(path))
    if fi_rows:
        fi = pd.concat(fi_rows, ignore_index=True)
        fi = fi.sort_values(["stock_code", "stat_date"])
        fi["trade_date"] = fi["stat_date"]
        df = df.merge(fi[["stock_code", "trade_date", "roe",
                          "grossprofit_margin"]],
                      on=["trade_date", "stock_code"], how="left")
        for col in ["roe", "grossprofit_margin"]:
            df[col] = df.groupby("stock_code")[col].ffill()

    return df


# ─── cross-sectional IC ────────────────────────────────────────

def cross_section_ic(signal, fwd_ret):
    """Rank IC for one cross-section."""
    mask = signal.notna() & fwd_ret.notna()
    if mask.sum() < 10:
        return np.nan
    s, r = signal[mask], fwd_ret[mask]
    if s.nunique() < 2 or r.nunique() < 2:
        return np.nan
    rho, _ = spearmanr(s.rank(method="average", pct=True), r)
    return float(rho) if np.isfinite(rho) else np.nan


def compute_factor_ic(panel, name, signal_col, fwd_window=20):
    """Given a panel with pre-computed signal_col, compute daily rank IC."""
    df = panel[["trade_date", "stock_code", "close", signal_col]].copy()
    df = df.sort_values(["stock_code", "trade_date"])
    df["fwd_ret"] = (df.groupby("stock_code")["close"]
                     .shift(-fwd_window) / df["close"] - 1.0)
    ics = []
    for d, g in df.groupby("trade_date", sort=True):
        ic = cross_section_ic(g[signal_col], g["fwd_ret"])
        ics.append({"trade_date": d, "ic": ic,
                     "n": int(g[signal_col].notna().sum())})
    return pd.DataFrame(ics).sort_values("trade_date").reset_index(drop=True)


def ic_metrics(ic_series):
    s = ic_series["ic"].dropna()
    if len(s) == 0:
        return {}
    return {
        "n_days": int(len(s)),
        "ic_mean": float(s.mean()),
        "ic_median": float(s.median()),
        "ic_std": float(s.std()),
        "ic_sharpe": float(s.mean() / (s.std() + 1e-10)),
        "ic_winrate": float((s > 0).mean()),
        "icir": float(s.mean() / (s.std() + 1e-10) * np.sqrt(252)),
        "t_stat": float(s.mean() / (s.std() + 1e-10) * np.sqrt(len(s))),
    }


def _n(v):
    """Convert None to 0 for safe formatting."""
    return v if v is not None else 0.0


# ─── factor definitions ──────────────────────────────────────

FACTOR_DEFS = [
    # (name, reported_ic, family, compute_fn)
    # ── Covariance ──
  ("cov_vr_5",      0.238, "Cov",
     lambda g: -g["volume"].rolling(5, min_periods=2).cov(g["returns"])),
  ("cov_vr_10",     0.238, "Cov",
     lambda g: -g["volume"].rolling(10, min_periods=2).cov(g["returns"])),
    ("vwap_ratio",    0.230, "Cov",
     lambda g: g["vwap"] / (g["close"] + 1e-10)),
    # ── Technical / RSI ──
    ("rsi_14",        0.190, "RSI",
     lambda g: _rsi(g["close"], 14)),
    ("min_20",        0.222, "RSI",
     lambda g: -(g["close"] / g["close"].rolling(20, min_periods=1).min())),
    ("med_20",        0.224, "RSI",
     lambda g: -(g["close"] / g["close"].rolling(20, min_periods=1).median())),
    # ── RZYE (margin) ──
    ("rzye_delta_5",  0.170, "RZYE",
     lambda g: -g["rzye"].diff(5)),
    ("rzye_avdiff_10", 0.162, "RZYE",
     lambda g: -(g["rzye"] - g["rzye"].rolling(10, min_periods=1).mean())),
    # ── TSM long-term momentum ──
    ("decay_mom_252", -0.091, "TSM",
     lambda g: -_ts_decay_linear(g["returns"], 252)),
    ("mom_6_1_126",  -0.072, "TSM",
     lambda g: -(g["close"] / g["close"].shift(126) - 1.0)),
    # ── Size & liquidity ──
    ("small_cap",     0.190, "Size",
     lambda g: -g["circ_mv"]),
    ("low_turnover",  0.160, "Liquidity",
     lambda g: -g["turnover_rate_f"]),
    # ── Volatility ──
    ("low_vol_60",    0.150, "Vol",
     lambda g: -g["returns"].rolling(60, min_periods=10).std()),
    # ── Short-term reversal ──
    ("short_rev_5",   0.150, "Rev",
     lambda g: -g["returns"].rolling(5, min_periods=2).mean()),
    # ── Money flow ──
    ("neg_buy_lg_vol", 0.125, "MF",
     lambda g: -g["buy_lg_vol"]),
    ("net_mf_vol",    0.100, "MF",
     lambda g: g["net_mf_vol"]),
    # ── Fundamental ──
    ("roe_momentum",  0.150, "Fund",
     lambda g: g["roe"].diff(1)),
 
   # ── New: RZYE+RZMRE composites (from pre-computed library, h=20) ──
   ("rzye_rzmre_tsmean",  0.095, "RZYE",
    lambda g: -(g["rzye"] / g["rzye"].mean() +
                g["rzmre"] / g["rzmre"].mean() +
                g["circ_mv"] / g["circ_mv"].mean()).rolling(5, min_periods=1).mean()),

   ("rzye_rzmre_composite",  0.063, "RZYE",
    lambda g: -(g["rzye"] / g["rzye"].mean() +
                g["rzmre"] / g["rzmre"].mean())),

   # ── New: Margin + Size composites ──
   ("margin_smallcap",  0.100, "RZYE",
    lambda g: -(g["rzye"] / g["rzye"].mean() *
                g["circ_mv"] / g["circ_mv"].mean())),

   ("margin_delta_smallcap",  0.125, "RZYE",
    lambda g: -(g["rzye"].diff(5) / g["rzye"].mean() *
                g["circ_mv"] / g["circ_mv"].mean())),

   # ── New: RZMRE+LowVol+Smallcap ──
   ("rzmre_lowvol_smallcap",  0.113, "RZYE",
    lambda g: -(g["rzmre"] / g["rzmre"].mean() *
                g["returns"].rolling(20, min_periods=5).std() /
                g["returns"].rolling(20, min_periods=5).std().mean() *
                g["circ_mv"] / g["circ_mv"].mean())),

   # ── New: Big Player Moneyflow + LowVol ──
   ("mf_bigplayer_lowvol",  0.083, "MF",
    lambda g: -((g["buy_lg_vol"] + g["sell_lg_vol"]) /
                (g["buy_lg_vol"] + g["sell_lg_vol"]).mean() *
                g["returns"].rolling(20, min_periods=5).std() /
                g["returns"].rolling(20, min_periods=5).std().mean())),
]

def _rsi(s, n):
    d = s.diff()
    up = d.clip(lower=0)
    dn = (-d).clip(lower=0)
    ru = up.rolling(n, min_periods=1).mean()
    rd = dn.rolling(n, min_periods=1).mean()
    return 100 - 100 / (1 + ru / (rd + 1e-10))


def _ts_decay_linear(s, n):
    n = int(n)
    w = np.arange(1, n + 1, dtype=float)
    w /= w.sum()
    return s.rolling(n, min_periods=1).apply(
        lambda x: (x * w[-len(x):]).sum(), raw=True)


# ─── main ──────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--fwd", type=int, default=20)
    parser.add_argument("--is-end", default="2024-12-31")
    parser.add_argument("--end", default="2026-06-12")
    args = parser.parse_args()

    buf_start = "2020-01-01"  # enough warm-up for 252d windows
    pool_codes = load_universe(args.pool, args.end)
    print(f"[INFO] Pool {args.pool}: {len(pool_codes)} stocks", flush=True)

    print(f"[INFO] Loading panel {buf_start} -> {args.end}...", flush=True)
    panel = load_panel(pool_codes, buf_start, args.end)
    print(f"[INFO] Panel: {len(panel):,} rows, "
          f"{panel['trade_date'].nunique()} days, "
          f"{panel['stock_code'].nunique()} stocks", flush=True)
    if panel.empty:
        sys.exit("[ERROR] empty panel")

    print(f"[INFO] Merging auxiliary data...", flush=True)
    t0 = time.time()
    panel = merge_aux(panel)
    print(f"[INFO] Done in {time.time()-t0:.1f}s. "
          f"Columns: {list(panel.columns)}", flush=True)

    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    results = []

    for name, reported_ic, family, fn in FACTOR_DEFS:
        print(f"\n  [{family:>10}] {name:20s}  "
              f"(reported IC={reported_ic:+.3f})", end="", flush=True)

        signal_col = f"sig_{name}"
        parts = []
        for code, g in panel.groupby("stock_code", sort=False):
            g = g.sort_values("trade_date").copy()
            try:
                raw = fn(g)
                g[signal_col] = raw.values if hasattr(raw, "values") else raw
            except Exception:
                g[signal_col] = np.nan
            parts.append(g[["trade_date", "stock_code", "close", signal_col]])
        sig_panel = pd.concat(parts, ignore_index=True)

        ic_ser = compute_factor_ic(sig_panel, name, signal_col, args.fwd)

        is_end = pd.Timestamp(args.is_end)
        is_ic = ic_ser[ic_ser["trade_date"] <= is_end]
        oos25 = ic_ser[(ic_ser["trade_date"] > is_end) &
                       (ic_ser["trade_date"] < "2026-01-01")]
        oos26 = ic_ser[ic_ser["trade_date"] >= "2026-01-01"]

        m_is = ic_metrics(is_ic)
        m_oos25 = ic_metrics(oos25)
        m_oos26 = ic_metrics(oos26)
        m_all = ic_metrics(ic_ser)

        entry = {
            "name": name, "family": family, "reported_ic": reported_ic,
            "is": {"ic_mean": m_is.get("ic_mean"),
                   "ic_sharpe": m_is.get("ic_sharpe"),
                   "icir": m_is.get("icir"),
                   "n_days": m_is.get("n_days")},
            "oos_2025": {"ic_mean": m_oos25.get("ic_mean"),
                         "ic_sharpe": m_oos25.get("ic_sharpe"),
                         "icir": m_oos25.get("icir"),
                         "n_days": m_oos25.get("n_days")},
            "oos_2026": {"ic_mean": m_oos26.get("ic_mean"),
                         "ic_sharpe": m_oos26.get("ic_sharpe"),
                         "icir": m_oos26.get("icir"),
                         "n_days": m_oos26.get("n_days")},
            "all": {"ic_mean": m_all.get("ic_mean"),
                    "ic_median": m_all.get("ic_median"),
                    "ic_sharpe": m_all.get("ic_sharpe"),
                    "icir": m_all.get("icir"),
                    "winrate": m_all.get("ic_winrate"),
                    "n_days": m_all.get("n_days")},
        }
        results.append(entry)

        print(f"  IS={(m_is.get('ic_mean') or 0):+.4f} "
              f"OOS25={(m_oos25.get('ic_mean') or 0):+.4f} "
              f"OOS26={(m_oos26.get('ic_mean') or 0):+.4f} "
              f"ALL={(m_all.get('ic_mean') or 0):+.4f}  "
              f"IR={(m_all.get('icir') or 0):.2f}  "
              f"WR={(m_all.get('ic_winrate') or 0):.0%}",
              flush=True)

    # Save JSON
    out_path = os.path.join(
        OUTPUT_DIR, f"factor_oos_{args.pool}_fwd{args.fwd}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[SAVED] {out_path}", flush=True)

    # Summary table
    print("\n" + "=" * 120)
    hdr = (f"{'Factor':22s} {'Family':>10s} {'RepIC':>7s}   "
           f"{'IS_IC':>7s} {'IS_IR':>6s}   "
           f"{'OOS25_IC':>8s} {'OOS25_IR':>7s}   "
           f"{'OOS26_IC':>8s} {'OOS26_IR':>7s}   "
           f"{'All_IC':>7s} {'All_IR':>6s}  {'WR':>4s}")
    print(hdr)
    print("-" * 120)
    for r in results:
       print(f"{r['name']:22s} {r['family']:>10s} "
             f"{r['reported_ic']:+7.3f}   "
             f"{_n(r['is']['ic_mean']):+7.4f} {_n(r['is']['icir']):6.2f}   "
             f"{_n(r['oos_2025']['ic_mean']):+8.4f} {_n(r['oos_2025']['icir']):7.2f}   "
             f"{_n(r['oos_2026']['ic_mean']):+8.4f} {_n(r['oos_2026']['icir']):7.2f}   "
             f"{_n(r['all']['ic_mean']):+7.4f} {_n(r['all']['icir']):6.2f}  "
             f"{_n(r['all']['winrate']):3.0%}")
    print("=" * 120)

    # Degradation
    print("\n[Degradation: Rep - OOS]")
    print(f"{'Factor':22s} {'Rep→IS':>8s} {'Rep→OOS25':>10s} "
          f"{'Rep→OOS26':>10s} {'IS→OOS25':>10s} {'IS→OOS26':>10s}")
    print("-" * 72)
    for r in results:
        rep = r["reported_ic"]
        is_ic = _n(r["is"]["ic_mean"])
        oos25 = _n(r["oos_2025"]["ic_mean"])
        oos26 = _n(r["oos_2026"]["ic_mean"])
        print(f"{r['name']:22s} {rep - is_ic:+8.4f} {rep - oos25:+10.4f} "
              f"{rep - oos26:+10.4f} {is_ic - oos25:+10.4f} "
              f"{is_ic - oos26:+10.4f}")

    print("\n[Cross-period Stats]")
    for label, key in [("OOS-2025", "oos_2025"), ("OOS-2026", "oos_2026"),
                       ("All", "all")]:
        vals = [r[key]["ic_mean"] for r in results
                if r[key]["ic_mean"] is not None]
        if vals:
            print(f"  {label:>10s}: mean={np.mean(vals):+.4f}  "
                  f"median={np.median(vals):+.4f}  "
                  f"positive={np.mean([v > 0 for v in vals]):.0%}")

    # Markdown report
    report_path = os.path.join(
        OUTPUT_DIR, f"factor_oos_{args.pool}_fwd{args.fwd}.md")
    with open(report_path, "w") as f:
        f.write(f"# OOS Factor Validation Report\n\n")
        f.write(f"**Pool:** {args.pool}  |  **Forward:** {args.fwd}d  |  "
                f"**Data:** {buf_start} - {args.end}\n\n")
        f.write("| Factor | Family | RepIC | IS_IC | IS_IR | "
                "OOS25_IC | OOS25_IR | OOS26_IC | OOS26_IR | All_IC | All_IR | WR |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in results:
            f.write(
                f"| {r['name']} | {r['family']} | {r['reported_ic']:+.3f} "
                f"| {_n(r['is']['ic_mean']):+.4f} | {_n(r['is']['icir']):.2f} "
                f"| {_n(r['oos_2025']['ic_mean']):+.4f} | {_n(r['oos_2025']['icir']):.2f} "
                f"| {_n(r['oos_2026']['ic_mean']):+.4f} | {_n(r['oos_2026']['icir']):.2f} "
                f"| {_n(r['all']['ic_mean']):+.4f} | {_n(r['all']['icir']):.2f} "
                f"| {_n(r['all']['winrate']):.0%} |\n")
        f.write("\n### Degradation\n\n")
        for label, key in [("IS", "is"), ("OOS25", "oos_2025"), ("OOS26", "oos_2026")]:
            diffs = [abs(r["reported_ic"] - (r[key]["ic_mean"] or 0))
                     for r in results]
            f.write(f"**Mean |Rep - {label}|:** {np.mean(diffs):.4f}\n")
    print(f"[SAVED] {report_path}", flush=True)


if __name__ == "__main__":
    main()
