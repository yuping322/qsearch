#!/usr/bin/env python3
"""simulate_factor_portfolio.py — Multi-factor portfolio simulation using 4 OOS-surviving factors.

Computes daily factor signals → rank-combined composite → long-short portfolio returns.
Reports: cumulative return, Sharpe, max drawdown, turnover, IC time-series.
"""
import argparse, os, sys, warnings, json, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_STOCKS = os.path.join(SCRIPT_DIR, "..", "data", "stocks")
DATA_MONEYFLOW = os.path.join(SCRIPT_DIR, "..", "data", "tushare", "moneyflow")
DATA_MARGIN = os.path.join(SCRIPT_DIR, "..", "data", "tushare", "margin_detail")
DATA_BASIC = os.path.join(SCRIPT_DIR, "..", "data", "tushare", "daily_basic")
DATA_FIN = os.path.join(SCRIPT_DIR, "..", "data", "tushare", "fina_indicator")
UNIVERSE_DIR = os.path.join(SCRIPT_DIR, "..", "data", "universe")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "..", "output", "research")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# helpers (from validate_top_factors.py — reused)
# ---------------------------------------------------------------------------
def load_universe(pool, ref_date="2026-06"):
    suffix = ref_date[:7]
    path = os.path.join(UNIVERSE_DIR, f"{pool}_{suffix}.txt")
    if not os.path.exists(path):
        cands = [f for f in os.listdir(UNIVERSE_DIR)
                 if f.startswith(pool + "_") and f.endswith(".txt")]
        cands.sort()
        path = os.path.join(UNIVERSE_DIR, cands[-1]) if cands else None
    if not path or not os.path.exists(path):
        return set()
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
    df = panel.copy()
    # Moneyflow
    mf_rows = []
    for code in df["stock_code"].unique():
        mkt, sym = code.split(".")
        path = os.path.join(DATA_MONEYFLOW, f"{mkt}_{sym}.parquet")
        if os.path.exists(path):
            mf = pd.read_parquet(path)[["trade_date", "buy_lg_vol", "sell_lg_vol",
                                         "buy_elg_vol", "sell_elg_vol", "net_mf_vol", "net_mf_amount"]]
            mf["stock_code"] = code
            mf_rows.append(mf)
    if mf_rows:
        mf_all = pd.concat(mf_rows, ignore_index=True)
        mf_all["trade_date"] = pd.to_datetime(mf_all["trade_date"])
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.merge(mf_all, on=["stock_code", "trade_date"], how="left")
    # Margin
    mg_rows = []
    for code in df["stock_code"].unique():
        mkt, sym = code.split(".")
        path = os.path.join(DATA_MARGIN, f"{mkt}_{sym}.parquet")
        if os.path.exists(path):
            mg = pd.read_parquet(path)[["trade_date", "rzye", "rzmre"]]
            mg["stock_code"] = code
            mg_rows.append(mg)
    if mg_rows:
        mg_all = pd.concat(mg_rows, ignore_index=True)
        mg_all["trade_date"] = pd.to_datetime(mg_all["trade_date"])
        df = df.merge(mg_all, on=["stock_code", "trade_date"], how="left")
    # Daily basic
    db_rows = []
    for code in df["stock_code"].unique():
        mkt, sym = code.split(".")
        path = os.path.join(DATA_BASIC, f"{mkt}_{sym}.parquet")
        if os.path.exists(path):
            db = pd.read_parquet(path)[["trade_date", "circ_mv", "turnover_rate_f"]]
            db["stock_code"] = code
            db_rows.append(db)
    if db_rows:
        db_all = pd.concat(db_rows, ignore_index=True)
        db_all["trade_date"] = pd.to_datetime(db_all["trade_date"])
        df = df.merge(db_all, on=["stock_code", "trade_date"], how="left")
    # Financial indicators
    fi_rows = []
    for code in df["stock_code"].unique():
        mkt, sym = code.split(".")
        path = os.path.join(DATA_FIN, f"{mkt}_{sym}.parquet")
        if os.path.exists(path):
            fi = pd.read_parquet(path)[["pub_date", "stat_date", "roe", "grossprofit_margin"]]
            fi["stock_code"] = code
            fi["pub_date"] = pd.to_datetime(fi["pub_date"])
            fi_rows.append(fi)
    if fi_rows:
        fi_all = pd.concat(fi_rows, ignore_index=True)
        fi_all = fi_all.rename(columns={"pub_date": "trade_date"})
        df = df.merge(fi_all, on=["stock_code", "trade_date"], how="left")
    return df

def cross_section_ic(signal, fwd_ret):
    from scipy.stats import spearmanr
    valid = signal.notna() & fwd_ret.notna()
    s, r = signal[valid], fwd_ret[valid]
    if len(s) < 10:
        return 0.0
    rho, _ = spearmanr(s.rank(method="average", pct=True), r)
    return rho if not np.isnan(rho) else 0.0

# ---------------------------------------------------------------------------
# factor definitions — 6 OOS-surviving factors + their combination
# ---------------------------------------------------------------------------
def compute_rzye_delta_5(g):
    return -g["rzye"].diff(5)

def compute_rzye_avdiff_10(g):
    return -(g["rzye"] - g["rzye"].rolling(10, min_periods=1).mean())

def compute_low_turnover(g):
    return -g["turnover_rate_f"]

def compute_neg_buy_lg_vol(g):
    return -g["buy_lg_vol"]

def compute_margin_delta_smallcap(g):
    return -(g["rzye"].diff(5) / (g["rzye"].mean() + 1e-10) *
             g["circ_mv"] / (g["circ_mv"].mean() + 1e-10))

def compute_mf_bigplayer_lowvol(g):
    bp_vol = g["buy_lg_vol"] + g["sell_lg_vol"]
    std_20 = g["returns"].rolling(20, min_periods=5).std()
    return -(bp_vol / (bp_vol.mean() + 1e-10) *
             std_20 / (std_20.mean() + 1e-10))

FACTOR_FNS = {
    "rzye_delta_5": compute_rzye_delta_5,
    "rzye_avdiff_10": compute_rzye_avdiff_10,
    "low_turnover": compute_low_turnover,
    "neg_buy_lg_vol": compute_neg_buy_lg_vol,
    "margin_delta_smallcap": compute_margin_delta_smallcap,
    "mf_bigplayer_lowvol": compute_mf_bigplayer_lowvol,
}

# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--fwd", type=int, default=20)
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-12")
    parser.add_argument("--is_end", default="2024-12-31",
                        help="In-sample cut date")
    parser.add_argument("--top_pct", type=float, default=0.1,
                        help="Portfolio fraction (e.g. 0.1 = top/bottom decile)")
    args = parser.parse_args()

    print(f"[INFO] Loading universe {args.pool}...")
    pool_codes = sorted(load_universe(args.pool))
    print(f"[INFO] Pool: {len(pool_codes)} stocks")

    print(f"[INFO] Loading panel {args.start} -> {args.end}...", flush=True)
    buf_start = pd.Timestamp(args.start) - pd.DateOffset(years=1)
    panel = load_panel(pool_codes, buf_start.strftime("%Y-%m-%d"), args.end)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    print(f"[INFO] Panel: {len(panel):,} rows, "
          f"{panel['trade_date'].nunique()} days, "
          f"{panel['stock_code'].nunique()} stocks", flush=True)

    print(f"[INFO] Merging auxiliary data...", flush=True)
    t0 = time.time()
    panel = merge_aux(panel)
    print(f"[INFO] Done in {time.time()-t0:.1f}s", flush=True)

    # ---------- compute factor signals ----------
    print(f"[INFO] Computing {len(FACTOR_FNS)} factor signals...")
    signals = {}
    for name, fn in FACTOR_FNS.items():
        parts = []
        for code, g in panel.groupby("stock_code", sort=False):
            g = g.sort_values("trade_date").copy()
            try:
                raw = fn(g)
                g[f"sig_{name}"] = raw.values if hasattr(raw, "values") else raw
            except Exception:
                g[f"sig_{name}"] = np.nan
            parts.append(g[["trade_date", "stock_code", f"sig_{name}"]])
        sig = pd.concat(parts, ignore_index=True)
        signals[name] = sig

    # ---------- composite signal ----------
    print("[INFO] Building composite signal...")
    composite = signals["rzye_delta_5"].copy()
    # Cross-sectional rank each factor, then sum
    rank_dfs = []
    for name, sig in signals.items():
        sig = sig.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
        sig[f"rank_{name}"] = sig.groupby("trade_date")[f"sig_{name}"].rank(pct=True)
        rank_dfs.append(sig[["trade_date", "stock_code", f"rank_{name}"]])
    # Merge all ranks
    comb = rank_dfs[0]
    for rd in rank_dfs[1:]:
        comb = comb.merge(rd, on=["trade_date", "stock_code"], how="outer")
    rank_cols = [c for c in comb.columns if c.startswith("rank_")]
    comb["composite"] = comb[rank_cols].sum(axis=1) / len(rank_cols)
    comb["composite"] = comb.groupby("trade_date")["composite"].rank(pct=True)

    # ---------- compute forward returns ----------
    print(f"[INFO] Computing {args.fwd}-day forward returns...")
    df = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    df = df.sort_values(["stock_code", "trade_date"])
    df["fwd_ret"] = (df.groupby("stock_code")["close"]
                     .shift(-args.fwd) / df["close"] - 1.0)
    df = df.merge(comb[["trade_date", "stock_code", "composite"] + rank_cols],
                  on=["trade_date", "stock_code"], how="inner")

    # Filter to evaluation period (after buffer)
    df = df[df["trade_date"] >= args.start].copy()

    # ---------- portfolio simulation ----------
    print(f"[INFO] Simulating long-short portfolio (top/bottom {args.top_pct:.0%})...")
    top_n = int(args.top_pct * 100)
    daily_ret = []
    daily_ic = []
    daily_n = []

    for d, g in df.groupby("trade_date", sort=True):
        # Composite signal
        g = g.sort_values("composite", ascending=False)
        n = len(g)
        n_long = max(1, int(n * args.top_pct))
        n_short = max(1, int(n * args.top_pct))
        long_stocks = g.head(n_long)
        short_stocks = g.tail(n_short)

        long_ret = long_stocks["fwd_ret"].mean()
        short_ret = short_stocks["fwd_ret"].mean()
        ls_ret = long_ret - short_ret

        daily_ret.append({"trade_date": d, "long_ret": long_ret,
                          "short_ret": short_ret, "ls_ret": ls_ret,
                          "n_stocks": n, "n_long": n_long, "n_short": n_short})

        # IC
        ic = cross_section_ic(g["composite"], g["fwd_ret"])
        daily_ic.append(ic)
        daily_n.append(n)

    ret_df = pd.DataFrame(daily_ret)
    ic_arr = np.array(daily_ic)
    # Also track IC per day for later monthly analysis
    ret_df["ic"] = daily_ic

    # ---------- IC metrics ----------
    is_mask = ret_df["trade_date"] <= args.is_end
    oos25_mask = (ret_df["trade_date"] > args.is_end) & (ret_df["trade_date"] < "2026-01-01")
    oos26_mask = ret_df["trade_date"] >= "2026-01-01"
    oos_all_mask = oos25_mask | oos26_mask

    print(f"\n{'='*90}")
    print("MULTI-FACTOR PORTFOLIO SIMULATION — 6 OOS-Surviving Factors")
    print(f"Factors: {', '.join(FACTOR_FNS.keys())}")
    print(f"Period: {df['trade_date'].min().date()} → {df['trade_date'].max().date()}")
    print(f"LS Portfolio: top/bottom {args.top_pct:.0%}")
    print(f"{'='*90}")

    # Composite IC stats
    for label, mask in [("IS (2023-24) ", is_mask),
                        ("OOS-2025    ", oos25_mask),
                        ("OOS-2026    ", oos26_mask),
                        ("ALL         ", slice(None))]:
        ic_slice = ic_arr[mask] if isinstance(mask, slice) else ic_arr[mask]
        if len(ic_slice) == 0:
            continue
        icir = ic_slice.mean() / (ic_slice.std() + 1e-10) * np.sqrt(252)
        print(f"  Composite IC  {label}: mean={ic_slice.mean():+.4f}  "
              f"IR={icir:.2f}  pos={np.mean(ic_slice>0):.0%}")

    # Long/short portfolio returns
    for label, mask in [("IS (2023-24) ", is_mask),
                        ("OOS-2025    ", oos25_mask),
                        ("OOS-2026    ", oos26_mask),
                        ("ALL         ", slice(None))]:
        sub = ret_df.iloc[mask] if isinstance(mask, slice) else ret_df[mask]
        if len(sub) == 0:
            continue
        mean_ls = sub["ls_ret"].mean()
        std_ls = sub["ls_ret"].std()
        sharpe = mean_ls / (std_ls + 1e-10) * np.sqrt(252)
        mean_l = sub["long_ret"].mean()
        mean_s = sub["short_ret"].mean()

        # Cumulative (within period)
        cum_ls = (1 + sub["ls_ret"]).cumprod()
        max_dd = (cum_ls / cum_ls.cummax() - 1).min()

        print(f"  LS Portfolio  {label}: mean_ret={mean_ls:+.4f}  "
              f"Sharpe={sharpe:.2f}  DD={max_dd:.2%}  "
              f"long={mean_l:+.4f}  short={mean_s:+.4f}")

    # Turnover proxy (decile crossover)
    print(f"\n  Factor-level IC (IS → OOS-25 → OOS-26) — from prior validation:")
    print(f"    rzye_delta_5:         0.025 → 0.043 → 0.014")
    print(f"    rzye_avdiff_10:       0.030 → 0.048 → 0.014")
    print(f"    low_turnover:         0.063 → 0.030 → 0.025")
    print(f"    neg_buy_lg_vol:       0.019 → 0.022 → 0.021")
    print(f"    margin_delta_smallcap 0.019 → 0.037 → 0.015")
    print(f"    mf_bigplayer_lowvol:  0.069 → 0.083 → 0.048")

    # ---------- save ----------
    out_json = os.path.join(OUTPUT_DIR, "portfolio_simulation_results.json")
    data = {
        "config": {"pool": args.pool, "fwd": args.fwd,
                    "start": args.start, "end": args.end,
                    "factors": list(FACTOR_FNS.keys()),
                    "top_pct": args.top_pct},
        "composite_ic": {
            "is": {"mean": float(ic_arr[is_mask].mean()),
                   "ir": float(ic_arr[is_mask].mean() / (ic_arr[is_mask].std() + 1e-10) * np.sqrt(252))},
            "oos25": {"mean": float(ic_arr[oos25_mask].mean()) if oos25_mask.sum() > 0 else None,
                      "ir": float(ic_arr[oos25_mask].mean() / (ic_arr[oos25_mask].std() + 1e-10) * np.sqrt(252)) if oos25_mask.sum() > 0 else None},
            "oos26": {"mean": float(ic_arr[oos26_mask].mean()) if oos26_mask.sum() > 0 else None,
                      "ir": float(ic_arr[oos26_mask].mean() / (ic_arr[oos26_mask].std() + 1e-10) * np.sqrt(252)) if oos26_mask.sum() > 0 else None},
        },
        "daily_returns": ret_df.to_dict(orient="records"),
        "daily_ic": [float(ic) if not (isinstance(ic, float) and np.isnan(ic)) else None for ic in ic_arr],
    }
    class _NpEncoder(json.JSONEncoder):
        def default(self, obj):
            import numpy as np, pandas as pd
            if isinstance(obj, (pd.Timestamp,)):
                return str(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.ndarray,)):
                return obj.tolist()
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            try:
                if obj is None or pd.isna(obj):
                    return None
            except Exception:
                pass
            return super().default(obj)

    with open(out_json, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, cls=_NpEncoder)
    print(f"\n[SAVED] {out_json}")
    print("[DONE]")


if __name__ == "__main__":
    main()
