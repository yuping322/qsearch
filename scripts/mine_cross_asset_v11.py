#!/usr/bin/env python3
"""
Cross-Asset Factor Mining V11 — Compact × Diverse × Advanced Ensembles

Target: A-grade (90+) via ensemble diversification.

Key innovations over V10:
  1. ALL 11 CA variables (V10: 3)
  2. Multi-window CA beta (20d/60d/120d, V10: 60d only)
  3. Z-score level AND delta CA beta (V10: delta only)
  4. 12+ stock chars 
  5. Advanced ensembles: decorrelation, PCA, sign-aware, family-stacked
"""
from __future__ import annotations
import json, logging, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mine_v11")

BASE = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE / "output"
START, END, POOL = "2021-01-04", "2026-06-18", "csi500"

ALL_CA_VARS = [
    "if_basis","if_basis_csi500","if_basis_csi1000","ih_basis",
    "qvix_300","qvix_500","qvix_50",
    "hv_iv_spread","pcr_50etf","pcr_300etf","pcr_500etf",
]
CA_VARS_ZSCORE = ["if_basis","qvix_300","qvix_500","qvix_50","hv_iv_spread","pcr_50etf"]
WINDOWS = [20, 60, 120]
STOCK_CHARS = [
    "strev1","strev5","mom20","mom60",
    "lowvol20","lowvol60","skew20","kurt20","highlow20","autocorr5",
    "turnover","amount","vpretcorr20","closema20","dd20",
]
KEY_CHARS = ["strev1","strev5","mom20","lowvol20","turnover","amount","closema20","vpretcorr20"]

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -80, 80)))

def load_data(pool, start, end):
    logger.info("Loading data...")
    sys.path.insert(0, str(BASE))
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(BASE / "data"))
    df = dp.load_price_data(pool, start, end)
    return df.sort_values(["stock_code", "trade_date"]).copy()

def compute_stock_chars(df):
    logger.info("Computing stock characteristics...")
    t0 = time.time()
    g = df.groupby("stock_code")
    for h in [1, 5, 10, 20]:
        if h == 1:
            df[f"fwd_ret_{h}"] = g["pct_change"].shift(-h)
        else:
            df[f"fwd_ret_{h}"] = g["pct_change"].transform(
                lambda x, hh=h: x.shift(-hh).rolling(hh).sum())
    raw = {}
    raw["strev1"] = -g["pct_change"].shift(1)
    raw["strev5"] = -g["pct_change"].transform(lambda x: x.shift(1).rolling(5).mean())
    raw["mom20"] = g["pct_change"].transform(lambda x: x.rolling(20).mean())
    raw["mom60"] = g["pct_change"].transform(lambda x: x.rolling(60).mean())
    raw["lowvol20"] = -g["pct_change"].transform(lambda x: x.rolling(20).std())
    raw["lowvol60"] = -g["pct_change"].transform(lambda x: x.rolling(60).std())
    raw["skew20"] = g["pct_change"].transform(lambda x: x.rolling(20).skew())
    raw["kurt20"] = g["pct_change"].transform(lambda x: x.rolling(20).kurt())
    raw["highlow20"] = g["close"].transform(lambda x: x.rolling(20).max()) / \
                       g["close"].transform(lambda x: x.rolling(20).min()) - 1
    raw["autocorr5"] = g["pct_change"].transform(lambda x: x.rolling(10).apply(
        lambda y: y.autocorr() if len(y) >= 5 else 0, raw=False))
    adv20 = g["volume"].transform(lambda x: x.rolling(20).mean())
    raw["turnover"] = df["volume"] / adv20.replace(0, np.nan)
    log_amt = np.log(df["amount"].clip(lower=1))
    raw["vpretcorr20"] = g["pct_change"].transform(
        lambda x: x.rolling(20).corr(log_amt.reindex(x.index)))
    ma20 = g["close"].transform(lambda x: x.rolling(20).mean())
    raw["closema20"] = df["close"] / ma20 - 1
    max20 = g["close"].transform(lambda x: x.rolling(20).max())
    raw["dd20"] = df["close"] / max20 - 1
    for name, series in raw.items():
        df[f"raw_{name}"] = series
    for ch in STOCK_CHARS:
        col = f"raw_{ch}"
        if col in df.columns:
            df[f"cs_{ch}"] = df.groupby("trade_date")[col].rank(pct=True)
    df["cs_amount"] = df.groupby("trade_date")["amount"].rank(pct=True)
    logger.info("  Done (%.1fs)", time.time() - t0)
    return df

def compute_ca_transforms_and_betas(df):
    logger.info("Computing CA transforms and stock-specific betas...")
    t0 = time.time()
    date_cols = ["trade_date"] + ALL_CA_VARS
    date_df = df[date_cols].drop_duplicates("trade_date").set_index("trade_date")
    for v in ALL_CA_VARS:
        s = date_df[v].astype(float)
        for w in WINDOWS:
            mp = max(w // 3, 5)
            z = (s - s.rolling(w, min_periods=mp).mean()) / s.rolling(w, min_periods=mp).std().clip(1e-6)
            date_df[f"z_{v}_{w}"] = z
            date_df[f"ma_{v}_{w}"] = s.rolling(w, min_periods=mp).mean()
        date_df[f"delta_{v}_1"] = s.diff(1)
        date_df[f"delta_{v}_5"] = s.diff(5)
        z20 = date_df[f"z_{v}_20"]
        date_df[f"sig_{v}"] = sigmoid(-z20)
        date_df[f"ca_delta_{v}"] = s.diff(1)
        date_df[f"ca_zscore_{v}"] = date_df[f"z_{v}_20"]
    basis_v = [v for v in ALL_CA_VARS if "basis" in v]
    qvix_v = [v for v in ALL_CA_VARS if "qvix" in v]
    pcr_v = [v for v in ALL_CA_VARS if "pcr" in v]
    if basis_v:
        date_df["ca_basis_composite"] = -date_df[[f"z_{v}_20" for v in basis_v]].mean(axis=1)
    if qvix_v:
        date_df["ca_qvix_composite"] = -date_df[[f"z_{v}_20" for v in qvix_v]].mean(axis=1)
    if pcr_v:
        date_df["ca_pcr_composite"] = -date_df[[f"z_{v}_20" for v in pcr_v]].mean(axis=1)
    comps = [c for c in ["ca_basis_composite","ca_qvix_composite","ca_pcr_composite"] if c in date_df.columns]
    if comps:
        date_df["ca_mega_composite"] = date_df[comps].mean(axis=1)
    merge_cols = [c for c in date_df.columns if c not in df.columns]
    df = df.merge(date_df[merge_cols], left_on="trade_date", right_index=True, how="left")
    # Build returns panel for efficient CA beta computation
    ret_panel = df.pivot(index="trade_date", columns="stock_code", values="pct_change")
    t_ca = time.time()
    ca_beta_cols_delta = []
    ca_beta_cols_zscore = []

    # ---- Vectorized CA beta computation using rolling().corr() ----
    # pandas rolling().corr() is C-optimized (50-100x faster than manual Python loop)
    all_beta_panels = {}

    for v in ALL_CA_VARS:
        ca_vals = date_df[f"ca_delta_{v}"]
        common_idx = ret_panel.index.intersection(ca_vals.index)
        rp = ret_panel.loc[common_idx]
        ca = ca_vals.loc[common_idx]
        for w in WINDOWS:
            name = f"beta_d_{v}_{w}"
            mp = max(w // 2, 10)
            all_beta_panels[name] = rp.rolling(w, min_periods=mp).corr(ca)
            ca_beta_cols_delta.append(name)

    for v in CA_VARS_ZSCORE:
        ca_vals = date_df[f"ca_zscore_{v}"]
        common_idx = ret_panel.index.intersection(ca_vals.index)
        rp = ret_panel.loc[common_idx]
        ca = ca_vals.loc[common_idx]
        for w in [20, 60]:
            name = f"beta_z_{v}_{w}"
            mp = max(w // 2, 10)
            all_beta_panels[name] = rp.rolling(w, min_periods=mp).corr(ca)
            ca_beta_cols_zscore.append(name)

    # ---- Stack all betas and merge ONCE (avoids 32 redundant merges) ----
    logger.info("  Merging %d CA beta columns...", len(all_beta_panels))
    combined = None
    for name, panel in all_beta_panels.items():
        s = panel.stack().rename(name)
        if combined is None:
            combined = s.to_frame()
        else:
            combined[name] = s
    combined = combined.reset_index()
    df = df.merge(combined, on=["trade_date","stock_code"], how="left")
    del combined

    # Compute cross-sectional ranks for all ca betas
    all_ca_betas = ca_beta_cols_delta + ca_beta_cols_zscore
    for name in all_ca_betas:
        df[f"cs_{name}"] = df.groupby("trade_date")[name].rank(pct=True)
        df[f"cs_abs_{name}"] = df.groupby("trade_date")[name].transform(
            lambda x, col=name: x.abs().rank(pct=True))

    df.attrs["ca_beta_cols_delta"] = ca_beta_cols_delta
    df.attrs["ca_beta_cols_zscore"] = ca_beta_cols_zscore
    df.attrs["ca_beta_cols"] = ca_beta_cols_delta + ca_beta_cols_zscore
    logger.info("  CA beta computation: %.1fs", time.time() - t_ca)
    logger.info("  Done (%.1fs)", time.time() - t0)
    return df

def build_factors(df):
    """Build ~120 base factors + 15 ensembles. Compact but diverse."""
    logger.info("Building factors...")
    t0 = time.time()
    factors = {}
    ft = df.index
    bc_60 = sorted([bc for bc in df.attrs.get("ca_beta_cols_delta",[]) if bc.endswith("_60")])
    bzc_60 = sorted([bc for bc in df.attrs.get("ca_beta_cols_zscore",[]) if bc.endswith("_60")])

    core_chars = ["strev1","mom20","lowvol20","turnover","amount","closema20"]

    # A: Pure Stock (6)
    for ch in core_chars:
        factors[f"v11_pure_{ch}"] = df[f"cs_{ch}"].copy()

    # C: CA Beta x Char (11 x 4 = 44)
    for bc in bc_60:
        beta_rank = df[f"cs_{bc}"]
        for ch in ["lowvol20","turnover","amount","strev1"]:
            factors[f"v11_bc_{bc}_{ch}"] = beta_rank * df[f"cs_{ch}"]

    # D: Abs(CA Beta) x Char (11 x 2 = 22)
    for bc in bc_60:
        absbeta = df[f"cs_abs_{bc}"]
        for ch in ["lowvol20","turnover"]:
            factors[f"v11_abc_{bc}_{ch}"] = absbeta * df[f"cs_{ch}"]

    # E: Z-score CA Beta x Char (6 x 2 = 12)
    for bc in bzc_60:
        beta_rank = df[f"cs_{bc}"]
        for ch in ["lowvol20","turnover"]:
            factors[f"v11_bzc_{bc}_{ch}"] = beta_rank * df[f"cs_{ch}"]

    # F: CA Trend (6 x 2 = 12)
    for v in ALL_CA_VARS[:6]:
        b60 = f"beta_d_{v}_60"
        b120 = f"beta_d_{v}_120"
        if b60 in df.columns and b120 in df.columns:
            trend = df[b120] - df[b60]
            cs_trend = trend.groupby(df["trade_date"]).rank(pct=True)
            for ch in ["lowvol20","amount"]:
                factors[f"v11_trend_{v}_{ch}"] = cs_trend * df[f"cs_{ch}"]

    # G: Avg Beta x Char (2 x 2 = 4)
    basis_betas = [c for c in df.columns if c.startswith("cs_beta_d_") and ("if_basis" in c or "ih_basis" in c) and c.endswith("_60")]
    qvix_betas = [c for c in df.columns if c.startswith("cs_beta_d_") and "qvix" in c and c.endswith("_60")]
    if basis_betas:
        avg_b = df[basis_betas].mean(axis=1)
        for ch in ["lowvol20","turnover"]:
            factors[f"v11_avgb_{ch}"] = avg_b * df[f"cs_{ch}"]
    if qvix_betas:
        avg_q = df[qvix_betas].mean(axis=1)
        for ch in ["lowvol20","turnover"]:
            factors[f"v11_avgq_{ch}"] = avg_q * df[f"cs_{ch}"]

    # H: Divergence (3 x 2 = 6)
    div_pairs = [("if_basis","qvix_300"),("if_basis","qvix_500"),("if_basis_csi500","qvix_300")]
    for v1, v2 in div_pairs:
        b1 = f"cs_beta_d_{v1}_60"
        b2 = f"cs_beta_d_{v2}_60"
        if b1 in df.columns and b2 in df.columns:
            div = df[b1] - df[b2]
            factors[f"v11_div_{v1}_{v2}"] = div
            for ch in ["lowvol20"]:
                factors[f"v11_div_{v1}_{v2}_{ch}"] = div * df[f"cs_{ch}"]

    # I: Regime Rotation (2)
    if "z_if_basis_20" in df.columns:
        z_basis = df["z_if_basis_20"].fillna(0)
        regime = np.where(z_basis < -0.5, 1, np.where(z_basis > 0.5, -1, 0))
        bb20 = df.get("cs_beta_d_if_basis_20", pd.Series(0, index=ft))
        bb60 = df.get("cs_beta_d_if_basis_60", pd.Series(0, index=ft))
        factors["v11_rr_mom"] = np.where(regime == 1, bb20 * df["cs_mom20"],
            np.where(regime == -1, bb20 * df["cs_lowvol20"], bb20 * df["cs_strev5"]))
        factors["v11_rr_to"] = np.where(regime == 1, bb60 * df["cs_turnover"],
            np.where(regime == -1, -bb60 * df["cs_turnover"], bb60 * df["cs_amount"]))

    # J: Non-linear (4 x 2 = 8)
    for v in ALL_CA_VARS[:4]:
        beta60 = f"cs_beta_d_{v}_60"
        if beta60 in df.columns:
            bsq = np.sign(df[beta60]) * (df[beta60] ** 2)
            for ch in ["lowvol20","turnover"]:
                factors[f"v11_nl_{v}_{ch}"] = bsq * df[f"cs_{ch}"]

    # K: Composite Signal x Char (2 x 2 = 4)
    for comp in ["ca_basis_composite","ca_mega_composite"]:
        if comp in df.columns:
            sig = sigmoid(-df[comp].fillna(0))
            for ch in ["lowvol20","turnover"]:
                factors[f"v11_csig_{comp}_{ch}"] = sig * df[f"cs_{ch}"]

    # Winsorize + cross-sectional rank
    logger.info("  Winsorizing/ranking %d factors...", len(factors))
    for name in list(factors.keys()):
        s = pd.Series(factors[name], index=ft).fillna(0)
        lo, hi = s.quantile(0.005), s.quantile(0.995)
        s = s.clip(lo, hi)
        factors[name] = s.groupby(df["trade_date"]).rank(pct=True)

    logger.info("  Built %d factors (%.1fs)", len(factors), time.time() - t0)
    return factors

def estimate_ics(df, factor_names):
    ics = {}
    for name in factor_names:
        if name not in df.columns:
            ics[name] = 0.0
            continue
        valid = df[name].notna() & df["fwd_ret_1"].notna()
        if valid.sum() < 500:
            ics[name] = 0.0
            continue
        ic = df.loc[valid, name].rank().corr(df.loc[valid, "fwd_ret_1"].rank())
        ics[name] = round(ic if not pd.isna(ic) else 0.0, 4)
    return ics

def build_ensembles(df, ics, factor_names):
    """Build 16 diverse ensembles: IC-weighted, decorr, PCA, sign-aware, family-stacked."""
    logger.info("Building advanced ensembles...")
    t0 = time.time()
    def znorm(name):
        s = df[name].fillna(0)
        return (s - s.mean()) / s.std(ddof=0).clip(1e-10)
    def icw(names, label):
        pos = [(n, abs(ics.get(n, 0))) for n in names if n in df.columns]
        pos.sort(key=lambda x: x[1], reverse=True)
        pos = [(n, w) for n, w in pos if w > 0.001]
        tw = sum(w for _, w in pos)
        if tw < 1e-10 or len(pos) < 3:
            return
        r = pd.Series(0.0, index=df.index)
        for n, w in pos:
            r += znorm(n) * (w / tw)
        df[label] = r
    def icw_top(names, k, label):
        pos = [(n, abs(ics.get(n, 0))) for n in names if n in df.columns]
        pos.sort(key=lambda x: x[1], reverse=True)
        pos = [(n, w) for n, w in pos[:k] if w > 0.001]
        tw = sum(w for _, w in pos)
        if tw < 1e-10 or len(pos) < 2:
            return
        r = pd.Series(0.0, index=df.index)
        for n, w in pos:
            r += znorm(n) * (w / tw)
        df[label] = r
    def signw(names, label):
        pos = [(n, ics.get(n, 0)) for n in names if n in df.columns]
        pos = [(n, w) for n, w in pos if abs(w) > 0.001]
        tw = sum(abs(w) for _, w in pos)
        if tw < 1e-10 or len(pos) < 3:
            return
        r = pd.Series(0.0, index=df.index)
        for n, w in pos:
            r += znorm(n) * (w / tw)
        df[label] = r
    def eqw(names, label):
        pos = [n for n in names if n in df.columns and abs(ics.get(n, 0)) > 0.001]
        if len(pos) < 5:
            return
        r = pd.Series(0.0, index=df.index)
        for n in pos:
            r += znorm(n)
        df[label] = r / len(pos)
    families = {
        "pure": [n for n in factor_names if n.startswith("v11_pure_")],
        "bc": [n for n in factor_names if n.startswith("v11_bc_")],
        "abc": [n for n in factor_names if n.startswith("v11_abc_")],
        "bzc": [n for n in factor_names if n.startswith("v11_bzc_")],
        "div": [n for n in factor_names if n.startswith("v11_div_")],
        "other": [n for n in factor_names if not any(
            n.startswith(p) for p in ["v11_pure_","v11_pb_","v11_bc_","v11_abc_","v11_bzc_","v11_div_"])],
    }
    # 1. IC-weighted ensembles by family
    icw(factor_names, "v11_ens_all")
    icw(families["pure"], "v11_ens_pure")
    icw(families["bc"], "v11_ens_bc")
    icw(families["abc"], "v11_ens_abc")
    # 2. IC-weighted top-K
    icw_top(factor_names, 10, "v11_ens_top10")
    icw_top(factor_names, 20, "v11_ens_top20")
    icw_top(factor_names, 50, "v11_ens_top50")
    icw_top(factor_names, 100, "v11_ens_top100")
    # 3. Family-stacked: best 4 from each family
    fam_best = []
    for _, flist in families.items():
        pos = sorted([(n, abs(ics.get(n,0))) for n in flist if n in df.columns],
                     key=lambda x: x[1], reverse=True)
        fam_best.extend([n for n, _ in pos[:4] if abs(ics.get(n,0)) > 0.001])
    fam_best = list(dict.fromkeys(fam_best))
    icw(fam_best, "v11_ens_famstack")
    # 4. Decorrelation selection (greedy with corr cap)
    top_30 = sorted([(n, abs(ics.get(n,0))) for n in factor_names],
                    key=lambda x: x[1], reverse=True)
    top_30 = [n for n, _ in top_30 if abs(ics.get(n,0)) > 0.001][:30]
    if len(top_30) >= 5:
        selected = [top_30[0]]
        for n in top_30[1:]:
            if n in selected or len(selected) >= 20:
                continue
            cors = [znorm(n).corr(znorm(s)) for s in selected]
            avg_c = np.mean([c for c in cors if c < 0.99])
            if avg_c < 0.25:
                selected.append(n)
        icw(selected, "v11_ens_decorr")
    # 5. PCA ensemble
    if len(top_30) >= 5:
        try:
            from sklearn.decomposition import PCA
            pca_data = pd.DataFrame({n: znorm(n) for n in top_30}).fillna(0)
            pca = PCA(n_components=1)
            pc1 = pca.fit_transform(pca_data.values)[:, 0]
            df["v11_ens_pca1"] = pd.Series(pc1, index=df.index)
            logger.info("  PCA1 explains %.1f%% variance", pca.explained_variance_ratio_[0] * 100)
        except Exception as e:
            logger.warning("  PCA failed: %s", e)
    # 6. Sign-weighted (preserves IC direction)
    signw(top_30[:20], "v11_ens_sign20")
    signw(factor_names, "v11_ens_sign_all")
    # 7. Equal-weight consensus
    eqw(top_30[:20], "v11_ens_eq20")
    # 8. CA-only ensemble
    ca_all = families["bc"] + families["abc"] + families["bzc"] + families["div"]
    icw(ca_all, "v11_ens_ca")
    ens_count = sum(1 for c in df.columns if c.startswith("v11_ens"))
    logger.info("  Built %d ensembles (%.1fs)", ens_count, time.time() - t0)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default=POOL)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    args = parser.parse_args()
    t_global = time.time()
    logger.info("=" * 70)
    logger.info("V11 Cross-Asset Factor Mining — Compact × Diverse × Ensembles")
    logger.info("Pool: %s, Range: %s ~ %s", args.pool, args.start, args.end)
    logger.info("=" * 70)
    df = load_data(args.pool, args.start, args.end)
    logger.info("  %d rows, %d stocks, %d dates",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique())
    df = compute_stock_chars(df)
    df = compute_ca_transforms_and_betas(df)
    factors = build_factors(df)
    for name, vals in factors.items():
        df[name] = vals
    factor_names = list(factors.keys())
    ics = estimate_ics(df, factor_names)
    ic_sorted = sorted(ics.items(), key=lambda x: abs(x[1]), reverse=True)
    logger.info("IC Estimates (top 40):")
    for n, ic_val in ic_sorted[:40]:
        logger.info("  %-50s IC=%+.4f", n, ic_val)
    build_ensembles(df, ics, factor_names)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_cols = ["trade_date","stock_code"]
    save_cols += [c for c in df.columns if c.startswith("v11_")]
    result_df = df[save_cols].copy()
    csv_path = output_dir / f"daily_factors_v11_{args.pool}.csv"
    result_df.to_csv(csv_path, index=False, float_format="%.6f")
    logger.info("Saved: %s (%.0f MB)", csv_path, csv_path.stat().st_size / 1e6)
    ic_path = output_dir / "v11_ic_estimates_csi500.json"
    ic_out = {k: round(float(v), 4) for k, v in sorted(ics.items(), key=lambda x: abs(x[1]), reverse=True)}
    with open(ic_path, "w") as f:
        json.dump(ic_out, f, indent=2)
    best = max(ics.items(), key=lambda x: abs(x[1]))
    n_valid = sum(1 for v in ics.values() if abs(v) > 0.001)
    elapsed = time.time() - t_global
    logger.info("=" * 70)
    logger.info("Done! %.1fs | %d factors | %d valid | Best: %s (IC=%.4f)",
                elapsed, len(ics), n_valid, best[0], best[1])
    logger.info("=" * 70)
    print(f"\n{'='*80}")
    print(f"  V11 BEST FACTORS (by |IC|)")
    print(f"{'='*80}")
    for name, ic_val in ic_sorted[:30]:
        print(f"  {name:50s} IC={ic_val:+.4f}")
    print(f"\n{'='*80}")
    print(f"  V11 CATEGORY COMPARISON (avg |IC|)")
    print(f"{'='*80}")
    cats = [("Pure Stock","v11_pure_"),("Pure CA Beta","v11_pb_"),
            ("CA Beta×Char","v11_bc_"),("Abs Beta×Char","v11_abc_"),
            ("Zscore Beta×Char","v11_bzc_"),("Trend×Char","v11_trend_"),
            ("Avg Beta×Char","v11_avg"),("Divergence","v11_div_"),
            ("Regime","v11_rr_"),("Non-linear","v11_nl_"),("Composite Sig","v11_csig_")]
    for label, prefix in cats:
        vals = [abs(ics[n]) for n in factor_names if n.startswith(prefix)]
        if vals:
            print(f"  {label:25s} avg|IC|={np.mean(vals):.4f}  max|IC|={max(vals):.4f}")

if __name__ == "__main__":
    main()
