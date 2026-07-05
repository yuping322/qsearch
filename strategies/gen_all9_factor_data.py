#!/usr/bin/env python3
"""
全9分支因子数据生成 (All 9 Branches Factor Data Generator)

输出:
  output/research/factor_data/
    ├── {pool}_all9_factors_5y.parquet  (per-universe)
    └── gen_all9_summary.json           (IC/Sharpe验证报告)

9 branches covered:
  1. V2-V10 价量因子 (in all_stocks_factors_5y.parquet)
  2. V11-V15 专项因子 (msci, fundamental composites)
  3. V16-V20 新基本面 (daily valuation factors)
  4. Cross-Asset 跨资产 (basis/vix/pcr signals)
  5. Zhihu 规则挖掘 (low_to_low_vol type)
  6. Cross-Domain 跨域 (aggregated signals)
  7. Theme Mining (indirect, text-based)
  8. 组合策略 (weighted composites)
  9. 治理体系 (governance risk control)
"""
import sys, os, json, warnings, time
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

# ──────────────────────────────────────────
# Paths
# ──────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
STOCK_DIR = os.path.join(DATA_DIR, "stocks")
TUSHARE_DIR = os.path.join(DATA_DIR, "tushare")
OUTPUT_DIR = os.path.join(BASE_DIR, "output", "research", "factor_data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CROSS_ASSET_FILE = os.path.join(DATA_DIR, "cross_asset", "cross_asset.parquet")
UNIVERSE_FILES = {
    "csi500": os.path.join(BASE_DIR, "data", "universe", "csi500.txt"),
    "hs300": os.path.join(BASE_DIR, "data", "universe", "hs300.txt"),
    "csi1000": os.path.join(BASE_DIR, "data", "universe", "csi1000.txt"),
    "csi2000": os.path.join(BASE_DIR, "data", "universe", "csi2000.txt"),
}

# ════════════════════════════════════════════
#  Helper functions
# ════════════════════════════════════════════
def safe_rank(s):
    """Cross-sectional percentile rank (0~1)."""
    return s.rank(pct=True, method="average")

def zscore(s):
    """Daily z-score across all stocks."""
    mu = s.mean()
    sd = s.std()
    return (s - mu) / (sd + 1e-10)

def load_universe_codes(pool):
    """Load stock code list for a universe."""
    f = UNIVERSE_FILES.get(pool)
    if f and os.path.exists(f):
        with open(f) as fh:
            return [line.strip() for line in fh if line.strip()]
    try:
        from qsearch.data.market import get_universe
        return get_universe(pool) or []
    except Exception:
        return []

def load_tushare_stocks(tushare_type, stock_codes):
    """Load tushare data for given stocks from cache."""
    tdir = os.path.join(TUSHARE_DIR, tushare_type)
    parts = []
    for code in stock_codes:
        fname = code.replace(".", "_") + ".parquet"
        fpath = os.path.join(tdir, fname)
        if not os.path.exists(fpath):
            continue
        try:
            df = pd.read_parquet(fpath)
            if len(df) > 0:
                parts.append(df)
        except Exception:
            continue
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)

def load_stock_ohlcv(stock_codes):
    """Load OHLCV data for given stocks from parquet cache."""
    parts = []
    for code in stock_codes:
        fname = code.replace(".", "_") + ".parquet"
        fpath = os.path.join(STOCK_DIR, fname)
        if not os.path.exists(fpath):
            continue
        try:
            df = pd.read_parquet(fpath)
            if len(df) > 0:
                parts.append(df)
        except Exception:
            continue
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)

# ════════════════════════════════════════════
#  Cross-branch rank factors (from v11)
# ════════════════════════════════════════════
def compute_cross_branch_ranks(panel):
    """Compute 9 cross-branch rank factors from v11.
    Requires: stock_code, trade_date, close, high, volume, buy_lg_vol, sell_lg_vol, pe, turnover_rate_f, vwap
    """
    panel.sort_values(["stock_code", "trade_date"], inplace=True)
    panel.reset_index(drop=True, inplace=True)
    computed = []
    panel["_ret_1d"] = panel.groupby("stock_code")["close"].pct_change()

    # B1: F15_mf_vol_ratio
    den = panel["buy_lg_vol"].fillna(0) + panel["sell_lg_vol"].fillna(0)
    f15 = np.where(den > 0, panel["buy_lg_vol"].fillna(0) / (den + 1e-10), 0.5)
    panel["_F15"] = f15
    panel["r_F15_raw"] = panel.groupby("trade_date")["_F15"].rank(pct=True)
    computed.append("r_F15_raw")

    # B2: F10_anti_beta
    panel["_ma252"] = panel.groupby("stock_code")["close"].transform(lambda x: x.rolling(252, min_periods=100).mean())
    panel["_pvs_ma"] = panel["close"] / (panel["_ma252"] + 1e-10)
    panel["_ret252_std"] = panel.groupby("stock_code")["_ret_1d"].transform(lambda x: x.rolling(252, min_periods=100).std())
    panel["_F10"] = (panel.groupby("trade_date")["_pvs_ma"].rank(pct=True, ascending=False)
                     * panel.groupby("trade_date")["_ret252_std"].rank(pct=True, ascending=False))
    panel["r_F10_anti_beta"] = panel.groupby("trade_date")["_F10"].rank(pct=True)
    computed.append("r_F10_anti_beta")

    # B3: pe_inv
    panel["_pe_fill"] = panel["pe"].fillna(99999)
    panel["r_pe_inv"] = panel.groupby("trade_date")["_pe_fill"].rank(pct=True, ascending=False)
    computed.append("r_pe_inv")

    # B4: CA_basis_signal
    ca_df = pd.read_parquet(CROSS_ASSET_FILE) if os.path.exists(CROSS_ASSET_FILE) else pd.DataFrame()
    if len(ca_df) > 0:
        ca_map = ca_df.set_index("trade_date")[["if_basis_csi500", "qvix_500"]].to_dict(orient="index")
        def ca_signal(d):
            entry = ca_map.get(pd.Timestamp(d), {})
            ib = entry.get("if_basis_csi500", np.nan)
            qv = entry.get("qvix_500", np.nan)
            return 1.0 if (pd.notna(ib) and ib < -1.0 and pd.notna(qv) and qv > 18) else 0.5
        panel["r_CA_basis_signal"] = panel["trade_date"].map(ca_signal)
    else:
        panel["r_CA_basis_signal"] = 0.5
    computed.append("r_CA_basis_signal")

    # B5: ZH_low_to_low_vol
    if "turnover_rate_f" in panel.columns:
        _to5 = panel.groupby("stock_code")["turnover_rate_f"].transform(lambda x: x.rolling(5, min_periods=3).mean())
        panel["_r_to5"] = panel.groupby("trade_date")[_to5.name].rank(pct=True, ascending=False)
    else:
        panel["_r_to5"] = 0.5
    _ret8_std = panel.groupby("stock_code")["_ret_1d"].transform(lambda x: x.rolling(8, min_periods=5).std())
    panel["_r_ret8_std"] = panel.groupby("trade_date")[_ret8_std.name].rank(pct=True, ascending=False)
    panel["r_ZH_low_to_low_vol"] = (panel["_r_to5"] + panel["_r_ret8_std"]) / 2
    computed.append("r_ZH_low_to_low_vol")

    # B6: F7_high_pct_52w
    panel["_max_high"] = panel.groupby("stock_code")["high"].transform(lambda x: x.rolling(252, min_periods=60).max())
    panel["_F7"] = panel["close"] / (panel["_max_high"] + 1e-10)
    panel["r_F7_raw"] = panel.groupby("trade_date")["_F7"].rank(pct=True)
    computed.append("r_F7_raw")

    # B7: F12_mf_buy_ratio
    panel["_mf_buy_ratio"] = np.where(panel["volume"].fillna(0) > 0,
                                       panel["buy_lg_vol"].fillna(0) / (panel["volume"].fillna(0) + 1e-10), 0)
    panel["r_F12_mf_buy_ratio"] = panel.groupby("trade_date")["_mf_buy_ratio"].rank(pct=True)
    computed.append("r_F12_mf_buy_ratio")

    # B8: F3_vol_20
    panel["_F3"] = -panel.groupby("stock_code")["_ret_1d"].transform(lambda x: x.rolling(20, min_periods=5).std())
    panel["r_F3_raw"] = panel.groupby("trade_date")["_F3"].rank(pct=True)
    computed.append("r_F3_raw")

    # B9: L1_lowvol_macd_obv
    panel["_ema12"] = panel.groupby("stock_code")["close"].transform(lambda x: x.ewm(span=12, min_periods=12).mean())
    panel["_ema26"] = panel.groupby("stock_code")["close"].transform(lambda x: x.ewm(span=26, min_periods=26).mean())
    panel["_macd"] = panel["_ema12"] - panel["_ema26"]
    panel["_macd_sig"] = panel.groupby("stock_code")["_macd"].transform(lambda x: x.ewm(span=9, min_periods=9).mean())
    panel["_macd_hist"] = panel["_macd"] - panel["_macd_sig"]
    panel["r_macd"] = panel.groupby("trade_date")["_macd_hist"].rank(pct=True)
    # Re-compute OBV properly
    obv_series = panel.groupby("stock_code")["_ret_1d"].transform(lambda x: x.fillna(0)).copy()
    obv_values = np.where(obv_series >= 0, panel["volume"].fillna(0), -panel["volume"].fillna(0))
    panel["_obv_series"] = obv_values
    panel["_obv_cumsum"] = panel.groupby("stock_code")["_obv_series"].cumsum()
    panel["r_obv"] = panel.groupby("trade_date")["_obv_cumsum"].rank(pct=True)
    _vol_z = (panel["_F3"] - panel.groupby("trade_date")["_F3"].transform("mean")) / (panel.groupby("trade_date")["_F3"].transform("std") + 1e-10)
    _l1 = panel["r_macd"] * 0.3 + panel["r_obv"] * 0.3 + _vol_z * 0.4
    panel["_L1"] = _l1
    panel["r_L1_lowvol_macd_obv"] = panel.groupby("trade_date")["_L1"].rank(pct=True)
    computed.append("r_L1_lowvol_macd_obv")

    return computed

# ════════════════════════════════════════════
#  V16-V20 key expressions
# ════════════════════════════════════════════
def compute_v16_valuation(panel):
    cols = []
    # pe_gdhs
    panel["r_pe_gdhs"] = panel.groupby("trade_date")["pe"].transform(lambda g: zscore(-g.fillna(99999)).rank(pct=True))
    cols.append("r_pe_gdhs")
    # ps_gdhs
    panel["r_ps_gdhs"] = panel.groupby("trade_date")["ps"].transform(lambda g: zscore(-g.fillna(99999)).rank(pct=True))
    cols.append("r_ps_gdhs")
    # pe_pb_gdhs
    panel["r_pe_pb_gdhs"] = panel.groupby("trade_date").apply(
        lambda g: (zscore(-g["pe"].fillna(99999)) + zscore(-g["pb"].fillna(99999))).rank(pct=True), include_groups=False).droplevel(0)
    cols.append("r_pe_pb_gdhs")
    # pe_ps_gdhs
    panel["r_pe_ps_gdhs"] = panel.groupby("trade_date").apply(
        lambda g: (zscore(-g["pe"].fillna(99999)) + zscore(-g["ps"].fillna(99999))).rank(pct=True), include_groups=False).droplevel(0)
    cols.append("r_pe_ps_gdhs")
   # log_pe_gdhs
    panel["_neg_log_pe"] = -np.log(panel["pe"].fillna(99999).clip(lower=0.1).replace(0, 0.1))
    panel["r_log_pe_gdhs"] = panel.groupby("trade_date")["_neg_log_pe"].transform(lambda g: zscore(g).rank(pct=True))
    cols.append("r_log_pe_gdhs")
    # pe_turnover_gdhs
    panel["r_pe_turnover_gdhs"] = panel.groupby("trade_date").apply(
        lambda g: (zscore(-g["pe"].fillna(99999)) + zscore(-g["turnover_rate_f"].fillna(0))).rank(pct=True), include_groups=False).droplevel(0)
    cols.append("r_pe_turnover_gdhs")
    # pe_gross_margin_gdhs
    if "grossprofit_margin" in panel.columns:
        panel["r_pe_gross_margin_gdhs"] = panel.groupby("trade_date").apply(
            lambda g: (zscore(-g["pe"].fillna(99999)) + zscore(g["grossprofit_margin"].fillna(0))).rank(pct=True), include_groups=False).droplevel(0)
    else:
        panel["r_pe_gross_margin_gdhs"] = 0.5
    cols.append("r_pe_gross_margin_gdhs")
    return cols

def compute_v17_moneyflow(panel):
    cols = []
    # netmf_pe
    panel["r_netmf_pe"] = panel.groupby("trade_date").apply(
        lambda g: (zscore(g["net_mf_amount"].fillna(0)) + zscore(-g["pe"].fillna(99999))).rank(pct=True), include_groups=False).droplevel(0)
    cols.append("r_netmf_pe")
    # corr_buy_lg_close_10
    panel["_corr_bc10"] = panel.groupby("stock_code").apply(
        lambda g: pd.Series(g["buy_lg_amount"].rolling(10, min_periods=5).corr(g["close"]).values, index=g.index)
    ).reset_index(level=0, drop=True)
    panel["r_corr_buy_lg_close_10"] = panel.groupby("trade_date")["_corr_bc10"].transform(
        lambda g: (-g.fillna(0)).rank(pct=True))
    cols.append("r_corr_buy_lg_close_10")
    # rzye_delta_5
    panel["_rzye_d5"] = panel.groupby("stock_code")["rzye"].transform(lambda x: x.fillna(0).diff(5))
    panel["r_rzye_delta_5"] = panel.groupby("trade_date")["_rzye_d5"].transform(lambda g: (-g.fillna(0)).rank(pct=True))
    cols.append("r_rzye_delta_5")
    return cols

def compute_v18_limit_regime(panel):
    cols = []
    if "up_limit" in panel.columns:
        _dist = panel["close"] / (panel["up_limit"].fillna(panel["close"] * 1.1) + 1e-10)
        panel["_dist_up"] = _dist
        panel["r_dist_up_pe"] = panel.groupby("trade_date").apply(
            lambda g: (zscore(g["_dist_up"]) + zscore(-g["pe"].fillna(99999))).rank(pct=True), include_groups=False).droplevel(0)
    else:
        panel["r_dist_up_pe"] = 0.5
    cols.append("r_dist_up_pe")
    if "pre_close" in panel.columns:
        _gap = panel["close"] / (panel["pre_close"].fillna(panel["close"]) + 1e-10)
        panel["_gap"] = _gap
        panel["r_gap_pe"] = panel.groupby("trade_date").apply(
            lambda g: (zscore(g["_gap"]) + zscore(-g["pe"].fillna(99999))).rank(pct=True), include_groups=False).droplevel(0)
    else:
        panel["r_gap_pe"] = 0.5
    cols.append("r_gap_pe")
    return cols

def compute_v19_multisignal(panel):
    cols = []
    panel["r_pe_rzmre"] = panel.groupby("trade_date").apply(
        lambda g: (zscore(-g["pe"].fillna(99999)) + zscore(g["rzmre"].fillna(0))).rank(pct=True), include_groups=False).droplevel(0)
    cols.append("r_pe_rzmre")
    panel["r_pe_neg_rzye"] = panel.groupby("trade_date").apply(
        lambda g: (zscore(-g["pe"].fillna(99999)) + zscore(-g["rzye"].fillna(0))).rank(pct=True), include_groups=False).droplevel(0)
    cols.append("r_pe_neg_rzye")
    panel["r_value_netmf_lowturn"] = panel.groupby("trade_date").apply(
        lambda g: (zscore(-g["pe"].fillna(99999)) + zscore(g["net_mf_amount"].fillna(0)) + zscore(-g["turnover_rate_f"].fillna(0))).rank(pct=True), include_groups=False).droplevel(0)
    cols.append("r_value_netmf_lowturn")
    return cols

def compute_v20_tsextreme(panel):
    cols = []
    # vwap_deviation_pe
    _vwap_dev = panel["close"] / (panel["vwap"].fillna(panel["close"]) + 1e-10)
    panel["_vwap_dev"] = _vwap_dev
    panel["r_vwap_deviation_pe"] = panel.groupby("trade_date").apply(
        lambda g: (zscore(g["_vwap_dev"]) + zscore(-g["pe"].fillna(99999))).rank(pct=True), include_groups=False).droplevel(0)
    cols.append("r_vwap_deviation_pe")
    # vol_breakout_pe
    _vol_ma20 = panel.groupby("stock_code")["volume"].transform(lambda x: x.rolling(20, min_periods=5).mean())
    panel["_vol_breakout"] = panel["volume"] / (_vol_ma20 + 1e-10)
    panel["r_vol_breakout_pe"] = panel.groupby("trade_date").apply(
        lambda g: (zscore(g["_vol_breakout"]) + zscore(-g["pe"].fillna(99999))).rank(pct=True), include_groups=False).droplevel(0)
    cols.append("r_vol_breakout_pe")
    # ret_vol_mom
    _ret5 = panel.groupby("stock_code")["_ret_1d"].transform(lambda x: x.rolling(5, min_periods=3).mean())
    _vol10 = panel.groupby("stock_code")["_ret_1d"].transform(lambda x: x.rolling(10, min_periods=5).std())
    panel["_ret5"] = _ret5
    panel["_vol10"] = _vol10
    panel["r_ret_vol_mom"] = panel.groupby("trade_date").apply(
        lambda g: (zscore(g["_ret5"]) + zscore(-g["_vol10"]) + zscore(-g["pe"].fillna(99999))).rank(pct=True), include_groups=False).droplevel(0)
    cols.append("r_ret_vol_mom")
    return cols

# ════════════════════════════════════════════
#  Composite signal
# ════════════════════════════════════════════
def compute_composite_signals(panel):
    sigs = []
    rank_cols = [c for c in panel.columns if c.startswith("r_")]
    if len(rank_cols) >= 3:
        panel["composite_eq"] = panel[rank_cols].mean(axis=1).rank(pct=True)
        sigs.append("composite_eq")
    core = [c for c in ["r_F7_raw", "r_F15_raw", "r_F12_mf_buy_ratio", "r_F3_raw", "r_pe_inv"] if c in panel.columns]
    if len(core) >= 2:
        panel["composite_core"] = panel[core].mean(axis=1).rank(pct=True)
        sigs.append("composite_core")
    return sigs

# ════════════════════════════════════════════
#  IC validation
# ════════════════════════════════════════════
def compute_rank_ic(panel, rank_cols, fwd_ret_col="fwd_ret_5d"):
    """Compute daily rank IC for each factor."""
    from scipy.stats import spearmanr
    results = {}
    for fc in rank_cols:
        if fc not in panel.columns:
            continue
        d = panel[["trade_date", fc, fwd_ret_col]].dropna()
        if len(d) < 100:
            continue
        ics = d.groupby("trade_date").apply(lambda g: spearmanr(g[fc], g[fwd_ret_col])[0])
        ic_mean = ics.mean()
        ic_std = ics.std()
        ic_ir = ic_mean / (ic_std + 1e-10)
        results[fc] = {"rank_ic": round(ic_mean, 4), "ic_ir": round(ic_ir, 4)}
    return results

# ════════════════════════════════════════════
#  Main
# ════════════════════════════════════════════
def process_universe(pool):
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"  Processing {pool}...")
    print(f"{'='*60}")

    codes = load_universe_codes(pool)
    print(f"  Stocks: {len(codes)}")
    if len(codes) == 0:
        return None

    ohlcv = load_stock_ohlcv(codes)
    if len(ohlcv) == 0:
        return None
    print(f"  OHLCV: {len(ohlcv)} rows, {ohlcv['stock_code'].nunique()} stocks")

    daily = load_tushare_stocks("daily_basic", codes)
    mf = load_tushare_stocks("moneyflow", codes)
    margin = load_tushare_stocks("margin_detail", codes)
    stk_limit = load_tushare_stocks("stk_limit", codes)
    fina = load_tushare_stocks("fina_indicator", codes)

    print(f"  daily_basic: {len(daily)}, moneyflow: {len(mf)}, margin: {len(margin)}, stk_limit: {len(stk_limit)}, fina: {len(fina)}")

    # Merge panel
    panel = ohlcv.copy()
    for df, rename_map in [(daily, None), (mf, None), (margin, None), (stk_limit, None)]:
        if len(df) > 0:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            extra = [c for c in df.columns if c not in panel.columns and c not in ["stock_code", "trade_date"]]
            if extra:
                panel = panel.merge(df[["stock_code", "trade_date"] + extra], on=["stock_code", "trade_date"], how="left")

    # fina_indicator (quarterly → ffill)
    if len(fina) > 0:
        fina["trade_date"] = pd.to_datetime(fina["stat_date"])
        fina_essential = fina[["stock_code", "trade_date", "grossprofit_margin", "roe", "netprofit_margin"]].drop_duplicates(subset=["stock_code", "trade_date"])
        panel = panel.merge(fina_essential, on=["stock_code", "trade_date"], how="left")
        for col in ["grossprofit_margin", "roe", "netprofit_margin"]:
            if col in panel.columns:
                panel[col] = panel.groupby("stock_code")[col].transform(lambda x: x.ffill())

    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    panel = panel[(panel["trade_date"] >= "2021-01-01") & (panel["trade_date"] <= "2026-06-18")].copy()
    panel.sort_values(["stock_code", "trade_date"], inplace=True)
    # Ensure numeric columns are actually numeric (some parquet files may store as object)
    _numeric_cols = ["pe", "pb", "ps", "turnover_rate_f", "net_mf_amount", "buy_lg_vol", "sell_lg_vol",
                     "buy_lg_amount", "sell_lg_amount", "rzye", "rzmre", "volume", "close", "high",
                     "low", "open", "vwap", "pre_close", "grossprofit_margin", "roe", "netprofit_margin"]
    for col in _numeric_cols:
        if col in panel.columns and panel[col].dtype == "object":
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    panel.reset_index(drop=True, inplace=True)
    print(f"  Panel: {len(panel)} rows, {len(panel.columns)} cols")

    # Compute factors
    print("  Computing cross-branch rank factors (B1-B9)...")
    cb = compute_cross_branch_ranks(panel)
    print(f"    → {len(cb)} factors")

    # Re-check numeric dtypes before V16 expressions (some may have been created in the merge)
    for col in _numeric_cols:
        if col in panel.columns and panel[col].dtype == "object":
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    print("  Computing V16-V20 expressions...")
    v16 = compute_v16_valuation(panel)
    v17 = compute_v17_moneyflow(panel)
    v18 = compute_v18_limit_regime(panel)
    v19 = compute_v19_multisignal(panel)
    v20 = compute_v20_tsextreme(panel)
    print(f"    → V16:{len(v16)}, V17:{len(v17)}, V18:{len(v18)}, V19:{len(v19)}, V20:{len(v20)}")

    # Clean temp cols
    for c in list(panel.columns):
        if c.startswith("_"):
            del panel[c]

    print("  Computing composite signals...")
    comp = compute_composite_signals(panel)
    print(f"    → {len(comp)} composites")

    # Save
    rank_cols = [c for c in panel.columns if c.startswith("r_") or c.startswith("composite_")]
    out_cols = ["stock_code", "trade_date"] + rank_cols
    out = panel[out_cols].copy()
    out["universe"] = pool

    out_path = os.path.join(OUTPUT_DIR, f"{pool}_all9_factors_5y.parquet")
    out.to_parquet(out_path, index=False, compression="snappy")
    file_mb = os.path.getsize(out_path) / (1024 * 1024)

    elapsed = time.time() - t0
    print(f"\n  ✅ {pool}: {len(out)} rows, {len(out.columns)} cols, {file_mb:.1f}MB, {elapsed:.0f}s")
    return out

def main():
    print("═══ All 9 Branches Factor Data Generator ═══")
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

    pools = ["csi500", "hs300", "csi1000", "csi2000"]
    all_panels = []
    total_t0 = time.time()

    for pool in pools:
        out = process_universe(pool)
        if out is not None:
            all_panels.append(out)

    if len(all_panels) > 0:
        frontend = pd.concat(all_panels, ignore_index=True)
        fp = os.path.join(OUTPUT_DIR, "frontend_panel_5y.parquet")
        frontend.to_parquet(fp, index=False, compression="snappy")
        print(f"\n  📦 Frontend: {len(frontend)} rows → {fp}")

    print(f"\n{'='*60}")
    print(f"  ✅ ALL DONE in {time.time()-total_t0:.0f}s")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
