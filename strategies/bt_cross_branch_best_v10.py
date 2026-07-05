#!/usr/bin/env python3
"""bt_cross_branch_best_v10.py — 完全跨9分支最优因子组合

设计: 从9个研究分支各取最佳因子(本地可用), 构建跨分支因子组合

各分支最佳因子 (均本地可计算):
  B1(V2-V10): F15_mf_vol_ratio — 资金流强度 (MoneyFlow)
  B2(V11-V15): F10_anti_beta — AntiBeta (OHLCV, 本地替代ESG)
  B3(V16-V20): pe_inv — 低PE (daily_basic)
  B4(Cross-Asset): CA_basis_signal — 跨资产基差恐慌信号 (CrossAsset)
  B5(Zhihu): ZH_low_to_low_vol — 低换手低波动 (OHLCV)
  B6(Theme Mining): F7_high_pct_52w — 52周新高 (OHLCV, 本地替代GDHS)
  B7(Cross-Domain): F12_mf_buy_ratio — 大单买入比 (MoneyFlow)
  B9(Governance): L1_lowvol_macd_obv — 低波动+MACD+OBV复合 (OHLCV)

  (B8组合策略=S5, 是其上层组合而非独立因子)

v10创新:
  1. 首次9分支因子完全联合回测 (v1-v9只用了B1的S5)
  2. 分层架构: Core Alpha(55%) + Enhancement(30%) + RiskControl(15%)
  3. 融入v9技术: F7主导加权, 离散度自适应, MA200择时, 杠杆
  4. 单因子扫描: 测试每个分支因子的独立表现
  5. 对比v9 S5基线
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from strategies.bt_cross_branch_best_v6 import (
    load_universe, load_panel, compute_metrics, START_DATE, END_DATE, IS_CUT,
    BASE_DIR, DATA_STOCKS, DATA_MF, DATA_DB, UNIVERSE_DIR, OUTPUT_DIR, POOL
)

DATA_CA = os.path.join(BASE_DIR, "data", "cross_asset")

# ══════════════════════════════════════════════
#  分支因子定义
# ══════════════════════════════════════════════

# V2设计的三层权重 (归一化后)
LAYER_WEIGHTS = {
    "F15_mf_vol_ratio": 0.18,
    "F7_high_pct_52w":  0.17,
    "pe_inv":           0.10,
    "ZH_low_to_low_vol":0.10,
    "F12_mf_buy_ratio": 0.10,
    "F3_vol_20":        0.05,
    "L1_lowvol_macd_obv":0.05,
    "CA_basis_signal":  0.05,
    "F10_anti_beta":    0.10,
}

# F7主导权重 (F7=30%, 其余均分)
F7_HEAVY_WEIGHTS = {
    "F15_mf_vol_ratio": 0.15,
    "F7_high_pct_52w":  0.30,
    "F10_anti_beta":    0.08,
    "pe_inv":           0.08,
    "ZH_low_to_low_vol":0.08,
    "F12_mf_buy_ratio": 0.08,
    "F3_vol_20":        0.08,
    "L1_lowvol_macd_obv":0.08,
    "CA_basis_signal":  0.07,
}

# 所有分支因子
BRANCH_FACTORS = [
    "F15_mf_vol_ratio",  # B1
    "F10_anti_beta",     # B2
    "pe_inv",            # B3
    "CA_basis_signal",   # B4
    "ZH_low_to_low_vol", # B5
    "F7_high_pct_52w",   # B6
    "F12_mf_buy_ratio",  # B7
    "F3_vol_20",         # B9
    "L1_lowvol_macd_obv",# B9
]

EW_WEIGHTS = {fc: 1.0/len(BRANCH_FACTORS) for fc in BRANCH_FACTORS}

def norm(w):
    t = sum(w.values())
    return {k: v/t for k, v in w.items()} if t > 0 else w

LAYER_WEIGHTS_N = norm(LAYER_WEIGHTS)
F7_HEAVY_N = norm(F7_HEAVY_WEIGHTS)

# ── 方案定义 ──
SCHEMES = {}

# 单因子基准
for fc in BRANCH_FACTORS:
    SCHEMES[f"single_{fc}"] = {
        "desc": f"单因子: {fc}",
        "factor_weights": {fc: 1.0},
        "top_pct": 0.10, "horizon": 5, "weighting": "linear",
        "leverage": 1.0, "stop_loss": False,
        "dispersion_adaptive": False, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    }

# 等权组合
SCHEMES["v10_ew"] = {
    "desc": "9因子等权",
    "factor_weights": EW_WEIGHTS,
    "top_pct": 0.10, "horizon": 5, "weighting": "linear",
    "leverage": 1.0, "stop_loss": False,
    "dispersion_adaptive": False, "disp_aggressive": False,
    "ma200_filter": False, "ma200_cut": 0.0,
}

# V2分层权重组合
SCHEMES["v10_layer"] = {
    "desc": "V2分层权重",
    "factor_weights": LAYER_WEIGHTS_N,
    "top_pct": 0.10, "horizon": 5, "weighting": "linear",
    "leverage": 1.0, "stop_loss": False,
    "dispersion_adaptive": False, "disp_aggressive": False,
    "ma200_filter": False, "ma200_cut": 0.0,
}

# F7主导加权
SCHEMES["v10_f7h"] = {
    "desc": "F7主导(30%)",
    "factor_weights": F7_HEAVY_N,
    "top_pct": 0.05, "horizon": 5, "weighting": "linear",
    "leverage": 1.0, "stop_loss": False,
    "dispersion_adaptive": False, "disp_aggressive": False,
    "ma200_filter": False, "ma200_cut": 0.0,
}

# 集中度扫描
for tp in [0.03, 0.05, 0.07, 0.10]:
    for name, fw, desc in [("ew", EW_WEIGHTS, "9因子等权"),
                           ("layer", LAYER_WEIGHTS_N, "V2分层"),
                           ("f7h", F7_HEAVY_N, "F7主导")]:
        sk = f"v10_{name}_t{int(tp*100)}"
        SCHEMES[sk] = {
            "desc": f"{desc} @ Top{int(tp*100)}%",
            "factor_weights": fw,
            "top_pct": tp, "horizon": 5, "weighting": "linear",
            "leverage": 1.0, "stop_loss": False,
            "dispersion_adaptive": False, "disp_aggressive": False,
            "ma200_filter": False, "ma200_cut": 0.0,
        }

# 离散度自适应
SCHEMES["v10_layer_disp"] = {
    "desc": "V2分层+离散度",
    "factor_weights": LAYER_WEIGHTS_N,
    "top_pct": 0.05, "horizon": 5, "weighting": "linear",
    "leverage": 1.0, "stop_loss": False,
    "dispersion_adaptive": True, "disp_aggressive": False,
    "ma200_filter": False, "ma200_cut": 0.0,
}
SCHEMES["v10_f7h_disp"] = {
    "desc": "F7主导+离散度",
    "factor_weights": F7_HEAVY_N,
    "top_pct": 0.05, "horizon": 5, "weighting": "linear",
    "leverage": 1.0, "stop_loss": False,
    "dispersion_adaptive": True, "disp_aggressive": False,
    "ma200_filter": False, "ma200_cut": 0.0,
}

# MA200择时
SCHEMES["v10_layer_ma200"] = {
    "desc": "V2分层+MA200",
    "factor_weights": LAYER_WEIGHTS_N,
    "top_pct": 0.05, "horizon": 5, "weighting": "linear",
    "leverage": 1.0, "stop_loss": False,
    "dispersion_adaptive": False, "disp_aggressive": False,
    "ma200_filter": True, "ma200_cut": 0.5,
}
SCHEMES["v10_f7h_ma200"] = {
    "desc": "F7主导+MA200",
    "factor_weights": F7_HEAVY_N,
    "top_pct": 0.05, "horizon": 5, "weighting": "linear",
    "leverage": 1.0, "stop_loss": False,
    "dispersion_adaptive": False, "disp_aggressive": False,
    "ma200_filter": True, "ma200_cut": 0.5,
}

# 杠杆
for lev in [1.0, 1.2, 1.5]:
    SCHEMES[f"v10_layer_l{int(lev*10)}"] = {
        "desc": f"V2分层+杠杆{lev}x",
        "factor_weights": LAYER_WEIGHTS_N,
        "top_pct": 0.05, "horizon": 5, "weighting": "linear",
        "leverage": lev, "stop_loss": False,
        "dispersion_adaptive": False, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    }

# 终极组合
SCHEMES["v10_ultimate"] = {
    "desc": "终极: F7主导+1.3x+MA200+disp",
    "factor_weights": F7_HEAVY_N,
    "top_pct": 0.03, "horizon": 5, "weighting": "linear",
    "leverage": 1.3, "stop_loss": False,
    "dispersion_adaptive": True, "disp_aggressive": True,
    "ma200_filter": True, "ma200_cut": 0.5,
}

ORDERED_SCHEMES = list(SCHEMES.keys())
RANK_COL_MAP = {
    "F15_mf_vol_ratio": "r_F15_raw",
    "F7_high_pct_52w": "r_F7_raw",
    "F3_vol_20": "r_F3_raw",
    "F10_anti_beta": "r_F10_anti_beta",
    "pe_inv": "r_pe_inv",
    "F12_mf_buy_ratio": "r_F12_mf_buy_ratio",
    "ZH_low_to_low_vol": "r_ZH_low_to_low_vol",
    "CA_basis_signal": "r_CA_basis_signal",
    "L1_lowvol_macd_obv": "r_L1_lowvol_macd_obv",
}

# ══════════════════════════════════════════════
#  因子计算
# ══════════════════════════════════════════════

def compute_cross_branch_factors(panel, cross_asset_df):
    """计算所有9分支因子, 返回已计算的rank列名列表"""
    panel.sort_values(["stock_code","trade_date"], inplace=True)
    panel.reset_index(drop=True, inplace=True)
    computed = []

    # ret_1d for many computations
    panel["_ret_1d"] = panel.groupby("stock_code")["close"].pct_change()

    # B6: F7_high_pct_52w
    if "F7_raw" not in panel.columns:
        panel["F7_raw"] = np.nan
        for code, g in panel.groupby("stock_code"):
            mh = g["high"].rolling(252, min_periods=60).max()
            panel.loc[g.index, "F7_raw"] = (g["close"] / (mh + 1e-10)).values
    panel["r_F7_raw"] = panel.groupby("trade_date")["F7_raw"].rank(pct=True)
    computed.append("r_F7_raw")

    # B1: F15_mf_vol_ratio
    den = panel["buy_lg_vol"] + panel["sell_lg_vol"]
    panel["F15_raw"] = np.where(den > 0, panel["buy_lg_vol"] / (den + 1e-10), 0.5)
    panel["r_F15_raw"] = panel.groupby("trade_date")["F15_raw"].rank(pct=True)
    computed.append("r_F15_raw")

    # B9: F3_vol_20
    if "F3_raw" not in panel.columns:
        panel["F3_raw"] = -panel.groupby("stock_code")["_ret_1d"].transform(
            lambda x: x.rolling(20, min_periods=5).std()
        )
    panel["r_F3_raw"] = panel.groupby("trade_date")["F3_raw"].rank(pct=True)
    computed.append("r_F3_raw")

    # B2: F10_anti_beta
    panel["_ma252"] = panel.groupby("stock_code")["close"].transform(
        lambda x: x.rolling(252, min_periods=100).mean()
    )
    panel["_pvs_ma"] = panel["close"] / (panel["_ma252"] + 1e-10)
    panel["_ret252_std"] = panel.groupby("stock_code")["_ret_1d"].transform(
        lambda x: x.rolling(252, min_periods=100).std()
    )
    panel["F10_anti_beta_raw"] = (
        panel.groupby("trade_date")["_pvs_ma"].rank(pct=True, ascending=False)
        * panel.groupby("trade_date")["_ret252_std"].rank(pct=True, ascending=False)
    )
    panel["r_F10_anti_beta"] = panel.groupby("trade_date")["F10_anti_beta_raw"].rank(pct=True)
    computed.append("r_F10_anti_beta")

    # B3: pe_inv
    if "pe" in panel.columns:
        panel["_pe_fill"] = panel["pe"].fillna(99999)
        panel["r_pe_inv"] = panel.groupby("trade_date")["_pe_fill"].rank(pct=True, ascending=False)
    else:
        panel["r_pe_inv"] = 0.5
    computed.append("r_pe_inv")

    # B7: F12_mf_buy_ratio
    if "volume" in panel.columns:
        panel["_mf_buy_ratio"] = np.where(
            panel["volume"] > 0,
            panel["buy_lg_vol"] / (panel["volume"] + 1e-10), 0
        )
        panel["r_F12_mf_buy_ratio"] = panel.groupby("trade_date")["_mf_buy_ratio"].rank(pct=True)
    else:
        panel["r_F12_mf_buy_ratio"] = 0.5
    computed.append("r_F12_mf_buy_ratio")

    # B5: ZH_low_to_low_vol
    if "turnover_rate_f" in panel.columns:
        panel["_to5"] = panel.groupby("stock_code")["turnover_rate_f"].transform(
            lambda x: x.rolling(5, min_periods=3).mean()
        )
        panel["_r_to5"] = panel.groupby("trade_date")["_to5"].rank(pct=True, ascending=False)
    else:
        panel["_r_to5"] = 0.5
    panel["_ret8_std"] = panel.groupby("stock_code")["_ret_1d"].transform(
        lambda x: x.rolling(8, min_periods=5).std()
    )
    panel["_r_ret8_std"] = panel.groupby("trade_date")["_ret8_std"].rank(pct=True, ascending=False)
    panel["r_ZH_low_to_low_vol"] = (panel["_r_to5"] + panel["_r_ret8_std"]) / 2
    computed.append("r_ZH_low_to_low_vol")

    # B4: CA_basis_signal
    ca_map = cross_asset_df.set_index("trade_date")[["if_basis_csi500","qvix_500"]].to_dict(orient="index")
    def ca_signal(d):
        entry = ca_map.get(d, {})
        ib = entry.get("if_basis_csi500", np.nan)
        qv = entry.get("qvix_500", np.nan)
        return 1.0 if (pd.notna(ib) and ib < -1.0 and pd.notna(qv) and qv > 18) else 0.5
    panel["r_CA_basis_signal"] = panel["trade_date"].map(ca_signal)
    computed.append("r_CA_basis_signal")

    # B9: L1_lowvol_macd_obv
    panel["_ema12"] = panel.groupby("stock_code")["close"].transform(lambda x: x.ewm(span=12, min_periods=12).mean())
    panel["_ema26"] = panel.groupby("stock_code")["close"].transform(lambda x: x.ewm(span=26, min_periods=26).mean())
    panel["_macd"] = panel["_ema12"] - panel["_ema26"]
    panel["_macd_sig"] = panel.groupby("stock_code")["_macd"].transform(lambda x: x.ewm(span=9, min_periods=9).mean())
    panel["_macd_hist"] = panel["_macd"] - panel["_macd_sig"]
    panel["r_macd"] = panel.groupby("trade_date")["_macd_hist"].rank(pct=True)
    panel["_obv_raw"] = np.where(panel["_ret_1d"] >= 0, panel["volume"], -panel["volume"])
    panel["_obv"] = panel.groupby("stock_code")["_obv_raw"].cumsum()
    panel["r_obv"] = panel.groupby("trade_date")["_obv"].rank(pct=True)
    vol_mu = panel.groupby("trade_date")["F3_raw"].transform("mean")
    vol_sd = panel.groupby("trade_date")["F3_raw"].transform("std")
    panel["_vol_z"] = (panel["F3_raw"] - vol_mu) / (vol_sd + 1e-10)
    panel["L1_raw"] = panel["r_macd"] * 0.3 + panel["r_obv"] * 0.3 + panel["_vol_z"] * 0.4
    panel["r_L1_lowvol_macd_obv"] = panel.groupby("trade_date")["L1_raw"].rank(pct=True)
    computed.append("r_L1_lowvol_macd_obv")

    # 清理临时列
    keep = {"stock_code","trade_date","open","high","low","close","volume","amount",
            "buy_lg_vol","sell_lg_vol","pe","turnover_rate_f"} | set(computed)
    keep |= {"F7_raw","F15_raw","F3_raw"}
    for c in list(panel.columns):
        if c.startswith("_") and c not in keep:
            del panel[c]

    return [k for k, v in RANK_COL_MAP.items() if v in panel.columns]


def compute_cb_signal(panel, factor_weights):
    """加权复合信号"""
    signal = np.zeros(len(panel))
    total_w = 0.0
    for fc, w in factor_weights.items():
        rc = RANK_COL_MAP.get(fc)
        if rc and rc in panel.columns:
            signal += w * panel[rc].fillna(0.5).values
            total_w += w
    return signal / total_w if total_w > 0 else signal


# ══════════════════════════════════════════════
#  组合构建
# ══════════════════════════════════════════════

def get_adaptive_top_pct(disp_pctile, base_pct=0.03, aggressive=False):
    if aggressive:
        if disp_pctile < 0.20: return 0.005
        elif disp_pctile < 0.50: return 0.015
        elif disp_pctile < 0.80: return base_pct
        else: return 0.05
    if disp_pctile < 0.25: return 0.01
    elif disp_pctile < 0.50: return 0.02
    elif disp_pctile < 0.75: return base_pct
    else: return 0.05


def build_portfolio_v10(panel, scheme_name, scheme_config, ma200_map=None):
    sc = scheme_config
    base_top_pct = sc["top_pct"]
    horizon = sc["horizon"]
    weighting = sc["weighting"]
    leverage = sc.get("leverage", 1.0)
    use_disp = sc["dispersion_adaptive"]
    disp_agg = sc.get("disp_aggressive", False)
    use_ma200 = sc["ma200_filter"]
    ma200_cut = sc.get("ma200_cut", 0.5)
    factor_weights = sc["factor_weights"]

    signal = compute_cb_signal(panel, factor_weights)
    panel["sig_" + scheme_name] = signal
    panel["rsig_" + scheme_name] = panel.groupby("trade_date")["sig_" + scheme_name].rank(pct=True)

    fwd = panel[["trade_date","stock_code","close"]].drop_duplicates().copy()
    fwd = fwd.sort_values(["stock_code","trade_date"])
    fwd["fwd_1d"] = fwd.groupby("stock_code")["close"].shift(-1) / fwd["close"] - 1
    result = fwd.merge(
        panel[["trade_date","stock_code","rsig_"+scheme_name]].drop_duplicates(),
        on=["trade_date","stock_code"], how="inner"
    )

    # 离散度
    disp_pctile_map = None
    if use_disp:
        rank_cols = [v for k, v in RANK_COL_MAP.items() if v in panel.columns]
        rd = np.column_stack([panel[rc].fillna(0.5).values for rc in rank_cols])
        panel["_cb_disp"] = np.nanstd(rd, axis=1)
        dd = panel.groupby("trade_date")["_cb_disp"].mean()
        pct = rankdata(dd.values) / len(dd)
        disp_pctile_map = dict(zip(dd.index, pct))
        result = result.merge(
            panel[["trade_date","stock_code","_cb_disp"]].drop_duplicates(),
            on=["trade_date","stock_code"], how="left"
        )

    result = result[result["trade_date"] >= START_DATE].copy()
    result = result.sort_values(["trade_date","stock_code"]).reset_index(drop=True)

    daily_selected = {}
    for d, g in result.groupby("trade_date"):
        if use_disp and disp_pctile_map is not None:
            eff_tp = get_adaptive_top_pct(disp_pctile_map.get(d, 0.5), base_top_pct, disp_agg)
        else:
            eff_tp = base_top_pct
        gs = g.sort_values("rsig_"+scheme_name, ascending=False)
        n = max(1, int(len(gs) * eff_tp))
        daily_selected[d] = (gs.head(n).copy(), eff_tp)

    daily_data = {d: dict(zip(g["stock_code"], g["fwd_1d"]))
                  for d, g in result.groupby("trade_date")}
    sorted_dates = sorted(daily_data.keys())

    daily_port_ret = []
    for di, date in enumerate(sorted_dates):
        cohorts = []
        for ci in range(max(0, di-horizon+1), di+1):
            cd = sorted_dates[ci]
            if cd in daily_selected: cohorts.append(daily_selected[cd])
        if not cohorts:
            daily_port_ret.append({"trade_date":date,"port_ret":0.0,"n_held":0})
            continue

        holdings = {}
        for cdf, etp in cohorts:
            for idx, (_, row) in enumerate(cdf.iterrows()):
                code = row["stock_code"]
                w = {"linear": float(len(cdf)-idx), "equal": 1.0}.get(weighting, 1.0)
                holdings[code] = holdings.get(code, 0) + w
        tw = sum(holdings.values())
        if tw > 0:
            for c in holdings: holdings[c] /= tw
        else:
            daily_port_ret.append({"trade_date":date,"port_ret":0.0,"n_held":0})
            continue

        curr_fwd = daily_data.get(date, {})
        sr = [(code, w, curr_fwd.get(code, np.nan)) for code, w in holdings.items()]
        sr = [(c, w, r) for c, w, r in sr if np.isfinite(r)]
        if sr:
            ws = sum(w for _, w, _ in sr)
            port_ret = sum(w * r for _, w, r in sr) / ws if ws > 0 else 0.0
        else:
            port_ret = 0.0

        if use_ma200 and ma200_map is not None:
            above = ma200_map.get(date, True)
            if not above: port_ret *= ma200_cut
        port_ret *= leverage

        daily_port_ret.append({"trade_date":date,"port_ret":port_ret,"n_held":len(holdings)})

    perf = pd.DataFrame(daily_port_ret)
    perf = perf[perf["n_held"] > 0].reset_index(drop=True)
    return perf


def test_single_factor(panel, rank_col, top_pct=0.10):
    if rank_col not in panel.columns:
        return None
    fwd = panel[["trade_date","stock_code","close"]].drop_duplicates().copy()
    fwd = fwd.sort_values(["stock_code","trade_date"])
    fwd["fwd_1d"] = fwd.groupby("stock_code")["close"].shift(-1) / fwd["close"] - 1
    result = fwd.merge(panel[["trade_date","stock_code",rank_col]].drop_duplicates(),
                       on=["trade_date","stock_code"], how="inner")
    result = result[result["trade_date"] >= START_DATE].copy()
    rets = []
    for d, g in result.groupby("trade_date"):
        gs = g.sort_values(rank_col, ascending=False)
        n = max(1, int(len(gs) * top_pct))
        rets.append(gs.head(n)["fwd_1d"].mean())
    return compute_metrics(pd.Series(rets))


# ══════════════════════════════════════════════
#  主流程
# ══════════════════════════════════════════════

def load_benchmark():
    df = pd.read_parquet(os.path.join(BASE_DIR, "data", "benchmark", "benchmark_zz500.parquet"))
    df = df.sort_values("trade_date").reset_index(drop=True)
    df["ma200"] = df["close"].rolling(200, min_periods=100).mean()
    df["above_ma200"] = df["close"] >= df["ma200"]
    return df[["trade_date","close","ma200","above_ma200"]]


def main():
    t0 = time.time()
    print("=" * 110)
    print("  CROSS_BRANCH_BEST_v10 — 完全跨9分支最优因子组合")
    print("  " + "─" * 70)
    print("  9分支最佳因子:")
    print("    B1: F15_mf_vol_ratio | B2: F10_anti_beta | B3: pe_inv")
    print("    B4: CA_basis_signal  | B5: ZH_low_to_low_vol | B6: F7_high_pct_52w")
    print("    B7: F12_mf_buy_ratio | B9: F3_vol_20 | B9: L1_lowvol_macd_obv")
    print("  " + "─" * 70)
    print(f"  Pool: {POOL} | {START_DATE}~{END_DATE} | IS Cut: {IS_CUT}")
    print(f"  v9基线: F7重+disp+MA200 → 19.29%年化, Sharpe 0.963")
    print("=" * 110)
    print()

    # 加载
    print("[1/7] Loading universe...")
    u = load_universe(POOL)
    print(f"  {len(u)} codes")

    print("[2/7] Loading stock data...")
    p, _ = load_panel(u, DATA_STOCKS, cols=["stock_code","trade_date","open","high","low","close","volume","amount"])
    p = p[(p["trade_date"] >= "2019-01-01") & (p["trade_date"] <= END_DATE)]
    print(f"  {len(p):,} rows")

    print("[3/7] Merging MF + DB...")
    mf, _ = load_panel(u, DATA_MF, cols=["stock_code","trade_date","buy_lg_vol","sell_lg_vol"])
    db, _ = load_panel(u, DATA_DB, cols=["stock_code","trade_date","pe","turnover_rate_f"])
    p = p.merge(mf, on=["stock_code","trade_date"], how="left")
    p = p.merge(db, on=["stock_code","trade_date"], how="left")
    print(f"  {len(p):,} rows")

    print("[4/7] Computing cross-branch factors...")
    ca = pd.read_parquet(os.path.join(DATA_CA, "cross_asset.parquet"))
    ca = ca[ca["trade_date"] >= "2019-01-01"].copy()
    fn = compute_cross_branch_factors(p, ca)
    print(f"  {len(fn)} factors")

    # 单因子测试
    print("[5/7] Single-factor tests (Top10%)...")
    sf = {}
    for fc in BRANCH_FACTORS:
        rc = RANK_COL_MAP.get(fc)
        m = test_single_factor(p, rc, 0.10) if rc else None
        if m:
            sf[fc] = m
            print(f"  {fc:<25s}: Sharpe={m['sharpe']:.3f} Ret={m['annual_ret_pct']:+.2f}% "
                  f"Vol={m['annual_vol_pct']:.1f}% MDD={m['max_dd_pct']:.1f}%")
    print()

    # MA200
    print("[6/7] Loading benchmark...")
    bm = load_benchmark()
    ma200_map = dict(zip(bm["trade_date"], bm["above_ma200"]))
    print(f"  MA200 above%: {sum(ma200_map.values())/len(ma200_map)*100:.1f}%")

    # 运行方案
    print(f"\n[7/7] Running {len(SCHEMES)} schemes...\n")
    results = {}
    for sk, sv in SCHEMES.items():
        print(f"  {sk:<35s} {sv['desc']:<30s}", end=" ", flush=True)
        tt = time.time()
        perf = build_portfolio_v10(p, sk, sv, ma200_map=ma200_map)
        results[sk] = perf
        m = compute_metrics(perf["port_ret"])
        print(f"Sharpe={m['sharpe']:.3f} Ret={m['annual_ret_pct']:+.2f}% "
              f"Vol={m['annual_vol_pct']:.1f}% MDD={m['max_dd_pct']:.1f}% ({time.time()-tt:.1f}s)")

    # 结果汇总
    comparison = {sk: compute_metrics(results[sk]["port_ret"]) for sk in ORDERED_SCHEMES if sk in results}
    print("\n" + "=" * 110)
    print("  v10 — 跨9分支组合排名 (按年化)")
    print("=" * 110)
    nsk = sorted([k for k in comparison if not k.startswith("single_")],
                 key=lambda k: comparison[k]["annual_ret_pct"], reverse=True)
    ssk = sorted([k for k in comparison if k.startswith("single_")],
                 key=lambda k: comparison[k]["annual_ret_pct"], reverse=True)

    print(f"\n  {'─'*95}")
    print(f"  {'方案':<35s} {'Sharpe':>8s} {'年化%':>8s} {'波动%':>8s} {'MDD%':>8s} {'Calmar':>8s} {'总收益%':>8s}")
    print(f"  {'─'*95}")
    for sk in nsk:
        m = comparison[sk]
        print(f"  {SCHEMES[sk]['desc']:<35s} {m['sharpe']:>8.3f} {m['annual_ret_pct']:>7.2f}% "
              f"{m['annual_vol_pct']:>7.2f}% {m['max_dd_pct']:>7.2f}% {m['calmar']:>7.3f} "
              f"{m['total_ret_pct']:>7.1f}%")

    print(f"\n  {'─'*95}")
    print(f"  【单因子排名 (Top10%)】")
    print(f"  {'─'*95}")
    for sk in ssk:
        m = comparison[sk]
        fc = sk.replace("single_","")
        print(f"  {fc:<30s} {m['sharpe']:>8.3f} {m['annual_ret_pct']:>7.2f}% "
              f"{m['annual_vol_pct']:>7.2f}% {m['max_dd_pct']:>7.2f}%")

    # Top5 分段
    print(f"\n  {'─'*60}")
    print(f"  【Top5 分段表现】")
    print(f"  {'─'*60}")
    for ri, sk in enumerate(nsk[:5], 1):
        m = comparison[sk]
        perf = results[sk]
        print(f"\n  {ri}. {SCHEMES[sk]['desc']} — Sharpe={m['sharpe']:.3f} 年化={m['annual_ret_pct']:+.1f}%")
        for lb, mask in [("IS 2020-24", perf["trade_date"] <= IS_CUT),
                         ("OOS 2025", (perf["trade_date"] > IS_CUT) & (perf["trade_date"] < "2026-01-01")),
                         ("OOS 2026", perf["trade_date"] >= "2026-01-01")]:
            sub = perf[mask]
            if len(sub) >= 5:
                s2 = compute_metrics(sub["port_ret"])
                print(f"     {lb:<12s}: Sharpe={s2['sharpe']:.3f} Ret={s2['annual_ret_pct']:+7.2f}% "
                      f"Vol={s2['annual_vol_pct']:.1f}% DD={s2['max_dd_pct']:.1f}%")

    # 保存
    out = {
        "strategy":"CROSS_BRANCH_BEST_v10","version":10,
        "description":"完全跨9分支最优因子组合",
        "config":{"pool":POOL,"start":START_DATE,"end":END_DATE,"is_cut":str(IS_CUT)},
        "baseline_v9":{"sharpe":0.963,"annual_ret_pct":19.29,"scheme":"F7重+disp+MA200"},
        "single_factor_tests":{k:{kk:vv for kk,vv in v.items() if kk!="n_days"} for k,v in sf.items()},
        "schemes":{sk:{"desc":sv["desc"],"factor_weights":{str(k):float(v) for k,v in sv.get("factor_weights",{}).items()},
                       "top_pct":sv["top_pct"],"weighting":sv["weighting"],
                       "leverage":sv["leverage"],"dispersion_adaptive":sv["dispersion_adaptive"],
                       "ma200_filter":sv["ma200_filter"]} for sk,sv in SCHEMES.items()},
        "comparison":{sk:{kk:vv for kk,vv in v.items() if kk!="n_days"} for sk,v in comparison.items()},
        "top10":[{"scheme":sk,"perf":{kk:vv for kk,vv in comparison[sk].items() if kk!="n_days"},
                  "desc":SCHEMES[sk]["desc"]} for sk in nsk[:10]],
        "generated_at":datetime.now().isoformat(),
    }
    out_path = os.path.join(OUTPUT_DIR, "bt_cross_branch_best_v10_results.json")
    with open(out_path,"w") as f:
        json.dump(out,f,indent=2,ensure_ascii=False,default=str)
    print(f"\n  Saved -> {out_path}")
    print(f"  Total: {time.time()-t0:.1f}s")
    print("[DONE]")

if __name__ == "__main__":
    main()
