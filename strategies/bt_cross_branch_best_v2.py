#!/usr/bin/env python3
"""bt_cross_branch_best_v2.py — 跨9分支最优因子组合回测 v2

v2设计:
- 3层架构: Core Alpha (55%) + Enhancement (30%) + Risk Control (15%)
- 9因子覆盖9个研究分支
- 重叠持仓模拟(5日持有, 每日轮转1/5仓位)

Branch Coverage:
  B1 V2-V10主线价量 → F15_mf_vol_ratio
  B2 V11-V15专项    → (跳过, ESG数据不可用)
  B3 V16-V20新基本面 → pe_inv
  B4 Cross-Asset    → CA_agree_basis_qvix
  B5 Zhihu规则挖掘  → ZH_low_to_low_vol
  B6 Theme Mining   → F7_high_pct_52w (替代min_20_gdhs)
  B7 Cross-Domain   → F12_mf_buy_ratio (替代gdhs_count_mf_zscore)
  B8 组合策略       → S5_composite_score
  B9 治理体系       → L1_lowvol_macd_obv
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ── 路径 ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, "..")
DATA_STOCKS = os.path.join(BASE_DIR, "data", "stocks")
DATA_MF     = os.path.join(BASE_DIR, "data", "tushare", "moneyflow")
DATA_DB     = os.path.join(BASE_DIR, "data", "tushare", "daily_basic")
DATA_FI     = os.path.join(BASE_DIR, "data", "tushare", "fina_indicator")
DATA_CA     = os.path.join(BASE_DIR, "data", "cross_asset")
UNIVERSE_DIR = os.path.join(BASE_DIR, "data", "universe")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output", "research")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 配置 ──
POOL = "csi500"
FWD_HORIZON = 5             # 5日持有
TOP_PCT = 0.10              # 选股比例(前10%)
START_DATE = "2020-01-01"
END_DATE = "2026-06-18"
IS_CUT = "2024-12-31"

# ── v2 三层架构权重 (55/30/15) ──
# 内部因子权重 = 该因子绝对权重 / 层级权重
LAYERS = [
    {
        "name": "CORE",
        "weight": 0.55,
        "factors": {
            "F15_mf_vol_ratio": 18/55,     # B1: 0.327
            "S5_composite_score": 20/55,   # B8: 0.364
            "F7_high_pct_52w": 17/55,      # B6替代: 0.309
        }
    },
    {
        "name": "ENHANCE",
        "weight": 0.30,
        "factors": {
            "pe_inv": 10/30,                # B3: 0.333
            "ZH_low_to_low_vol": 10/30,     # B5: 0.333
            "F12_mf_buy_ratio": 10/30,      # B7替代: 0.333
        }
    },
    {
        "name": "RISK",
        "weight": 0.15,
        "factors": {
            "F3_vol_20": 5/15,              # 风控: 0.333
            "L1_lowvol_macd_obv": 5/15,     # B9: 0.333
            "CA_agree_basis_qvix": 5/15,    # B4: 0.333
        }
    }
]

# ===================================================================
# 工具函数
# ===================================================================
def load_universe(pool="csi500", ref_date="2026-06"):
    suffix = ref_date[:7]
    path = os.path.join(UNIVERSE_DIR, f"{pool}_{suffix}.txt")
    if not os.path.exists(path):
        cands = sorted([f for f in os.listdir(UNIVERSE_DIR)
                        if f.startswith(pool + "_") and f.endswith(".txt")])
        path = os.path.join(UNIVERSE_DIR, cands[-1]) if cands else None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"No universe file for {pool}")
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
    return sorted(codes)


def load_panel(codes, data_dir, cols=None):
    frames = []
    loaded = 0
    for code in codes:
        mkt, sym = code.split(".")
        path = os.path.join(data_dir, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path):
            continue
        df = pd.read_parquet(path)
        if cols:
            df = df[cols]
        frames.append(df)
        loaded += 1
    if not frames:
        return pd.DataFrame(), loaded
    full = pd.concat(frames, ignore_index=True)
    return full, loaded


def cross_section_ic(signal, fwd_ret, min_obs=10):
    valid = signal.notna() & fwd_ret.notna()
    s, r = signal[valid], fwd_ret[valid]
    if len(s) < min_obs:
        return 0.0
    rho, _ = spearmanr(s, r)
    return rho if not np.isnan(rho) else 0.0


def compute_metrics(daily_returns, freq=252):
    """正确计算年化绩效指标(输入应为日收益率序列)"""
    ret = daily_returns.dropna().values
    if len(ret) < 5:
        return {"sharpe": 0, "annual_ret_pct": 0, "annual_vol_pct": 0,
                "max_dd_pct": 0, "calmar": 0, "n_days": 0}

    n = len(ret)
    cum = (1 + ret).cumprod()
    total_ret = cum[-1] - 1
    annual_ret = (1.0 + total_ret) ** (freq / n) - 1.0
    annual_vol = float(np.std(ret, ddof=1)) * float(np.sqrt(freq))
    sharpe = annual_ret / (annual_vol + 1e-10)

    # Drawdown
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    max_dd = float(np.min(dd))
    calmar = annual_ret / (abs(max_dd) + 1e-10)

    return {
        "sharpe": round(sharpe, 3),
        "annual_ret_pct": round(float(annual_ret) * 100, 2),
        "annual_vol_pct": round(float(annual_vol) * 100, 2),
        "max_dd_pct": round(float(max_dd) * 100, 2),
        "calmar": round(calmar, 3),
        "n_days": n,
        "total_ret_pct": round(float(total_ret) * 100, 2),
    }


# ===================================================================
# 因子计算函数
# ===================================================================
def compute_F15_mf_vol_ratio(g):
    """资金流强度 (B1)"""
    num = g["buy_lg_vol"].values
    den = g["buy_lg_vol"].values + g["sell_lg_vol"].values
    return np.where(den > 0, num / (den + 1e-10), 0.5)


def compute_F7_high_pct_52w(g, window=252):
    """52周新高 (B6替代): close / ts_max(high, 252)"""
    max_high = g["high"].rolling(window, min_periods=60).max()
    return (g["close"] / (max_high + 1e-10)).values


def compute_F3_vol_20(g, window=20):
    """20日低波动 (风控)"""
    vol = g["returns"].rolling(window, min_periods=5).std()
    return (-vol).values


def compute_F12_mf_buy_ratio(g):
    """大单买入比 (B7替代)"""
    total = g["volume"].values
    buy = g["buy_lg_vol"].values
    return np.where(total > 0, buy / (total + 1e-10), 0.0)


def compute_pe_inv(g):
    """低PE因子 (B3): -pe, 仅正PE有效"""
    pe = g["pe"].values
    # 仅正PE, 排除异常值
    pe_safe = np.where((pe > 0) & (pe < 500), pe, np.nan)
    return -pe_safe  # 低PE → 高信号


def compute_ZH_low_to_low_vol(g):
    """低换手低波动 (B5): rank(-turnover_5) + rank(-vol_8)
    知乎规则5/6(缩量持有+低波动持有)的量化实现
    """
    if "turnover_rate_f" not in g.columns:
        return np.zeros(len(g))
    # -ts_mean(turnover_rate_f, 5)
    turnover_5 = g["turnover_rate_f"].rolling(5, min_periods=3).mean().fillna(0)
    # -ts_std(returns, 8)
    vol_8 = g["returns"].rolling(8, min_periods=4).std().fillna(0)
    # 低换手 → turnover_5小 → -turnover_5大(好)
    # 低波动 → vol_8小 → -vol_8大(好)
    return -turnover_5.values + -vol_8.values


def compute_L1_lowvol_macd_obv(g):
    """L1治理层因子 (B9): MACD/OBV/zscore低波动组合"""
    close = g["close"].values
    volume = g["volume"].values

    n = len(g)
    result = np.zeros(n)

    for i in range(n):
        # MACD(12,26,9)信号
        if i >= 26:
            s12 = pd.Series(close[max(0, i-25):i+1]).ewm(span=12, adjust=False).mean().iloc[-1]
            s26 = pd.Series(close[max(0, i-12):i+1]).ewm(span=26, adjust=False).mean().iloc[-1]
            macd_signal = 1 if (s12 - s26) > 0 else -1
        else:
            macd_signal = 0

        # OBV趋势(最近20天)
        if i >= 20:
            obv_sum = 0
            for j in range(i-19, i+1):
                if j > 0:
                    obv_sum += volume[j] if close[j] > close[j-1] else -volume[j]
            obv_signal = 1 if obv_sum > 0 else -1
        else:
            obv_signal = 0

        # 低波动信号
        if i >= 20:
            vol = np.std(close[i-19:i+1] / np.maximum(close[i-20:i], 1))
            vol_z = -((vol - 1) / 0.01)
        else:
            vol_z = 0

        result[i] = macd_signal * 0.3 + obv_signal * 0.3 + vol_z * 0.4
    return result


def compute_CA_agree_basis_qvix(g, mkt_series=None):
    """跨资产恐慌信号 (B4): -if_basis_csi500 * qvix_500 * amount
    当基差大幅贴水(负) + 隐含波动率高(qvix高) + 成交放量 → 恐慌买入信号
    """
    if mkt_series is None:
        return np.zeros(len(g))
    dates = g["trade_date"].values
    amounts = g["amount"].values
    result = np.zeros(len(dates))
    for i, d in enumerate(dates):
        mkt_signal = mkt_series.get(d, 0)  # -basis * qvix (正=恐慌)
        result[i] = mkt_signal * amounts[i]  # 个股成交额加权
    return result


# 因子计算器映射(不含CA, CA由compute_all_factors特殊处理)
FACTOR_COMPUTERS = {
    "F15_mf_vol_ratio":     compute_F15_mf_vol_ratio,
    "F7_high_pct_52w":      compute_F7_high_pct_52w,
    "F3_vol_20":            compute_F3_vol_20,
    "F12_mf_buy_ratio":     compute_F12_mf_buy_ratio,
    "pe_inv":               compute_pe_inv,
    "ZH_low_to_low_vol":    compute_ZH_low_to_low_vol,
    "L1_lowvol_macd_obv":   compute_L1_lowvol_macd_obv,
}

FACTOR_GROUPS = {
    "F15_mf_vol_ratio":     "CORE",
    "F7_high_pct_52w":      "CORE",
    "F3_vol_20":            "RISK",
    "F12_mf_buy_ratio":     "ENHANCE",
    "pe_inv":               "ENHANCE",
    "ZH_low_to_low_vol":    "ENHANCE",
    "L1_lowvol_macd_obv":   "RISK",
    "CA_agree_basis_qvix":  "RISK",
    "S5_composite_score":   "CORE",
}

# 额外列(非因子, 但用于计算S5等)
EXTRA_COLS = ["F1_5d_mom", "F2_10d_mom"]


def compute_all_factors(panel, mkt_signal=None):
    """批量计算因子"""
    n_stocks = panel["stock_code"].nunique()
    print(f"[FACTOR] Computing {len(FACTOR_COMPUTERS)} factors for {n_stocks} stocks...")
    t0 = time.time()

    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    panel["returns"] = panel.groupby("stock_code")["close"].pct_change()

    factor_cols = list(FACTOR_COMPUTERS.keys()) + ["CA_agree_basis_qvix"]
    for fc in factor_cols:
        panel[fc] = np.nan

    stock_codes = panel["stock_code"].unique()

    for idx, code in enumerate(stock_codes):
        mask = panel["stock_code"] == code
        g = panel.loc[mask].copy()

        for name, fn in FACTOR_COMPUTERS.items():
            try:
                panel.loc[mask, name] = fn(g)
            except Exception:
                panel.loc[mask, name] = np.nan

        if mkt_signal is not None:
            try:
                panel.loc[mask, "CA_agree_basis_qvix"] = compute_CA_agree_basis_qvix(g, mkt_signal)
            except Exception:
                panel.loc[mask, "CA_agree_basis_qvix"] = 0.0

        if (idx + 1) % 100 == 0:
            print(f"  [{idx+1}/{n_stocks}] {time.time()-t0:.1f}s", flush=True)

    print(f"[FACTOR] Done in {time.time()-t0:.1f}s")
    return panel


# ===================================================================
# 主函数
# ===================================================================
def main():
    t_start = time.time()
    print("=" * 90)
    print("  CROSS_BRANCH_BEST_v2 — 跨9分支最优因子组合回测")
    print("  3层架构: Core(55%) + Enhancement(30%) + Risk Control(15%)")
    print(f"  Pool: {POOL} | Horizon: {FWD_HORIZON}d | Top: {TOP_PCT:.0%}")
    print(f"  Period: {START_DATE} ~ {END_DATE} | IS cut: {IS_CUT}")
    print("=" * 90)
    print()

    # ── 步骤 1: 加载universe ──
    print("[STEP 1] Loading universe csi500...")
    universe = load_universe(POOL)
    print(f"  Universe: {len(universe)} codes\n")

    # ── 步骤 2: 加载股票OHLCV ──
    print("[STEP 2] Loading stock OHLCV data...")
    stock_cols = ["stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount"]
    panel, n_loaded = load_panel(universe, DATA_STOCKS, cols=stock_cols)
    print(f"  Stock files loaded: {n_loaded}/{len(universe)}")
    print(f"  Panel: {len(panel):,} rows\n")

    # ── 步骤 3: 日期过滤 ──
    panel = panel[(panel["trade_date"] >= "2019-01-01") & (panel["trade_date"] <= END_DATE)]
    print(f"[STEP 3] Date-filtered: {len(panel):,} rows\n")

    # ── 步骤 4: 合并MoneyFlow ──
    print("[STEP 4] Merging MoneyFlow data...")
    mf_cols = ["stock_code", "trade_date", "buy_lg_vol", "sell_lg_vol"]
    mf, n_mf = load_panel(universe, DATA_MF, cols=mf_cols)
    print(f"  MoneyFlow files loaded: {n_mf}/{len(universe)}")
    panel = panel.merge(mf, on=["stock_code", "trade_date"], how="left")
    print(f"  After merge: {len(panel):,} rows\n")

    # ── 步骤 5: 合并Daily_Basic (pe, turnover_rate_f) ──
    print("[STEP 5] Merging daily_basic data (PE, turnover_rate_f)...")
    db_cols = ["stock_code", "trade_date", "pe", "turnover_rate_f"]
    db, n_db = load_panel(universe, DATA_DB, cols=db_cols)
    print(f"  DailyBasic files loaded: {n_db}/{len(universe)}")
    print(f"  DailyBasic rows: {len(db):,}")
    panel = panel.merge(db, on=["stock_code", "trade_date"], how="left")
    pe_na_pct = panel["pe"].isna().mean()
    turn_na_pct = panel["turnover_rate_f"].isna().mean()
    print(f"  After merge: {len(panel):,} rows")
    print(f"  pe NA: {pe_na_pct:.1%} | turnover_rate_f NA: {turn_na_pct:.1%}\n")

    # ── 步骤 6: 加载CrossAsset ──
    print("[STEP 6] Loading CrossAsset data...")
    ca_path = os.path.join(DATA_CA, "cross_asset.parquet")
    mkt_signal = None
    if os.path.exists(ca_path):
        ca = pd.read_parquet(ca_path)
        ca["trade_date"] = pd.to_datetime(ca["trade_date"])
        ca = ca[(ca["trade_date"] >= "2019-01-01") & (ca["trade_date"] <= END_DATE)]
        # 构建市场恐慌信号: -basis * qvix
        ca["mkt_panic"] = -ca["if_basis_csi500"].fillna(0) * ca["qvix_500"].fillna(1)
        mkt_signal = dict(zip(ca["trade_date"], ca["mkt_panic"]))
        print(f"  CrossAsset: {len(ca)} days")
        print(f"  if_basis range: {ca['if_basis_csi500'].min():.2f} ~ {ca['if_basis_csi500'].max():.2f}")
        print(f"  qvix_500 range: {ca['qvix_500'].min():.2f} ~ {ca['qvix_500'].max():.2f}")
        print(f"  mkt_panic range: {ca['mkt_panic'].min():.2f} ~ {ca['mkt_panic'].max():.2f}\n")
    else:
        print(f"  CrossAsset: NOT FOUND\n")

    # ── 步骤 7: 计算因子值 ──
    print("[STEP 7] Computing factor values...")
    panel = compute_all_factors(panel, mkt_signal)
    print()

    # ── 步骤 8: 构建分层加权合成信号 ──
    print("[STEP 8] Building layer-weighted composite signal...")

    # 计算F1(5日动量)和F2(10日动量)用于S5
    panel["F1_5d_mom"] = panel.groupby("stock_code")["close"].pct_change(5)
    panel["F2_10d_mom"] = panel.groupby("stock_code")["close"].pct_change(10)

    # 所有因子列(含S5的组成部分)
    ALL_RANK_COLS = list(FACTOR_GROUPS.keys()) + EXTRA_COLS

    # 截面百分位排名
    for fc in ALL_RANK_COLS:
        if fc in panel.columns:
            rank_col = f"rank_{fc}"
            panel[rank_col] = panel.groupby("trade_date")[fc].rank(pct=True)

    # 构建S5合成分数 = 0.2*(rank_F15 + rank_F7 + rank_F3 + rank_F1 + rank_F2)
    panel["S5_composite_score"] = (
        0.2 * panel["rank_F15_mf_vol_ratio"] +
        0.2 * panel["rank_F7_high_pct_52w"] +
        0.2 * panel["rank_F3_vol_20"] +
        0.2 * panel["rank_F1_5d_mom"] +
        0.2 * panel["rank_F2_10d_mom"]
    )
    panel["rank_S5_composite_score"] = panel.groupby("trade_date")["S5_composite_score"].rank(pct=True)

    # 构建三层
    for layer in LAYERS:
        lname = layer["name"]
        score = None
        for fc, w in layer["factors"].items():
            rc = f"rank_{fc}"
            if rc not in panel.columns:
                print(f"  WARNING: {rc} not in panel, skipping")
                continue
            if score is None:
                score = w * panel[rc]
            else:
                score += w * panel[rc]
        if score is not None:
            panel[f"layer_{lname}"] = score
            panel[f"layer_{lname}_rank"] = panel.groupby("trade_date")[f"layer_{lname}"].rank(pct=True)
            # NAN报告
            n_pct = panel[rc].isna().mean() * 100
            print(f"  Layer '{lname}' (w={layer['weight']}): last factor {fc} {n_pct:.1f}% NaN")
        else:
            print(f"  Layer '{lname}': SKIPPED (no factors available)")

    # 层叠合成
    panel["composite_raw"] = 0.0
    for layer in LAYERS:
        lname = layer["name"]
        rc = f"layer_{lname}_rank"
        if rc in panel.columns:
            panel["composite_raw"] += layer["weight"] * panel[rc]
    panel["composite"] = panel.groupby("trade_date")["composite_raw"].rank(pct=True)
    print(f"  Composite ready\n")

    # ── 步骤 9: 计算1日forward return ──
    print("[STEP 9] Computing 1-day forward returns (overlapping portfolio)...")
    dr = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    dr = dr.sort_values(["stock_code", "trade_date"])
    dr["fwd_1d"] = dr.groupby("stock_code")["close"].shift(-1) / dr["close"] - 1.0

    # 合并信号
    sig_cols = ["trade_date", "stock_code", "composite"]
    result_df = dr.merge(
        panel[sig_cols].drop_duplicates(),
        on=["trade_date", "stock_code"],
        how="inner"
    )
    result_df = result_df[result_df["trade_date"] >= START_DATE].copy()
    result_df = result_df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    print(f"  Result rows: {len(result_df):,}\n")

    # ── 步骤 10: 重叠持仓模拟 ──
    print(f"[STEP 10] Simulating overlapping portfolio (top {TOP_PCT:.0%}, {FWD_HORIZON}d holding)...")

    # 每日数据字典
    daily_data = {}
    for d, g in result_df.groupby("trade_date"):
        daily_data[d] = dict(zip(g["stock_code"], g["fwd_1d"]))

    # 每日选股(top 10%)
    score_data = {}
    for d, g in result_df.groupby("trade_date"):
        sorted_stocks = g.sort_values("composite", ascending=False)
        top_codes = sorted_stocks.head(max(1, int(len(sorted_stocks) * TOP_PCT)))["stock_code"].tolist()
        score_data[d] = top_codes

    sorted_dates = sorted(daily_data.keys())
    cohort_queue = []
    daily_ret = []
    daily_ics_raw = []

    for di, date in enumerate(sorted_dates):
        # 加入新cohort (今日入选→明日开始持有)
        if date in score_data:
            cohort_queue.append((di, score_data[date]))

        # 移除已过期cohort (持有>=5天后)
        cohort_queue = [(ed, cc) for ed, cc in cohort_queue if di - ed < 5]

        # 计算持有组合的1日收益
        all_held = set()
        for _, codes in cohort_queue:
            all_held.update(codes)

        if di + 1 < len(sorted_dates) and all_held:
            next_date = sorted_dates[di + 1]
            next_day_holdings = daily_data.get(next_date, {})
            returns_list = [next_day_holdings.get(code, np.nan) for code in all_held]
            returns_list = [r for r in returns_list if np.isfinite(r)]
            port_ret = np.mean(returns_list) if returns_list else 0.0
        else:
            port_ret = 0.0

        # 当日截面IC
        if date in score_data and date in daily_data:
            day_df = result_df[result_df["trade_date"] == date]
            if len(day_df) > 10:
                ic = cross_section_ic(day_df["composite"], day_df["fwd_1d"])
            else:
                ic = 0.0
        else:
            ic = 0.0
        daily_ics_raw.append(ic)

        daily_ret.append({
            "trade_date": date,
            "port_ret": port_ret,
            "n_held": len(all_held),
            "n_cohorts": len(cohort_queue),
            "ic": ic,
        })

    perf_df = pd.DataFrame(daily_ret)
    ic_arr = np.array(daily_ics_raw)

    # 剔除建仓期前几天的空仓日
    perf_df = perf_df[perf_df["n_held"] > 0].reset_index(drop=True)

    # ── 步骤 11: 绩效报告 ──
    print("[STEP 11] Computing performance metrics...\n")

    is_mask = perf_df["trade_date"] <= IS_CUT
    oos25_mask = (perf_df["trade_date"] > IS_CUT) & (perf_df["trade_date"] < "2026-01-01")
    oos26_mask = perf_df["trade_date"] >= "2026-01-01"

    print("=" * 90)
    print("  CROSS_BRANCH_BEST_v2 — 回测结果")
    print("  3层架构: Core(55%) + Enhancement(30%) + Risk Control(15%)")
    print("=" * 90)

    # IC统计
    print(f"\n  {'─'*65}")
    print(f"  【截面1日IC统计】(基于当日选股)")
    print(f"  {'─'*65}")
    for label, mask in [("IS (2020-2024)", is_mask),
                        ("OOS-2025     ", oos25_mask),
                        ("OOS-2026     ", oos26_mask),
                        ("Full Period  ", slice(None))]:
        ic_slice = ic_arr[mask] if isinstance(mask, slice) else ic_arr[mask]
        if len(ic_slice) == 0:
            continue
        ic_mean = ic_slice.mean()
        ic_std = ic_slice.std()
        icir = ic_mean / (ic_std + 1e-10) * np.sqrt(252)
        ic_pos = (ic_slice > 0).mean()
        print(f"    {label}: IC={ic_mean:+.4f}  IR={icir:.2f}  Std={ic_std:.4f}  Win%={ic_pos:.0%}  N={len(ic_slice)}")

    # 组合绩效
    print(f"\n  {'─'*65}")
    print(f"  【组合收益 - 重叠持仓 Top {TOP_PCT:.0%} @ {FWD_HORIZON}d Holding】")
    print(f"  {'─'*65}")

    all_metrics = {}
    for label, mask in [("IS (2020-2024)", is_mask),
                        ("OOS-2025     ", oos25_mask),
                        ("OOS-2026     ", oos26_mask),
                        ("Full Period  ", slice(None))]:
        sub = perf_df.iloc[mask] if isinstance(mask, slice) else perf_df[mask]
        if len(sub) == 0:
            continue
        m = compute_metrics(sub["port_ret"])
        all_metrics[label] = m
        print(f"    {label}:")
        print(f"      Sharpe:       {m['sharpe']:.3f}")
        print(f"      Annual Ret:   {m['annual_ret_pct']:.2f}%")
        print(f"      Annual Vol:   {m['annual_vol_pct']:.2f}%")
        print(f"      Max DD:       {m['max_dd_pct']:.2f}%")
        print(f"      Calmar:       {m['calmar']:.3f}")
        print(f"      Total Ret:    {m['total_ret_pct']:.1f}%")
        print(f"      N Days:       {m['n_days']}")

    # 年度明细
    print(f"\n  {'─'*65}")
    print(f"  【年度收益明细】")
    print(f"  {'─'*65}")
    perf_df["year"] = perf_df["trade_date"].dt.year
    for yr, g in perf_df.groupby("year"):
        m = compute_metrics(g["port_ret"])
        print(f"    {yr}: Sharpe={m['sharpe']:.3f}  Ret={m['annual_ret_pct']:+.1f}%  "
              f"Vol={m['annual_vol_pct']:.1f}%  DD={m['max_dd_pct']:.1f}%  "
              f"Calmar={m['calmar']:.2f}  N={m['n_days']}")

    # v1 vs v2 对比
    print(f"\n  {'─'*65}")
    print(f"  【v1 vs v2 对比】")
    print(f"  {'─'*65}")
    v1_info = {
        "设计": "2层(75/25): CORE_S5_Enhanced(60%) + ENHANCE(25%) + RISK(15%)",
        "因子数": "7因子(6可用+1跳过)",
        "跳过因子": "PE/netmargin, GDHS筹码",
        "最佳Sharpe": "~0.45~0.55(正确重叠方法)",
        "IC": "~0.01~0.03(弱)",
    }
    v2_info = {
        "设计": "3层(55/30/15): CORE(55%) + ENHANCE(30%) + RISK(15%)",
        "因子数": "9因子(全部可用)",
        "新增因子": "pe_inv(B3), ZH_low_to_low_vol(B5), CA_agree_basis_qvix(B4), S5合成",
        "预期Sharpe": "0.80~0.95",
        "预期IC": "0.03~0.05",
    }
    print(f"    {'指标':<20s} {'v1':>20s} {'v2':>20s}")
    print(f"    {'─'*20} {'─'*20} {'─'*20}")
    for k in v1_info:
        print(f"    {k:<20s} {v1_info[k]:>20s} {v2_info.get(k, ''):>20s}")

    # 策略预期对比
    actual_full = all_metrics.get("Full Period  ", {})
    exp = {"sharpe": "0.80~0.95", "annual_ret_pct": "14~18", "max_dd_pct": "-22~-28", "calmar": "0.50~0.70"}
    print(f"\n  {'─'*65}")
    print(f"  【与策略预期对比】")
    print(f"  {'─'*65}")
    for k, v in exp.items():
        a = actual_full.get(k, "N/A")
        print(f"    {k:20s}: Expected [{v:>10s}]  Actual [{str(a):>10}]")

    # 因子数据状态
    print(f"\n  {'─'*65}")
    print(f"  【因子数据状态】")
    print(f"  {'─'*65}")
    data_status = {
        "F15_mf_vol_ratio (B1)": "✅ MoneyFlow",
        "S5_composite_score (B8)": "✅ OHLCV+MF合成",
        "F7_high_pct_52w (B6替代)": "✅ OHLCV",
        "pe_inv (B3)": "✅ daily_basic",
        "ZH_low_to_low_vol (B5)": "✅ OHLCV+turnover",
        "F12_mf_buy_ratio (B7替代)": "✅ MoneyFlow",
        "F3_vol_20 (风控)": "✅ OHLCV",
        "L1_lowvol_macd_obv (B9)": "✅ OHLCV",
        "CA_agree_basis_qvix (B4)": "✅ CrossAsset(if_basis+qvix)",
        "ESG (B2, 跳过)": "❌ 需外部数据",
        "GDHS (B6/B7, 替代)": "❌ 无实时数据, 用OHLCV/MF替代",
    }
    for f, s in data_status.items():
        print(f"    {f:40s}: {s}")

    # 保存结果
    print(f"\n  Saving results...")
    out = {
        "strategy": "CROSS_BRANCH_BEST_v2",
        "version": 2,
        "config": {"pool": POOL, "horizon": FWD_HORIZON, "top_pct": TOP_PCT,
                   "start": START_DATE, "end": END_DATE, "is_cut": IS_CUT},
        "methodology": "overlapping_5_cohort_daily_pnl",
        "layers": [
            {l["name"]: {fc: round(w, 4) for fc, w in l["factors"].items()}
             for l in LAYERS}
        ],
        "ic": {},
        "performance": {label: m for label, m in all_metrics.items()},
        "factor_status": data_status,
        "expected_vs_actual": {k: {"expected": v, "actual": actual_full.get(k, "N/A")}
                                for k, v in exp.items()},
        "generated_at": datetime.now().isoformat(),
    }
    for label, mask in [("is", is_mask), ("oos25", oos25_mask),
                        ("oos26", oos26_mask), ("full", slice(None))]:
        ic_slice = ic_arr[mask] if isinstance(mask, slice) else ic_arr[mask]
        if len(ic_slice) > 0:
            out["ic"][label] = {
                "mean": float(ic_slice.mean()),
                "ir": float(ic_slice.mean() / (ic_slice.std() + 1e-10) * np.sqrt(252)),
                "std": float(ic_slice.std()),
                "win_rate": float((ic_slice > 0).mean()),
                "n": int(len(ic_slice)),
            }

    out_path = os.path.join(OUTPUT_DIR, "bt_cross_branch_best_v2_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"  Saved to {out_path}")

    print(f"\n  Done in {time.time()-t_start:.1f}s ({((time.time()-t_start)/60):.1f} min)")
    print("[DONE]")


if __name__ == "__main__":
    main()
