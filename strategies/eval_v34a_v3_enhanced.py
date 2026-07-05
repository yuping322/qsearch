#!/usr/bin/env python3
"""
eval_v34a_v3_enhanced.py — v34a 增强版 v3

基于 v34a_triple_enhanced, 测试多种增强:
  1. 行业中性化 (demean within industry_code)
  2. 质量增强 (ROE, debt_to_assets, netprofit_margin)
  3. 价值增强 (PE, pe_ttm)
  4. 动量反转 (avoid recent run-ups)
  5. 流通盘变化 (circ_mv variations)

策略:
  - 计算基础因子信号 (pandas)
  - 应用多种变换生成 variants
  - 快速 IC/IR/Sharpe 评估
  - 对 top variants 做成本回测

运行:
  .venv/bin/python strategies/eval_v34a_v3_enhanced.py --pool csi1000
  .venv/bin/python strategies/eval_v34a_v3_enhanced.py --pool both
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, "..")
DATA_STOCKS  = os.path.join(BASE_DIR, "data", "stocks")
DATA_MF      = os.path.join(BASE_DIR, "data", "tushare", "moneyflow")
DATA_DB      = os.path.join(BASE_DIR, "data", "tushare", "daily_basic")
DATA_FI      = os.path.join(BASE_DIR, "data", "tushare", "fina_indicator")
DATA_IND     = os.path.join(BASE_DIR, "data", "industry")
UNIVERSE_DIR = os.path.join(BASE_DIR, "data", "universe")
OUTPUT_DIR   = os.path.join(BASE_DIR, "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

START_DATE = "2020-01-01"
END_DATE = "2026-06-18"
IS_CUT = "2024-12-31"

# ════════════════════════════════════════════════
#  数据加载
# ════════════════════════════════════════════════

def load_universe(pool="csi1000"):
    suffix = "2026-06"
    path = os.path.join(UNIVERSE_DIR, f"{pool}_{suffix}.txt")
    if not os.path.exists(path):
        cands = sorted([f for f in os.listdir(UNIVERSE_DIR) if f.startswith(pool+"_") and f.endswith(".txt")])
        path = os.path.join(UNIVERSE_DIR, cands[-1]) if cands else None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"No universe for {pool}")
    codes = set()
    with open(path) as f:
        for line in f:
            code = line.strip()
            if not code: continue
            if "." in code: codes.add(code)
            elif code.startswith(("6","9")): codes.add("sh."+code)
            else: codes.add("sz."+code)
    return sorted(codes)


def load_panel(codes, data_dir, cols=None):
    frames = []
    for code in codes:
        mkt, sym = code.split(".")
        path = os.path.join(data_dir, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path): continue
        df = pd.read_parquet(path)
        if cols:
            avail = [c for c in cols if c in df.columns]
            df = df[avail]
        frames.append(df)
    if not frames: return pd.DataFrame(), 0
    return pd.concat(frames, ignore_index=True), len(frames)


def load_industry(codes):
    """Load industry mapping from parquet"""
    df = pd.read_parquet(os.path.join(DATA_IND, "industry_2026-06.parquet"))
    df = df[df["stock_code"].isin(codes)][["stock_code", "industry_code"]].drop_duplicates()
    return df


def load_fina_indicator(codes, fields=None):
    """Load fundamentals, forward-fill quarterly to daily"""
    if fields is None:
        fields = ["roe", "debt_to_assets", "netprofit_margin", "netprofit_yoy", "grossprofit_margin"]
    frames = []
    for code in codes:
        mkt, sym = code.split(".")
        path = os.path.join(DATA_FI, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path): continue
        df = pd.read_parquet(path)
        if df.empty: continue
        # Keep relevant fields
        avail = ["stock_code", "pub_date", "stat_date"] + [f for f in fields if f in df.columns]
        df = df[avail].copy()
        # Use pub_date as the disclosure date (when market knows)
        df["trade_date"] = pd.to_datetime(df["pub_date"]).astype("datetime64[ns]")
        frames.append(df)
    if not frames: return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["stock_code", "trade_date"])
    return df


# ════════════════════════════════════════════════
#  因子计算
# ════════════════════════════════════════════════

def compute_base_features(panel: pd.DataFrame) -> pd.DataFrame:
    """计算基础 TS 特征 (用于构造所有 variants)"""
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # ts_corr(close, volume, 10)
    panel["_corr_cv_10"] = np.nan
    for code, g in panel.groupby("stock_code"):
        idx = g.index
        panel.loc[idx, "_corr_cv_10"] = g["close"].rolling(10, min_periods=5).corr(g["volume"]).values
    panel["_neg_corr"] = -panel["_corr_cv_10"]

    # ts_mean((H-L)/close, 20)
    panel["_hl_div_c"] = (panel["high"] - panel["low"]) / (panel["close"] + 1e-10)
    panel["_hl_div_c_ma20"] = panel.groupby("stock_code")["_hl_div_c"].transform(
        lambda s: s.rolling(20, min_periods=5).mean()
    )
    panel["_neg_hl_ma"] = -panel["_hl_div_c_ma20"]

    # ts_zscore(close, 60)
    panel["_close_ma60"] = panel.groupby("stock_code")["close"].transform(
        lambda s: s.rolling(60, min_periods=20).mean()
    )
    panel["_close_std60"] = panel.groupby("stock_code")["close"].transform(
        lambda s: s.rolling(60, min_periods=20).std(ddof=0)
    )
    panel["_neg_close_z60"] = -(panel["close"] - panel["_close_ma60"]) / (panel["_close_std60"] + 1e-10)

    # ts_mean(returns, 5) - 短期动量 (反转信号)
    panel["returns"] = panel.groupby("stock_code")["close"].pct_change()
    panel["_mom_5"] = panel.groupby("stock_code")["returns"].transform(
        lambda s: s.rolling(5, min_periods=3).mean()
    )

    # ts_mean(returns, 20) - 中期动量
    panel["_mom_20"] = panel.groupby("stock_code")["returns"].transform(
        lambda s: s.rolling(20, min_periods=10).mean()
    )

    # ts_std(returns, 60) - 长期波动率
    panel["_vol_60"] = panel.groupby("stock_code")["returns"].transform(
        lambda s: s.rolling(60, min_periods=20).std(ddof=0)
    )

    return panel


def cs_zscore(s: pd.Series, dates: pd.Series) -> pd.Series:
    """Cross-sectional z-score"""
    mu = s.groupby(dates).transform("mean")
    sd = s.groupby(dates).transform("std")
    return (s - mu) / (sd + 1e-10)


def cs_rank(s: pd.Series, dates: pd.Series) -> pd.Series:
    """Cross-sectional rank (percentile)"""
    return s.groupby(dates).rank(pct=True)


def compute_base_composite(panel: pd.DataFrame) -> pd.Series:
    """计算 v34a_triple_enhanced 基础复合信号 (cross-sectionally ranked)"""
    dates = panel["trade_date"]
    # DS_core
    z_neg_corr = cs_zscore(panel["_neg_corr"], dates)
    z_neg_hl_ma = cs_zscore(panel["_neg_hl_ma"], dates)
    z_neg_close_z60 = cs_zscore(panel["_neg_close_z60"], dates)

    ds_core = z_neg_corr * 0.40 + z_neg_hl_ma * 0.30 + z_neg_close_z60 * 0.30

    # 增强项
    if "circ_mv" in panel.columns:
        z_neg_circ = cs_zscore(-panel["circ_mv"], dates)
    else:
        z_neg_circ = pd.Series(0.0, index=panel.index)
    if "turnover_rate_f" in panel.columns:
        z_neg_turn = cs_zscore(-panel["turnover_rate_f"], dates)
    else:
        z_neg_turn = pd.Series(0.0, index=panel.index)
    if "buy_lg_amount" in panel.columns:
        z_neg_buylg = cs_zscore(-panel["buy_lg_amount"], dates)
    else:
        z_neg_buylg = pd.Series(0.0, index=panel.index)

    composite = (
        cs_zscore(ds_core, dates) * 0.55
        + z_neg_circ * 0.15
        + z_neg_turn * 0.15
        + z_neg_buylg * 0.15
    )

    # Final rank
    return cs_rank(composite, dates)


def industry_neutralize(signal: pd.Series, panel: pd.DataFrame, industry_df: pd.DataFrame) -> pd.Series:
    """行业中性化: 在每个 (date, industry_code) 内 demean"""
    df = pd.DataFrame({"signal": signal, "trade_date": panel["trade_date"], "stock_code": panel["stock_code"]})
    df = df.merge(industry_df, on="stock_code", how="left")
    df["industry_code"] = df["industry_code"].fillna("UNKNOWN")
    # Group by (trade_date, industry_code), demean
    group_mean = df.groupby(["trade_date", "industry_code"])["signal"].transform("mean")
    df["ind_neutral"] = df["signal"] - group_mean
    return df["ind_neutral"].values


def apply_quality_filter(signal: pd.Series, panel: pd.DataFrame,
                          fina_df: pd.DataFrame, weights: dict = None) -> pd.Series:
    """质量增强: 用 ROE 等正向增强, debt_to_assets 反向"""
    if weights is None:
        weights = {"roe": 0.5, "debt_to_assets": -0.3, "netprofit_margin": 0.2}

    # Forward-fill quality to daily
    panel_dates = panel[["stock_code", "trade_date"]].copy()
    if fina_df.empty:
        return signal
    # Drop any null trade_date values (merge_asof requires non-null)
    fina_df = fina_df.dropna(subset=["trade_date"]).copy()
    panel_dates = panel_dates.dropna(subset=["trade_date"]).copy()

    # Merge and forward-fill (merge_asof requires global sort by on column)
    panel_dates_g = panel_dates.sort_values("trade_date").reset_index(drop=True)

    quality_cols = [c for c in weights if c in fina_df.columns]
    if not quality_cols:
        return signal

    # Build a quality series per (stock_code, trade_date)
    q_signal_g = pd.Series(0.0, index=panel_dates_g.index, dtype=float)
    field_present_g = pd.Series(False, index=panel_dates_g.index, dtype=bool)
    for col, w in weights.items():
        if col not in fina_df.columns: continue
        sub = fina_df[["stock_code", "trade_date", col]].dropna(subset=[col]).copy()
        if sub.empty: continue
        sub_g = sub.sort_values("trade_date").reset_index(drop=True)
        sub_g = sub_g.rename(columns={col: "qval"})
        merged = pd.merge_asof(
            panel_dates_g, sub_g[["trade_date", "stock_code", "qval"]],
            on="trade_date", by="stock_code",
            direction="backward"
        )
        merged["qval"] = merged["qval"].fillna(0)
        merged["_z"] = cs_zscore(merged["qval"], merged["trade_date"]).fillna(0)
        q_signal_g = q_signal_g + w * merged["_z"].values
        field_present_g = field_present_g | merged["qval"].notna().values

    # 仅在 field_present 时施加
    if not field_present_g.any():
        return signal

    # 把 q_signal_g 映射回 panel.index
    panel_dates_g_index = pd.MultiIndex.from_frame(panel_dates_g[["stock_code", "trade_date"]])
    q_signal_map = pd.Series(q_signal_g.values, index=panel_dates_g_index)
    q_signal = q_signal_map.reindex(
        pd.MultiIndex.from_frame(panel[["stock_code", "trade_date"]])
    ).values

    # 把 quality 当作增强器, multiply
    alpha = 0.20
    enhanced = signal * (1 + alpha * q_signal)

    # Re-rank cross-sectionally to keep ranking semantics
    dates = panel["trade_date"]
    return cs_rank(pd.Series(enhanced, index=panel.index), dates)


def apply_value_filter(signal: pd.Series, panel: pd.DataFrame,
                       value_fields: list = None) -> pd.Series:
    """价值增强: 低 PE, 低 PB"""
    if value_fields is None:
        value_fields = ["pe", "pb"]
    dates = panel["trade_date"]
    # Clip PE to avoid outliers (negative or extreme values)
    panel["_pe_clip"] = panel["pe"].clip(lower=1, upper=200) if "pe" in panel.columns else None
    panel["_pb_clip"] = panel["pb"].clip(lower=0.1, upper=20) if "pb" in panel.columns else None

    value_signal = pd.Series(0.0, index=panel.index, dtype=float)
    n_present = 0
    for field in value_fields:
        col = f"_{field.split('_')[0]}_clip" if field.startswith("pe") else "_pb_clip"
        if field == "pe":
            s = panel["_pe_clip"]
        elif field == "pe_ttm":
            s = panel.get("pe_ttm")
            if s is not None: s = s.clip(lower=1, upper=200)
        elif field == "pb":
            s = panel["_pb_clip"]
        else:
            continue
        if s is None or s.isna().all(): continue
        s = -s  # 低估值好
        z = cs_zscore(s, dates).fillna(0)
        value_signal = value_signal + z
        n_present += 1

    if n_present == 0:
        return signal
    value_signal = value_signal / n_present

    alpha = 0.15
    enhanced = signal * (1 + alpha * value_signal.values)
    return cs_rank(enhanced, dates)


def apply_momentum_filter(signal: pd.Series, panel: pd.DataFrame) -> pd.Series:
    """动量反转: 避免已大幅上涨的股票"""
    dates = panel["trade_date"]
    # 使用 _mom_5 (短期动量) 作为反向过滤器
    mom = panel["_mom_5"].fillna(0)
    z_mom = cs_zscore(mom, dates).fillna(0)
    alpha = -0.15  # 反向权重
    enhanced = signal * (1 + alpha * z_mom.values)
    return cs_rank(enhanced, dates)


def apply_circ_mv_v2(signal: pd.Series, panel: pd.DataFrame) -> pd.Series:
    """流通盘变体: 用 free_share / circ_mv 作为 effective float 比率"""
    dates = panel["trade_date"]
    if "free_share" not in panel.columns or "circ_mv" not in panel.columns:
        return signal
    # effective_free_ratio = free_share / circ_mv
    eff_free = panel["free_share"] / (panel["circ_mv"] + 1e-10)
    # 低 effective_free_ratio = 受限股票 (无法快速建仓)
    # 我们希望 neg effective_free 排名 = 高 eff_free_ratio = 流动性好
    # 但作为 small_cap 增强, 我们想要 neg circ_mv
    # 替换: 用 circ_mv * (1 + 0.2 * (1 - eff_free))
    # 这样 circ_mv 越小越好, eff_free 越高越好
    z_neg_circ = cs_zscore(-panel["circ_mv"], dates).fillna(0)
    z_eff_free = cs_zscore(eff_free, dates).fillna(0)
    composite_circ = z_neg_circ * 0.7 + z_eff_free * 0.3

    # 替换原 signal 中的 circ_mv 部分 (估计占 0.15)
    # 简单做法: 增强 signal 用 composite_circ * 0.15
    alpha = 0.15
    enhanced = signal + alpha * composite_circ.values * signal.values
    return cs_rank(enhanced, dates)


# ════════════════════════════════════════════════
#  评估函数
# ════════════════════════════════════════════════

def evaluate_signal(signal: pd.Series, panel: pd.DataFrame, horizon: int = 20) -> dict:
    """快速 IC/IR/Sharpe/Turnover 评估"""
    df = pd.DataFrame({"signal": signal, "stock_code": panel["stock_code"], "trade_date": panel["trade_date"]})
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # Forward returns
    p = panel[["stock_code", "trade_date", "close"]].sort_values(["stock_code", "trade_date"]).copy()
    p["fwd"] = p.groupby("stock_code")["close"].shift(-horizon) / p["close"] - 1
    df = df.merge(p[["stock_code", "trade_date", "fwd"]], on=["stock_code", "trade_date"], how="left")
    df = df.dropna(subset=["signal", "fwd"])

    # 排名 (转 0-1)
    df["rank_sig"] = df.groupby("trade_date")["signal"].rank(pct=True)
    df["rank_fwd"] = df.groupby("trade_date")["fwd"].rank(pct=True)

    # IC per day
    ics = []
    for d, g in df.groupby("trade_date"):
        if len(g) < 20: continue
        ic, _ = spearmanr(g["rank_sig"], g["rank_fwd"])
        if np.isfinite(ic): ics.append(ic)
    if not ics:
        return {"rank_ic": 0, "ic_ir": 0, "sharpe": 0, "turnover": 1.0, "n_days": 0}
    ics = np.array(ics)

    # Turnover (top-10% consecutive days)
    top_pct = 0.10
    daily_top = {}
    for d, g in df.groupby("trade_date"):
        gs = g.sort_values("rank_sig", ascending=False)
        n = max(1, int(len(gs) * top_pct))
        daily_top[d] = set(gs.head(n)["stock_code"].tolist())

    sorted_dates = sorted(daily_top.keys())
    turnover_list = []
    for i in range(1, len(sorted_dates)):
        prev = daily_top[sorted_dates[i-1]]
        curr = daily_top[sorted_dates[i]]
        if not prev or not curr: continue
        union = len(prev | curr)
        if union == 0: continue
        churn = len(prev ^ curr)  # symmetric diff
        turnover_list.append(churn / union)
    avg_turnover = float(np.mean(turnover_list)) if turnover_list else 1.0

    # Sharpe (top-10% portfolio)
    daily_ret = []
    for d, g in df.groupby("trade_date"):
        if len(g) < 20: continue
        gs = g.sort_values("rank_sig", ascending=False)
        n = max(1, int(len(gs) * top_pct))
        top = gs.head(n)
        bot = gs.tail(n)
        if "fwd" not in top.columns or top["fwd"].isna().all():
            continue
        daily_ret.append({"d": d, "long_short": top["fwd"].mean() - bot["fwd"].mean()})
    if not daily_ret:
        return {"rank_ic": float(ics.mean()), "ic_ir": float(ics.mean() / (ics.std() + 1e-10) * np.sqrt(252)),
                "sharpe": 0, "turnover": avg_turnover, "n_days": len(ics)}
    ret_df = pd.DataFrame(daily_ret).sort_values("d")
    rets = ret_df["long_short"].values
    if len(rets) < 5:
        return {"rank_ic": float(ics.mean()), "ic_ir": float(ics.mean() / (ics.std() + 1e-10) * np.sqrt(252)),
                "sharpe": 0, "turnover": avg_turnover, "n_days": len(ics)}
    cum = (1 + rets).cumprod()
    total_ret = float(cum[-1] - 1)
    n_days = len(rets)
    ann_ret = float((1 + total_ret) ** (252 / n_days) - 1)
    ann_vol = float(np.std(rets, ddof=1) * np.sqrt(252))
    sharpe = ann_ret / (ann_vol + 1e-10)

    return {
        "rank_ic": round(float(ics.mean()), 4),
        "ic_ir": round(float(ics.mean() / (ics.std() + 1e-10) * np.sqrt(252)), 4),
        "sharpe": round(sharpe, 4),
        "turnover": round(avg_turnover, 4),
        "n_days": len(ics),
    }


# ════════════════════════════════════════════════
#  成本回测 (复用 bt_v34a_cost.py 的逻辑)
# ════════════════════════════════════════════════

def simulate_portfolio(signal: pd.Series, panel: pd.DataFrame,
                       top_pct: float = 0.10, horizon: int = 20,
                       cost_bps: float = 15.0,
                       weighting: str = "linear") -> pd.DataFrame:
    """带交易成本的重叠持仓模拟"""
    rsig = signal.groupby(panel["trade_date"]).rank(pct=True)
    panel = panel.copy()
    panel["_rsig"] = rsig.values
    panel["_sig"] = signal.values

    fwd = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    fwd = fwd.sort_values(["stock_code", "trade_date"])
    fwd["fwd_1d"] = fwd.groupby("stock_code")["close"].shift(-1) / fwd["close"] - 1

    result = fwd.merge(
        panel[["trade_date", "stock_code", "_rsig"]].drop_duplicates(),
        on=["trade_date", "stock_code"], how="inner"
    )
    result = result.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)

    daily_selected = {}
    for d, g in result.groupby("trade_date"):
        gs = g.sort_values("_rsig", ascending=False)
        n = max(1, int(len(gs) * top_pct))
        daily_selected[d] = gs.head(n).copy()

    daily_fwd = {d: dict(zip(g["stock_code"], g["fwd_1d"]))
                 for d, g in result.groupby("trade_date")}
    sorted_dates = sorted(daily_fwd.keys())
    sorted_dates = [d for d in sorted_dates if d >= pd.Timestamp(START_DATE)]

    daily_port_ret = []
    prev_holdings: set = set()
    entry_cost = cost_bps / 10000.0
    exit_cost = cost_bps / 10000.0

    for di, date in enumerate(sorted_dates):
        cohorts = []
        for ci in range(max(0, di - horizon + 1), di + 1):
            cd = sorted_dates[ci]
            if cd in daily_selected:
                cohorts.append(daily_selected[cd])
        if not cohorts:
            continue

        holdings = {}
        for cohort_df in cohorts:
            n_in = len(cohort_df)
            for idx, (_, row) in enumerate(cohort_df.iterrows()):
                code = row["stock_code"]
                if weighting == "linear":
                    w = float(n_in - idx)
                else:
                    w = 1.0
                holdings[code] = holdings.get(code, 0) + w

        tw = sum(holdings.values())
        if tw > 0:
            for c in holdings:
                holdings[c] /= tw

        current_set = set(holdings.keys())
        new_entries = current_set - prev_holdings
        exits = prev_holdings - current_set

        total_cost = 0.0
        for c in new_entries:
            total_cost += holdings[c] * entry_cost
        n_exit = len(exits)
        avg_exit_w = 1.0 / max(1, len(holdings))
        total_cost += n_exit * avg_exit_w * exit_cost * 0.5

        prev_holdings = current_set

        curr_fwd = daily_fwd.get(date, {})
        valid = [(c, w, curr_fwd.get(c, np.nan)) for c, w in holdings.items()
                 if np.isfinite(curr_fwd.get(c, np.nan))]
        if valid:
            ws = sum(w for _, w, _ in valid)
            gross_ret = sum(w * r for _, w, r in valid) / ws if ws > 0 else 0.0
        else:
            gross_ret = 0.0

        net_ret = gross_ret - total_cost
        daily_port_ret.append({
            "trade_date": date, "gross_ret": gross_ret, "net_ret": net_ret,
            "total_cost": total_cost, "n_held": len(holdings),
        })

    return pd.DataFrame(daily_port_ret)


def compute_metrics(daily_returns, freq=252):
    ret = daily_returns.dropna().values
    if len(ret) < 5:
        return {"sharpe": 0, "annual_ret_pct": 0, "annual_vol_pct": 0,
                "max_dd_pct": 0, "n_days": 0, "total_ret_pct": 0}
    n = len(ret)
    cum = (1 + ret).cumprod()
    total_ret = float(cum[-1] - 1)
    annual_ret = float((1 + total_ret) ** (freq / n) - 1)
    annual_vol = float(np.std(ret, ddof=1) * np.sqrt(freq))
    sharpe = annual_ret / (annual_vol + 1e-10)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    max_dd = float(np.min(dd))
    return {"sharpe": round(sharpe, 3), "annual_ret_pct": round(annual_ret * 100, 2),
            "annual_vol_pct": round(annual_vol * 100, 2),
            "max_dd_pct": round(max_dd * 100, 2), "n_days": n,
            "total_ret_pct": round(total_ret * 100, 2)}


# ════════════════════════════════════════════════
#  主流程
# ════════════════════════════════════════════════

def evaluate_pool(pool_name: str, panel: pd.DataFrame, industry_df: pd.DataFrame, fina_df: pd.DataFrame):
    """评估一个宇宙的所有 variants"""
    print(f"\n  ═══ {pool_name} ═══")

    # ── Compute base signal ──
    print(f"  [1/3] Computing base features...")
    t0 = time.time()
    panel = compute_base_features(panel)
    print(f"    Features computed ({time.time()-t0:.1f}s)")

    print(f"  [2/3] Computing base composite signal...")
    t0 = time.time()
    base_signal = compute_base_composite(panel)
    print(f"    Base signal computed ({time.time()-t0:.1f}s)")

    # ── Generate variants ──
    print(f"  [3/3] Generating and evaluating variants...")
    variants = []

    # V0: base
    variants.append(("v34a_base", base_signal))
    # V1: industry neutralize
    variants.append(("v34a_ind_neutral",
                     pd.Series(industry_neutralize(base_signal, panel, industry_df),
                               index=panel.index)))
    # V2: quality (ROE)
    variants.append(("v34a_quality_roe",
                     apply_quality_filter(base_signal, panel, fina_df,
                                          weights={"roe": 0.6, "netprofit_margin": 0.4})))
    # V3: quality (ROE + debt)
    variants.append(("v34a_quality_roe_debt",
                     apply_quality_filter(base_signal, panel, fina_df,
                                          weights={"roe": 0.5, "debt_to_assets": -0.3, "netprofit_margin": 0.2})))
    # V4: value (PE + PB)
    variants.append(("v34a_value_pe_pb",
                     apply_value_filter(base_signal, panel, ["pe", "pb"])))
    # V5: value (PE only)
    variants.append(("v34a_value_pe",
                     apply_value_filter(base_signal, panel, ["pe"])))
    # V6: momentum reversal
    variants.append(("v34a_mom_reversal",
                     apply_momentum_filter(base_signal, panel)))
    # V7: circ_mv v2
    variants.append(("v34a_circ_mv_v2",
                     apply_circ_mv_v2(base_signal, panel)))
    # V8: industry neutralize + quality
    ind_neutral = pd.Series(industry_neutralize(base_signal, panel, industry_df),
                             index=panel.index)
    variants.append(("v34a_ind_quality",
                     apply_quality_filter(ind_neutral, panel, fina_df,
                                          weights={"roe": 0.5, "netprofit_margin": 0.5})))
    # V9: industry neutralize + value
    variants.append(("v34a_ind_value",
                     apply_value_filter(ind_neutral, panel, ["pe", "pb"])))
    # V10: industry neutralize + quality + value
    iq = apply_quality_filter(ind_neutral, panel, fina_df,
                               weights={"roe": 0.5, "netprofit_margin": 0.5})
    variants.append(("v34a_ind_quality_value",
                     apply_value_filter(iq, panel, ["pe", "pb"])))
    # V11: industry neutralize + momentum reversal
    variants.append(("v34a_ind_mom",
                     apply_momentum_filter(ind_neutral, panel)))
    # V12: full combo
    full = apply_momentum_filter(ind_neutral, panel)
    full = apply_quality_filter(full, panel, fina_df,
                                 weights={"roe": 0.4, "netprofit_margin": 0.3, "debt_to_assets": -0.3})
    full = apply_value_filter(full, panel, ["pe"])
    variants.append(("v34a_full_combo", full))

    # ── Quick evaluation ──
    eval_results = []
    print(f"\n  {'─'*70}")
    print(f"  快速 IC 评估 (h=20):")
    print(f"  {'Variant':<28s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'Turn':>6s} {'A+':>4s}")
    print(f"  {'─'*28} {'─'*8} {'─'*8} {'─'*8} {'─'*6} {'─'*4}")
    for name, sig in variants:
        m = evaluate_signal(sig, panel, horizon=20)
        eval_results.append({"name": name, **m})
        grade = "★" if (abs(m["rank_ic"]) > 0.10 and m["ic_ir"] > 0.40 and m["sharpe"] > 0.5) else \
                "☆" if (abs(m["rank_ic"]) > 0.08 and m["ic_ir"] > 0.30) else " "
        print(f"  {name:<28s} {m['rank_ic']:>+8.4f} {m['ic_ir']:>+8.4f} "
              f"{m['sharpe']:>+8.4f} {m['turnover']:>6.4f} {grade:>4s}")

    # ── Cost backtest top variants ──
    print(f"\n  ─── 成本回测 (15bps) — Top 3 ───")
    ranked = sorted(eval_results, key=lambda r: -(abs(r["rank_ic"]) + r["ic_ir"]))
    top3 = ranked[:3]

    bt_results = []
    for entry in top3:
        name = entry["name"]
        sig = dict(variants)[name]
        t0 = time.time()
        perf = simulate_portfolio(sig, panel, top_pct=0.10, horizon=20, cost_bps=15.0)
        gm = compute_metrics(perf["gross_ret"])
        nm = compute_metrics(perf["net_ret"])
        # 分段
        is_g = compute_metrics(perf[perf["trade_date"] <= IS_CUT]["net_ret"])
        oos25 = compute_metrics(perf[(perf["trade_date"] > IS_CUT) & (perf["trade_date"] < "2026-01-01")]["net_ret"])
        oos26 = compute_metrics(perf[perf["trade_date"] >= "2026-01-01"]["net_ret"])
        bt_results.append({
            "name": name, "gross_sharpe": gm["sharpe"], "net_sharpe": nm["sharpe"],
            "gross_ret_pct": gm["annual_ret_pct"], "net_ret_pct": nm["annual_ret_pct"],
            "vol_pct": gm["annual_vol_pct"], "max_dd_pct": gm["max_dd_pct"],
            "is_sharpe": is_g["sharpe"], "oos25_sharpe": oos25["sharpe"], "oos26_sharpe": oos26["sharpe"],
            "oos25_ret_pct": oos25["annual_ret_pct"], "oos26_ret_pct": oos26["annual_ret_pct"],
        })
        grade = "★ A+" if nm["sharpe"] > 0.5 else ("☆ A" if nm["sharpe"] > 0.3 else "×")
        print(f"    {name:<28s}: 净Sharpe={nm['sharpe']:.3f} {grade}, "
              f"净收益={nm['annual_ret_pct']:+.1f}%, "
              f"IS={is_g['sharpe']:.2f}, OOS25={oos25['sharpe']:.2f}({oos25['annual_ret_pct']:+.1f}%), "
              f"OOS26={oos26['sharpe']:.2f}({oos26['annual_ret_pct']:+.1f}%)")

    return {"variants": eval_results, "backtest": bt_results, "panel": panel}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="v34a v3 enhanced evaluation")
    parser.add_argument("--pool", default="csi1000",
                        choices=["csi1000", "csi2000", "both"])
    args = parser.parse_args()

    pools = {"both": ["csi1000", "csi2000"], "csi1000": ["csi1000"], "csi2000": ["csi2000"]}[args.pool]

    t0 = time.time()
    print("=" * 110)
    print(f"  v34a v3 增强因子评测 — 行业中性化 + 质量(ROE) + 价值(PE) + 流通盘增强")
    print("=" * 110)

    all_results = {}
    for pool_name in pools:
        print(f"\n  ═══ {pool_name} ═══")
        print(f"  ─── 加载数据 ───")
        universe = load_universe(pool_name)
        print(f"    Universe: {len(universe)} stocks")

        p, _ = load_panel(universe, DATA_STOCKS,
                          cols=["stock_code", "trade_date", "open", "high", "low",
                                "close", "volume", "amount"])
        p = p[(p["trade_date"] >= "2019-01-01") & (p["trade_date"] <= END_DATE)]
        print(f"    Stock panel: {len(p):,} rows")

        mf, _ = load_panel(universe, DATA_MF,
                           cols=["stock_code", "trade_date", "buy_lg_amount", "buy_lg_vol", "sell_lg_vol"])
        db, _ = load_panel(universe, DATA_DB,
                           cols=["stock_code", "trade_date", "pe", "pe_ttm", "pb",
                                 "circ_mv", "turnover_rate_f", "free_share"])
        p = p.merge(mf, on=["stock_code", "trade_date"], how="left")
        p = p.merge(db, on=["stock_code", "trade_date"], how="left")
        print(f"    After merges: {len(p):,} rows, {len(p.columns)} cols")

        industry_df = load_industry(universe)
        print(f"    Industry mapping: {len(industry_df)} stocks, "
              f"{industry_df['industry_code'].nunique()} industries")
        fina_df = load_fina_indicator(universe)
        print(f"    Fina indicators: {len(fina_df)} records, "
              f"{fina_df['stock_code'].nunique() if not fina_df.empty else 0} stocks")

        result = evaluate_pool(pool_name, p, industry_df, fina_df)
        all_results[pool_name] = result

    # ── Summary ──
    print(f"\n{'='*110}")
    print(f"  v34a v3 — 跨宇宙 Top Variants 汇总")
    print(f"{'='*110}")
    for pool_name in pools:
        bt = all_results[pool_name]["backtest"]
        print(f"\n  ─── {pool_name} Top 3 Cost Backtest (15bps) ───")
        print(f"  {'Variant':<28s} {'毛Sh':>6s} {'净Sh':>6s} {'净年化':>8s} {'波动':>6s} {'MDD':>6s} {'IS':>6s} {'OOS25':>7s} {'OOS26':>7s}")
        print(f"  {'─'*28} {'─'*6} {'─'*6} {'─'*8} {'─'*6} {'─'*6} {'─'*6} {'─'*7} {'─'*7}")
        for r in bt:
            print(f"  {r['name']:<28s} {r['gross_sharpe']:>6.2f} {r['net_sharpe']:>6.2f} "
                  f"{r['net_ret_pct']:>+7.1f}% {r['vol_pct']:>5.1f}% {r['max_dd_pct']:>5.1f}% "
                  f"{r['is_sharpe']:>6.2f} {r['oos25_sharpe']:>+7.2f} {r['oos26_sharpe']:>+7.2f}")

    # ── Champion identification ──
    print(f"\n  ─── A+ Champion Identification ───")
    for pool_name in pools:
        bt = all_results[pool_name]["backtest"]
        for r in bt:
            if r["net_sharpe"] > 0.5:
                print(f"    ★ {pool_name} {r['name']}: 净Sharpe={r['net_sharpe']:.3f} → A+")
                break

    # ── Save ──
    out = {
        "strategy": "v34a_v3_enhanced",
        "version": 3,
        "description": "v34a_v3 — 行业中性 + 质量(ROE) + 价值(PE) + 流通盘增强",
        "config": {
            "horizon": 20,
            "top_pct": 0.10,
            "cost_bps": 15.0,
            "start": START_DATE, "end": END_DATE, "is_cut": str(IS_CUT),
        },
        "universes": {
            pn: {
                "variants": [
                    {"name": r["name"], "rank_ic": r["rank_ic"], "ic_ir": r["ic_ir"],
                     "sharpe": r["sharpe"], "turnover": r["turnover"]}
                    for r in rr["variants"]
                ],
                "backtest": rr["backtest"],
            } for pn, rr in all_results.items()
        },
        "generated_at": datetime.now().isoformat(),
    }
    out_path = os.path.join(OUTPUT_DIR, "v34a_v3_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  结果已保存: {out_path}")
    print(f"  总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
