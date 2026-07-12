"""ETF carrier discovery for beta sleeves.

This module does not infer ETF price cycles unless ETF daily prices exist. It
builds the tradable carrier layer first, so the framework can later attach ETF
momentum/RSRS/BBI lifecycle signals without changing the portfolio contract.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from qsearch.beta_alpha_framework.config import CONCEPT_KEYWORDS_BY_BETA, FrameworkConfig


def _resolve_data_root(config: FrameworkConfig) -> Path:
    root = Path(config.data_root)
    if not root.is_absolute():
        root = Path.cwd() / root
    return root


def build_etf_carrier_board(config: FrameworkConfig) -> pd.DataFrame:
    root = _resolve_data_root(config)
    etf_path = root / "tushare" / "etf_basic" / "static.parquet"
    if not etf_path.exists():
        return pd.DataFrame(columns=["beta_id", "etf_code", "etf_name", "carrier_score"])

    etf = pd.read_parquet(etf_path)
    if etf.empty:
        return pd.DataFrame(columns=["beta_id", "etf_code", "etf_name", "carrier_score"])

    text_cols = [c for c in ["csname", "extname", "cname", "index_name"] if c in etf.columns]
    board_text = etf[text_cols].fillna("").astype(str).agg(" ".join, axis=1)
    rows = []
    for beta_id, keywords in CONCEPT_KEYWORDS_BY_BETA.items():
        hit_count = pd.Series(0, index=etf.index, dtype=float)
        matched_terms = [[] for _ in range(len(etf))]
        for keyword in keywords:
            mask = board_text.str.contains(keyword, case=False, na=False, regex=False)
            hit_count += mask.astype(float)
            for idx in etf.index[mask]:
                matched_terms[idx].append(keyword)
        selected = etf.loc[hit_count > 0].copy()
        if selected.empty:
            continue
        selected["beta_id"] = beta_id
        selected["matched_keywords"] = ["|".join(matched_terms[i]) for i in selected.index]
        selected["carrier_score"] = hit_count.loc[selected.index] / max(len(keywords), 1)
        rows.append(selected)
    if not rows:
        return pd.DataFrame(columns=["beta_id", "etf_code", "etf_name", "carrier_score"])

    out = pd.concat(rows, ignore_index=True)
    rename = {
        "ts_code": "etf_code",
        "csname": "etf_short_name",
        "cname": "etf_name",
    }
    out = out.rename(columns=rename)
    keep = [
        "beta_id",
        "etf_code",
        "etf_short_name",
        "etf_name",
        "index_code",
        "index_name",
        "exchange",
        "list_date",
        "mgr_name",
        "matched_keywords",
        "carrier_score",
    ]
    available = [c for c in keep if c in out.columns]
    return out[available].sort_values(["beta_id", "carrier_score"], ascending=[True, False]).reset_index(drop=True)


def _load_fund_daily(config: FrameworkConfig, etf_codes: pd.Series) -> pd.DataFrame:
    root = _resolve_data_root(config)
    daily_dir = root / "tushare" / "fund_daily"
    if not daily_dir.exists():
        return pd.DataFrame()

    wanted = set(etf_codes.dropna().astype(str))
    parts = []
    all_path = daily_dir / "all.parquet"
    if all_path.exists():
        parts.append(pd.read_parquet(all_path))
    else:
        for path in sorted(daily_dir.glob("*.parquet")):
            if path.name == "static.parquet":
                continue
            parts.append(pd.read_parquet(path))
    if not parts:
        return pd.DataFrame()

    daily = pd.concat(parts, ignore_index=True)
    if daily.empty:
        return pd.DataFrame()
    code_col = "ts_code" if "ts_code" in daily.columns else "etf_code" if "etf_code" in daily.columns else "fund_code" if "fund_code" in daily.columns else None
    if code_col is None or "trade_date" not in daily.columns:
        return pd.DataFrame()
    daily = daily.rename(columns={code_col: "etf_code"})
    daily["etf_code"] = daily["etf_code"].astype(str)
    daily = daily[daily["etf_code"].isin(wanted)].copy()
    if daily.empty:
        return pd.DataFrame()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    for col in ["close", "amount", "vol", "pct_chg"]:
        if col in daily.columns:
            daily[col] = pd.to_numeric(daily[col], errors="coerce")
    return daily.sort_values(["etf_code", "trade_date"]).reset_index(drop=True)


def _phase_from_etf_row(row: pd.Series) -> str:
    heat = row["etf_heat_score"]
    delta = row["etf_heat_delta_5"]
    amount = row["etf_amount_score"]
    if heat >= 0.72 and delta < -0.03:
        return "climax_or_rollover"
    if heat >= 0.62 and delta > 0.02 and amount >= 0.55:
        return "start"
    if heat >= 0.58 and abs(delta) <= 0.04:
        return "platform"
    if heat < 0.48 and delta > 0.02:
        return "brewing"
    if delta <= -0.05:
        return "fade"
    if heat < 0.42:
        return "cooldown"
    return "neutral"


ETF_PHASE_SCORE = {
    "start": 1.00,
    "platform": 0.85,
    "brewing": 0.70,
    "neutral": 0.55,
    "climax_or_rollover": 0.40,
    "cooldown": 0.30,
    "fade": 0.15,
}


def _nanmean_or_na(series: pd.Series) -> float | pd.NA:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return pd.NA
    return float(values.mean())


ETF_LIFECYCLE_COLUMNS = [
    "trade_date",
    "beta_id",
    "etf_code",
    "etf_short_name",
    "etf_name",
    "index_code",
    "index_name",
    "close",
    "etf_ret_5",
    "etf_ret_20",
    "etf_heat_score",
    "etf_heat_delta_5",
    "etf_amount_score",
    "etf_phase",
    "etf_phase_score",
    "carrier_score",
]

BETA_ETF_LIFECYCLE_COLUMNS = [
    "trade_date",
    "beta_id",
    "etf_count",
    "top_etf_code",
    "top_etf_name",
    "beta_etf_heat_score",
    "beta_etf_phase_score",
    "beta_etf_ret_5",
    "beta_etf_ret_20",
    "dominant_etf_phase",
]


def build_etf_lifecycle_features(
    etf_carrier_board: pd.DataFrame,
    config: FrameworkConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build ETF lifecycle features when fund_daily exists.

    Returns ETF-level rows and beta-level rows. Both are empty when ETF daily
    prices are unavailable.
    """
    if etf_carrier_board.empty or "etf_code" not in etf_carrier_board.columns:
        return pd.DataFrame(columns=ETF_LIFECYCLE_COLUMNS), pd.DataFrame(columns=BETA_ETF_LIFECYCLE_COLUMNS)

    daily = _load_fund_daily(config, etf_carrier_board["etf_code"])
    if daily.empty or "close" not in daily.columns:
        return pd.DataFrame(columns=ETF_LIFECYCLE_COLUMNS), pd.DataFrame(columns=BETA_ETF_LIFECYCLE_COLUMNS)

    merged = daily.merge(etf_carrier_board, on="etf_code", how="inner")
    if merged.empty:
        return pd.DataFrame(columns=ETF_LIFECYCLE_COLUMNS), pd.DataFrame(columns=BETA_ETF_LIFECYCLE_COLUMNS)

    grouped = merged.groupby("etf_code", sort=True)
    merged["etf_ret_5"] = grouped["close"].pct_change(5)
    merged["etf_ret_20"] = grouped["close"].pct_change(20)
    merged["etf_close_ma20"] = grouped["close"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    merged["etf_above_ma20"] = (merged["close"] > merged["etf_close_ma20"]).astype(float)
    if "amount" in merged.columns:
        merged["etf_amount_score"] = merged.groupby("trade_date")["amount"].rank(pct=True).fillna(0.5)
    elif "vol" in merged.columns:
        merged["etf_amount_score"] = merged.groupby("trade_date")["vol"].rank(pct=True).fillna(0.5)
    else:
        merged["etf_amount_score"] = 0.5
    merged["etf_mom20_score"] = merged.groupby("trade_date")["etf_ret_20"].rank(pct=True).fillna(0.5)
    merged["etf_mom5_score"] = merged.groupby("trade_date")["etf_ret_5"].rank(pct=True).fillna(0.5)
    merged["etf_heat_score"] = (
        0.40 * merged["etf_mom20_score"]
        + 0.25 * merged["etf_mom5_score"]
        + 0.20 * merged["etf_above_ma20"].fillna(0.5)
        + 0.15 * merged["etf_amount_score"].fillna(0.5)
    )
    merged["etf_heat_ma5"] = merged.groupby("etf_code")["etf_heat_score"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    merged["etf_heat_delta_5"] = merged["etf_heat_score"] - merged.groupby("etf_code")["etf_heat_ma5"].shift(1).fillna(merged["etf_heat_score"])
    merged["etf_phase"] = merged.apply(_phase_from_etf_row, axis=1)
    merged["etf_phase_score"] = merged["etf_phase"].map(ETF_PHASE_SCORE).fillna(0.5)

    etf_lifecycle = merged[[c for c in ETF_LIFECYCLE_COLUMNS if c in merged.columns]].copy()
    for col in ETF_LIFECYCLE_COLUMNS:
        if col not in etf_lifecycle.columns:
            etf_lifecycle[col] = pd.NA
    etf_lifecycle = etf_lifecycle[ETF_LIFECYCLE_COLUMNS]
    beta_rows = []
    for (trade_date, beta_id), df in etf_lifecycle.groupby(["trade_date", "beta_id"], sort=True):
        ranked = df.sort_values(["carrier_score", "etf_heat_score"], ascending=[False, False]).head(5)
        beta_rows.append(
            {
                "trade_date": trade_date,
                "beta_id": beta_id,
                "etf_count": int(df["etf_code"].nunique()),
                "top_etf_code": ranked["etf_code"].iloc[0],
                "top_etf_name": ranked["etf_short_name"].iloc[0] if "etf_short_name" in ranked.columns else ranked["etf_code"].iloc[0],
                "beta_etf_heat_score": _nanmean_or_na(ranked["etf_heat_score"]),
                "beta_etf_phase_score": _nanmean_or_na(ranked["etf_phase_score"]),
                "beta_etf_ret_5": _nanmean_or_na(ranked["etf_ret_5"]),
                "beta_etf_ret_20": _nanmean_or_na(ranked["etf_ret_20"]),
                "dominant_etf_phase": ranked["etf_phase"].mode().iloc[0] if not ranked["etf_phase"].mode().empty else "neutral",
            }
        )
    beta_lifecycle = pd.DataFrame(beta_rows)
    for col in BETA_ETF_LIFECYCLE_COLUMNS:
        if col not in beta_lifecycle.columns:
            beta_lifecycle[col] = pd.NA
    return etf_lifecycle.reset_index(drop=True), beta_lifecycle[BETA_ETF_LIFECYCLE_COLUMNS]
