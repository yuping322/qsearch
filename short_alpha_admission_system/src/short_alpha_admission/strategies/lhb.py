from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data import require_unique
from ..market_data import DataRequest
from ..market_data.provider import MarketDataProvider
from ..schema import normalise_signals

# ── Best reason codes (price deviation) ──────────────────────
_BEST_REASONS = [
    "日收盘价格涨幅偏离值达到7%的前三只证券",
    "连续三个交易日内，涨幅偏离值累计达到20%的证券",
    "非ST、*ST和S证券连续三个交易日内收盘价格涨幅偏离值累计",
    "日涨幅偏离值达到7%的前五只证券",
]

# ── Filter presets ──────────────────────────────────────────
# Each preset is a list of (column, operator, value) tuples applied as AND chain.
# Column names match the provider output from _lhb_detail_summary.
_FILTER_PRESETS: dict[str, dict[str, object]] = {
    "net_buy_pos": {
        "display": "龙虎榜净买额 > 0",
        "filters": [("net_buy_cny", "gt", 0)],
    },
    "inst_hint": {
        "display": "机构买入提示",
        "filters": [("inst_hint", "eq", True)],
    },
    "best_reasons": {
        "display": "最佳涨幅偏离值原因",
        "filters": [("reason_text", "isin_best", None), ("net_buy_cny", "gt", 0)],
    },
    "net_buy_ratio_10": {
        "display": "净买占比 > 10% 且净买额为正",
        "filters": [("net_buy_ratio", "gt", 10), ("net_buy_cny", "gt", 0)],
    },
    "inst_buy_enhanced": {
        "display": "机构买入提示且净买额为正",
        "filters": [("inst_hint", "eq", True), ("net_buy_cny", "gt", 0)],
    },
    "s_grade": {
        "display": "S 级: 最佳原因 + 净买占比 > 10% + 净买额为正",
        "filters": [
            ("reason_text", "isin_best", None),
            ("net_buy_ratio", "gt", 10),
            ("net_buy_cny", "gt", 0),
        ],
    },
}


# ── Internal helpers ────────────────────────────────────────


def _apply_filter_chain(events: pd.DataFrame, filters: list[tuple]) -> pd.DataFrame:
    """Apply an AND chain of filters to the event DataFrame."""
    result = events.copy()
    for column, operator, value in filters:
        if operator == "isin_best":
            result = result[result[column].isin(_BEST_REASONS)]
        elif operator == "gt":
            result = result[pd.to_numeric(result[column], errors="coerce").gt(float(value))]
        elif operator == "ge":
            result = result[pd.to_numeric(result[column], errors="coerce").ge(float(value))]
        elif operator == "eq":
            if isinstance(value, bool):
                result = result[result[column] == value]
            else:
                result = result[result[column].astype(str).eq(str(value))]
        else:
            raise ValueError(f"unknown filter operator: {column} {operator} {value}")
    return result


def _grade_events(events: pd.DataFrame) -> pd.DataFrame:
    """Assign S / A / B grade and a weight multiplier.

    S — best reasons + net_buy_ratio > 10 %  -> multiplier 2.0
    A — net_buy_ratio > 10 % (not S)         -> multiplier 1.5
    B — institution hint + net_buy_cny > 0   -> multiplier 1.0 (default)
    """
    out = events.copy()
    out["grade"] = "B"
    out["grade_multiplier"] = 1.0

    ratio = pd.to_numeric(out.get("net_buy_ratio", pd.NA), errors="coerce")
    s_mask = out["reason_text"].isin(_BEST_REASONS) & ratio.gt(10) & ratio.notna()
    out.loc[s_mask, "grade"] = "S"
    out.loc[s_mask, "grade_multiplier"] = 2.0

    a_mask = (~s_mask) & ratio.gt(10) & ratio.notna()
    out.loc[a_mask, "grade"] = "A"
    out.loc[a_mask, "grade_multiplier"] = 1.5
    return out


def _mark_gap_risk(events: pd.DataFrame) -> pd.DataFrame:
    """Flag events where the stock surged > 9 % on signal day (high T+1 gap risk)."""
    out = events.copy()
    pct = pd.to_numeric(out.get("pct_change", 0), errors="coerce").fillna(0)
    out["gap_risk"] = pct > 9.0
    out["gap_risk_weight_factor"] = np.where(out["gap_risk"], 0.5, 1.0)
    return out


def _weighted_target_weight(events: pd.DataFrame) -> pd.DataFrame:
    """Compute grade- and gap-adjusted target weights, renormalised per day."""
    out = events.copy()
    daily_n = out.groupby("trade_date")["stock_code"].transform("count").replace(0, 1)
    out["_base"] = 1.0 / daily_n
    raw_w = out["_base"] * out["grade_multiplier"] * out["gap_risk_weight_factor"]
    daily_sum = out.groupby("trade_date")["stock_code"].transform(lambda x: raw_w[x.index].sum())
    out["target_weight"] = raw_w / daily_sum.replace(0, 1)
    out.drop(columns="_base", inplace=True)
    return out


# ── Public builders ─────────────────────────────────────────


def build_lhb_overlay(
    root: Path,
    start: str,
    end: str | None,
    variant: str = "net_buy_pos",
    *,
    data_provider: MarketDataProvider,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build an additive overlay from a single filter preset.

    Parameters
    ----------
    variant : str
        One of ``_FILTER_PRESETS`` keys.
    """
    events = data_provider.read("lhb_detail_summary", DataRequest.build(start=start, end=end))
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()

    preset = _FILTER_PRESETS.get(variant)
    if preset is None:
        msg = f"unknown lhb filter preset: {variant!r}; available: {list(_FILTER_PRESETS)}"
        raise ValueError(msg)

    events = _apply_filter_chain(events, preset["filters"])
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()

    events = _grade_events(events)
    events = _mark_gap_risk(events)

    # Aggregate per date-stock (multiple event_ids can exist for one code-day)
    events = (
        events.groupby(["trade_date", "stock_code"], as_index=False)
        .agg(
            net_buy_cny=("net_buy_cny", "max"),
            float_mv_cny=("float_mv_cny", "first"),
            inst_hint=("inst_hint", "max"),
            grade=("grade", "first"),
            grade_multiplier=("grade_multiplier", "max"),
            gap_risk=("gap_risk", "max"),
            gap_risk_weight_factor=("gap_risk_weight_factor", "max"),
            reason_text=("reason_text", "first"),
        )
    )
    events = require_unique(events, ["trade_date", "stock_code"], "lhb event board")

    events["score"] = events.net_buy_cny / events.float_mv_cny.replace(0, pd.NA)
    events["rank_pct"] = events.groupby("trade_date")["score"].rank(pct=True)

    events = _weighted_target_weight(events)

    events["known_at"] = data_provider.known_at(
        ["lhb_detail_summary"], events["trade_date"]
    )

    signals = normalise_signals(
        events.rename(columns={"trade_date": "signal_date"}),
        "lhb_overlay",
        "vendor_event_v1",
        3,
        "overlay",
        "local_contract_v1",
        "local_tushare:lhb_detail_summary",
        entry_model="next_vwap",
    )
    signals["beta_tag"] = "event"
    signals["alpha_tag"] = variant
    signals["capacity_tag"] = "tiny"
    defects = ["sample_sparse;capacity_tiny;summary_field_risk"]
    if events["gap_risk"].any():
        defects.append("gap_sensitive")
    signals["defect_tags"] = ";".join(defects)

    daily = (
        events.groupby("trade_date")
        .agg(n_names=("stock_code", "nunique"), event_count=("stock_code", "size"))
        .reset_index()
    )
    daily["strategy_id"] = "lhb_overlay"
    daily["strategy_version"] = "vendor_event_v1"
    daily["source_quality"] = "external_research"
    return signals, daily


def build_lhb_enhancement(
    root: Path,
    start: str,
    end: str | None,
    variant: str = "s_grade",
    *,
    data_provider: MarketDataProvider,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a *multiplicative* enhancement signal.

    Instead of taking independent portfolio weight this produces a ``boost_factor``
    column that the runner (or downstream) uses to multiply the target weight of
    core strategies that overlap with the same stock on the same date.

    The strategy card sets ``max_portfolio_weight: 0.0`` and
    ``overlay_semantics: multiplicative`` so the runner treats it differently.
    """
    events = data_provider.read("lhb_detail_summary", DataRequest.build(start=start, end=end))
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()

    preset = _FILTER_PRESETS.get(variant)
    if preset is None:
        msg = f"unknown lhb filter preset: {variant!r}; available: {list(_FILTER_PRESETS)}"
        raise ValueError(msg)

    events = _apply_filter_chain(events, preset["filters"])
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()

    events = _grade_events(events)
    events = _mark_gap_risk(events)

    events = (
        events.groupby(["trade_date", "stock_code"], as_index=False)
        .agg(
            net_buy_cny=("net_buy_cny", "max"),
            float_mv_cny=("float_mv_cny", "first"),
            grade=("grade", "first"),
            grade_multiplier=("grade_multiplier", "max"),
            gap_risk=("gap_risk", "max"),
            gap_risk_weight_factor=("gap_risk_weight_factor", "max"),
        )
    )
    events = require_unique(events, ["trade_date", "stock_code"], "lhb enhancement board")

    events["score"] = events.net_buy_cny / events.float_mv_cny.replace(0, pd.NA)
    events["rank_pct"] = events.groupby("trade_date")["score"].rank(pct=True)

    # boost_factor = grade_multiplier * gap_risk adjustment
    events["boost_factor"] = events["grade_multiplier"] * events["gap_risk_weight_factor"]

    events["known_at"] = data_provider.known_at(
        ["lhb_detail_summary"], events["trade_date"]
    )

    signals = normalise_signals(
        events.rename(columns={"trade_date": "signal_date"}),
        "lhb_enhancement",
        "vendor_event_v1",
        3,
        "overlay",
        "local_contract_v1",
        "local_tushare:lhb_detail_summary",
        entry_model="next_vwap",
    )
    signals["beta_tag"] = "event"
    signals["alpha_tag"] = f"boost_{variant}"
    signals["capacity_tag"] = "tiny"
    signals["defect_tags"] = "sample_sparse;capacity_tiny;requires_core_signal"
    # Extra columns the runner uses for multiplicative overlay
    signals["boost_factor"] = events["boost_factor"].values
    signals["overlay_semantics"] = "multiplicative"

    daily = (
        events.groupby("trade_date")
        .agg(n_names=("stock_code", "nunique"), event_count=("stock_code", "size"))
        .reset_index()
    )
    daily["strategy_id"] = "lhb_enhancement"
    daily["strategy_version"] = "vendor_event_v1"
    daily["source_quality"] = "external_research"
    return signals, daily
