from __future__ import annotations

import re

import numpy as np
import pandas as pd


def canonical_code(value: object) -> str:
    text = str(value).strip()
    if "." in text:
        left, right = text.split(".", 1)
        if right.upper() in {"SH", "SZ", "BJ"}:
            return f"{right.lower()}.{left.zfill(6)}"
        if left.lower() in {"sh", "sz", "bj"}:
            return f"{left.lower()}.{right.zfill(6)}"
    digits = re.sub(r"\D", "", text)[-6:]
    if len(digits) != 6:
        return ""
    return ("bj" if digits.startswith(("4", "8")) else "sh" if digits.startswith(("5", "6", "9")) else "sz") + "." + digits


def _stock_day(frame: pd.DataFrame, dataset_id: str) -> pd.DataFrame:
    out = frame.copy()
    if "ts_code" in out:
        out["stock_code"] = out["ts_code"].map(canonical_code)
    elif "stock_code" in out:
        out["stock_code"] = out["stock_code"].map(canonical_code)
    out["trade_date"] = pd.to_datetime(out.get("trade_date"), errors="coerce")
    if dataset_id == "stock_daily":
        out = out.rename(columns={"vol": "volume", "pct_chg": "pct_change"})
        volume = pd.to_numeric(out.get("volume"), errors="coerce")
        amount = pd.to_numeric(out.get("amount"), errors="coerce")
        if "vwap" not in out:
            out["vwap"] = amount / volume.replace(0, np.nan)
        cols = ["stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount", "pct_change", "vwap"]
    elif dataset_id == "stk_limit":
        cols = ["stock_code", "trade_date", "pre_close", "up_limit", "down_limit"]
    elif dataset_id == "daily_basic":
        cols = ["stock_code", "trade_date", "close", "pe", "pe_ttm", "pb", "ps", "ps_ttm", "total_mv", "circ_mv", "turnover_rate", "turnover_rate_f", "volume_ratio", "free_share", "limit_status"]
    elif dataset_id == "moneyflow":
        cols = ["stock_code", "trade_date", "buy_lg_vol", "sell_lg_vol", "buy_lg_amount", "sell_lg_amount", "buy_elg_vol", "sell_elg_vol", "buy_sm_vol", "sell_sm_vol", "buy_md_vol", "sell_md_vol", "net_mf_vol", "net_mf_amount", "trade_count"]
    else:
        raise KeyError(dataset_id)
    return out[[column for column in cols if column in out.columns]].dropna(subset=["stock_code", "trade_date"])


def normalize(dataset_id: str, frame: pd.DataFrame) -> pd.DataFrame:
    if dataset_id in {"stock_daily", "stk_limit", "daily_basic", "moneyflow"}:
        return _stock_day(frame, dataset_id)
    if dataset_id == "e5c_factor_cache":
        out = frame.copy().rename(columns={"date": "trade_date", "symbol": "stock_code"})
        out["trade_date"] = pd.to_datetime(out.get("trade_date"), errors="coerce")
        out["stock_code"] = out.get("stock_code", pd.Series("", index=out.index)).map(canonical_code)
        return out.dropna(subset=["trade_date", "stock_code"])
    if dataset_id == "industry_pit":
        out = frame.copy()
        out["trade_date"] = pd.to_datetime(out.get("trade_date"), errors="coerce")
        out["stock_code"] = out.get("ts_code", out.get("stock_code", pd.Series("", index=out.index))).map(canonical_code)
        out["industry_l2"] = out.get("l2_name", out.get("industry_l2", pd.Series(index=out.index))).fillna(
            out.get("l1_name", pd.Series(index=out.index))
        )
        return out[["stock_code", "trade_date", "industry_l2"]].dropna(subset=["stock_code", "trade_date", "industry_l2"])
    out = frame.copy()
    out["trade_date"] = pd.to_datetime(out.get("trade_date"), errors="coerce")
    if dataset_id == "benchmark_csi1000":
        out = out.rename(columns={"pct_chg": "pct_change", "vol": "volume"})
        if "daily_return" not in out:
            out["daily_return"] = pd.to_numeric(out.get("pct_change"), errors="coerce") / 100.0
        return out[[column for column in ["ts_code", "trade_date", "close", "open", "high", "low", "pre_close", "change", "pct_change", "volume", "amount", "daily_return"] if column in out.columns]].dropna(subset=["trade_date", "close"])
    if dataset_id == "trade_calendar":
        out = out.rename(columns={"cal_date": "trade_date"})
        out["trade_date"] = pd.to_datetime(out.get("trade_date"), errors="coerce")
        return out[[column for column in ["exchange", "trade_date", "is_open", "pretrade_date"] if column in out.columns]].dropna(subset=["trade_date", "is_open"])
    if dataset_id == "option_pcr":
        return out.dropna(subset=["trade_date", "option_symbol"])
    raise KeyError(dataset_id)
