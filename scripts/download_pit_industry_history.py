#!/usr/bin/env python3
"""Download and validate point-in-time SW2021 industry membership history."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd
import tushare as ts


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "industry_pit"


def load_token() -> str:
    token = os.environ.get("TUSHARE_TOKEN", "").strip()
    if token:
        return token
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("TUSHARE_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("TUSHARE_TOKEN is not set")


def fetch_with_retry(call, **kwargs) -> pd.DataFrame:
    for attempt in range(5):
        try:
            return call(**kwargs)
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def download_members(pro) -> tuple[pd.DataFrame, pd.DataFrame]:
    classes = fetch_with_retry(pro.index_classify, src="SW2021")
    l1 = classes.loc[classes["level"].eq("L1"), ["index_code", "industry_name"]]
    frames: list[pd.DataFrame] = []
    for row in l1.itertuples(index=False):
        for is_new in ("Y", "N"):
            frame = fetch_with_retry(
                pro.index_member_all, l1_code=row.index_code, is_new=is_new
            )
            if not frame.empty:
                frames.append(frame)
            time.sleep(0.12)
    if not frames:
        raise RuntimeError("index_member_all returned no rows")
    members = pd.concat(frames, ignore_index=True).drop_duplicates()
    return classes, members


def normalize_intervals(members: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    valid_code = members["ts_code"].str.fullmatch(r"\d{6}\.(SH|SZ|BJ)", na=False)
    result = members.loc[valid_code].copy()
    result["effective_from"] = pd.to_datetime(result["in_date"], format="%Y%m%d")
    result["effective_to"] = pd.to_datetime(result["out_date"], format="%Y%m%d")
    result["effective_to"] = result["effective_to"].fillna(as_of)
    result["is_current"] = result["out_date"].isna()
    result = result.rename(columns={"name": "stock_name"})
    cols = [
        "ts_code", "stock_name", "effective_from", "effective_to", "is_current",
        "l1_code", "l1_name", "l2_code", "l2_name", "l3_code", "l3_name",
        "in_date", "out_date", "is_new",
    ]
    result = result[cols].sort_values(["ts_code", "effective_from", "effective_to"])
    if (result["effective_from"] > result["effective_to"]).any():
        raise ValueError("found industry intervals with effective_from > effective_to")
    return result.reset_index(drop=True)


def validate_intervals(intervals: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ts_code, group in intervals.groupby("ts_code", sort=False):
        group = group.sort_values(["effective_from", "effective_to"])
        previous_end = group["effective_to"].shift()
        overlap = group["effective_from"].le(previous_end)
        if overlap.any():
            rows.append({"ts_code": ts_code, "overlap_rows": int(overlap.sum())})
    return pd.DataFrame(rows, columns=["ts_code", "overlap_rows"])


def load_trade_dates(pro, start: str, end: str) -> pd.DatetimeIndex:
    candidates = [
        ROOT / "data" / "tushare" / "trade_cal" / "static.parquet",
        ROOT / "data" / "tushare" / "trade_cal" / "trade_cal.parquet",
    ]
    for path in candidates:
        if path.exists():
            cal = pd.read_parquet(path)
            date_col = "cal_date" if "cal_date" in cal.columns else "trade_date"
            if "is_open" in cal.columns:
                cal = cal[cal["is_open"].astype(str).isin(["1", "1.0", "True"])]
            dates = pd.to_datetime(cal[date_col].astype(str), format="%Y%m%d", errors="coerce")
            dates = dates[(dates >= start) & (dates <= end)].dropna().drop_duplicates()
            if len(dates):
                return pd.DatetimeIndex(dates.sort_values())
    cal = fetch_with_retry(
        pro.trade_cal,
        exchange="SSE",
        start_date=pd.Timestamp(start).strftime("%Y%m%d"),
        end_date=pd.Timestamp(end).strftime("%Y%m%d"),
        is_open="1",
    )
    dates = pd.to_datetime(cal["cal_date"], format="%Y%m%d", errors="raise")
    return pd.DatetimeIndex(dates.sort_values().drop_duplicates())


def expand_daily(intervals: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    keep = ["ts_code", "l1_code", "l1_name", "l2_code", "l2_name", "l3_code", "l3_name"]
    for row in intervals.itertuples(index=False):
        active = dates[(dates >= row.effective_from) & (dates <= row.effective_to)]
        if len(active):
            data = {"trade_date": active}
            data.update({col: getattr(row, col) for col in keep})
            frames.append(pd.DataFrame(data))
    daily = pd.concat(frames, ignore_index=True)
    daily["stock_code"] = daily["ts_code"].str.split(".").str[0]
    daily["industry"] = daily["l2_name"]
    dup = daily.duplicated(["trade_date", "ts_code"], keep=False)
    if dup.any():
        sample = daily.loc[dup, ["trade_date", "ts_code"]].head().to_dict("records")
        raise ValueError(f"ambiguous PIT membership on the same date: {sample}")
    return daily.sort_values(["trade_date", "ts_code"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    pro = ts.pro_api(load_token())
    classes, raw = download_members(pro)
    as_of = pd.Timestamp(args.end)
    invalid_code = ~raw["ts_code"].str.fullmatch(r"\d{6}\.(SH|SZ|BJ)", na=False)
    if invalid_code.any():
        raw.loc[invalid_code].to_csv(out / "sw2021_rejected_members.csv", index=False)
    intervals = normalize_intervals(raw, as_of)
    overlaps = validate_intervals(intervals)
    if not overlaps.empty:
        overlaps.to_csv(out / "sw2021_interval_overlaps.csv", index=False)
        raise ValueError(f"found overlapping intervals for {len(overlaps)} stocks")

    dates = load_trade_dates(pro, args.start, args.end)
    daily = expand_daily(intervals, dates)
    classes.to_parquet(out / "sw2021_classification.parquet", index=False)
    intervals.to_parquet(out / "sw2021_membership_intervals.parquet", index=False)
    daily.to_parquet(out / "sw2021_membership_daily.parquet", index=False)

    summary = pd.DataFrame(
        [
            {"metric": "classification_rows", "value": len(classes)},
            {"metric": "rejected_member_rows", "value": int(invalid_code.sum())},
            {"metric": "interval_rows", "value": len(intervals)},
            {"metric": "unique_stocks", "value": intervals["ts_code"].nunique()},
            {"metric": "changed_stocks", "value": int(intervals.groupby("ts_code").size().gt(1).sum())},
            {"metric": "daily_rows", "value": len(daily)},
            {"metric": "first_trade_date", "value": daily["trade_date"].min().date().isoformat()},
            {"metric": "last_trade_date", "value": daily["trade_date"].max().date().isoformat()},
            {"metric": "daily_unique_stocks_latest", "value": daily.loc[daily["trade_date"].eq(daily["trade_date"].max()), "ts_code"].nunique()},
        ]
    )
    summary.to_csv(out / "sw2021_pit_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
