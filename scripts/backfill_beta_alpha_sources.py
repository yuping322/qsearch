#!/usr/bin/env python3
"""Backfill narrow data sources needed by the beta + alpha framework.

Default mode is a dry run. Online fetching requires TUSHARE_TOKEN (or compatible
env var) and explicit flags.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qsearch.beta_alpha_framework.config import CONCEPT_KEYWORDS_BY_BETA, FrameworkConfig
from qsearch.beta_alpha_framework.etf import build_etf_carrier_board


def _token() -> str | None:
    return os.environ.get("TUSHARE_TOKEN") or os.environ.get("ANALYSIS_TUSHARE_TOKEN") or os.environ.get("QUANTGPT_TUSHARE_TOKEN")


def _pro_api():
    token = _token()
    if not token:
        raise SystemExit("TUSHARE_TOKEN is not set; run without --execute for dry-run audit.")
    import tushare as ts

    return ts.pro_api(token=token, timeout=60)


def _stock_code_from_ts(ts_code: str) -> str:
    value = str(ts_code)
    num = value.split(".")[0]
    if value.endswith(".SH"):
        return f"sh.{num}"
    return f"sz.{num}"


def _target_ths_indices(tushare_root: Path, limit: int | None = None, limit_per_beta: int | None = None) -> pd.DataFrame:
    index_path = tushare_root / "ths_index" / "static.parquet"
    if not index_path.exists():
        return pd.DataFrame(columns=["index_code", "name", "beta_id", "matched_keywords"])
    index_df = pd.read_parquet(index_path)
    if "index_code" not in index_df.columns or "name" not in index_df.columns:
        return pd.DataFrame(columns=["index_code", "name", "beta_id", "matched_keywords"])

    names = index_df["name"].astype(str)
    rows = []
    for beta_id, keywords in CONCEPT_KEYWORDS_BY_BETA.items():
        hit = pd.Series(False, index=index_df.index)
        matched = [[] for _ in range(len(index_df))]
        for keyword in keywords:
            mask = names.str.contains(keyword, case=False, na=False, regex=False)
            hit |= mask
            for idx in index_df.index[mask]:
                matched[idx].append(keyword)
        selected = index_df.loc[hit, ["index_code", "name"]].copy()
        if selected.empty:
            continue
        selected["beta_id"] = beta_id
        selected["matched_keywords"] = ["|".join(matched[i]) for i in selected.index]
        rows.append(selected)
    if not rows:
        return pd.DataFrame(columns=["index_code", "name", "beta_id", "matched_keywords"])
    out = pd.concat(rows, ignore_index=True).drop_duplicates(["index_code", "beta_id"])
    out = out.sort_values(["beta_id", "index_code"]).reset_index(drop=True)
    if limit_per_beta:
        out = out.groupby("beta_id", group_keys=False).head(limit_per_beta).reset_index(drop=True)
    if limit:
        out = out.head(limit)
    return out


def _fetch_ths_member(output_dir: Path, execute: bool, limit: int | None, limit_per_beta: int | None) -> None:
    path = output_dir / "ths_member" / "static.parquet"
    target = _target_ths_indices(output_dir, limit=limit, limit_per_beta=limit_per_beta)
    print(f"[ths_member] target concept-index rows={len(target)}, unique_indices={target['index_code'].nunique() if not target.empty else 0}")
    if not execute:
        print(f"[dry-run] would refresh matched ths_member -> {path}")
        if not target.empty:
            print(target.head(20).to_string(index=False))
        return
    if target.empty:
        print("[ths_member] no target concept indices found; refresh ths_index first")
        return
    pro = _pro_api()
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    unique_indices = target["index_code"].dropna().astype(str).drop_duplicates().tolist()
    for i, index_code in enumerate(unique_indices, 1):
        try:
            df = pro.ths_member(ts_code=index_code, fields="ts_code,con_code,in_date,out_date")
            if df is not None and not df.empty:
                rows.append(df)
        except Exception as exc:
            print(f"[ths_member] {index_code} failed: {exc}")
        if i % 20 == 0:
            print(f"[ths_member] fetched {i}/{len(unique_indices)}")
        time.sleep(0.2)
    if not rows:
        print("[ths_member] no rows fetched")
        return
    df = pd.concat(rows, ignore_index=True)
    df = df.rename(columns={"ts_code": "index_code", "con_code": "stock_code"})
    df["stock_code"] = df["stock_code"].map(_stock_code_from_ts)
    if path.exists():
        existing = pd.read_parquet(path)
        df = pd.concat([existing, df], ignore_index=True)
    df = df.drop_duplicates(["index_code", "stock_code", "in_date", "out_date"], keep="last")
    df.to_parquet(path, index=False)
    print(f"[ths_member] wrote {len(df)} rows -> {path}")


def _fetch_fund_daily(output_dir: Path, start: str, end: str, execute: bool, limit: int | None) -> None:
    framework_root = output_dir.parent if output_dir.name == "tushare" else output_dir
    cfg = FrameworkConfig(data_root=framework_root)
    carriers = build_etf_carrier_board(cfg)
    if carriers.empty:
        carriers = build_etf_carrier_board(FrameworkConfig())
    codes = carriers["etf_code"].dropna().astype(str).drop_duplicates().tolist() if "etf_code" in carriers else []
    if limit:
        codes = codes[:limit]
    tushare_root = output_dir if output_dir.name == "tushare" else output_dir / "tushare"
    path = tushare_root / "fund_daily" / "all.parquet"
    print(f"[fund_daily] target ETF codes={len(codes)}, output={path}")
    if not execute:
        print("[dry-run] first codes:", ", ".join(codes[:20]))
        return
    pro = _pro_api()
    rows = []
    for i, code in enumerate(codes, 1):
        try:
            df = pro.fund_daily(ts_code=code, start_date=start.replace("-", ""), end_date=end.replace("-", ""))
            if df is not None and not df.empty:
                rows.append(df)
        except Exception as exc:
            print(f"[fund_daily] {code} failed: {exc}")
        if i % 25 == 0:
            print(f"[fund_daily] fetched {i}/{len(codes)}")
        time.sleep(0.25)
    if not rows:
        print("[fund_daily] no rows fetched")
        return
    out = pd.concat(rows, ignore_index=True).drop_duplicates(["ts_code", "trade_date"], keep="last")
    out["trade_date"] = pd.to_datetime(out["trade_date"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    print(f"[fund_daily] wrote {len(out)} rows -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill beta+alpha framework data sources")
    parser.add_argument("--data-root", default="data/tushare", help="Tushare cache root, usually data/tushare")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-07-11")
    parser.add_argument("--refresh-ths-member", action="store_true")
    parser.add_argument("--fetch-fund-daily", action="store_true")
    parser.add_argument("--limit-etfs", type=int, default=None)
    parser.add_argument("--limit-concepts", type=int, default=None)
    parser.add_argument("--limit-concepts-per-beta", type=int, default=None)
    parser.add_argument("--execute", action="store_true", help="Actually call Tushare; default is dry-run")
    args = parser.parse_args()

    output_dir = Path(args.data_root)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    tushare_root = output_dir if output_dir.name == "tushare" else output_dir / "tushare"
    framework_root = tushare_root.parent
    print(f"framework_data_root={framework_root}")
    print(f"tushare_cache_root={tushare_root}")
    print(f"execute={args.execute}, token={'set' if _token() else 'not set'}")

    if args.refresh_ths_member:
        _fetch_ths_member(tushare_root, args.execute, args.limit_concepts, args.limit_concepts_per_beta)
    if args.fetch_fund_daily:
        _fetch_fund_daily(tushare_root, args.start, args.end, args.execute, args.limit_etfs)
    if not args.refresh_ths_member and not args.fetch_fund_daily:
        carriers = build_etf_carrier_board(FrameworkConfig(data_root=framework_root))
        print(f"[audit] ETF carrier rows={len(carriers)}")
        if not carriers.empty:
            print(carriers.groupby("beta_id")["etf_code"].nunique().sort_values(ascending=False).to_string())
        print("[audit] add --refresh-ths-member and/or --fetch-fund-daily; add --execute to call Tushare")


if __name__ == "__main__":
    main()
