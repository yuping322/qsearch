#!/usr/bin/env python3
"""Lightweight QSearch CLI for screening temporary local alternative-data Parquets.

Usage (Mode 1 — Single-dataset quick screen):
    python3 scripts/screen_alt_parquet.py \
        --market-parquet "/path/to/stock_daily_*.parquet" \
        --adj-parquet "/path/to/adj_factor_*.parquet" \
        --alt-name dragon_tiger \
        --alt-parquet "/path/to/dragon_tiger_2016.parquet" \
        --value-cols net_amount,buy_amount \
        --agg sum \
        --op rolling_sum_to_amount \
        --window 20 \
        --out-dir ./alt_screen_out

Usage (Mode 2 — Declarative multi-dataset JSON config, zero code changes to add #2/#3):
    python3 scripts/screen_alt_parquet.py \
        --market-parquet "/path/to/stock_daily_*.parquet" \
        --adj-parquet "/path/to/adj_factor_*.parquet" \
        --config alt_datasets.json \
        --out-dir ./alt_screen_out
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from qsearch.engine.alt_data_screener import (  # noqa: E402
    AltDataSourceSpec,
    AltFactorTransform,
    AltScreenConfig,
    format_screen_summary_markdown,
    load_anchor_dir,
    load_market_wide_panels,
    screen_alt_datasets,
)


def _load_specs_from_json(config_path: Path) -> list[AltDataSourceSpec]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    items = raw["datasets"] if isinstance(raw, dict) and "datasets" in raw else raw
    if not isinstance(items, list):
        raise ValueError("JSON config must be a list of dataset specs or {'datasets': [...]}.")

    specs: list[AltDataSourceSpec] = []
    for entry in items:
        paths = entry["parquet_paths"]
        if isinstance(paths, str):
            paths = [paths]
        factors: list[AltFactorTransform] = []
        for f in entry.get("factors", []):
            factors.append(
                AltFactorTransform(
                    name=f["name"],
                    value_col=f["value_col"],
                    op=f.get("op", "raw"),
                    window=int(f.get("window", 1)),
                    direction=int(f.get("direction", 1)),  # type: ignore[arg-type]
                    min_periods=f.get("min_periods"),
                )
            )
        specs.append(
            AltDataSourceSpec(
                name=entry["name"],
                parquet_paths=tuple(str(p) for p in paths),
                date_col=entry.get("date_col"),
                symbol_col=entry.get("symbol_col"),
                available_ts_col=entry.get("available_ts_col"),
                release_timing=entry.get("release_timing", "after_close"),
                agg_rules=dict(entry.get("agg_rules", {})),
                ffill_limit=int(entry.get("ffill_limit", 0)),
                fill_missing_with_zero=bool(entry.get("fill_missing_with_zero", False)),
                filter_expr=entry.get("filter_expr"),
                factors=tuple(factors),
            )
        )
    return specs


def _build_single_spec_from_args(args: argparse.Namespace) -> AltDataSourceSpec:
    if not args.alt_parquet or not args.alt_name:
        raise ValueError("Single-dataset mode requires both --alt-name and --alt-parquet.")
    cols = [c.strip() for c in (args.value_cols or "").split(",") if c.strip()]
    agg_rules = {c: args.agg for c in cols}
    factors = tuple(
        AltFactorTransform(
            name=f"{args.alt_name}_{c}_{args.op}_{args.window}d"
            if args.op != "raw"
            else f"{args.alt_name}_{c}",
            value_col=c,
            op=args.op,
            window=args.window,
            direction=args.direction,
        )
        for c in cols
    )
    return AltDataSourceSpec(
        name=args.alt_name,
        parquet_paths=tuple(args.alt_parquet),
        date_col=args.date_col,
        symbol_col=args.symbol_col,
        available_ts_col=args.available_ts_col,
        release_timing=args.release_timing,
        agg_rules=agg_rules,
        ffill_limit=args.ffill_limit,
        fill_missing_with_zero=args.fill_zero,
        filter_expr=args.filter_expr,
        factors=factors,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Lightweight PIT alternative-data screening CLI for QSearch."
    )
    p.add_argument(
        "--market-parquet",
        nargs="+",
        required=True,
        help="Market stock_daily parquet file(s), glob(s), or directory.",
    )
    p.add_argument(
        "--adj-parquet",
        nargs="+",
        default=None,
        help="Optional adj_factor parquet file(s), glob(s), or directory.",
    )
    p.add_argument("--start-date", default=None, help="Optional YYYY-MM-DD start date.")
    p.add_argument("--end-date", default=None, help="Optional YYYY-MM-DD end date.")
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON config describing one or more alt-data datasets.",
    )
    # Single-dataset shortcut flags
    p.add_argument("--alt-name", default=None, help="Dataset name (single-dataset mode).")
    p.add_argument("--alt-parquet", nargs="+", default=None, help="Alt-data parquet path(s)/glob.")
    p.add_argument("--date-col", default=None, help="Override date column name.")
    p.add_argument("--symbol-col", default=None, help="Override symbol column name.")
    p.add_argument("--available-ts-col", default=None, help="Optional availability timestamp col.")
    p.add_argument(
        "--release-timing",
        choices=("after_close", "intraday", "t_plus_1"),
        default="after_close",
    )
    p.add_argument("--value-cols", default=None, help="Comma-separated numeric columns to screen.")
    p.add_argument(
        "--agg",
        choices=("sum", "mean", "last", "first", "max", "min", "count"),
        default="mean",
    )
    p.add_argument(
        "--op",
        choices=(
            "raw",
            "rolling_sum",
            "rolling_mean",
            "rolling_std",
            "rolling_zscore",
            "rolling_sum_to_amount",
            "rolling_count",
            "pct_change",
        ),
        default="raw",
    )
    p.add_argument("--window", type=int, default=20, help="Rolling window length.")
    p.add_argument("--direction", type=int, choices=(1, -1), default=1)
    p.add_argument("--ffill-limit", type=int, default=0)
    p.add_argument("--fill-zero", action="store_true")
    p.add_argument("--filter-expr", default=None)

    # Screening thresholds & anchors
    p.add_argument("--horizons", default="5,10,20", help="Comma-separated forward horizons.")
    p.add_argument("--primary-horizon", type=int, default=20)
    p.add_argument("--min-cross-section", type=int, default=20)
    p.add_argument("--min-active-days", type=int, default=20)
    p.add_argument(
        "--anchor-dir",
        type=Path,
        default=None,
        help="Optional directory of pre-cached MAIN_POOL wide parquet anchors.",
    )
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for JSON/MD report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    horizons = tuple(int(x.strip()) for x in args.horizons.split(",") if x.strip())
    cfg = AltScreenConfig(
        horizons=horizons,
        primary_horizon=args.primary_horizon,
        min_cross_section=args.min_cross_section,
        min_active_days=args.min_active_days,
    )

    market_panels = load_market_wide_panels(
        args.market_parquet,
        adj_factor_paths=args.adj_parquet,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    extra_anchors = (
        load_anchor_dir(args.anchor_dir, market_panels) if args.anchor_dir is not None else None
    )

    if args.config is not None:
        specs = _load_specs_from_json(args.config)
    else:
        specs = [_build_single_spec_from_args(args)]

    results = screen_alt_datasets(
        specs,
        market_panels,
        config=cfg,
        extra_anchors=extra_anchors,
    )
    md = format_screen_summary_markdown(results, primary_horizon=cfg.primary_horizon)
    print(md)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "market_dates": {
                "start": str(market_panels["close"].index.min().date()),
                "end": str(market_panels["close"].index.max().date()),
                "n_dates": int(len(market_panels["close"].index)),
                "n_symbols": int(len(market_panels["close"].columns)),
            },
            "config": {
                "horizons": list(cfg.horizons),
                "primary_horizon": cfg.primary_horizon,
                "min_cross_section": cfg.min_cross_section,
                "min_active_days": cfg.min_active_days,
            },
            "results": [r.to_dict() for r in results],
        }
        (args.out_dir / "alt_screen_report.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (args.out_dir / "alt_screen_summary.md").write_text(md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
