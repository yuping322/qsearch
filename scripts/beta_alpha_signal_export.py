#!/usr/bin/env python3
"""Export a regime-aware beta+alpha signal snapshot.

This is a thin wrapper over the existing qsearch governor stack:

* detect market regime
* select factors through AdaptiveEnsemble
* export a signal JSON that downstream backtests can consume

The goal is not to invent a new engine, but to provide a concrete,
executable first-run entrypoint for the beta+alpha plan.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _ensure_import_path() -> None:
    root = str(_project_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def _build_db(config_dict: dict):
    from qsearch.governor.config import GovernorConfig
    from qsearch.governor.governor_db import GovernorDB

    db_path = config_dict.get("db_path", "governor.db")
    db = GovernorDB(db_path)
    db.init_schema()

    config = GovernorConfig(
        **{
            k: v
            for k, v in config_dict.items()
            if k in GovernorConfig.__dataclass_fields__
        }
    )
    return db, config


def _export_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def _cmd_export_signal(args: argparse.Namespace) -> int:
    from qsearch.governor.adaptive_ensemble import AdaptiveEnsemble
    from qsearch.governor.data_provider import GovernorDataProvider
    from qsearch.governor.regime_atlas import AtlasBuilder
    from qsearch.core.regime import detect_regime, detect_regime_historical

    db, config = _build_db(vars(args))
    dp = GovernorDataProvider(data_dir=args.data_dir)
    builder = AtlasBuilder(db, dp, None, config)

    pool = args.pool
    version = args.version

    if args.date:
        # Make the signal date explicit for reproducibility.
        trade_date = args.date
    else:
        trade_date = datetime.now().strftime("%Y-%m-%d")

    regime = detect_regime(pool=pool, date=trade_date)
    regime_payload = asdict(regime) if hasattr(regime, "__dict__") else {"label": str(regime)}

    ensemble = AdaptiveEnsemble(
        db=db,
        atlas=builder,
        dp=dp,
        expr_utils=None,
        config=config,
        version=version,
    )

    signal = ensemble.generate_today_signal(pool, n_stocks=args.n_stocks, version=version)

    signal_dict = {
        "trade_date": signal.trade_date,
        "pool": signal.pool,
        "status": signal.status,
        "message": signal.message,
        "conviction": signal.conviction,
        "factors_used": signal.factors_used,
        "stocks": signal.stocks,
        "regime": regime_payload,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "version": version,
        "n_stocks": args.n_stocks,
    }

    out_dir = Path(args.output_dir)
    out_path = out_dir / pool / f"beta_alpha_signal_{trade_date}.json"
    _export_json(out_path, signal_dict)

    if args.historical_regime:
        hist = detect_regime_historical(
            pool=pool,
            start=args.historical_start,
            end=args.historical_end or trade_date,
        )
        hist_path = out_dir / pool / "historical_regime.csv"
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        hist.to_csv(hist_path, index=False)
        print(f"Historical regime exported: {hist_path}")

    print(f"Signal exported: {out_path}")
    print(f"Status: {signal.status}")
    print(f"Conviction: {signal.conviction:.3f}")
    print(f"Factors used: {len(signal.factors_used)}")
    for f in signal.factors_used:
        print(f"  - {f}")
    if signal.stocks:
        print(f"Selected stocks: {len(signal.stocks)}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a beta+alpha regime-aware signal snapshot."
    )
    parser.add_argument("--db-path", default="governor.db")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="output/beta_alpha_signals")
    parser.add_argument("--pool", default="csi1000", choices=["hs300", "csi500", "csi1000", "sz50"])
    parser.add_argument("--n-stocks", type=int, default=20)
    parser.add_argument("--version", type=int, default=2)
    parser.add_argument("--date", default=None, help="Explicit trade date (YYYY-MM-DD). Default: today")
    parser.add_argument("--historical-regime", action="store_true", help="Also export historical regime CSV")
    parser.add_argument("--historical-start", default="2023-06-01")
    parser.add_argument("--historical-end", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    _ensure_import_path()
    parser = _build_parser()
    args = parser.parse_args(argv)
    return _cmd_export_signal(args)


if __name__ == "__main__":
    raise SystemExit(main())

