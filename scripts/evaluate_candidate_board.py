#!/usr/bin/env python3
"""Evaluate prioritized factors from the multi-direction candidate board.

This runner is intentionally process-isolated: each factor is evaluated in a
child process so slow formulas can be killed without losing the whole batch.
It complements ``mine_multi_direction.py`` for rolling, resumable mining.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from queue import Empty
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qsearch.data.provider import DataProvider
from qsearch.engine.evaluator import Evaluator


class PriceOnlyDataProvider(DataProvider):
    """DataProvider variant for first-pass mining.

    The standard evaluator eagerly tries to merge fundamentals, industry maps,
    and Tushare data after loading prices. That is useful for final validation
    but unnecessarily slow for formulas that only use price, volume, money-flow,
    and daily-basic fields already present in the price cache.
    """

    def load_fundamental_data(self, df=None, *args, **kwargs):  # type: ignore[override]
        return df if df is not None else super().load_fundamental_data(df, *args, **kwargs)

    def load_industry_map(self, *args, **kwargs):  # type: ignore[override]
        import pandas as pd

        return pd.DataFrame()

    def load_all_tushare(self, *args, **kwargs):  # type: ignore[override]
        import pandas as pd

        return pd.DataFrame()


@dataclass(frozen=True)
class Candidate:
    direction: str
    name: str
    formula: str
    rationale: str
    failure_mode: str
    hold_period: str
    turnover_guess: str
    priority_score: float
    flags: list[str]


def _score(metrics: dict[str, Any]) -> float:
    rank_ic = abs(float(metrics.get("rank_ic", 0.0) or 0.0))
    sharpe = float(metrics.get("sharpe", 0.0) or 0.0)
    turnover = float(metrics.get("turnover", 0.0) or 0.0)
    turnover_bonus = max(0.0, 1.0 - abs(turnover - 0.05) / 0.05) * 5
    return rank_ic * 100 + sharpe * 10 + turnover_bonus


def _load_candidates(
    board_path: Path,
    per_direction: int,
    include_flagged: bool,
    skip_per_direction: int,
) -> list[Candidate]:
    board = json.loads(board_path.read_text(encoding="utf-8"))
    rows: list[Candidate] = []
    for direction_board in board.get("directions_board", []):
        if "top_price_only" in direction_board:
            pool_key = "top_price_only"
        else:
            pool_key = "top_all" if include_flagged else "top_safe"
        selected_items = direction_board.get(pool_key, [])[skip_per_direction:]
        for item in selected_items[:per_direction]:
            rows.append(
                Candidate(
                    direction=str(direction_board["direction"]),
                    name=str(item["name"]),
                    formula=str(item["formula"]),
                    rationale=str(item.get("rationale", "")),
                    failure_mode=str(item.get("failure_mode", "")),
                    hold_period=str(item.get("hold_period", "")),
                    turnover_guess=str(item.get("turnover_guess", "")),
                    priority_score=float(item.get("priority_score", 0.0) or 0.0),
                    flags=list(item.get("flags", [])),
                )
            )
    return rows


def _evaluate_worker(candidate: Candidate, args: argparse.Namespace, queue: mp.Queue) -> None:
    try:
        provider = PriceOnlyDataProvider() if args.fast_price_only else DataProvider()
        evaluator = Evaluator(
            data_provider=provider,
            universe=args.universe,
            start_date=args.start,
            end_date=args.end,
            horizon=args.horizon,
            delay=args.delay,
        )
        entry = evaluator.evaluate(candidate.formula, stock_pool=args.universe, horizon=args.horizon)
        metrics = entry.metrics or {}
        row = {
            "status": "ok",
            "direction": candidate.direction,
            "name": candidate.name,
            "formula": candidate.formula,
            "rationale": candidate.rationale,
            "failure_mode": candidate.failure_mode,
            "hold_period": candidate.hold_period,
            "turnover_guess": candidate.turnover_guess,
            "priority_score": candidate.priority_score,
            "flags": candidate.flags,
            "rank_ic": float(metrics.get("rank_ic", 0.0) or 0.0),
            "ic_ir": float(metrics.get("ic_ir", 0.0) or 0.0),
            "sharpe": float(metrics.get("sharpe", 0.0) or 0.0),
            "turnover": float(metrics.get("turnover", 0.0) or 0.0),
            "metric_path": metrics.get("metric_path", ""),
        }
        if row["metric_path"] == "mock":
            row["status"] = "mock"
        row["score"] = _score(row)
        queue.put(row)
    except Exception as exc:  # pragma: no cover - exercised by live data quirks
        queue.put(
            {
                "status": "error",
                "direction": candidate.direction,
                "name": candidate.name,
                "formula": candidate.formula,
                "priority_score": candidate.priority_score,
                "flags": candidate.flags,
                "error": repr(exc),
            }
        )


def _run_one(candidate: Candidate, args: argparse.Namespace) -> dict[str, Any]:
    queue: mp.Queue = mp.Queue(maxsize=1)
    proc = mp.Process(target=_evaluate_worker, args=(candidate, args, queue))
    started = time.time()
    proc.start()
    proc.join(args.timeout_seconds)
    elapsed = round(time.time() - started, 3)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        return {
            "status": "timeout",
            "direction": candidate.direction,
            "name": candidate.name,
            "formula": candidate.formula,
            "priority_score": candidate.priority_score,
            "flags": candidate.flags,
            "elapsed_seconds": elapsed,
            "timeout_seconds": args.timeout_seconds,
        }
    try:
        row = queue.get_nowait()
    except Empty:
        row = {
            "status": "error",
            "direction": candidate.direction,
            "name": candidate.name,
            "formula": candidate.formula,
            "priority_score": candidate.priority_score,
            "flags": candidate.flags,
            "error": f"worker exited with code {proc.exitcode} and no result",
        }
    row["elapsed_seconds"] = elapsed
    return row


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default="output/multi_direction_candidate_board.json")
    ap.add_argument("--output-dir", default="output/candidate_board_eval")
    ap.add_argument("--universe", default="csi1000")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default=date.today().isoformat())
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--delay", type=int, default=1)
    ap.add_argument("--per-direction", type=int, default=1)
    ap.add_argument("--skip-per-direction", type=int, default=0)
    ap.add_argument("--max-factors", type=int, default=0)
    ap.add_argument("--timeout-seconds", type=int, default=120)
    ap.add_argument("--include-flagged", action="store_true")
    ap.add_argument(
        "--fast-price-only",
        action="store_true",
        help="Skip fundamental/industry/Tushare merges for first-pass price-field mining.",
    )
    ap.add_argument(
        "--directions",
        default="",
        help="Comma-separated direction allowlist, e.g. value,quality_proxy,lowturn_value.",
    )
    args = ap.parse_args()

    board_path = Path(args.board)
    candidates = _load_candidates(
        board_path,
        args.per_direction,
        args.include_flagged,
        args.skip_per_direction,
    )
    if args.directions.strip():
        allowed = {item.strip() for item in args.directions.split(",") if item.strip()}
        candidates = [candidate for candidate in candidates if candidate.direction in allowed]
    if args.max_factors > 0:
        candidates = candidates[: args.max_factors]
    if not candidates:
        raise SystemExit("No candidates selected")

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.universe}_h{args.horizon}_{args.start}_{args.end}".replace("/", "-")
    jsonl_path = outdir / f"{stem}.jsonl"
    summary_path = outdir / f"{stem}_summary.json"

    rows: list[dict[str, Any]] = []
    for idx, candidate in enumerate(candidates, start=1):
        print(f"[{idx}/{len(candidates)}] {candidate.direction}:{candidate.name}", flush=True)
        row = _run_one(candidate, args)
        rows.append(row)
        _append_jsonl(jsonl_path, row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    ok_rows = [row for row in rows if row.get("status") == "ok"]
    ok_rows.sort(key=lambda row: float(row.get("score", -999.0)), reverse=True)
    summary = {
        "board": str(board_path),
        "universe": args.universe,
        "start": args.start,
        "end": args.end,
        "horizon": args.horizon,
        "delay": args.delay,
        "selected": len(candidates),
        "ok": len(ok_rows),
        "mock": sum(1 for row in rows if row.get("status") == "mock"),
        "timeout": sum(1 for row in rows if row.get("status") == "timeout"),
        "error": sum(1 for row in rows if row.get("status") == "error"),
        "jsonl_path": str(jsonl_path),
        "top": ok_rows[:10],
        "rows": rows,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary_path": str(summary_path), **{k: summary[k] for k in ("selected", "ok", "mock", "timeout", "error")}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
