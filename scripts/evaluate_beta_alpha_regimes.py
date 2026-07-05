#!/usr/bin/env python3
"""Evaluate beta->alpha regime gating on cached factor data.

This script focuses on the question the user actually cares about:

    beta first selects the market state / tradable subset,
    alpha only needs to work when the gate says the environment is favorable.

Compared with the simple score-sum proxy, this one:
- separates gate and alpha
- measures alpha performance inside gate quantiles
- reports the "trade only when gate is strong" behavior

The output is intentionally compact and reproducible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
PLAN_JSON = OUTPUT_DIR / "beta_alpha_next_experiments_plan.json"
FACTOR_DIR_DEFAULT = PROJECT_ROOT.parent / "analysis_v2" / "data_cache" / "factors"
MARKET_DIR_DEFAULT = PROJECT_ROOT.parent / "analysis_v2" / "data_cache" / "market_data" / "daily" / "stock_daily"


def _load_plan() -> list[dict]:
    return json.loads(PLAN_JSON.read_text(encoding="utf-8"))["experiments"]


def _load_panel(factor_dir: Path, cols: list[str]) -> pd.DataFrame:
    pieces = []
    for pq in sorted(factor_dir.rglob("factors.parquet")):
        try:
            df = pd.read_parquet(pq, columns=["date", "symbol", *cols])
        except Exception:
            continue
        keep = [c for c in cols if c in df.columns]
        if not keep:
            continue
        pieces.append(df[["date", "symbol", *keep]].copy())
    if not pieces:
        raise RuntimeError("No factor parquet rows loaded")
    panel = pd.concat(pieces, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.drop_duplicates(subset=["date", "symbol"], keep="last")
    return panel.set_index(["date", "symbol"]).sort_index()


def _load_close(market_dir: Path) -> pd.Series:
    pieces = []
    for d in sorted(market_dir.glob("date=*")):
        ds = d.name.replace("date=", "")
        pq = d / "data.parquet"
        if not pq.exists():
            continue
        try:
            df = pd.read_parquet(pq, columns=["symbol", "close"])
        except Exception:
            continue
        if df.empty:
            continue
        df["date"] = pd.to_datetime(ds)
        pieces.append(df)
    if not pieces:
        raise RuntimeError("No market close rows loaded")
    df = pd.concat(pieces, ignore_index=True)
    df = df.dropna(subset=["close"]).drop_duplicates(subset=["date", "symbol"], keep="last")
    return df.set_index(["date", "symbol"])["close"].sort_index()


def _forward_return(close: pd.Series, horizon: int) -> pd.Series:
    df = close.rename("close").reset_index().sort_values(["symbol", "date"])
    df["fwd_ret"] = df.groupby("symbol")["close"].shift(-horizon) / df["close"] - 1
    return df.set_index(["date", "symbol"])["fwd_ret"].sort_index()


def _zscore_by_date(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = panel[cols].copy()
    for c in cols:
        out[c] = out[c].groupby(level="date").transform(lambda x: (x - x.mean()) / (x.std() + 1e-12))
    return out.replace([np.inf, -np.inf], np.nan)


def _daily_ls(score: pd.Series, fwd: pd.Series, top_pct: float) -> dict:
    panel = pd.DataFrame({"score": score, "fwd": fwd}).dropna()
    spreads = []
    ic_list = []
    for dt, grp in panel.groupby(level="date"):
        if len(grp) < 30:
            continue
        q = grp["score"].rank(method="first", pct=True)
        top = grp["fwd"][q >= 1 - top_pct].mean()
        bot = grp["fwd"][q <= top_pct].mean()
        spread = top - bot
        spreads.append(spread)
        ic = grp["score"].rank().corr(grp["fwd"].rank())
        if pd.notna(ic):
            ic_list.append(ic)
    arr = np.asarray(spreads, dtype=float)
    if len(arr) == 0:
        return {"n_days": 0, "mean_excess": 0.0, "sharpe": 0.0, "win_rate": 0.0, "ic_mean": 0.0}
    return {
        "n_days": int(len(arr)),
        "mean_excess": float(arr.mean()),
        "sharpe": float(arr.mean() / (arr.std() + 1e-12) * np.sqrt(252)),
        "win_rate": float((arr > 0).mean()),
        "ic_mean": float(np.mean(ic_list)) if ic_list else 0.0,
    }


def _day_gate_score(panel: pd.DataFrame, gate_cols: list[str]) -> pd.Series:
    if not gate_cols:
        return pd.Series(0.0, index=panel.index)
    z = _zscore_by_date(panel, gate_cols)
    return z.mean(axis=1).rename("gate_score")


def _alpha_score(panel: pd.DataFrame, alpha_cols: list[str]) -> pd.Series:
    if not alpha_cols:
        return pd.Series(0.0, index=panel.index)
    z = _zscore_by_date(panel, alpha_cols)
    return z.mean(axis=1).rename("alpha_score")


def _gate_day_quantiles(day_gate: pd.Series, q: float = 0.2) -> pd.Series:
    day_gate = day_gate.dropna()
    if day_gate.empty:
        return day_gate
    ranks = day_gate.rank(method="first", pct=True)
    labels = pd.Series(index=day_gate.index, dtype="object")
    labels[ranks >= 1 - q] = "top"
    labels[ranks <= q] = "bottom"
    labels[(ranks > q) & (ranks < 1 - q)] = "middle"
    return labels


def _evaluate_exp(panel: pd.DataFrame, exp: dict, horizon: int, top_pct: float, gate_q: float) -> dict:
    gate_cols = exp.get("gate", [])
    alpha_cols = exp.get("alpha", [])
    gate_score = _day_gate_score(panel, gate_cols)
    alpha_score = _alpha_score(panel, alpha_cols)
    fwd = panel[f"fwd_{horizon}"]

    # Whole-sample alpha result.
    alpha_all = _daily_ls(alpha_score, fwd, top_pct=top_pct)

    # Gate-split alpha result.
    day_gate = gate_score.groupby(level="date").mean()
    day_bucket = _gate_day_quantiles(day_gate, q=gate_q)

    bucket_rows = []
    for bucket in ["top", "middle", "bottom"]:
        bucket_dates = day_bucket[day_bucket == bucket].index
        mask = panel.index.get_level_values("date").isin(bucket_dates)
        bucket_stats = _daily_ls(alpha_score[mask], fwd[mask], top_pct=top_pct)
        bucket_stats["bucket"] = bucket
        bucket_rows.append(bucket_stats)

    # Trade only when gate is top.
    top_dates = day_bucket[day_bucket == "top"].index
    top_mask = panel.index.get_level_values("date").isin(top_dates)
    top_only = _daily_ls(alpha_score[top_mask], fwd[top_mask], top_pct=top_pct)

    return {
        "exp_id": exp["exp_id"],
        "purpose": exp.get("purpose", ""),
        "gate": gate_cols,
        "alpha": alpha_cols,
        "top_pct": top_pct,
        "horizon": horizon,
        "alpha_all": alpha_all,
        "gate_bucket": {
            "top": next(x for x in bucket_rows if x["bucket"] == "top"),
            "middle": next(x for x in bucket_rows if x["bucket"] == "middle"),
            "bottom": next(x for x in bucket_rows if x["bucket"] == "bottom"),
            "top_only": top_only,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate beta->alpha regime gating.")
    ap.add_argument("--factor-dir", default=str(FACTOR_DIR_DEFAULT))
    ap.add_argument("--market-dir", default=str(MARKET_DIR_DEFAULT))
    ap.add_argument("--out", default=str(OUTPUT_DIR / "beta_alpha_regime_results.json"))
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--top-pct", type=float, default=0.2)
    ap.add_argument("--gate-quantile", type=float, default=0.2)
    args = ap.parse_args()

    plan = _load_plan()
    cols = sorted({c for e in plan for c in (e.get("gate", []) + e.get("alpha", []))})
    factor_dir = Path(args.factor_dir)
    market_dir = Path(args.market_dir)

    panel = _load_panel(factor_dir, cols)
    close = _load_close(market_dir)
    panel = panel.join(_forward_return(close, args.horizon).rename(f"fwd_{args.horizon}"), how="inner")
    panel = panel.dropna(subset=[f"fwd_{args.horizon}"])

    results = [_evaluate_exp(panel, exp, args.horizon, args.top_pct, args.gate_quantile) for exp in plan]

    out = Path(args.out)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    for item in results:
        a = item["alpha_all"]
        top = item["gate_bucket"]["top"]
        bot = item["gate_bucket"]["bottom"]
        print(
            f"{item['exp_id']}: all_sharpe={a['sharpe']:.3f}, "
            f"top_gate_sharpe={top['sharpe']:.3f}, bottom_gate_sharpe={bot['sharpe']:.3f}, "
            f"top_only_sharpe={item['gate_bucket']['top_only']['sharpe']:.3f}"
        )

    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
