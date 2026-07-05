"""Evaluate the beta+alpha proxy experiments on cached factor data.

This is a first-pass proxy evaluator:
- uses the real factor cache under analysis_v2/data_cache/factors
- computes a D3 forward return from close prices
- combines gate/alpha columns into a simple cross-sectional score
- reports long-short top/bottom 20% performance per experiment

The point is not final model fidelity. The point is to produce an
observable first cut that can be iterated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
FACTOR_DIR_DEFAULT = PROJECT_ROOT.parent / "analysis_v2" / "data_cache" / "factors"
MARKET_DIR_DEFAULT = PROJECT_ROOT.parent / "analysis_v2" / "data_cache" / "market_data" / "daily" / "stock_daily"
PLAN_JSON = OUTPUT_DIR / "beta_alpha_next_experiments_plan.json"


def _load_plan() -> dict:
    return json.loads(PLAN_JSON.read_text(encoding="utf-8"))


def _load_factor_panel(factor_dir: Path, cols: list[str]) -> pd.DataFrame:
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
    panel = panel.set_index(["date", "symbol"]).sort_index()
    return panel


def _load_close_panel(market_dir: Path, start: str | None = None, end: str | None = None) -> pd.Series:
    pieces = []
    for d in sorted(market_dir.glob("date=*")):
        ds = d.name.replace("date=", "")
        if start and ds < start:
            continue
        if end and ds > end:
            continue
        pq = d / "data.parquet"
        if not pq.exists():
            continue
        try:
            df = pd.read_parquet(pq, columns=["symbol", "close"])
        except Exception:
            continue
        if df.empty or "symbol" not in df.columns or "close" not in df.columns:
            continue
        df["date"] = pd.to_datetime(ds)
        pieces.append(df)
    if not pieces:
        raise RuntimeError("No market close rows loaded")
    df = pd.concat(pieces, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    s = df.dropna(subset=["close"]).drop_duplicates(subset=["date", "symbol"], keep="last")
    return s.set_index(["date", "symbol"])["close"].sort_index()


def _forward_return(close: pd.Series, horizon: int = 3) -> pd.Series:
    df = close.rename("close").reset_index()
    df = df.sort_values(["symbol", "date"])
    fwd = df.groupby("symbol")["close"].shift(-horizon) / df["close"] - 1
    df["fwd_ret"] = fwd.replace([np.inf, -np.inf], np.nan)
    return df.set_index(["date", "symbol"])["fwd_ret"].sort_index()


def _zscore_by_date(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = panel[cols].copy()
    for c in cols:
        grp = out[c].groupby(level="date")
        out[c] = grp.transform(lambda x: (x - x.mean()) / (x.std() + 1e-12))
        out[c] = out[c].replace([np.inf, -np.inf], np.nan)
    return out


def _experiment_score(panel: pd.DataFrame, gate: list[str], alpha: list[str]) -> pd.Series:
    cols = [c for c in gate + alpha if c in panel.columns]
    z = _zscore_by_date(panel, cols)
    gate_cols = [c for c in gate if c in z.columns]
    alpha_cols = [c for c in alpha if c in z.columns]
    gate_score = z[gate_cols].mean(axis=1) if gate_cols else 0.0
    alpha_score = z[alpha_cols].mean(axis=1) if alpha_cols else 0.0
    if isinstance(gate_score, float):
        return alpha_score
    return (alpha_score + gate_score).rename("score")


def _daily_ls_stats(score: pd.Series, fwd_ret: pd.Series, top_pct: float = 0.2) -> dict:
    panel = pd.DataFrame({"score": score, "fwd_ret": fwd_ret}).dropna()
    daily = []
    ic_list = []
    cover_list = []
    for dt, grp in panel.groupby(level="date"):
        if len(grp) < 30:
            continue
        s = grp["score"]
        r = grp["fwd_ret"]
        q = s.rank(method="first", pct=True)
        top = r[q >= 1 - top_pct].mean()
        bot = r[q <= top_pct].mean()
        spread = top - bot
        daily.append(spread)
        ic = s.rank().corr(r.rank())
        if pd.notna(ic):
            ic_list.append(ic)
        cover_list.append(len(grp))
    arr = np.array(daily, dtype=float)
    if len(arr) == 0:
        return {
            "n_days": 0,
            "mean_excess": 0.0,
            "sharpe": 0.0,
            "win_rate": 0.0,
            "ic_mean": 0.0,
            "coverage": 0.0,
        }
    return {
        "n_days": int(len(arr)),
        "mean_excess": float(arr.mean()),
        "sharpe": float(arr.mean() / (arr.std() + 1e-12) * np.sqrt(252)),
        "win_rate": float((arr > 0).mean()),
        "ic_mean": float(np.mean(ic_list)) if ic_list else 0.0,
        "coverage": float(np.mean(cover_list)) if cover_list else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate beta+alpha proxy experiments")
    parser.add_argument("--factor-dir", default=str(FACTOR_DIR_DEFAULT))
    parser.add_argument("--market-dir", default=str(MARKET_DIR_DEFAULT))
    parser.add_argument("--out", default=str(OUTPUT_DIR / "beta_alpha_proxy_results.json"))
    args = parser.parse_args()

    plan = _load_plan()["experiments"]
    all_cols = sorted({c for e in plan for c in (e["gate"] + e["alpha"])})
    factor_dir = Path(args.factor_dir)
    market_dir = Path(args.market_dir)

    panel = _load_factor_panel(factor_dir, all_cols)
    close = _load_close_panel(market_dir)
    fwd3 = _forward_return(close, horizon=3)
    panel = panel.join(fwd3.rename("fwd3"), how="inner")
    panel = panel.dropna(subset=["fwd3"])

    results = []
    for exp in plan:
        score = _experiment_score(panel, exp["gate"], exp["alpha"])
        stats = _daily_ls_stats(score, panel["fwd3"])
        stats.update({
            "exp_id": exp["exp_id"],
            "gate": exp["gate"],
            "alpha": exp["alpha"],
            "abstract_gate": exp.get("abstract_gate", []),
            "abstract_alpha": exp.get("abstract_alpha", []),
            "purpose": exp.get("purpose", ""),
        })
        results.append(stats)
        print(f"{exp['exp_id']}: sharpe={stats['sharpe']:.3f}, ic={stats['ic_mean']:.4f}, mean_excess={stats['mean_excess']:.5f}, coverage={stats['coverage']:.1f}")

    out = Path(args.out)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
