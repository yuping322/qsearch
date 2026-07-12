#!/usr/bin/env python3
"""Compare structured moneyflow repair against E5c gate buckets.

Research-only. Builds:
- E5c day buckets from analysis_v2 factor cache
- daily long-short returns for moneyflow repair variants on qsearch data
- bucket-level complementarity tables
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qsearch.data.provider import DataProvider
from qsearch.engine.evaluator import Evaluator


PLAN_JSON = ROOT / "output" / "beta_alpha_next_experiments_plan.json"
FACTOR_DIR_DEFAULT = ROOT.parent / "analysis_v2" / "data_cache" / "factors"
MARKET_DIR_DEFAULT = ROOT.parent / "analysis_v2" / "data_cache" / "market_data" / "daily" / "stock_daily"


FLOW_FORMULAS = {
    "flow_stable_value_turn": (
        "rank(zscore(net_mf_vol) + zscore(negate(pb)) "
        "+ zscore(negate(ts_corr(close, volume, 20))) "
        "+ zscore(negate(ts_std(returns, 20))) "
        "+ zscore(negate(turnover_rate_f)) + zscore(negate(circ_mv)))"
    ),
    "structure_stable_value_turn": (
        "rank(zscore(negate(pb)) + zscore(negate(ts_corr(close, volume, 20))) "
        "+ zscore(negate(ts_std(returns, 20))) "
        "+ zscore(negate(turnover_rate_f)) + zscore(negate(circ_mv)))"
    ),
    "flow_netmf_tech": "rank(zscore(net_mf_vol) + zscore(-ts_corr(close, volume, 20)))",
    "flow_calm_flow_turn": (
        "rank(zscore(net_mf_vol) + zscore(negate(ts_std(returns, 60))) "
        "+ zscore(negate(abs(close / vwap - 1))) "
        "+ zscore(negate(turnover_rate_f)) + zscore(negate(circ_mv)))"
    ),
}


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
        if keep:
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
        pq = d / "data.parquet"
        if not pq.exists():
            continue
        try:
            df = pd.read_parquet(pq, columns=["symbol", "close"])
        except Exception:
            continue
        if df.empty:
            continue
        df["date"] = pd.to_datetime(d.name.replace("date=", ""))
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


def _daily_ls(score: pd.Series, fwd: pd.Series, top_pct: float, date_level: str) -> pd.DataFrame:
    panel = pd.DataFrame({"score": score, "fwd": fwd}).dropna()
    rows = []
    for dt, grp in panel.groupby(level=date_level, sort=False):
        if len(grp) < 30:
            continue
        q = grp["score"].rank(method="first", pct=True)
        top = grp["fwd"][q >= 1 - top_pct].mean()
        bot = grp["fwd"][q <= top_pct].mean()
        ic = grp["score"].rank().corr(grp["fwd"].rank())
        rows.append({"date": pd.Timestamp(dt), "ls_ret": float(top - bot), "ic": float(ic) if pd.notna(ic) else np.nan, "n": len(grp)})
    return pd.DataFrame(rows)


def _summary(x: pd.Series) -> dict:
    x = x.dropna().astype(float)
    if x.empty:
        return {"n_days": 0, "mean": np.nan, "sharpe": np.nan, "win_rate": np.nan, "max_drawdown": np.nan}
    arr = x.to_numpy()
    cum = np.cumprod(1 + arr)
    dd = cum / np.maximum.accumulate(cum) - 1
    return {
        "n_days": int(len(arr)),
        "mean": float(arr.mean()),
        "sharpe": float(arr.mean() / (arr.std() + 1e-12) * np.sqrt(252)),
        "win_rate": float((arr > 0).mean()),
        "max_drawdown": float(dd.min()) if len(dd) else 0.0,
    }


def _e5c_daily(factor_dir: Path, market_dir: Path, horizon: int, top_pct: float, gate_q: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    exp = next(e for e in _load_plan() if e["exp_id"] == "E5c")
    cols = sorted(set(exp["gate"] + exp["alpha"]))
    panel = _load_panel(factor_dir, cols)
    close = _load_close(market_dir)
    panel = panel.join(_forward_return(close, horizon).rename("fwd"), how="inner").dropna(subset=["fwd"])

    gate_z = _zscore_by_date(panel, exp["gate"])
    alpha_z = _zscore_by_date(panel, exp["alpha"])
    gate_score = gate_z.mean(axis=1)
    alpha_score = alpha_z.mean(axis=1)

    day_gate = gate_score.groupby(level="date").mean().dropna()
    ranks = day_gate.rank(method="first", pct=True)
    buckets = pd.Series(index=day_gate.index, dtype="object", name="e5c_bucket")
    buckets[ranks >= 1 - gate_q] = "top"
    buckets[ranks <= gate_q] = "bottom"
    buckets[(ranks > gate_q) & (ranks < 1 - gate_q)] = "middle"

    e5c_ls = _daily_ls(alpha_score, panel["fwd"], top_pct, "date")
    e5c_ls = e5c_ls.merge(buckets.rename_axis("date").reset_index(), on="date", how="left")
    return buckets.rename_axis("date").reset_index(), e5c_ls


def _flow_daily(universe: str, start: str, end: str, horizon: int, delay: int, top_pct: float) -> pd.DataFrame:
    ev = Evaluator(
        data_provider=DataProvider(),
        universe=universe,
        start_date=start,
        end_date=end,
        horizon=horizon,
        delay=delay,
        use_mock_fallback=False,
    )
    ev._ensure_data_loaded(horizon)
    parser = ev._make_parse_wrapper()
    parts = []
    for name, formula in FLOW_FORMULAS.items():
        fv = parser(formula, ev._price_df).replace([np.inf, -np.inf], np.nan)
        daily = _daily_ls(fv, ev._forward_returns, top_pct, "trade_date")
        daily["factor"] = name
        parts.append(daily)
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="csi1000")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2026-07-03")
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--delay", type=int, default=1)
    ap.add_argument("--top-pct", type=float, default=0.2)
    ap.add_argument("--gate-quantile", type=float, default=0.2)
    ap.add_argument("--factor-dir", default=str(FACTOR_DIR_DEFAULT))
    ap.add_argument("--market-dir", default=str(MARKET_DIR_DEFAULT))
    ap.add_argument("--output-dir", default="output/moneyflow_e5c_complement")
    args = ap.parse_args()

    outdir = ROOT / args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)

    buckets, e5c_ls = _e5c_daily(Path(args.factor_dir), Path(args.market_dir), args.horizon, args.top_pct, args.gate_quantile)
    flow_ls = _flow_daily(args.universe, args.start, args.end, args.horizon, args.delay, args.top_pct)
    joined = flow_ls.merge(buckets, on="date", how="inner")

    rows = []
    for factor, fg in joined.groupby("factor"):
        for bucket in ["top", "middle", "bottom"]:
            bg = fg[fg["e5c_bucket"] == bucket]
            s = _summary(bg["ls_ret"])
            rows.append({"factor": factor, "e5c_bucket": bucket, **s})
        s = _summary(fg["ls_ret"])
        rows.append({"factor": factor, "e5c_bucket": "all_overlap", **s})

    e5c_rows = []
    for bucket in ["top", "middle", "bottom"]:
        bg = e5c_ls[e5c_ls["e5c_bucket"] == bucket]
        e5c_rows.append({"strategy": "E5c_alpha", "e5c_bucket": bucket, **_summary(bg["ls_ret"])})
    e5c_rows.append({"strategy": "E5c_alpha", "e5c_bucket": "all", **_summary(e5c_ls["ls_ret"])})

    summary = pd.DataFrame(rows)
    e5c_summary = pd.DataFrame(e5c_rows)

    # Correlation on overlapping daily returns.
    pivot = joined.pivot_table(index="date", columns="factor", values="ls_ret", aggfunc="mean")
    e5c_daily = e5c_ls.set_index("date")["ls_ret"].rename("E5c_alpha")
    corr = pivot.join(e5c_daily, how="inner").corr()

    joined.to_csv(outdir / "moneyflow_e5c_daily_joined.csv", index=False)
    summary.to_csv(outdir / "moneyflow_by_e5c_bucket.csv", index=False)
    e5c_summary.to_csv(outdir / "e5c_bucket_summary.csv", index=False)
    corr.to_csv(outdir / "moneyflow_e5c_daily_corr.csv")

    lines = [
        "# Moneyflow vs E5c Complement Report",
        "",
        f"- universe: `{args.universe}`",
        f"- period: `{args.start}` to `{args.end}`",
        f"- horizon: `{args.horizon}`",
        f"- delay: `{args.delay}`",
        f"- top_pct: `{args.top_pct}`",
        "",
        "## E5c Bucket Summary",
        "",
        e5c_summary.to_markdown(index=False),
        "",
        "## Moneyflow By E5c Bucket",
        "",
        summary.to_markdown(index=False),
        "",
        "## Daily Return Correlation",
        "",
        corr.round(4).to_markdown(),
    ]
    (outdir / "moneyflow_e5c_complement_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"wrote {outdir / 'moneyflow_e5c_complement_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
