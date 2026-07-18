from __future__ import annotations

import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .config import PeriodSpec
from .review import strategy_board
from .review_health import health_check_board
from .review_lhb import lhb_diagnosis_board
from .review_gate import activation_gate_board


def _manifest(path: Path) -> dict[str, Any]:
    file = path / "manifest.json"
    if not file.exists():
        raise FileNotFoundError(f"manifest.json is missing: {path}")
    return json.loads(file.read_text(encoding="utf-8"))


def _periods(manifest: dict[str, Any]) -> PeriodSpec:
    raw = manifest.get("periods", {}) or {}
    return PeriodSpec(**{
        key: tuple(value) for key, value in raw.items()
        if key in {"research", "validation", "lockbox"}
    })


def _read_run(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    manifest = _manifest(path)
    daily_path = path / "all_strategy_daily_pnl.parquet"
    execution_path = path / "all_execution_board.parquet"
    holdings_path = path / "portfolio_holdings.parquet"
    legacy_reference = False
    if not daily_path.exists():
        daily_candidates = sorted(path.glob("**/daily_strategy_pnl.parquet"))
        if len(daily_candidates) == 1:
            daily_path = daily_candidates[0]
            legacy_reference = True
    if not execution_path.exists():
        execution_candidates = sorted(path.glob("**/execution_board.parquet"))
        if len(execution_candidates) == 1:
            execution_path = execution_candidates[0]
    if not holdings_path.exists():
        holding_candidates = sorted(path.glob("**/holdings.parquet"))
        if len(holding_candidates) == 1:
            holdings_path = holding_candidates[0]
    if not daily_path.exists():
        raise FileNotFoundError(f"all_strategy_daily_pnl.parquet is missing: {path}")
    daily = pd.read_parquet(daily_path)
    executions = pd.read_parquet(execution_path) if execution_path.exists() else pd.DataFrame()
    holdings = pd.read_parquet(holdings_path) if holdings_path.exists() else pd.DataFrame()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    if "scenario_id" not in daily:
        entry_model = "legacy"
        if not executions.empty and "entry_model" in executions:
            values = executions["entry_model"].dropna().astype(str).unique()
            if len(values) == 1:
                entry_model = values[0]
        daily["scenario_id"] = f"legacy_{entry_model}"
    if not executions.empty:
        if "scenario_id" not in executions:
            executions["scenario_id"] = daily["scenario_id"].iloc[0]
        for column in ("signal_date", "entry_date", "trade_date"):
            if column in executions:
                executions[column] = pd.to_datetime(executions[column])
    if not holdings.empty and "trade_date" in holdings:
        holdings["trade_date"] = pd.to_datetime(holdings["trade_date"])
    daily["source_run_id"] = str(manifest.get("run_id", path.name))
    manifest["source_quality"] = "legacy_reference" if legacy_reference else manifest.get("source_quality", "current_run")
    manifest.setdefault("primary_scenario", str(daily["scenario_id"].iloc[0]))
    if not executions.empty:
        executions["source_run_id"] = str(manifest.get("run_id", path.name))
    if not holdings.empty:
        holdings["source_run_id"] = str(manifest.get("run_id", path.name))
    return daily, executions, holdings, manifest


def _deduplicate(frame: pd.DataFrame, keys: list[str], value_columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if frame.empty:
        return frame, pd.DataFrame()
    frame = frame.sort_values("source_run_id").copy()
    conflicts = []
    duplicate_rows = frame[frame.duplicated(keys, keep=False)]
    for key, group in duplicate_rows.groupby(keys, dropna=False, sort=False):
        for column in value_columns:
            if column not in group:
                continue
            values = pd.to_numeric(group[column], errors="coerce").dropna().round(12).unique()
            if len(values) > 1:
                row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
                row.update({"field": column, "values": ",".join(map(str, values)), "source_runs": ",".join(group.source_run_id.astype(str).unique())})
                conflicts.append(row)
    return frame.drop_duplicates(keys, keep="last"), pd.DataFrame(conflicts)


def build_longitudinal_review(run_dirs: list[Path], output_dir: Path, paper_dir: Path | None = None) -> Path:
    if not run_dirs:
        raise ValueError("at least one run directory is required")
    runs = [path.expanduser().resolve() for path in run_dirs]
    daily_parts, execution_parts, holding_parts, manifests = [], [], [], []
    for path in runs:
        daily, executions, holdings, manifest = _read_run(path)
        daily_parts.append(daily)
        if not executions.empty:
            execution_parts.append(executions)
        if not holdings.empty:
            holding_parts.append(holdings)
        manifests.append(manifest)
    daily = pd.concat(daily_parts, ignore_index=True)
    executions = pd.concat(execution_parts, ignore_index=True) if execution_parts else pd.DataFrame()
    holdings = pd.concat(holding_parts, ignore_index=True) if holding_parts else pd.DataFrame()
    daily, daily_conflicts = _deduplicate(
        daily, ["strategy_id", "strategy_version", "scenario_id", "trade_date"],
        ["net_return", "gross_return", "capital_usage", "active_positions"],
    )
    if not executions.empty and {"strategy_id", "signal_date", "stock_code", "scenario_id"}.issubset(executions.columns):
        executions, execution_conflicts = _deduplicate(
            executions, ["strategy_id", "signal_date", "stock_code", "scenario_id"],
            ["entry_price", "fill_ratio", "can_enter"],
        )
    else:
        execution_conflicts = pd.DataFrame()
    periods = _periods(manifests[0])
    regime_parts = []
    activation_parts = []
    for path in runs:
        file = path / "regime_history.parquet"
        if file.exists():
            regime = pd.read_parquet(file)
            regime["trade_date"] = pd.to_datetime(regime["trade_date"])
            regime_parts.append(regime)
        activation_file = path / "activation_plan_daily.csv"
        if activation_file.exists():
            activation = pd.read_csv(activation_file)
            activation_parts.append(activation)
    regime = pd.concat(regime_parts, ignore_index=True).drop_duplicates("trade_date", keep="last") if regime_parts else pd.DataFrame()
    primary = daily[daily["scenario_id"].eq(manifests[0].get("primary_scenario", daily["scenario_id"].iloc[0]))].copy()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(output_dir / "longitudinal_daily.parquet", index=False)
    if not executions.empty:
        executions.to_parquet(output_dir / "longitudinal_executions.parquet", index=False)
    if not holdings.empty:
        holdings.to_parquet(output_dir / "longitudinal_holdings.parquet", index=False)
    health = health_check_board(primary, executions=executions, regime_history=regime, periods=periods)
    health.to_csv(output_dir / "review_health_check_board.csv", index=False)
    lhb = lhb_diagnosis_board(executions, primary)
    lhb.to_csv(output_dir / "review_lhb_diagnosis.csv", index=False)
    activation = pd.concat(activation_parts, ignore_index=True) if activation_parts else pd.DataFrame()
    gate = activation_gate_board(primary, activation, periods=periods)
    gate.to_csv(output_dir / "review_activation_gate_board.csv", index=False)
    strategy_board(primary).to_csv(output_dir / "review_longitudinal_strategy_board.csv", index=False)
    coverage = []
    for (sid, ver), group in primary.groupby(["strategy_id", "strategy_version"], dropna=False):
        labels = {str(periods.label(value)) for value in group["trade_date"]}
        coverage.append({"strategy_id": sid, "strategy_version": ver,
                         "date_min": str(group.trade_date.min().date()), "date_max": str(group.trade_date.max().date()),
                         "n_days": len(group), "research": "research" in labels,
                         "validation": "validation" in labels, "lockbox": "lockbox" in labels,
                         "evidence_status": "ok" if {"research", "validation", "lockbox"}.issubset(labels) else "incomplete_history"})
    pd.DataFrame(coverage).to_csv(output_dir / "longitudinal_coverage_board.csv", index=False)
    conflicts = pd.concat([daily_conflicts, execution_conflicts], ignore_index=True) if not daily_conflicts.empty or not execution_conflicts.empty else pd.DataFrame()
    conflicts.to_csv(output_dir / "longitudinal_conflicts.csv", index=False)
    source_rows = []
    for path, manifest in zip(runs, manifests):
        source_rows.append({"run_id": manifest.get("run_id", path.name), "path": str(path),
                            "manifest_sha256": hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest(),
                            "start": manifest.get("start"), "end": manifest.get("end"),
                            "market_data_snapshot_sha256": manifest.get("market_data", {}).get("snapshot_sha256"),
                            "source_quality": manifest.get("source_quality", "current_run")})
    pd.DataFrame(source_rows).to_csv(output_dir / "longitudinal_sources.csv", index=False)
    paper_summary = None
    if paper_dir:
        paper_path = paper_dir / "paper_daily_pnl.parquet"
        if paper_path.exists():
            paper = pd.read_parquet(paper_path)
            paper["trade_date"] = pd.to_datetime(paper["trade_date"])
            paper_summary = {"path": str(paper_dir.resolve()), "rows": int(len(paper)),
                             "date_min": str(paper["trade_date"].min().date()) if "trade_date" in paper else None,
                             "date_max": str(paper["trade_date"].max().date()) if "trade_date" in paper else None}
            paper.to_parquet(output_dir / "paper_daily_pnl.parquet", index=False)
            if {"strategy_id", "trade_date", "net_return"}.issubset(paper.columns):
                backtest = primary[["strategy_id", "trade_date", "net_return"]].rename(columns={"net_return": "backtest_net_return"})
                comparison = paper.merge(backtest, on=["strategy_id", "trade_date"], how="inner")
                if comparison.empty:
                    pd.DataFrame([{"status": "no_overlapping_dates", "paper_date_min": paper["trade_date"].min().date(),
                                    "paper_date_max": paper["trade_date"].max().date(), "backtest_date_max": primary["trade_date"].max().date()}]).to_csv(
                        output_dir / "paper_vs_backtest_comparison.csv", index=False
                    )
                else:
                    comparison["return_difference"] = comparison["net_return"] - comparison["backtest_net_return"]
                    comparison.to_csv(output_dir / "paper_vs_backtest_comparison.csv", index=False)
    payload = {
        "schema_version": "longitudinal_review/1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_run_ids": [item.get("run_id", path.name) for path, item in zip(runs, manifests)],
        "source_quality": [item.get("source_quality", "current_run") for item in manifests],
        "primary_scenario": manifests[0].get("primary_scenario"),
        "date_min": str(primary.trade_date.min().date()) if not primary.empty else None,
        "date_max": str(primary.trade_date.max().date()) if not primary.empty else None,
        "daily_conflict_count": int(len(daily_conflicts)),
        "execution_conflict_count": int(len(execution_conflicts)),
        "paper": paper_summary,
        "artifacts": {},
    }
    for file in output_dir.iterdir():
        if file.is_file() and file.name != "manifest.json":
            payload["artifacts"][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    (output_dir / "manifest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    _write_html(output_dir, payload, pd.DataFrame(coverage), health, lhb, gate)
    return output_dir


def _html_table(frame: pd.DataFrame, limit: int = 120) -> str:
    if frame.empty:
        return "<p>暂无数据</p>"
    view = frame.head(limit).copy()
    head = "".join(f"<th>{html.escape(str(col))}</th>" for col in view.columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>" for row in view.itertuples(index=False, name=None))
    return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _write_html(output_dir: Path, payload: dict[str, Any], coverage: pd.DataFrame,
                health: pd.DataFrame, lhb: pd.DataFrame, gate: pd.DataFrame) -> None:
    title = f"长期评估：{payload['source_run_ids'][0]}"
    summary = (
        f"<div class=\"summary\"><b>日期</b> {payload.get('date_min')} 至 {payload.get('date_max')} "
        f"<b>来源</b> {html.escape(', '.join(payload.get('source_run_ids', [])))} "
        f"<b>冲突</b> daily={payload.get('daily_conflict_count')} / execution={payload.get('execution_conflict_count')}</div>"
    )
    sections = [
        ("覆盖与证据状态", coverage),
        ("策略健康检查", health),
        ("启停策略的样本外审查", gate),
        ("LHB 亏损诊断", lhb),
    ]
    content = "".join(f"<section><h2>{name}</h2>{_html_table(frame)}</section>" for name, frame in sections)
    document = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>body{{font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#17242b;background:#f6f8f8;margin:0}}main{{max-width:1440px;margin:auto;padding:24px}}h1{{margin:0 0 8px}}h2{{font-size:18px;margin:28px 0 8px}}.summary{{background:#fff;border:1px solid #d9e2e5;padding:12px;word-spacing:6px}}.table{{overflow:auto;max-height:520px;background:#fff;border:1px solid #d9e2e5}}table{{border-collapse:collapse;width:100%;font-size:12px}}th{{position:sticky;top:0;background:#eef4f5;color:#52656c;text-align:left}}th,td{{padding:7px 9px;border-bottom:1px solid #e8eeee;white-space:nowrap}}tbody tr:hover{{background:#f5fbfb}}.note{{color:#65747b;font-size:12px}}</style><main><h1>{html.escape(title)}</h1><div class="note">只读汇总，不修改任何源 run；小样本状态必须结合 n_days 解读。</div>{summary}{content}</main></html>'''
    (output_dir / "longitudinal_report.html").write_text(document, encoding="utf-8")
