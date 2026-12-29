"""Cross-run state for :class:`~qsearch.routine.factor_monitor.FactorMonitor`.

A scheduled monitor should not redo work whose answer cannot have changed:

* If the lake has no newer trading day and the factor list is unchanged, skip the run.
* If only some factors are new (e.g. newly promoted mined factors), re-evaluate those
  and reuse the stored rows of the rest.
* Every run reports what *changed* versus the previous run (status flips, new/removed
  factors) so the weekly output is a delta, not a re-print of the same table.

State is one small JSON file (``fc_monitor_state.json``) in ``--state-dir`` that CI
persists with ``actions/cache``. Losing it only costs one full recompute.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

STATE_FILENAME = "fc_monitor_state.json"
STATE_VERSION = 2
_SHARD_DATE_RE = re.compile(r"(\d{4})[_-](\d{2})[_-](\d{2})")

_SEVERITY = {
    "ERROR": 4,
    "BROKEN": 4,
    "DEGRADING": 3,
    "OUT_OF_REGIME": 2,
    "HEALTHY": 1,
}


def latest_lake_date(data_root: str | Path | None) -> str | None:
    """Newest trading day present in a coarse Parquet lake, from shard file names only.

    Returns ``None`` when it cannot be determined cheaply (canonical qdata snapshot
    store, missing dir, unexpected layout). ``None`` always means "do not skip".
    """
    if not data_root:
        return None
    root = Path(data_root)
    shard_dir = root / "daily" / "stock_daily"
    if not shard_dir.is_dir():
        return None
    best: str | None = None
    for p in shard_dir.glob("*.parquet"):
        m = _SHARD_DATE_RE.search(p.stem)
        if m:
            day = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
            if best is None or day > best:
                best = day
    return best


def config_fingerprint(cfg: Any) -> str:
    """Hash of everything (except factors and data) that changes numeric results."""
    payload = {
        "horizon": cfg.horizon,
        "entry_shift": cfg.entry_shift,
        "groups": cfg.groups,
        "start_date": cfg.start_date,
        "end_date": cfg.end_date,
        "min_observations": cfg.min_observations,
        "min_dates": cfg.min_dates,
        "exclude_st": cfg.exclude_st,
        "min_listing_days": cfg.min_listing_days,
        "crowding_window": cfg.crowding_window,
        "crowding_step": cfg.crowding_step,
        "version": STATE_VERSION,
        "dry_run": cfg.dry_run,
        "seed": cfg.seed,
        "root": str(cfg.data_root or os.getenv("QDATA_ROOT", "")),
        "snapshot": os.getenv("QDATA_SNAPSHOT_ID"),
        "factor_compute_commit": os.getenv("QSEARCH_FACTOR_COMPUTE_COMMIT"),
        "factor_evaluation_commit": os.getenv("QSEARCH_FACTOR_EVALUATION_COMMIT"),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def factor_fingerprint(spec: Any, cfg_fp: str) -> str:
    payload = {
        "cfg": cfg_fp,
        "name": spec.name,
        "expression": getattr(spec, "expression", ""),
        "release_digest": getattr(spec, "release_digest", ""),
        "direction": spec.direction,
        "role": spec.role,
        "target_regimes": list(spec.target_regimes),
        "horizon": spec.horizon,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def load_state(state_dir: str | Path | None) -> dict[str, Any]:
    if not state_dir:
        return {}
    path = Path(state_dir) / STATE_FILENAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("version") != STATE_VERSION:
        return {}
    return data


def save_state(state_dir: str | Path, state: Mapping[str, Any]) -> Path:
    d = Path(state_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / STATE_FILENAME
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def plan_reuse(
    cfg: Any,
    state: Mapping[str, Any],
    market_date: str | None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Split factors into ``(reusable_rows_by_name, names_to_evaluate)``.

    Rows are reusable only if the lake's latest day equals the day the row was computed
    on *and* the factor+config fingerprint is unchanged. Unknown lake date → nothing reused.
    """
    cfg_fp = config_fingerprint(cfg)
    stored: Mapping[str, Any] = state.get("factors", {}) if state else {}
    reuse: dict[str, dict[str, Any]] = {}
    todo: list[str] = []
    for spec in cfg.factors:
        rec = stored.get(spec.name)
        if (
            market_date
            and rec
            and rec.get("market_date") == market_date
            and rec.get("fingerprint") == factor_fingerprint(spec, cfg_fp)
            and rec.get("row", {}).get("status") == "OK"
        ):
            reuse[spec.name] = dict(rec["row"])
        else:
            todo.append(spec.name)
    return reuse, todo


def _num(row: Mapping[str, Any], key: str) -> float:
    try:
        v = float(row.get(key, float("nan")))
    except (TypeError, ValueError):
        return float("nan")
    return v


def diff_tables(
    previous: Mapping[str, Mapping[str, Any]],
    table: pd.DataFrame,
    *,
    ic_move: float = 0.02,
) -> dict[str, list[dict[str, Any]]]:
    """Week-over-week changes between stored rows and the new table."""
    out: dict[str, list[dict[str, Any]]] = {
        "worsened": [],
        "improved": [],
        "new": [],
        "removed": [],
        "ic_moves": [],
    }
    current = {str(r["name"]): r for r in table.to_dict(orient="records")}
    for name, row in current.items():
        prev_row = (previous.get(name) or {}).get("row") if name in previous else None
        if not prev_row:
            out["new"].append({"name": name, "status": row.get("health_status")})
            continue
        old_s, new_s = str(prev_row.get("health_status")), str(row.get("health_status"))
        if old_s != new_s:
            bucket = "worsened" if _SEVERITY.get(new_s, 0) > _SEVERITY.get(old_s, 0) else "improved"
            out[bucket].append({"name": name, "from": old_s, "to": new_s})
        d6 = _num(row, "6m_ic") - _num(prev_row, "6m_ic")
        if d6 == d6 and abs(d6) >= ic_move:
            out["ic_moves"].append(
                {
                    "name": name,
                    "6m_ic_from": _num(prev_row, "6m_ic"),
                    "6m_ic_to": _num(row, "6m_ic"),
                }
            )
    for name in previous:
        if name not in current:
            out["removed"].append({"name": name})
    return out


def render_changes_markdown(
    changes: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    *,
    prev_market_date: str | None,
    market_date: str,
    n_reused: int,
    n_evaluated: int,
) -> str:
    lines = ["## 零、与上次对比", ""]
    if changes is None:
        lines += [
            f"- 首次运行（无历史状态）。本次评估 `{n_evaluated}` 个因子。",
            "",
        ]
        return "\n".join(lines)
    lines.append(
        f"- 上次数据日: `{prev_market_date}` → 本次: `{market_date}`；"
        f"重新评估 `{n_evaluated}` 个，复用 `{n_reused}` 个未变化因子。"
    )
    empty = True

    def _add(title: str, items: Sequence[Mapping[str, Any]], fmt: Any) -> None:
        nonlocal empty
        if items:
            empty = False
            lines.append(f"- **{title}**")
            lines.extend(f"  - {fmt(i)}" for i in items)

    _add("状态恶化", changes["worsened"], lambda i: f"`{i['name']}`: {i['from']} → **{i['to']}**")
    _add("状态改善", changes["improved"], lambda i: f"`{i['name']}`: {i['from']} → **{i['to']}**")
    _add("新纳入监控", changes["new"], lambda i: f"`{i['name']}`: {i['status']}")
    _add("移出监控", changes["removed"], lambda i: f"`{i['name']}`")
    _add(
        "近6月IC显著变动 (|Δ|≥0.02)",
        changes["ic_moves"],
        lambda i: f"`{i['name']}`: {i['6m_ic_from']:+.4f} → {i['6m_ic_to']:+.4f}",
    )
    if empty:
        lines.append("- 无状态变化，无显著 IC 变动。")
    lines.append("")
    return "\n".join(lines)


def build_new_state(
    cfg: Any,
    summary: Mapping[str, Any],
    table: pd.DataFrame,
    market_date: str,
) -> dict[str, Any]:
    cfg_fp = config_fingerprint(cfg)
    specs = {s.name: s for s in cfg.factors}
    factors: dict[str, Any] = {}
    for rec in summary.get("factors", []):
        spec = specs.get(str(rec.get("name")))
        if spec is None:
            continue
        factors[spec.name] = {
            "fingerprint": factor_fingerprint(spec, cfg_fp),
            "market_date": market_date,
            "row": rec,
        }
    return {
        "version": STATE_VERSION,
        "market_date": market_date,
        "generated_at": summary.get("generated_at"),
        "factors": factors,
    }


def would_skip(cfg: Any, *, state_dir: str | Path | None, lake_date: str | None) -> bool:
    """True when every configured factor is already up to date for ``lake_date``."""
    if not state_dir or not lake_date or not cfg.factors:
        return False
    state = load_state(state_dir)
    _, todo = plan_reuse(cfg, state, lake_date)
    return not todo and set(state.get("factors", {})) == {spec.name for spec in cfg.factors}


def run_monitor_with_state(
    cfg: Any,
    *,
    state_dir: str | Path | None,
    force: bool = False,
) -> tuple[Any | None, dict[str, Any]]:
    """Run ``FactorMonitor`` honouring cross-run state.

    Returns ``(result_or_None, info)``; ``result`` is ``None`` when skipped.
    """
    from qsearch.routine.factor_monitor import FactorMonitor

    info: dict[str, Any] = {"skipped": False, "reused": 0, "evaluated": len(cfg.factors)}
    if not state_dir:
        return FactorMonitor(cfg).run(), info

    state = {} if force else load_state(state_dir)
    market_date = None
    if not force:
        from qsearch.routine.factor_monitor import _resolve_data_root

        try:
            root: Path | None = _resolve_data_root(cfg.data_root)
        except Exception:
            root = None
        market_date = latest_lake_date(root)
    reuse, todo = plan_reuse(cfg, state, market_date)
    info.update(reused=len(reuse), evaluated=len(todo), lake_date=market_date)

    # A release can expire or be withdrawn without another trading day.
    # Emit the delta and rewrite the cache even when all surviving rows are reusable.
    if cfg.factors and not todo and set(state.get("factors", {})) == {spec.name for spec in cfg.factors}:
        info["skipped"] = True
        info["reason"] = f"lake latest day {market_date} unchanged and all factors up to date"
        return None, info

    run_cfg = replace(cfg, reuse_rows=reuse)
    result = FactorMonitor(run_cfg).run()
    latest = str(result.summary["latest_market_date"])
    prev = (state or {}).get("factors", {})
    changes = diff_tables(prev, result.table) if state else None
    md = render_changes_markdown(
        changes,
        prev_market_date=(state or {}).get("market_date"),
        market_date=latest,
        n_reused=len(reuse),
        n_evaluated=len(todo),
    )
    report = result.report_path.read_text(encoding="utf-8")
    marker = "## 一、"
    report = report.replace(marker, md + "\n" + marker, 1) if marker in report else report + "\n" + md
    result.report_path.write_text(report, encoding="utf-8")
    (result.run_dir / "factor_monitor_changes.json").write_text(
        json.dumps(changes, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    # A successful run on an unknown lake date still stores state, but with the lake
    # date it actually evaluated, so the next run can compare.
    save_state(state_dir, build_new_state(cfg, result.summary, result.table, latest))
    info["changes"] = changes
    return result, info


__all__ = [
    "STATE_FILENAME",
    "build_new_state",
    "config_fingerprint",
    "diff_tables",
    "factor_fingerprint",
    "latest_lake_date",
    "load_state",
    "plan_reuse",
    "render_changes_markdown",
    "run_monitor_with_state",
    "save_state",
    "would_skip",
]
