from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# ── Standalone readers (no analysis_v2 import) ──────────────────


def _read_certificates(directory: pathlib.Path) -> dict:
    """Standalone certificate package reader.

    Reads the file-protocol output WITHOUT importing analysis_v2.
    This is the decoupling boundary: qsearch only reads JSON files,
    never analysis_v2's Python objects.
    """
    cert_path = directory / "certificates.json"
    report_path = directory / "batch_report.json"
    meta_path = directory / "package_info.json"

    certificates = []
    if cert_path.exists():
        with cert_path.open() as f:
            certificates = json.load(f)

    batch_report = {}
    if report_path.exists():
        with report_path.open() as f:
            batch_report = json.load(f)

    meta = {}
    if meta_path.exists():
        with meta_path.open() as f:
            meta = json.load(f)

    return {
        "batch_id": meta.get("batch_id", directory.name),
        "evaluated_at": meta.get("evaluated_at", ""),
        "certificates": certificates,
        "batch_report": batch_report,
        "metadata": meta.get("metadata", {}),
        "manifest": meta.get("manifest"),
    }


def _list_batches(eval_root: str) -> list[dict]:
    """Standalone batch lister — lists directories in incoming/processing/completed/failed."""
    root = pathlib.Path(eval_root)
    batches = []
    for status_dir in ["incoming", "processing", "completed", "failed"]:
        d = root / status_dir
        if not d.exists():
            continue
        for batch_dir in sorted(d.iterdir()):
            if not batch_dir.is_dir():
                continue
            state = {"batch_id": batch_dir.name, "status": status_dir, "error": None}
            state_file = batch_dir / ".state.json"
            if state_file.exists():
                with state_file.open() as f:
                    state.update(json.load(f))
            batches.append(state)
    return batches


# ── Export command ──────────────────────────────────────────────


def _cmd_export(args: argparse.Namespace) -> None:
    candidates = _load_candidates(args)

    if not candidates:
        logger.error("No candidates to export")
        sys.exit(1)

    if args.zoo_db:
        _enrich_from_zoo(candidates, args.zoo_db)

    manifest = {
        "batch_id": args.batch_id or f"qsearch_{len(candidates)}_{args.horizon}h",
        "source": "qsearch",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "universe": args.pool or "",
        "horizon": args.horizon,
        "n_candidates": len(candidates),
        "schema_version": "factor_eval_v1",
        "metadata": {
            "pool": args.pool or "",
            "cli_args": vars(args),
        },
    }

    import tempfile
    out_dir = pathlib.Path(args.output_dir or tempfile.mkdtemp(prefix="candidate_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    _write_package(manifest, candidates, out_dir)
    print(json.dumps({
        "batch_id": manifest["batch_id"],
        "n_candidates": len(candidates),
        "output_dir": str(out_dir),
        "manifest": manifest,
    }, indent=2))


# ── Import (certificate pull) command ───────────────────────────


def _cmd_import(args: argparse.Namespace) -> None:
    src = pathlib.Path(args.input_dir)
    if not src.exists():
        logger.error("Certificate package directory not found: %s", src)
        sys.exit(1)

    pkg = _read_certificates(src)
    report = pkg.get("batch_report", {})
    certs = pkg.get("certificates", [])

    print(json.dumps({
        "batch_id": pkg.get("batch_id", ""),
        "n_certificates": len(certs),
        "n_pass": report.get("n_pass", 0),
        "n_watch": report.get("n_watch", 0),
        "n_fail": report.get("n_fail", 0),
        "pass_rate": report.get("pass_rate", 0.0),
        "evaluated_at": pkg.get("evaluated_at", ""),
    }, indent=2))

    if args.detail:
        for c in certs:
            fid = c.get("factor_id", c.get("factor_name", "?"))
            status = c.get("status", "?")
            grade = c.get("grade", "?")
            score = c.get("final_score", 0.0)
            reasons = "; ".join(c.get("failure_reasons", []))
            print(f"  {fid:<30} {status:<6} {grade:<4} {score:5.1f}  {reasons}")

    if args.zoo_db:
        _update_zoo(args.zoo_db, certs)


# ── List batches command ────────────────────────────────────────


def _cmd_list(args: argparse.Namespace) -> None:
    batches = _list_batches(args.eval_root)
    if not batches:
        print("No batches found.")
        return
    for b in batches:
        print(f"{b.get('batch_id', '?'):<40} {b.get('status', '?'):<12} "
              f"{b.get('source', '?'):<12} {b.get('created_at', ''):<26} "
              f"{b.get('error', '') or ''}")


def _load_candidates(args: argparse.Namespace) -> list[dict]:
    if args.input:
        candidates = []
        with open(args.input) as f:
            raw = json.load(f)
        for item in raw if isinstance(raw, list) else raw.get("factors", raw.get("candidates", [])):
            if isinstance(item, dict):
                candidates.append(_normalize_candidate(item))
        return candidates
    if args.zoo_db:
        return _load_from_zoo(args)
    logger.error("Provide --input (JSON) or --zoo-db to load candidates")
    sys.exit(1)


def _normalize_candidate(item: dict) -> dict:
    return {
        "factor_id": item.get("factor_id", item.get("id", "")),
        "name": item.get("name", item.get("expression", item.get("factor_id", "factor"))[:64]),
        "expr": item.get("expression", item.get("expr", "")),
        "source": item.get("source", "qsearch"),
        "universe": item.get("universe", item.get("stock_pool", "")),
        "horizon": item.get("horizon", 5),
        "direction": item.get("direction", 1),
        "qsearch_metrics": {
            "ic_mean": item.get("ic_mean", item.get("metrics", {}).get("ic_mean", 0.0)),
            "ic_ir": item.get("ic_ir", item.get("metrics", {}).get("ic_ir", 0.0)),
            "sharpe": item.get("sharpe", item.get("metrics", {}).get("sharpe", 0.0)),
            "turnover": item.get("turnover", item.get("metrics", {}).get("turnover", 0.0)),
        },
        "metadata": {
            "zoo_grade": item.get("tier", item.get("grade", "")),
            "expression": item.get("expression", ""),
            "stock_pool": item.get("stock_pool", ""),
            "horizon": item.get("horizon", 5),
        },
    }


def _load_from_zoo(args: argparse.Namespace) -> list[dict]:
    from qsearch.engine.zoo import AlphaZoo
    zoo = AlphaZoo(db_path=args.zoo_db, readonly=True)
    candidates = []
    pool = args.pool or ""
    for entry in zoo:
        if pool and entry.stock_pool != pool:
            continue
        candidates.append({
            "factor_id": str(entry.id),
            "name": entry.expression[:64] if entry.expression else str(entry.id),
            "expression": entry.expression,
            "source": entry.source.value if hasattr(entry.source, "value") else str(entry.source),
            "stock_pool": entry.stock_pool,
            "horizon": entry.horizon,
            "direction": 1,
            "ic_mean": entry.metrics.get("ic_mean", 0.0),
            "ic_ir": entry.metrics.get("ic_ir", 0.0),
            "sharpe": entry.metrics.get("sharpe", 0.0),
            "turnover": entry.metrics.get("turnover", 0.3),
            "tier": "",
            "metrics": entry.metrics,
        })
    zoo.close()
    logger.info("Loaded %d candidates from zoo (pool=%s)", len(candidates), pool or "all")
    return [_normalize_candidate(c) for c in candidates]


def _enrich_from_zoo(candidates: list[dict], zoo_db: str) -> None:
    from qsearch.engine.zoo import AlphaZoo
    try:
        zoo = AlphaZoo(db_path=zoo_db, readonly=True)
        zoo_exprs = {}
        for entry in zoo:
            if entry.expression:
                zoo_exprs[entry.expression] = entry
        for c in candidates:
            expr = c.get("expr") or c.get("metadata", {}).get("expression", "")
            if expr in zoo_exprs:
                ze = zoo_exprs[expr]
                if not c.get("qsearch_metrics", {}).get("ic_mean"):
                    c.setdefault("qsearch_metrics", {})["ic_mean"] = ze.metrics.get("ic_mean", 0.0)
                    c["qsearch_metrics"]["ic_ir"] = ze.metrics.get("ic_ir", 0.0)
                    c["qsearch_metrics"]["sharpe"] = ze.metrics.get("sharpe", 0.0)
        zoo.close()
    except Exception as e:
        logger.warning("Failed to enrich from zoo: %s", e)


def _write_package(manifest: dict, candidates: list[dict], out_dir: pathlib.Path) -> None:
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (out_dir / "candidates.json").write_text(json.dumps(candidates, indent=2, default=str))

    # Write .state.json if writing into a known subdirectory of shared_factor_eval
    if out_dir.parent.name in ("incoming", "processing", "completed", "failed"):
        state = {
            "batch_id": manifest["batch_id"],
            "status": out_dir.parent.name,
            "created_at": manifest["created_at"],
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "source": manifest["source"],
            "error": None,
            "metadata": manifest.get("metadata", {}),
        }
        (out_dir / ".state.json").write_text(json.dumps(state, indent=2, default=str))

    factors_df = _build_factors_parquet(candidates)
    if factors_df is not None:
        parquet_path = out_dir / "factors.parquet"
        factors_df.to_parquet(parquet_path, index=False)
        logger.info("Wrote %d factor rows to %s", len(factors_df), parquet_path)

    logger.info("Wrote candidate package to %s (%d candidates)", out_dir, len(candidates))


def _build_factors_parquet(candidates: list[dict]) -> object:
    """Build long-format factor DataFrame from candidate metadata.

    Returns a pd.DataFrame with columns [trade_date, stock_code, factor_id, value]
    if the candidates contain factor value data, otherwise None.
    """
    rows = []
    for c in candidates:
        fid = c.get("factor_id", "?")
        name = c.get("name", fid)
        values = c.get("metadata", {}).get("factor_values")
        if values and isinstance(values, list):
            for row in values:
                if isinstance(row, dict):
                    rows.append({
                        "trade_date": row.get("date", ""),
                        "stock_code": row.get("stock", ""),
                        "factor_id": fid,
                        "value": row.get("value", 0.0),
                    })
        if not rows:
            dates = c.get("metadata", {}).get("dates")
            stocks = c.get("metadata", {}).get("stocks")
            vals = c.get("metadata", {}).get("values")
            if dates and stocks and vals:
                for ri, date in enumerate(dates):
                    for ci, stock in enumerate(stocks):
                        v = vals[ri][ci] if ri < len(vals) and ci < len(vals[ri]) else None
                        if v is not None:
                            rows.append({
                                "trade_date": date,
                                "stock_code": stock,
                                "factor_id": fid,
                                "value": v,
                            })
    if rows:
        import pandas as pd
        return pd.DataFrame(rows)
    return None


def _update_zoo(zoo_db: str, certificates: list[dict]) -> None:
    logger.info("Zoo update for %d certificates (stub - not yet implemented)", len(certificates))


def main():
    """Entry point for: qsearch eval-batch <export|import|list> [options]"""
    parser = argparse.ArgumentParser(prog="qsearch eval-batch", description="因子评估批次管理")
    sub = parser.add_subparsers(dest="command", required=True)

    ep = sub.add_parser("export", help="导出候选因子到评估目录")
    ep.add_argument("--input", type=str, help="候选因子JSON文件路径")
    ep.add_argument("--zoo-db", type=str, help="AlphaZoo数据库路径")
    ep.add_argument("--batch-id", type=str, default="", help="批次ID")
    ep.add_argument("--pool", type=str, default="", help="股票池筛选")
    ep.add_argument("--horizon", type=int, default=5, help="持有期")
    ep.add_argument("--output-dir", type=str, default="", help="候选包输出目录")
    ep.set_defaults(func=_cmd_export)

    ip = sub.add_parser("import", help="导入评估证书")
    ip.add_argument("input_dir", type=str, help="证书包目录路径")
    ip.add_argument("--zoo-db", type=str, help="更新AlphaZoo数据库（可选）")
    ip.add_argument("--detail", action="store_true", help="打印详细评估结果")
    ip.set_defaults(func=_cmd_import)

    ls = sub.add_parser("list", help="查看评估目录中所有批次状态")
    ls.add_argument("--eval-root", type=str, default="/tmp/factor_eval", help="评估目录根路径")
    ls.set_defaults(func=_cmd_list)

    args = parser.parse_args()
    args.func(args)


def export_eval_batch_main():
    """Entry for: qsearch export-eval-batch [options] (no subcommand layer)"""
    parser = argparse.ArgumentParser(prog="qsearch export-eval-batch", description="导出候选因子到评估目录")
    parser.add_argument("--input", type=str, help="候选因子JSON文件路径")
    parser.add_argument("--zoo-db", type=str, help="AlphaZoo数据库路径")
    parser.add_argument("--batch-id", type=str, default="", help="批次ID")
    parser.add_argument("--pool", type=str, default="", help="股票池筛选")
    parser.add_argument("--horizon", type=int, default=5, help="持有期")
    parser.add_argument("--output-dir", type=str, default="", help="候选包输出目录")
    args = parser.parse_args()
    _cmd_export(args)


def import_certificates_main():
    """Entry for: qsearch import-certificates <input_dir> [options] (no subcommand layer)"""
    parser = argparse.ArgumentParser(prog="qsearch import-certificates", description="导入评估证书")
    parser.add_argument("input_dir", type=str, help="证书包目录路径")
    parser.add_argument("--zoo-db", type=str, help="更新AlphaZoo数据库（可选）")
    parser.add_argument("--detail", action="store_true", help="打印详细评估结果")
    args = parser.parse_args()
    _cmd_import(args)


if __name__ == "__main__":
    main()
