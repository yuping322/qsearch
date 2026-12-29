"""One production contract for per-run and cumulative QSearch manifests."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

SCHEMA = "factor_manifest/1.1"
PREVIEW_SCHEMA = "qsearch_research_preview/1.0"


def release_source(
    factor_compute_commit: str = "",
    factor_evaluation_commit: str = "",
    generated_at: str | None = None,
) -> dict[str, str]:
    """Require full revision pins, supplied explicitly or by the locked deployment."""
    source = {}
    for key, value in (
        ("factor_compute_commit", factor_compute_commit),
        ("factor_evaluation_commit", factor_evaluation_commit),
    ):
        env = f"QSEARCH_{key.upper()}"
        if value == "":
            value = os.environ.get(env, "")
        if not isinstance(value, str) or not re.fullmatch("[0-9a-fA-F]{40}", value) or int(value, 16) == 0:
            raise ValueError(f"{key} or {env} must identify a full, nonzero 40-character Git commit")
        source[key] = value.lower()
    if generated_at is None:
        generated_at = datetime.now(timezone.utc).isoformat()
    try:
        if not isinstance(generated_at, str) or "T" not in generated_at:
            raise ValueError
        timestamp = datetime.fromisoformat(generated_at.removesuffix("Z") + ("+00:00" if generated_at.endswith("Z") else ""))
        if timestamp.utcoffset() is None:
            raise ValueError
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("generated_at must be an ISO 8601 timestamp with timezone") from exc
    return {**source, "generated_at": generated_at}


def check_release(manifest: dict[str, Any]) -> None:
    from factor_evaluation.admission import validate_factor_manifest

    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA:
        raise ValueError("Only a QSearch factor_manifest/1.1 release can enter the cumulative ledger")
    errors = validate_factor_manifest(manifest, require_sha256=True)
    if errors:
        raise ValueError("Invalid release: " + "; ".join(errors))
    # Never resolve absent fields in an older record from the current environment.
    for key in ("factor_compute_commit", "factor_evaluation_commit", "generated_at"):
        if not manifest.get(key):
            raise ValueError(f"Missing release provenance: {key}")
    release_source(manifest["factor_compute_commit"], manifest["factor_evaluation_commit"], manifest["generated_at"])
    for name, entry in manifest["factors"].items():
        audit = entry.get("qsearch_gate0", {})
        if (
            not isinstance(audit, dict) or audit.get("factor_name") != name
            or audit.get("passed") is not True
            or audit.get("status") != "PASS"
            or type(audit.get("n_checked_cells")) is not int
            or audit["n_checked_cells"] <= 0
            or audit.get("n_changed_cells") != 0
        ):
            raise ValueError(f"Missing Gate 0 evidence for {name!r}")


def write_json_atomically(payload: dict[str, Any], path: str | Path) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False, mode="w", encoding="utf-8") as tmp:
        try:
            tmp.write(text)
            tmp.close()
            os.replace(tmp.name, target)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def publish(
    factors: dict[str, Any],
    source: dict[str, str],
    output_path: str | Path | None,
) -> dict[str, Any]:
    from factor_evaluation.admission import compute_manifest_sha256

    payload = {"schema_version": SCHEMA, **source, "factors": dict(sorted(factors.items()))}
    payload["manifest_sha256"] = compute_manifest_sha256(payload)
    check_release(payload)
    if output_path is not None:
        write_json_atomically(payload, output_path)
    return payload
