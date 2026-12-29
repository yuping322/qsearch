"""One production contract for per-run and cumulative QSearch manifests."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from qsearch.core.regime import normalize_target_regimes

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


def seal_qsearch_manifest(manifest: dict[str, Any]) -> None:
    """The requested FC revision is a compatibility target, not the author of these panels."""
    from factor_evaluation.admission import compute_manifest_sha256

    manifest["factor_compute_role"] = "compatibility_target"
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)


def check_admission_evidence(name: str, entry: dict[str, Any]) -> None:
    """Cross-check the candidate against its original Gate 0 and FE or C1–C6 decision."""
    cert = entry.get("qsearch_certificate")
    audit = entry.get("qsearch_gate0")
    route = entry.get("route")
    if (
        not isinstance(cert, dict) or cert.get("factor_name") != name
        or cert.get("admitted") is not True or cert.get("route") != route
        or cert.get("causality_passed") is not True or cert.get("causality_audit") != audit
        or cert.get("qsearch_expression", "") != entry.get("qsearch_expression", "")
        or not isinstance(audit, dict) or audit.get("factor_name") != name
        or audit.get("passed") is not True or audit.get("status") != "PASS"
        or type(audit.get("n_checked_cells")) is not int or audit["n_checked_cells"] <= 0
        or type(audit.get("n_changed_cells")) is not int or audit["n_changed_cells"] != 0
        or not audit.get("cutoff_date")
    ):
        raise ValueError(f"Missing or inconsistent certificate or Gate 0 evidence for {name!r}")
    checks = cert.get("gates")
    if not isinstance(checks, list) or any(
        not isinstance(g, dict) or not isinstance(g.get("name"), str)
        or type(g.get("passed")) is not bool for g in checks
    ):
        raise ValueError(f"Invalid gate evidence for {name!r}")
    gates = {g["name"]: g["passed"] for g in checks}
    if len(gates) != len(checks):
        raise ValueError(f"Duplicate gates for {name!r}")
    if route == "CONDITIONAL_REGIME":
        targets = entry.get("target_regimes")
        required = {
            "C1_target_icir_oos", "C2_hac_interaction_tstat", "C3_episodes_and_loeo",
            "C4_off_regime_safety", "C5_lag5_stress", "C6_block_permutation_null",
        }
        if (
            gates.keys() != required or not all(gates.values())
            or cert.get("gate6_pass") is not True or entry.get("gate6_pass") is not True
            or not isinstance(targets, list) or list(normalize_target_regimes(targets)) != targets
            or entry.get("valid_regime") != "+".join(targets)
            or any(cert.get(key) != entry.get(key) for key in (
                "target_regimes", "valid_regime", "direction", "best_horizon", "regime_affinity",
                "conditional_icir_by_regime", "off_regime_floor_ic", "conditional_audit_meta",
            ))
        ):
            raise ValueError(f"Missing or inconsistent conditional target or C1-C6 evidence for {name!r}")
        return
    gate_name = "gate6_overlay_tradability" if route == "ENTRY_OVERLAY" else "gate6_long_only_tradability"
    if (
        gate_name not in gates or gates[gate_name] is not entry.get("gate6_pass")
        or (route in ("MAIN_POOL", "ENTRY_OVERLAY") and not gates[gate_name])
        or (route == "GATE_ONLY" and gates[gate_name])
        or type(cert.get("effective_direction")) is not int
        or cert.get("effective_direction") != entry.get("direction")
        or entry.get("target_regimes") or cert.get("target_regimes")
    ):
        raise ValueError(f"Missing or inconsistent Gate 6 evidence or direction for {name!r}")
    half_life = cert.get("half_life_days")
    if half_life is not None and half_life >= 1 and round(half_life) != entry.get("best_horizon"):
        raise ValueError(f"Reported horizon differs from factor-evaluation for {name!r}")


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
    if manifest.get("factor_compute_role") != "compatibility_target":
        raise ValueError("QSearch must identify factor-compute as a compatibility target")
    for name, entry in manifest["factors"].items():
        check_admission_evidence(name, entry)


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
    payload = {"schema_version": SCHEMA, **source, "factors": dict(sorted(factors.items()))}
    seal_qsearch_manifest(payload)
    check_release(payload)
    if output_path is not None:
        write_json_atomically(payload, output_path)
    return payload
