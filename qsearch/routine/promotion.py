"""Promote mined factors into the effectiveness monitor.

The mining routine (``MiningRoutine`` + ``ResearchMemory``) accumulates every admitted
factor in ``state/cumulative_factor_manifest.json`` (``factor_manifest/1.1``). The monitor
reads that file so a newly admitted factor is tracked from the next scheduled run on,
with no manual step.

Only expressions the monitor can actually evaluate are promoted: it has OHLCV panels
(``open/high/low/close/volume/amount`` + derived ``returns/vwap/adv20``) and nothing else.
Expressions that reference other fields (e.g. free-float turnover, margin balances) are
skipped, not reported as perpetual errors.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from qsearch.engine.manifest import check_release

logger = logging.getLogger(__name__)


def load_promoted_specs(path: str | Path | None, *, max_factors: int = 40) -> tuple[Any, ...]:
    """Admitted manifest factors as monitor specs (at most ``max_factors``, in file order)."""
    from qsearch.routine.factor_monitor import RepresentativeFactorSpec
    from qsearch.routine.lake_market import expression_supported

    if not path:
        return ()
    p = Path(path)
    if not p.is_file():
        return ()
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Manifest root must be an object")
        check_release(payload)
        for key in ("factor_compute_commit", "factor_evaluation_commit"):
            pin = os.getenv(f"QSEARCH_{key.upper()}")
            if pin and payload[key].lower() != pin.lower():
                raise ValueError(f"Manifest {key} does not match the deployed revision")
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("[promotion] rejecting manifest %s: %s", p, exc)
        return ()
    factors = payload.get("factors", {}) if isinstance(payload, dict) else {}
    specs: list[Any] = []
    for name, entry in factors.items():
        if len(specs) >= max_factors:
            break
        if entry["route"] not in ("MAIN_POOL", "CONDITIONAL_REGIME") or not entry["gate6_pass"]:
            continue
        expr = str(entry.get("qsearch_expression") or "").strip()
        if not expr:
            continue
        if not expression_supported(expr):
            logger.info("[promotion] skip %s: uses fields outside monitor OHLCV panels", name)
            continue
        regimes = tuple(entry.get("target_regimes") or ())
        horizon = entry.get("best_horizon")
        specs.append(
            RepresentativeFactorSpec(
                name=str(name),
                release_digest=payload["manifest_sha256"],
                label=expr[:60],
                family="mined",
                role="conditional" if regimes else "unconditional",
                direction=-1 if int(entry.get("direction", 1)) < 0 else 1,
                target_regimes=regimes,
                horizon=int(horizon) if horizon else None,
                expression=expr,
            )
        )
    return tuple(specs)


__all__ = ["load_promoted_specs"]
