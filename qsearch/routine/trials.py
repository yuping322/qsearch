"""Research window and attempt accounting. No inference about unrecorded history."""

from __future__ import annotations

import pandas as pd


def split_windows(frame, sessions, horizon):
    dates = pd.to_datetime(frame.trade_date, errors="raise").dt.normalize()
    if dates.isna().any():
        raise ValueError("missing trade date")
    ordered = dates.drop_duplicates().sort_values()
    if sessions:
        gap = horizon + 1
        if sessions <= gap or len(ordered) - sessions - gap <= gap:
            raise ValueError("insufficient history for disjoint windows")
        search = frame.loc[dates < ordered.iloc[-sessions - gap]].copy()
        audit = frame.loc[dates >= ordered.iloc[-sessions]].copy()
    else:
        gap = 0
        search = audit = frame

    def bounds(x):
        days = pd.to_datetime(x.trade_date)
        return dict(first=str(days.min().date()), last=str(days.max().date()), sessions=int(days.nunique()))

    return (
        search,
        audit,
        dict(
            search=bounds(search),
            evaluation=bounds(audit),
            gap_sessions=gap,
            evidence="chronological_split" if sessions else "shared_window",
            independent_lockbox_verified=False,
        ),
    )


def record_batch(profile, direction, attempts, generated, selected, seed):
    expressions = set(attempts).union(generated, selected.values())
    return dict(
        profile=profile,
        direction=direction,
        seed=seed,
        ga_attempts=len(attempts),
        ga_unique=len(set(attempts)),
        generated=generated,
        attempted=attempts,
        total_trials=len(expressions),
        submitted=selected,
        discarded=sorted(expressions - set(selected.values())),
    )


def attempt_event(run_id: str, index: int, batch: dict) -> dict:
    """Count repeated searches, not the same expression copied between pipeline stages."""
    import hashlib
    import json
    from collections import Counter

    def fingerprint(value):
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    counts = Counter(batch.get("attempted", [])) | Counter(batch.get("generated", [])) | Counter(batch["submitted"].values())
    evidence = {k: batch.get(k) for k in ("profile", "direction", "seed", "attempted", "generated", "submitted")}
    body = {
        "schema": "research-event/v2",
        "source": "qsearch",
        "round_id": run_id,
        "trial_id": f"batch-{index:04d}",
        "attempts": max(1, batch["total_trials"], sum(counts.values())),
        "evidence_sha256": fingerprint(evidence),
    }
    return {**body, "event_id": fingerprint(body)}
