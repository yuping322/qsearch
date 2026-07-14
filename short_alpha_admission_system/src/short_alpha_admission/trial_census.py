from __future__ import annotations

import pandas as pd


def trial_census(cards, signal_frames: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Expose the multiple-testing evidence boundary without inventing DSR/PBO values.

    The four migrated cards currently declare a missing trial census. The framework
    records that fact explicitly so downstream review cannot mistake one selected
    backtest for an independently tested result.

    When ``signal_frames`` is provided, also record per-signal detail for
    ongoing calibration: strategy_id, version, signal_date, stock_code,
    target_weight, alpha_tag.

    Parameters
    ----------
    cards : list[StrategyCard]
        Strategy cards loaded from the strategy_cards directory.
    signal_frames : dict[str, pd.DataFrame], optional
        Mapping of strategy_id to its raw signal DataFrame. Used to record
        per-signal census detail.
    """
    rows = []
    signal_rows = []
    for card in cards:
        evidence = card.raw.get("evidence", {})
        rows.append({
            "strategy_id": card.strategy_id,
            "strategy_version": card.version,
            "experiment_family": evidence.get("experiment_family"),
            "final_experiment_id": evidence.get("final_experiment_id"),
            "trial_census_status": evidence.get("trial_census_status", "missing"),
            "tested_variants": evidence.get("tested_variants"),
            "selection_count": evidence.get("selection_count"),
            "dsr_status": "UNAVAILABLE",
            "pbo_status": "UNAVAILABLE",
            "fdr_status": "UNAVAILABLE",
            "reason": "trial census is required before multiple-testing corrections",
        })
        if signal_frames is not None and card.strategy_id in signal_frames:
            sig = signal_frames[card.strategy_id]
            for _, row in sig.iterrows():
                signal_rows.append({
                    "strategy_id": card.strategy_id,
                    "strategy_version": card.version,
                    "signal_date": row.get("signal_date", pd.NA),
                    "stock_code": row.get("stock_code", pd.NA),
                    "target_weight": row.get("target_weight", 0.0),
                    "alpha_tag": row.get("alpha_tag", ""),
                    "beta_tag": row.get("beta_tag", ""),
                    "defect_tags": row.get("defect_tags", ""),
                    "boost_factor": row.get("boost_factor", 1.0),
                })

    census = pd.DataFrame(rows)
    if signal_rows:
        detail = pd.DataFrame(signal_rows)
        return census, detail
    return census
