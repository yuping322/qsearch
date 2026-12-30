"""Unattended QSearch v2 MiningRoutine orchestrator (DeepSeek + GA + FE / alpha-governor).

Pipeline stages:
1. Load PIT market data from ``qdata`` (+ optional pre-``qdata`` staging alt-data overlay).
   When ``dry_run=False``, missing ``QDATA_ROOT`` fails closed.
2. Compute strictly causal 4-axis A-share regime series (``RISK_ON`` / ``NEUTRAL`` / ``RISK_OFF`` / ``STRESS``).
3. Build per-run ``DynamicFieldCatalog`` (base SSOT + verified staging alt fields).
4. For each configured mining profile (``unconditional`` and each ``conditional_regime`` bucket):
   - Generate candidate seeds via DeepSeek (budget-capped by ``llm_budget_calls``).
   - Evolve & score candidates via ``GASearch`` with mode-appropriate fitness.
5. Run hard Gate 0 causality audit + ``factor-evaluation`` (unconditional) and
   ``alpha-governor`` C1-C6 (conditional) admission.
6. Export immutable run artifacts under ``output_dir/<run_id>/``:
   - ``factor_manifest.json`` (``factor_manifest/1.1``)
   - ``routine_summary.json``
   - ``routine_report.md``
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qsearch.core.mining_mode import (
    MiningProfile,
    conditional_regime_profile,
    unconditional_profile,
)
from qsearch.core.regime import RegimeAxisConfig, compute_causal_regime_series
from qsearch.data import DataProvider, DynamicFieldCatalog, StagingDataProvider
from qsearch.engine.alt_data_screener import AltDataSourceSpec, AltFactorTransform
from qsearch.engine.fe_admission_bridge import (
    FEAdmissionConfig,
    QSearchAdmissionReport,
    WidePITPanel,
    admitted_entries,
    export_factor_manifest_v1_1,
    long_to_wide_panel,
    run_conditional_admission,
    run_fe_batch_admission,
)
from qsearch.engine.ga.search import GASearch
from qsearch.engine.llm.client import DeepSeekClient
from qsearch.engine.manifest import PREVIEW_SCHEMA, release_source, write_json_atomically
from qsearch.routine.config import MiningRoutineConfig
from qsearch.routine.memory import DirectionRecord, ResearchMemory
from qsearch.routine.trials import attempt_event, record_batch, split_windows

logger = logging.getLogger(__name__)


def _generate_synthetic_dry_run_market(
    *,
    n_dates: int = 180,
    n_stocks: int = 24,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministic synthetic OHLCV panel strictly for CI/dry-run smoke verification."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    syms = [f"{i:06d}.SZ" for i in range(1, n_stocks + 1)]
    rows: list[dict[str, Any]] = []
    for s_idx, sym in enumerate(syms):
        px = 12.0 + s_idx * 1.2
        for d_idx, dt in enumerate(dates):
            drift = 0.002 if (d_idx // 30) % 2 == 0 else -0.002
            vol = 0.030 if (d_idx // 30) % 3 == 2 else 0.014
            ret = float(rng.normal(drift, vol))
            px = max(1.0, px * (1.0 + ret))
            vol_sh = float(200_000 + s_idx * 15_000 + rng.integers(0, 10_000))
            amt = px * vol_sh
            rows.append(
                {
                    "trade_date": dt,
                    "stock_code": sym,
                    "open": px * 0.998,
                    "high": px * 1.015,
                    "low": px * 0.985,
                    "close": px,
                    "volume": vol_sh,
                    "amount": amt,
                    "returns": ret,
                    "vwap": px,
                    "adv20": amt,
                }
            )
    return pd.DataFrame(rows).sort_values(["stock_code", "trade_date"]).reset_index(drop=True)


def _load_alt_specs_from_json(path: str | Path) -> tuple[AltDataSourceSpec, ...]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    datasets = raw.get("datasets", []) if isinstance(raw, dict) else raw
    specs: list[AltDataSourceSpec] = []
    for ds in datasets:
        factors = tuple(
            AltFactorTransform(
                name=str(f["name"]),
                value_col=str(f["value_col"]),
                op=f.get("op", "raw"),
                window=int(f.get("window", 1)),
                direction=1 if int(f.get("direction", 1)) >= 0 else -1,
                min_periods=f.get("min_periods"),
            )
            for f in ds.get("factors", [])
        )
        specs.append(
            AltDataSourceSpec(
                name=str(ds["name"]),
                parquet_paths=tuple(str(p) for p in ds["parquet_paths"]),
                date_col=ds.get("date_col"),
                symbol_col=ds.get("symbol_col"),
                available_ts_col=ds.get("available_ts_col"),
                release_timing=ds.get("release_timing", "after_close"),
                agg_rules=dict(ds.get("agg_rules", {})),
                ffill_limit=int(ds.get("ffill_limit", 0)),
                fill_missing_with_zero=bool(ds.get("fill_missing_with_zero", False)),
                filter_expr=ds.get("filter_expr"),
                factors=factors,
            )
        )
    return tuple(specs)


def _mock_llm_candidates(profile: MiningProfile, catalog: DynamicFieldCatalog, n: int) -> list[dict[str, Any]]:
    """Deterministic zero-cost candidate generator for dry-run/CI tests."""
    pool = catalog.ordered_fields(max_fields=20)
    col_a = "close" if "close" in pool else pool[0]
    col_b = "volume" if "volume" in pool else col_a
    seeds = [
        f"rank(-ts_delta({col_a}, 5))",
        f"rank(ts_mean({col_a}, 5) / ts_mean({col_a}, 20) - 1)",
        f"-ts_zscore({col_b}, 10)",
        f"rank(ts_corr({col_a}, {col_b}, 10))",
    ]
    if catalog.staging_fields:
        stg = sorted(catalog.staging_fields)[0]
        seeds.insert(0, f"rank({stg})")
    return [
        {
            "name": f"mock_{profile.mode}_{i + 1}",
            "expression": expr,
            "hypothesis": f"Deterministic mock seed for {profile.profile_id()}",
            "direction": 1,
            "target_regimes": list(profile.target_regimes),
            "family": "mock",
        }
        for i, expr in enumerate(seeds[:n])
    ]


@dataclass
class MiningRoutineResult:
    """Artifacts and metrics returned by a single MiningRoutine execution."""

    run_id: str
    run_dir: Path
    manifest_path: Path
    summary_path: Path
    report_path: Path
    manifest_payload: dict[str, Any]
    summary: dict[str, Any]
    unconditional_report: QSearchAdmissionReport | None = None
    conditional_report: QSearchAdmissionReport | None = None
    promotion_proposal: dict[str, Any] = field(default_factory=dict)


class MiningRoutine:
    """Unattended scheduled factor discovery & admission runner."""

    def __init__(self, config: MiningRoutineConfig) -> None:
        self.cfg = config

    def _build_llm_client(self) -> DeepSeekClient | None:
        if self.cfg.dry_run or self.cfg.llm_provider == "none" or self.cfg.llm_budget_calls <= 0:
            return None
        if self.cfg.llm_provider == "mock":
            return None
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is required when llm_provider='deepseek' and dry_run=False."
            )
        return DeepSeekClient(
            model=self.cfg.llm_model,
            api_key=api_key,
            max_calls=self.cfg.llm_budget_calls,
        )

    def _load_data(
        self,
        market_df: pd.DataFrame | None,
    ) -> tuple[pd.DataFrame, DynamicFieldCatalog, dict[str, Any], dict[str, Any], bool]:
        overlay_specs = (
            _load_alt_specs_from_json(self.cfg.alt_overlay_config)
            if self.cfg.alt_overlay_config
            else ()
        )
        used_synthetic = False

        if market_df is not None:
            base_df = market_df.copy()
        else:
            qdata_root = None if self.cfg.dry_run else self.cfg.qdata_root or os.environ.get("QDATA_ROOT", "").strip() or None
            if not qdata_root:
                if not self.cfg.dry_run:
                    raise RuntimeError(
                        "QDATA_ROOT is not configured. Set QDATA_ROOT or pass --qdata-root (or use --dry-run)."
                    )
                logger.info("[MiningRoutine] Using deterministic synthetic data in dry_run mode.")
                base_df = _generate_synthetic_dry_run_market(seed=self.cfg.seed)
                used_synthetic = True
            else:
                provider = DataProvider(qdata_root=qdata_root)
                base_df = provider.load_price_data(
                    universe=self.cfg.universe,
                    start_date=self.cfg.start_date,
                    end_date=self.cfg.end_date,
                    pit_filter=False,
                )

        if overlay_specs:
            staging = StagingDataProvider(overlay_sources=overlay_specs, strict=False)
            merged_df, catalog, overlay_report = staging.load_with_overlay(base_df=base_df)
            _, proposal = staging.screen_before_mining(base_df)
            return merged_df, catalog, overlay_report.to_dict(), proposal, used_synthetic

        catalog = DynamicFieldCatalog.from_base_and_staging()
        return base_df, catalog, {"statuses": [], "added_columns": [], "rejected_datasets": []}, {}, used_synthetic

    def _build_profiles(self) -> list[MiningProfile]:
        profiles: list[MiningProfile] = []
        for mode in self.cfg.modes:
            if mode == "unconditional":
                profiles.append(unconditional_profile(primary_horizon=self.cfg.horizon, horizons=(self.cfg.horizon,)))
            elif mode == "conditional_regime":
                buckets = self.cfg.target_regimes or (("RISK_OFF", "STRESS"),)
                for b in buckets:
                    profiles.append(
                        conditional_regime_profile(
                            b,
                            primary_horizon=self.cfg.horizon,
                            horizons=(self.cfg.horizon,),
                        )
                    )
        return profiles

    def _has_llm_budget(self, llm_client: DeepSeekClient | None) -> bool:
        if llm_client is None:
            return False
        if llm_client.max_calls is None:
            return True
        return llm_client.total_calls < llm_client.max_calls

    def _mine_profile(
        self,
        profile: MiningProfile,
        df: pd.DataFrame,
        catalog: DynamicFieldCatalog,
        regime_labels: pd.Series,
        llm_client: DeepSeekClient | None,
        *,
        memory: ResearchMemory | None = None,
        direction: DirectionRecord | None = None,
        seed_offset: int = 0,
    ) -> tuple[dict[str, str], int, dict[str, Any]]:
        """Return ``({candidate_name: expression}, skipped_duplicates, trial_record)`` for one profile."""
        focus_dir = ""
        existing_summary = ""
        avoid_summary = ""
        if memory is not None:
            focus_dir, existing_summary, avoid_summary = memory.build_prompt_context(
                profile.mode, profile.target_regimes, direction
            )

        raw_cands: list[dict[str, Any]] = []
        if self._has_llm_budget(llm_client):
            try:
                assert llm_client is not None
                raw_cands = llm_client.generate_candidates_for_profile(
                    profile,
                    allowed_fields=catalog.ordered_fields(max_fields=100),
                    existing_summary=existing_summary,
                    focus_direction=focus_dir,
                    avoid_summary=avoid_summary,
                    n=self.cfg.llm_candidates_per_mode,
                )
            except Exception as exc:
                logger.warning("[MiningRoutine] LLM generation failed for %s: %s", profile.profile_id(), exc)
        elif self.cfg.llm_provider == "mock" or (self.cfg.dry_run and self.cfg.llm_provider != "none"):
            raw_cands = _mock_llm_candidates(profile, catalog, self.cfg.llm_candidates_per_mode)

        seed_exprs = [c["expression"] for c in raw_cands if c.get("expression")]
        if direction is not None and direction.best_expression and direction.best_expression not in seed_exprs:
            seed_exprs.append(direction.best_expression)
        base_factors = [c for c in ("close", "open", "high", "low", "volume", "amount", "returns", "vwap") if c in df.columns]
        base_factors.extend(sorted(catalog.staging_fields)[:8])

        ga = GASearch(
            base_factors=base_factors or ["close", "volume"],
            population_size=max(self.cfg.ga_population, len(seed_exprs) + 2),
            n_generations=self.cfg.ga_generations,
            seed_expressions=seed_exprs,
            random_state=self.cfg.seed + seed_offset,
            mining_profile=profile,
            regime_series=regime_labels if profile.is_conditional else None,
            extra_fields=catalog.staging_fields or None,
        )
        ga_res = ga.run(df, holding_period=self.cfg.horizon, verbose=False)

        collected: dict[str, str] = {}
        seen_exprs: set[str] = set()
        skipped_dups = 0
        dir_tag = f"{direction.direction_id}_" if direction is not None else ""
        prefix = profile.profile_id().replace(":", "_").replace("+", "_")

        def _try_add(name: str, expr: str) -> None:
            nonlocal skipped_dups
            if not expr or expr in seen_exprs:
                return
            if memory is not None and memory.has_tried(expr, profile.mode, profile.target_regimes):
                skipped_dups += 1
                return
            seen_exprs.add(expr)
            # Candidate names repeat across iterations, especially ga_best.
            suffix = hashlib.sha256(expr.encode()).hexdigest()[:12]
            collected[f"{name}_{suffix}"] = expr

        for idx, cand in enumerate(raw_cands):
            _try_add(f"{prefix}_{dir_tag}{cand['name']}_{idx + 1}", cand["expression"])
        if ga_res.best.expression:
            _try_add(f"{prefix}_{dir_tag}ga_best", ga_res.best.expression)
        for idx, p_ind in enumerate(ga_res.passed[:5]):
            _try_add(f"{prefix}_{dir_tag}ga_pass_{idx + 1}", p_ind.expression)
        return collected, skipped_dups, record_batch(
            profile.profile_id(), direction.direction_id if direction else None,
            ga.evaluation_attempts, [c["expression"] for c in raw_cands if c.get("expression")],
            collected, self.cfg.seed + seed_offset,
        )

    @staticmethod
    def _build_outcomes_from_report(
        exprs: dict[str, str],
        report: QSearchAdmissionReport | None,
        manifest_factors: dict[str, Any],
        *,
        is_conditional: bool,
    ) -> list[dict[str, Any]]:
        outcomes: list[dict[str, Any]] = []
        certs = report.certificates if report is not None else {}
        for name, expr in exprs.items():
            cert = certs.get(name, {})
            gates = cert.get("gates") or []
            failed_gates = [str(g.get("name", "")) for g in gates if not g.get("passed", False)]
            admitted = bool(cert.get("admitted", False)) and name in manifest_factors
            item: dict[str, Any] = {
                "name": name,
                "expression": expr,
                "route": str(cert.get("route", "REJECT")),
                "admitted": admitted,
                "failed_gates": failed_gates,
            }
            if is_conditional:
                item["target_icir_oos"] = cert.get("target_icir_oos")
                item["interaction_tstat"] = cert.get("interaction_tstat")
                item["loeo_min_icir"] = cert.get("loeo_min_icir")
                item["perm_pvalue"] = cert.get("permutation_pvalue")
            else:
                item["icir"] = cert.get("non_overlapping_icir")
                item["neut_icir"] = cert.get("neutralized_icir")
                item["stress_top_active_excess"] = cert.get("stress_top_active_excess")
            if admitted:
                item["manifest_entry"] = manifest_factors[name]
            outcomes.append(item)
        return outcomes

    def run(self, market_df: pd.DataFrame | None = None) -> MiningRoutineResult:
        """Execute one or more cumulative, dead-end-pruning mining iterations."""
        now = datetime.now(timezone.utc)
        run_id = f"routine_{now.strftime('%Y%m%d_%H%M%S_%f')}_s{self.cfg.seed}"
        run_dir = Path(self.cfg.output_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=False)

        memory_path = Path(self.cfg.memory_path) if self.cfg.memory_path else (run_dir.parent / "research_memory.json")
        cumulative_manifest_path = (
            Path(self.cfg.cumulative_manifest_path)
            if self.cfg.cumulative_manifest_path
            else (run_dir.parent / "cumulative_factor_manifest.json")
        )
        if self.cfg.dry_run:
            # Synthetic observations and trial direction history never enter live state.
            memory_path = run_dir.parent / "preview" / "research_memory.json"
            cumulative_manifest_path = run_dir.parent / "preview" / "cumulative.preview.json"
        if self.cfg.holdout_sessions and (memory_path.exists() or cumulative_manifest_path.exists()):
            raise ValueError("holdout requires a fresh research memory and output location")
        memory = ResearchMemory.load(memory_path)

        llm_client = self._build_llm_client()
        df, catalog, overlay_summary, promotion_proposal, used_synthetic = self._load_data(market_df)

        source = None if self.cfg.dry_run else release_source(generated_at=now.isoformat())
        search, df, windows = split_windows(df, self.cfg.holdout_sessions, self.cfg.horizon)
        batches: list[dict[str, Any]] = []
        prior_runs = len(memory.runs)
        n_dates = int(pd.to_datetime(df["trade_date"]).nunique())
        axis_cfg = RegimeAxisConfig(
            ma_window=min(20, max(5, n_dates // 8)),
            spread_window=min(20, max(5, n_dates // 8)),
            vol_short=min(20, max(5, n_dates // 8)),
            vol_long=min(60, max(10, n_dates // 4)),
            z_window=min(120, max(15, n_dates // 2)),
            min_periods=min(20, max(5, n_dates // 10)),
        )
        regime_df = compute_causal_regime_series(df, axis_config=axis_cfg)
        regime_labels = regime_df["regime_label"]
        search_labels = compute_causal_regime_series(search, axis_config=axis_cfg)["regime_label"] if self.cfg.holdout_sessions else regime_labels
        regime_counts = {str(k): int(v) for k, v in regime_labels.value_counts().to_dict().items()}

        panel: WidePITPanel = long_to_wide_panel(
            df,
            execution_price_col="open" if "open" in df.columns else None,
            volume_col="volume" if "volume" in df.columns else None,
        )
        fe_cfg = FEAdmissionConfig(
            horizons=(self.cfg.horizon,),
            primary_horizon=self.cfg.horizon,
            entry_shift=1,
            min_cross_section=min(10, max(2, panel.close.shape[1])),
            n_tranches=1 if used_synthetic else 4,
        )

        profiles = self._build_profiles()
        all_uncond_exprs: dict[str, str] = {}
        all_cond_exprs: dict[str, str] = {}
        all_uncond_rep: list[QSearchAdmissionReport] = []
        all_cond_rep: list[QSearchAdmissionReport] = []
        directions_explored: list[str] = []
        newly_pruned_dead_ends: list[str] = []
        proposed_new_directions: list[str] = []
        total_skipped_dups = 0
        iterations_run = 0

        for iteration in range(1, self.cfg.max_iterations + 1):
            iterations_run = iteration
            iter_any_mined = False

            for p_idx, prof in enumerate(profiles):
                if (
                    self.cfg.auto_propose_directions
                    and memory.needs_frontier_expansion(prof.mode, prof.target_regimes)
                    and self._has_llm_budget(llm_client)
                ):
                    try:
                        assert llm_client is not None
                        proposals = llm_client.propose_new_directions(
                            memory.build_frontier_summary(),
                            allowed_fields=catalog.ordered_fields(max_fields=100),
                            mode=prof.mode,
                            target_regimes=list(prof.target_regimes),
                            n=3,
                        )
                        added = memory.add_proposed_directions(
                            proposals,
                            default_mode=prof.mode,
                            default_target_regimes=prof.target_regimes,
                        )
                        proposed_new_directions.extend(d.direction_id for d in added)
                    except Exception as exc:
                        logger.warning("[MiningRoutine] Direction proposal failed for %s: %s", prof.profile_id(), exc)

                picked = memory.select_next_directions(
                    prof.mode,
                    prof.target_regimes,
                    k=1,
                    dead_end_zero_yield_limit=self.cfg.dead_end_zero_yield_limit,
                )
                direction = picked[0] if picked else None
                if direction is None:
                    logger.info("[MiningRoutine] No active directions left for %s; skipping to save compute.", prof.profile_id())
                    continue

                directions_explored.append(direction.direction_id)
                mined, skipped_dups, batch = self._mine_profile(
                    prof,
                    search,
                    catalog,
                    search_labels,
                    llm_client,
                    memory=memory,
                    direction=direction,
                    seed_offset=(iteration - 1) * 100 + p_idx * 17,
                )
                # Persist before the referee can fail. Never export dry runs as real searches.
                event = attempt_event(run_id, len(batches) + 1, batch)
                batch["unique_expressions"] = batch["total_trials"]
                batch["total_trials"] = event["attempts"]
                batch["event_id"] = event["event_id"]
                filename = "research-events.preview.jsonl" if self.cfg.dry_run or used_synthetic else "research-events.jsonl"
                with (run_dir / filename).open("a", encoding="utf-8") as out:
                    out.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")
                batches.append(batch)
                batch["iteration"] = iteration
                batch["status"] = "no_candidates"
                batch["fdr_trials"] = None
                total_skipped_dups += skipped_dups
                if not mined:
                    update = memory.record_direction_outcome(
                        direction.direction_id,
                        run_id=run_id,
                        outcomes=[],
                        dead_end_zero_yield_limit=self.cfg.dead_end_zero_yield_limit,
                        max_attempts_per_direction=self.cfg.max_attempts_per_direction,
                    )
                    if update["pruned"] or update.get("saturated"):
                        newly_pruned_dead_ends.append(direction.direction_id)
                    continue

                iter_any_mined = True
                rep: QSearchAdmissionReport | None = None
                if prof.is_conditional:
                    all_cond_exprs.update(mined)
                    target_map = {name: prof.target_regimes for name in mined}
                    try:
                        rep = run_conditional_admission(
                            panel=panel,
                            regime_series=regime_labels,
                            target_regimes_map=target_map,
                            candidate_expressions=mined,
                            long_df=df,
                            horizon=self.cfg.horizon,
                            extra_fields=catalog.staging_fields or None,
                            config=fe_cfg,
                        )
                        all_cond_rep.append(rep)
                    except Exception as exc:
                        raise RuntimeError(f"Conditional admission failed for {direction.direction_id}") from exc
                else:
                    all_uncond_exprs.update(mined)
                    batch["fdr_trials"] = sum(b["total_trials"] for b in batches if b["profile"] == batch["profile"])
                    try:
                        rep = run_fe_batch_admission(
                            panel=panel,
                            total_trials=batch["fdr_trials"],
                            candidate_expressions=mined,
                            long_df=df,
                            extra_fields=catalog.staging_fields or None,
                            config=fe_cfg,
                        )
                        all_uncond_rep.append(rep)
                    except Exception as exc:
                        raise RuntimeError(f"Unconditional admission failed for {direction.direction_id}") from exc

                entries = admitted_entries(rep, source) if rep is not None else {}
                batch["status"] = "evaluated" if rep is not None else "evaluation_failed"
                batch["admitted"] = sorted(entries)
                outcomes = self._build_outcomes_from_report(
                    mined,
                    rep,
                    entries,
                    is_conditional=prof.is_conditional,
                )
                update = memory.record_direction_outcome(
                    direction.direction_id,
                    run_id=run_id,
                    outcomes=outcomes,
                    dead_end_zero_yield_limit=self.cfg.dead_end_zero_yield_limit,
                    max_attempts_per_direction=self.cfg.max_attempts_per_direction,
                )
                if update["pruned"] or update.get("saturated"):
                    newly_pruned_dead_ends.append(direction.direction_id)

            if not iter_any_mined and not self._has_llm_budget(llm_client):
                break

        trial_summary = dict(windows=windows, synthetic=used_synthetic, prior_memory_runs=prior_runs,
                             scope="current_run_batch_attempts", total_trials=sum(b["total_trials"] for b in batches),
                             submitted=sum(len(b["submitted"]) for b in batches))
        (run_dir/"trial_ledger.json").write_text(json.dumps(dict(**trial_summary, batches=batches), ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        reports = all_uncond_rep + all_cond_rep
        if source is None:
            manifest_path = run_dir / "factor_manifest.preview.json"
            manifest_payload = {
                "schema_version": PREVIEW_SCHEMA,
                "generated_at": now.isoformat(),
                "factors": {k: v for rep in reports for k, v in admitted_entries(rep, None).items()},
            }
            write_json_atomically(manifest_payload, manifest_path)
        else:
            manifest_path = run_dir / "factor_manifest.json"
            manifest_payload = export_factor_manifest_v1_1(*reports, output_path=manifest_path, **source)
            memory.record_release(manifest_payload)
        status = "preview" if source is None else ("released" if manifest_payload["factors"] else "no_admissions")

        uncond_rep = all_uncond_rep[-1] if all_uncond_rep else None
        cond_rep = all_cond_rep[-1] if all_cond_rep else None
        admitted_main_pool = sorted({f for r in all_uncond_rep for f in r.main_pool})
        admitted_gate_only = sorted({f for r in all_uncond_rep for f in r.gate_only})
        admitted_cond = sorted({f for r in all_cond_rep for f in r.conditional_regime})
        causality_violations = sorted(
            {v for r in reports for v in r.causality_violations}
        )

        pre_stats = memory.summary_stats()
        memory.runs.append(
            {
                "run_id": run_id,
                "generated_at": now.isoformat(),
                "iterations_run": iterations_run,
                "directions_explored": directions_explored,
                "newly_pruned_dead_ends": newly_pruned_dead_ends,
                "proposed_new_directions": proposed_new_directions,
                "skipped_duplicate_expressions": total_skipped_dups,
                "admitted_this_run": len(manifest_payload["factors"]),
                "cumulative_admitted_total": pre_stats["cumulative_admitted_total"],
            }
        )
        memory_stats = memory.summary_stats()

        persisted_memory_path: str | None = None
        persisted_cum_manifest_path: str | None = None
        released_count = None
        if self.cfg.persist_memory:
            if source is None:
                write_json_atomically(
                    {"schema_version": PREVIEW_SCHEMA, "factors": memory.admitted_factors}, cumulative_manifest_path,
                )
            else:
                cumulative = memory.export_cumulative_manifest(cumulative_manifest_path, **source)
                released_count = len(cumulative["factors"])
            memory.save(memory_path)
            persisted_memory_path = str(memory_path)
            persisted_cum_manifest_path = str(cumulative_manifest_path)

        summary: dict[str, Any] = {
            "trials": trial_summary,
            "run_id": run_id,
            "generated_at": now.isoformat(),
            "dry_run": bool(self.cfg.dry_run),
            "used_synthetic_data": used_synthetic,
            "llm_provider": self.cfg.llm_provider,
            "llm_calls_used": int(llm_client.total_calls) if llm_client is not None else 0,
            "llm_budget_calls": int(self.cfg.llm_budget_calls),
            "iterations_run": iterations_run,
            "directions_explored": directions_explored,
            "proposed_new_directions": proposed_new_directions,
            "newly_pruned_dead_ends": newly_pruned_dead_ends,
            "skipped_duplicate_expressions": total_skipped_dups,
            "memory_path": persisted_memory_path,
            "cumulative_manifest_path": persisted_cum_manifest_path,
            "memory_stats": memory_stats,
            "cumulative_admitted_total": memory_stats["cumulative_admitted_total"],
            "release_status": status,
            "cumulative_released_total": released_count,
            "withheld_from_release": (
                sorted(memory.admitted_factors.keys() - cumulative["factors"].keys())
                if released_count is not None else None
            ),
            "n_dates": n_dates,
            "n_symbols": int(df["stock_code"].nunique()),
            "regime_distribution": regime_counts,
            "regime_unavailable_dates": int(regime_labels.isna().sum()),
            "staging_overlay": overlay_summary,
            "promotion_proposal": promotion_proposal,
            "unconditional_candidates": len(all_uncond_exprs),
            "conditional_candidates": len(all_cond_exprs),
            "admitted_total": len(manifest_payload["factors"]),
            "admitted_main_pool": admitted_main_pool,
            "admitted_gate_only": admitted_gate_only,
            "admitted_conditional_regime": admitted_cond,
            "causality_violations": causality_violations,
        }

        summary_path = run_dir / "routine_summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        report_lines = [
            f"# QSearch Routine Mining Report — `{run_id}`",
            "",
            f"- **Generated (UTC)**: `{summary['generated_at']}`",
            f"- **Mode**: `dry_run={summary['dry_run']}` | `synthetic={summary['used_synthetic_data']}`",
            f"- **LLM**: `{summary['llm_provider']}` (`{summary['llm_calls_used']}/{summary['llm_budget_calls']}` calls)",
            f"- **Iterations**: `{iterations_run}` | **Directions Explored**: `{directions_explored}`",
            f"- **Frontier Expansion**: `{proposed_new_directions}` | **Newly Pruned Dead Ends**: `{newly_pruned_dead_ends}` | **Skipped Duplicates**: `{total_skipped_dups}`",
            f"- **Universe**: `{summary['n_symbols']}` symbols × `{summary['n_dates']}` dates",
            f"- **Research evidence**: {windows['evidence']}, trials={trial_summary['total_trials']}, submitted={trial_summary['submitted']}. Independent lockbox unverified.",
            f"- **Regime Distribution**: `{regime_counts}`",
            f"- **Candidates**: unconditional=`{summary['unconditional_candidates']}`, conditional=`{summary['conditional_candidates']}`",
            f"- **Release** `{status}` · **Cumulative released** `{released_count}`",
            f"- **Admitted This Run (`{manifest_payload['schema_version']}`)**: total=`{summary['admitted_total']}` "
            f"(MAIN_POOL=`{len(admitted_main_pool)}`, "
            f"GATE_ONLY=`{len(admitted_gate_only)}`, "
            f"CONDITIONAL_REGIME=`{len(admitted_cond)}`)",
            f"- **Cumulative Admitted Total**: `{summary['cumulative_admitted_total']}` | **Memory Directions**: `{memory_stats['directions_by_status']}`",
            f"- **Causality Violations**: `{len(causality_violations)}`",
            "",
        ]
        if overlay_summary.get("added_columns"):
            report_lines.append(f"- **Staging Alt Columns**: `{overlay_summary['added_columns']}`")
        if promotion_proposal.get("promoted_datasets"):
            report_lines.append(f"- **Promotable to `qdata`**: `{promotion_proposal['promoted_datasets']}`")
        report_path = run_dir / "routine_report.md"
        report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

        return MiningRoutineResult(
            run_id=run_id,
            run_dir=run_dir,
            manifest_path=manifest_path,
            summary_path=summary_path,
            report_path=report_path,
            manifest_payload=manifest_payload,
            summary=summary,
            unconditional_report=uncond_rep,
            conditional_report=cond_rep,
            promotion_proposal=promotion_proposal,
        )


__all__ = ["MiningRoutine", "MiningRoutineResult"]
