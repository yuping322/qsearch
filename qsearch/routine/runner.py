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
    export_factor_manifest_v1_1,
    long_to_wide_panel,
    run_conditional_admission,
    run_fe_batch_admission,
)
from qsearch.engine.ga.search import GASearch
from qsearch.engine.llm.client import DeepSeekClient
from qsearch.routine.config import MiningRoutineConfig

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
        if self.cfg.llm_provider == "none" or self.cfg.llm_budget_calls <= 0:
            return None
        if self.cfg.llm_provider == "mock":
            return None
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            if self.cfg.dry_run:
                logger.info("[MiningRoutine] DEEPSEEK_API_KEY unset in dry_run mode; using deterministic mock seeds.")
                return None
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
            qdata_root = self.cfg.qdata_root or os.environ.get("QDATA_ROOT", "").strip() or None
            if not qdata_root:
                if not self.cfg.dry_run:
                    raise RuntimeError(
                        "QDATA_ROOT is not configured. Set QDATA_ROOT or pass --qdata-root (or use --dry-run)."
                    )
                logger.info("[MiningRoutine] QDATA_ROOT unset in dry_run mode; using deterministic synthetic data.")
                base_df = _generate_synthetic_dry_run_market(seed=self.cfg.seed)
                used_synthetic = True
            else:
                provider = DataProvider(qdata_root=qdata_root)
                base_df = provider.load_price_data(
                    universe=self.cfg.universe,
                    start_date=self.cfg.start_date,
                    end_date=self.cfg.end_date,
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

    def _mine_profile(
        self,
        profile: MiningProfile,
        df: pd.DataFrame,
        catalog: DynamicFieldCatalog,
        regime_labels: pd.Series,
        llm_client: DeepSeekClient | None,
    ) -> dict[str, str]:
        """Return ``{candidate_name: expression}`` for one MiningProfile."""
        raw_cands: list[dict[str, Any]] = []
        if llm_client is not None:
            try:
                raw_cands = llm_client.generate_candidates_for_profile(
                    profile,
                    allowed_fields=catalog.ordered_fields(max_fields=100),
                    n=self.cfg.llm_candidates_per_mode,
                )
            except Exception as exc:
                logger.warning("[MiningRoutine] LLM generation failed for %s: %s", profile.profile_id(), exc)
        elif self.cfg.llm_provider == "mock" or (self.cfg.dry_run and self.cfg.llm_provider != "none"):
            raw_cands = _mock_llm_candidates(profile, catalog, self.cfg.llm_candidates_per_mode)

        seed_exprs = [c["expression"] for c in raw_cands if c.get("expression")]
        base_factors = [c for c in ("close", "open", "high", "low", "volume", "amount", "returns", "vwap") if c in df.columns]
        base_factors.extend(sorted(catalog.staging_fields)[:8])

        ga = GASearch(
            base_factors=base_factors or ["close", "volume"],
            population_size=max(self.cfg.ga_population, len(seed_exprs) + 2),
            n_generations=self.cfg.ga_generations,
            seed_expressions=seed_exprs,
            random_state=self.cfg.seed,
            mining_profile=profile,
            regime_series=regime_labels if profile.is_conditional else None,
            extra_fields=catalog.staging_fields or None,
        )
        ga_res = ga.run(df, holding_period=self.cfg.horizon, verbose=False)

        collected: dict[str, str] = {}
        seen_exprs: set[str] = set()
        prefix = profile.profile_id().replace(":", "_").replace("+", "_")
        for idx, cand in enumerate(raw_cands):
            expr = cand["expression"]
            if expr not in seen_exprs:
                seen_exprs.add(expr)
                collected[f"{prefix}_{cand['name']}_{idx + 1}"] = expr
        if ga_res.best.expression and ga_res.best.expression not in seen_exprs:
            seen_exprs.add(ga_res.best.expression)
            collected[f"{prefix}_ga_best"] = ga_res.best.expression
        for idx, p_ind in enumerate(ga_res.passed[:5]):
            if p_ind.expression and p_ind.expression not in seen_exprs:
                seen_exprs.add(p_ind.expression)
                collected[f"{prefix}_ga_pass_{idx + 1}"] = p_ind.expression
        return collected

    def run(self, market_df: pd.DataFrame | None = None) -> MiningRoutineResult:
        """Execute one full unattended mining + admission + manifest export cycle."""
        now = datetime.now(timezone.utc)
        run_id = f"routine_{now.strftime('%Y%m%d_%H%M%S')}_s{self.cfg.seed}"
        run_dir = Path(self.cfg.output_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        llm_client = self._build_llm_client()
        df, catalog, overlay_summary, promotion_proposal, used_synthetic = self._load_data(market_df)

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
        regime_counts = {str(k): int(v) for k, v in regime_labels.value_counts().to_dict().items()}

        uncond_exprs: dict[str, str] = {}
        cond_exprs: dict[str, str] = {}
        cond_target_map: dict[str, tuple[str, ...]] = {}

        profiles = self._build_profiles()
        for prof in profiles:
            mined = self._mine_profile(prof, df, catalog, regime_labels, llm_client)
            if prof.is_conditional:
                for name, expr in mined.items():
                    cond_exprs[name] = expr
                    cond_target_map[name] = prof.target_regimes
            else:
                uncond_exprs.update(mined)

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

        uncond_rep: QSearchAdmissionReport | None = None
        cond_rep: QSearchAdmissionReport | None = None
        reports: list[QSearchAdmissionReport] = []

        if uncond_exprs:
            try:
                uncond_rep = run_fe_batch_admission(
                    panel=panel,
                    candidate_expressions=uncond_exprs,
                    long_df=df,
                    config=fe_cfg,
                )
                reports.append(uncond_rep)
            except Exception as exc:
                logger.warning("[MiningRoutine] Unconditional admission skipped: %s", exc)

        if cond_exprs:
            try:
                cond_rep = run_conditional_admission(
                    panel=panel,
                    regime_series=regime_labels,
                    target_regimes_map=cond_target_map,
                    candidate_expressions=cond_exprs,
                    long_df=df,
                    horizon=self.cfg.horizon,
                    extra_fields=catalog.staging_fields or None,
                    config=fe_cfg,
                )
                reports.append(cond_rep)
            except Exception as exc:
                logger.warning("[MiningRoutine] Conditional admission skipped: %s", exc)

        manifest_path = run_dir / "factor_manifest.json"
        manifest_payload = export_factor_manifest_v1_1(
            *reports,
            output_path=manifest_path,
            generated_at=now.isoformat(),
        )

        summary: dict[str, Any] = {
            "run_id": run_id,
            "generated_at": now.isoformat(),
            "dry_run": bool(self.cfg.dry_run),
            "used_synthetic_data": used_synthetic,
            "llm_provider": self.cfg.llm_provider,
            "llm_calls_used": int(llm_client.total_calls) if llm_client is not None else 0,
            "llm_budget_calls": int(self.cfg.llm_budget_calls),
            "n_dates": n_dates,
            "n_symbols": int(df["stock_code"].nunique()),
            "regime_distribution": regime_counts,
            "staging_overlay": overlay_summary,
            "promotion_proposal": promotion_proposal,
            "unconditional_candidates": len(uncond_exprs),
            "conditional_candidates": len(cond_exprs),
            "admitted_total": len(manifest_payload["factors"]),
            "admitted_main_pool": list(uncond_rep.main_pool) if uncond_rep else [],
            "admitted_gate_only": list(uncond_rep.gate_only) if uncond_rep else [],
            "admitted_conditional_regime": list(cond_rep.conditional_regime) if cond_rep else [],
            "causality_violations": (
                (list(uncond_rep.causality_violations) if uncond_rep else [])
                + (list(cond_rep.causality_violations) if cond_rep else [])
            ),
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
            f"- **Universe**: `{summary['n_symbols']}` symbols × `{summary['n_dates']}` dates",
            f"- **Regime Distribution**: `{regime_counts}`",
            f"- **Candidates**: unconditional=`{summary['unconditional_candidates']}`, conditional=`{summary['conditional_candidates']}`",
            f"- **Admitted (`factor_manifest/1.1`)**: total=`{summary['admitted_total']}` "
            f"(MAIN_POOL=`{len(summary['admitted_main_pool'])}`, "
            f"GATE_ONLY=`{len(summary['admitted_gate_only'])}`, "
            f"CONDITIONAL_REGIME=`{len(summary['admitted_conditional_regime'])}`)",
            f"- **Causality Violations**: `{len(summary['causality_violations'])}`",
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
