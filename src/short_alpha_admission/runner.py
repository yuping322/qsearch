from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .accounting import calendarize_daily, daily_pnl
from .activation import build_activation
from .artifacts import artifact_hashes, git_state, prepare_run, publish_run, sha256_file, source_tree_hash, write_json
from .cards import load_card, validate_card_against_runtime
from .config import ExecutionScenario, RunConfig, load_config
from .data_catalog import snapshot_json, snapshot_sources
from .decision import decision_table
from .execution import ExecutionConfig, apply_execution
from .integrations.analysis_v2_bridge import optional_calculate_metrics, optional_contract_info
from .market_data import DataRequest, local_provider_from_config
from .market_data.contracts import canonical_dataset_id
from .market_data.provider import MarketDataProvider
from .pit import validate_known_at
from .registry import StrategySpec, resolve_registry
from .review import strategy_board
from .review_combination import combination_board
from .review_execution import capacity_board, execution_board
from .review_overlap import drawdown_overlap, holding_overlap, pnl_overlap
from .review_periods import period_board, yearly_board
from .review_style import style_attribution
from .schema import validate_signals
from .trial_census import trial_census


def _enrich_prices(provider: MarketDataProvider, signals: pd.DataFrame, start: str, end: str | None) -> pd.DataFrame:
    codes = signals["stock_code"].drop_duplicates().tolist()
    request = DataRequest.build(start=start, end=end, stock_codes=codes)
    prices = provider.read("stock_daily", request)
    if prices.empty:
        raise RuntimeError("no price data for generated signals")
    limits = provider.read("stk_limit", request)
    if limits.empty:
        raise RuntimeError("stk_limit is required by the shared execution layer")
    prices = prices.merge(
        limits[["stock_code", "trade_date", "up_limit", "down_limit"]],
        on=["stock_code", "trade_date"], how="left", validate="one_to_one",
    )
    # Use PIT ST flags when available; fall back to static ST snapshot
    try:
        st_pit = provider.read("st_flags_pit", DataRequest.build(start=start, end=end, stock_codes=codes))
        if not st_pit.empty and "is_st_pit" in st_pit.columns:
            prices = prices.merge(
                st_pit[["stock_code", "trade_date", "is_st_pit"]],
                on=["stock_code", "trade_date"], how="left", validate="one_to_one"
            )
            prices["is_st_static"] = prices["is_st_pit"].fillna(False)
            prices = prices.drop(columns=["is_st_pit"], errors="ignore")
        else:
            raise ValueError("empty st_flags_pit, falling back to static")
    except Exception:
        basics = provider.read("stock_basic", DataRequest.build(stock_codes=codes))
        prices = prices.merge(basics[["stock_code", "is_st_static"]], on="stock_code", how="left", validate="many_to_one")
    prices["volume"] = prices["volume_shares"]
    if prices.duplicated(["stock_code", "trade_date"]).any():
        raise ValueError("shared price panel has duplicate primary keys")
    return prices


def _calendar(provider: MarketDataProvider, start: str, end: str | None, benchmark_id: str = "csi1000") -> tuple[pd.DataFrame, pd.DataFrame]:
    if benchmark_id != "csi1000":
        raise RuntimeError(f"unsupported benchmark for local provider: {benchmark_id}")
    request = DataRequest.build(start=start, end=end)
    benchmark = provider.read("benchmark_csi1000", request)
    if benchmark.empty:
        raise RuntimeError(f"{benchmark_id} benchmark is required by the shared runner")
    benchmark["trade_date"] = pd.to_datetime(benchmark["trade_date"])
    trade_calendar = provider.read("trade_calendar", request)
    calendar = trade_calendar[trade_calendar["is_open"].astype(int).eq(1)][["trade_date"]].drop_duplicates()
    calendar = calendar.merge(benchmark[["trade_date", "daily_return"]], on="trade_date", how="left", validate="one_to_one")
    calendar["daily_return"] = calendar["daily_return"].fillna(0.0)
    return calendar[["trade_date"]], calendar[["trade_date", "daily_return"]]


def _weights(specs: list[StrategySpec], text: str | None) -> dict[str, float]:
    if text:
        values = {}
        for item in text.split(","):
            sid, value = item.split("=", 1)
            values[sid.strip()] = float(value)
        if set(values) != {spec.strategy_id for spec in specs}:
            raise ValueError("portfolio weights must name exactly the selected strategies")
    else:
        defaults = {"e5c": 0.25, "industry_heat": 0.20, "lhb_overlay": 0.05, "moneyflow_repair": 0.08,
                    "structure_repair": 0.18, "moneyflow_confirm": 0.03, "flow_netmf_tech": 0.03,
                    "flow_calm_flow_turn": 0.04}
        values = {spec.strategy_id: defaults.get(spec.strategy_id, 0.0) for spec in specs}
        if len(specs) == 1:
            values[next(iter(values))] = 1.0
    if any(value <= 0 for value in values.values()) or sum(values.values()) > 1.000001:
        raise ValueError("portfolio weights must be positive and sum to at most one")
    return values


def _legacy_diff(root: Path, strategy_dir: Path, signals: pd.DataFrame, strategy_id: str) -> None:
    legacy_path = root / "output" / "short_alpha_review" / "runs" / "legacy_baseline_20260712" / "signal_board.parquet"
    if not legacy_path.exists():
        return
    legacy = pd.read_parquet(legacy_path, columns=["strategy_id", "trade_date", "stock_code"])
    legacy["strategy_id"] = legacy["strategy_id"].replace({"structure_repair": "moneyflow_repair"})
    legacy = legacy[legacy.strategy_id.eq(strategy_id)].rename(columns={"trade_date": "signal_date"})
    current = signals[["signal_date", "stock_code"]]
    diff = legacy.merge(current, on=["signal_date", "stock_code"], how="outer", indicator=True)
    diff["match_status"] = diff["_merge"].map({"both": "BOTH", "left_only": "LEGACY_ONLY", "right_only": "V2_ONLY"})
    diff.drop(columns="_merge").to_csv(strategy_dir / "migration_diff.csv", index=False)
    write_json(strategy_dir / "migration_diff_summary.json", {
        "strategy_id": strategy_id, "legacy_rows": int(len(legacy)), "current_rows": int(len(current)),
        "row_diff_counts": {str(k): int(v) for k, v in diff.match_status.value_counts().items()},
    })


def _scale_sleeve(daily: pd.DataFrame, holdings: pd.DataFrame, allocation: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert standalone holdings to portfolio weights.

    Daily PnL remains a standalone sleeve result. Currency notionals already use
    the sleeve capital base and must not be multiplied a second time.
    """
    h = holdings.copy()
    for column in ("weight", "gross_contribution", "entry_cost", "exit_cost", "net_contribution"):
        if column in h:
            h[column] = h[column] * allocation
    h["portfolio_weight"] = allocation
    return daily.copy(), h


def _prepare_signals(signals: pd.DataFrame, spec: StrategySpec, run_id: str,
                     scenario: ExecutionScenario, allocation: float) -> pd.DataFrame:
    out = signals.copy()
    out["run_id"] = run_id
    out["schema_version"] = "signal_board/1.1"
    out["entry_model"] = scenario.entry_model
    out["portfolio_weight"] = allocation
    return out


def _scenario_run(root: Path, spec: StrategySpec, signals: pd.DataFrame, prices: pd.DataFrame,
                  calendar: pd.DataFrame, benchmark: pd.DataFrame, scenario: ExecutionScenario,
                  allocation: float, config: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidate = _prepare_signals(signals, spec, config.run_id, scenario, allocation)
    validate_signals(candidate)
    sleeve_capital = config.capital_base_cny if config.sleeve_mode == "standalone" else config.capital_base_cny * allocation
    executions = apply_execution(candidate, prices, ExecutionConfig(
        one_way_cost=scenario.one_way_cost, capital_base_cny=sleeve_capital,
        min_amount_cny=scenario.min_amount_cny, max_open_gap=scenario.max_open_gap,
        participation_rate=scenario.participation_rate, entry_model=scenario.entry_model,
        block_static_st=config.block_st, block_entry_suspended=config.block_suspended,
        block_entry_limit_locked=config.block_limit_locked, scenario_id=scenario.scenario_id,
    ))
    daily, holdings = daily_pnl(
        executions, prices, cost=scenario.one_way_cost, max_exit_delay=config.max_exit_delay,
        block_exit_limit_down=config.block_limit_locked,
        block_exit_suspended=config.block_suspended,
    )
    if daily.empty:
        raise RuntimeError(f"{spec.strategy_id}/{spec.version} has no held tranches")
    daily = calendarize_daily(daily, calendar, benchmark)
    _, holdings = _scale_sleeve(daily, holdings, allocation)
    return executions, daily, holdings


def _default_config(project_root: Path, output_root: Path, run_id: str, start: str, end: str | None,
                    strategy_ids: list[str], weights_text: str | None, cost: float,
                    capital_base_cny: float, min_amount_cny: float, max_open_gap: float,
                    participation_rate: float) -> RunConfig:
    values: dict[str, float] = {}
    if weights_text:
        for item in weights_text.split(","):
            sid, value = item.split("=", 1)
            values[sid.strip()] = float(value)
    else:
        values = {"e5c": 0.25, "industry_heat": 0.20, "lhb_overlay": 0.05, "moneyflow_repair": 0.08,
                  "structure_repair": 0.18, "moneyflow_confirm": 0.03, "flow_netmf_tech": 0.03,
                  "flow_calm_flow_turn": 0.04}
    allocations = tuple({"strategy_id": sid, "allocation": values.get(sid, 0.0), "version": None} for sid in strategy_ids)
    raw = {
        "schema_version": "admission_config/1.1", "mode": "admission",
        "run": {"run_id": run_id, "start": start, "end": end},
        "strategies": allocations,
        "evaluation": {"benchmark": "csi1000", "sleeve_mode": "portfolio"},
        "execution": {"scenarios": ["next_open", "next_vwap", "next_close"],
                       "one_way_costs": [cost], "participation_rate": participation_rate,
                       "min_amount_cny": min_amount_cny, "max_open_gap": max_open_gap,
                       "primary_scenario": f"next_vwap_{int(cost * 10000)}bp_{format(participation_rate * 100, 'g').replace('.', 'p')}pct"},
        "periods": {"research": ["2021-01-01", "2023-12-31"], "validation": ["2024-01-01", "2024-12-31"], "lockbox": ["2025-01-01", "2026-12-31"]},
        "portfolio": {"capital_base_cny": capital_base_cny},
        "outputs": {"root": str(output_root), "fingerprint_inputs": True},
    }
    temp = project_root / ".runtime_config.tmp.yaml"
    import yaml
    temp.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    try:
        return load_config(temp)
    finally:
        temp.unlink(missing_ok=True)


def run_registered(
    root: Path, project_root: Path, strategy_ids: list[str] | None, start: str | None, end: str | None,
    output_root: Path, run_id: str, weights_text: str | None = None, cost: float | None = None,
    capital_base_cny: float | None = None, min_amount_cny: float | None = None,
    max_open_gap: float | None = None, participation_rate: float | None = None,
    config_path: Path | None = None, all_scenarios: bool = False,
) -> Path:
    strategy_ids = strategy_ids or ["e5c", "industry_heat", "lhb_overlay", "moneyflow_repair",
                                    "structure_repair", "moneyflow_confirm", "flow_netmf_tech",
                                    "flow_calm_flow_turn"]
    config = load_config(config_path, run_id=run_id, start=start, end=end, output_root=output_root,
                         weights_text=weights_text, cost=cost, capital_base_cny=capital_base_cny,
                         min_amount_cny=min_amount_cny, max_open_gap=max_open_gap,
                         participation_rate=participation_rate) if config_path else _default_config(
        project_root, output_root, run_id, start or "2021-01-01", end, strategy_ids, weights_text,
        cost if cost is not None else 0.0015,
        capital_base_cny if capital_base_cny is not None else 10_000_000.0,
        min_amount_cny if min_amount_cny is not None else 20_000_000.0,
        max_open_gap if max_open_gap is not None else 0.07,
        participation_rate if participation_rate is not None else 0.02,
    )
    specs = resolve_registry(project_root, strategy_ids)
    cards = [load_card(spec.card_path) for spec in specs]
    allocations = {item.strategy_id: item.allocation for item in config.allocations if item.enabled}
    if config.sleeve_mode == "standalone":
        allocations = {spec.strategy_id: 1.0 for spec in specs}
    for spec, card in zip(specs, cards):
        allocation = allocations.get(spec.strategy_id, 0.0)
        allocation_specs = {item.strategy_id: item for item in config.allocations}
        configured_version = allocation_specs.get(spec.strategy_id).version if spec.strategy_id in allocation_specs else None
        if configured_version and configured_version != spec.version:
            raise ValueError(f"config version mismatch for {spec.strategy_id}: {configured_version} != {spec.version}")
        if config.sleeve_mode == "portfolio" and allocation <= 0:
            raise ValueError(f"selected strategy has no positive portfolio allocation: {spec.strategy_id}")
        validate_card_against_runtime(card, strategy_id=spec.strategy_id, version=spec.version,
                                      hold_days=spec.hold_days, entry_model=spec.entry_model,
                                      role=spec.role, allocation=allocation if config.sleeve_mode == "portfolio" else None)
    provider = local_provider_from_config(root, project_root, config.data)
    calendar, benchmark = _calendar(provider, config.start, config.end, config.benchmark_id)
    staging, final = prepare_run(output_root, config.run_id)
    errors: list[str] = []
    daily_frames: list[pd.DataFrame] = []
    holdings_frames: list[pd.DataFrame] = []
    primary_holdings_frames: list[pd.DataFrame] = []
    execution_frames: list[pd.DataFrame] = []
    price_frames: list[pd.DataFrame] = []
    strategy_rows: list[dict[str, Any]] = []
    scenario_list = list(config.scenarios) if all_scenarios else [config.primary]
    try:
        snapshots = snapshot_sources(root, cards, config.start, config.end)
        write_json(staging / "data_declared_snapshot.json", snapshot_json(snapshots))
        pd.DataFrame([{
            "logical_name": item.logical_name, "status": item.status, "date_min": item.date_min,
            "date_max": item.date_max, "file_count": item.file_count, "byte_count": item.byte_count,
            "issues": ";".join(item.issues), "fingerprint": item.fingerprint,
        } for item in snapshots]).to_csv(staging / "data_declared_health_board.csv", index=False)
        snapshot_by_name = {item.logical_name: item for item in snapshots}
        for spec, card in zip(specs, cards):
            strategy_dir = staging / "strategies" / spec.strategy_id
            strategy_dir.mkdir(parents=True, exist_ok=True)
            try:
                if spec.uses_market_data_provider:
                    raw_signals, observations = spec.builder(root, config.start, config.end, data_provider=provider)
                else:
                    raw_signals, observations = spec.builder(root, config.start, config.end)
                if raw_signals.empty:
                    raise RuntimeError("builder generated no signals")
                if raw_signals.strategy_id.nunique() != 1 or raw_signals.strategy_id.iloc[0] != spec.strategy_id:
                    raise ValueError("builder returned unexpected strategy id")
                if raw_signals.strategy_version.nunique() != 1 or raw_signals.strategy_version.iloc[0] != spec.version:
                    raise ValueError("builder returned unexpected strategy version")
                pit_rejections = validate_known_at(raw_signals)
                pit_rejections.to_parquet(strategy_dir / "signal_rejections.parquet", index=False)
                if not pit_rejections.empty:
                    raise RuntimeError(f"PIT validation rejected {len(pit_rejections)} signal rows")
                source_items = [snapshot_by_name.get(str(item.get("logical_name"))) for item in card.data_sources]
                source_items = [item for item in source_items if item is not None]
                source_fingerprint = (
                    provider.snapshot()["snapshot_sha256"] if spec.uses_market_data_provider else
                    __import__("hashlib").sha256(
                        "|".join(sorted(item.fingerprint for item in source_items)).encode()
                    ).hexdigest() if source_items else "unknown"
                )
                raw_signals = raw_signals.copy()
                raw_signals["source_fingerprint"] = source_fingerprint
                prices = _enrich_prices(provider, raw_signals, config.start, config.end)
                price_frames.append(prices)
                allocation = allocations.get(spec.strategy_id, 0.0)
                for scenario in scenario_list:
                    if scenario.entry_model not in card.allowed_entry_models:
                        raise ValueError(
                            f"scenario entry_model {scenario.entry_model!r} is not allowed by card "
                            f"{card.strategy_id}: {sorted(card.allowed_entry_models)}"
                        )
                    executions, daily, holdings = _scenario_run(root, spec, raw_signals, prices, calendar, benchmark, scenario, allocation, config)
                    scenario_dir = strategy_dir / "scenarios" / scenario.scenario_id
                    scenario_dir.mkdir(parents=True, exist_ok=True)
                    prepared = _prepare_signals(raw_signals, spec, config.run_id, scenario, allocation)
                    prepared.to_parquet(scenario_dir / "signal_board.parquet", index=False)
                    executions.to_parquet(scenario_dir / "execution_board.parquet", index=False)
                    holdings.to_parquet(scenario_dir / "holdings.parquet", index=False)
                    daily.to_parquet(scenario_dir / "daily_strategy_pnl.parquet", index=False)
                    if scenario.scenario_id == config.primary_scenario:
                        observations.to_parquet(strategy_dir / "signal_observations.parquet", index=False)
                        _legacy_diff(root, strategy_dir, prepared, spec.strategy_id)
                    daily_frames.append(daily)
                    holdings_frames.append(holdings)
                    execution_frames.append(executions)
                    if scenario.scenario_id == config.primary_scenario:
                        primary_holdings_frames.append(holdings)
                trial_status = str(card.raw.get("evidence", {}).get("trial_census_status", "missing"))
                data_status = "BLOCK" if any(item.status == "BLOCK" for item in source_items) else ("WARN" if any(item.status == "WARN" for item in source_items) else "PASS")
                data_issues = ";".join(sorted({issue for item in source_items for issue in item.issues}))
                strategy_rows.append({"strategy_id": spec.strategy_id, "strategy_version": spec.version,
                                      "card_sha256": card.sha256, "allocation": allocation,
                                      "engineering_status": "PASS", "data_status": data_status,
                                      "data_issues": data_issues, "trial_census_status": trial_status,
                                      "signal_count": int(len(raw_signals))})
            except Exception as exc:
                errors.append(f"{spec.strategy_id}: {type(exc).__name__}: {exc}")
                strategy_rows.append({"strategy_id": spec.strategy_id, "strategy_version": spec.version,
                                      "card_sha256": card.sha256, "allocation": allocations.get(spec.strategy_id, 0.0),
                                      "engineering_status": "FAILED", "data_status": "UNKNOWN",
                                      "data_issues": "builder_failed", "trial_census_status": "unknown", "error": str(exc)})
        if not daily_frames:
            raise RuntimeError("all selected strategies failed")
        all_daily = pd.concat(daily_frames, ignore_index=True)
        primary_daily = all_daily[all_daily.scenario_id.eq(config.primary_scenario)].copy()
        primary_daily["portfolio_allocation"] = primary_daily["strategy_id"].map(allocations).fillna(0.0)
        portfolio = primary_daily.groupby("trade_date", as_index=False).agg(
            gross_return=("gross_return", lambda s: float((s * primary_daily.loc[s.index, "portfolio_allocation"]).sum())),
            entry_cost_return=("entry_cost_return", lambda s: float((s * primary_daily.loc[s.index, "portfolio_allocation"]).sum())),
            exit_cost_return=("exit_cost_return", lambda s: float((s * primary_daily.loc[s.index, "portfolio_allocation"]).sum())),
            net_return=("net_return", lambda s: float((s * primary_daily.loc[s.index, "portfolio_allocation"]).sum())),
            capital_usage=("capital_usage", lambda s: float((s * primary_daily.loc[s.index, "portfolio_allocation"]).sum())),
            active_positions=("active_positions", "sum"), active_tranches=("active_tranches", "sum"),
            requested_notional=("requested_notional", "sum"), filled_notional=("filled_notional", "sum"),
        )
        portfolio["cash_weight"] = 1.0 - portfolio["capital_usage"]
        benchmark_map = benchmark.set_index("trade_date")["daily_return"]
        portfolio["benchmark_return"] = portfolio.trade_date.map(benchmark_map).fillna(0.0)
        portfolio["full_benchmark_excess"] = portfolio.net_return - portfolio.benchmark_return
        portfolio["capital_matched_excess"] = portfolio.net_return - portfolio.capital_usage * portfolio.benchmark_return
        portfolio["capital_base_cny"] = config.capital_base_cny
        portfolio["turnover"] = portfolio["filled_notional"] / config.capital_base_cny
        portfolio["nav"] = (1.0 + portfolio.net_return).cumprod()
        if (portfolio.capital_usage > 1.000001).any():
            raise ValueError("portfolio capital usage exceeds one")
        portfolio.to_parquet(staging / "portfolio_daily_pnl.parquet", index=False)
        if primary_holdings_frames:
            pd.concat(primary_holdings_frames, ignore_index=True).to_parquet(staging / "portfolio_holdings.parquet", index=False)
        all_daily.to_parquet(staging / "all_strategy_daily_pnl.parquet", index=False)
        all_executions = pd.concat(execution_frames, ignore_index=True)
        all_executions.to_parquet(staging / "all_execution_board.parquet", index=False)
        strategy_frame = pd.concat([
            strategy_board(group) for _, group in primary_daily.groupby(["strategy_id", "strategy_version"], dropna=False)
        ], ignore_index=True) if not primary_daily.empty else pd.DataFrame()
        strategy_frame.to_csv(staging / "review_single_strategy_board.csv", index=False)
        periods = period_board(all_daily, config.periods)
        periods.to_csv(staging / "review_period_board.csv", index=False)
        yearly_board(primary_daily).to_csv(staging / "review_yearly_board.csv", index=False)
        execution_board(all_executions, all_daily, config.periods).to_csv(staging / "review_execution_board.csv", index=False)
        capacity_board(all_executions, all_daily, config.periods).to_csv(staging / "review_capacity_board.csv", index=False)
        pnl_overlap(primary_daily).to_csv(staging / "review_pnl_overlap.csv", index=False)
        drawdown_overlap(primary_daily).to_csv(staging / "review_drawdown_overlap.csv", index=False)
        if primary_holdings_frames:
            all_holdings = pd.concat(primary_holdings_frames, ignore_index=True)
            holding_overlap(all_holdings).to_csv(staging / "review_holding_overlap.csv", index=False)
            held_keys = all_holdings[["stock_code", "trade_date"]].drop_duplicates()
            style_prices = []
            # daily_basic is a large per-stock cache. Refuse an accidental full-cache
            # load during a broad E5c run; the output remains explicit UNAVAILABLE.
            held_codes = held_keys["stock_code"].drop_duplicates().tolist()
            if len(held_codes) <= 5000:
                for price_frame in price_frames:
                    part = price_frame.merge(held_keys, on=["stock_code", "trade_date"], how="inner")
                    if part.empty:
                        continue
                    basics = provider.read(
                        "daily_basic",
                        DataRequest.build(
                            start=config.start, end=config.end,
                            stock_codes=part["stock_code"].drop_duplicates().tolist(),
                        ),
                    )
                    if not basics.empty:
                        keep = [c for c in ["stock_code", "trade_date", "circ_mv_cny", "turnover_rate_f_pct"] if c in basics.columns]
                        part = part.merge(basics[keep], on=["stock_code", "trade_date"], how="left", validate="one_to_one")
                    style_prices.append(part)
            style_panel = (
                pd.concat(style_prices, ignore_index=True).drop_duplicates(["stock_code", "trade_date"])
                if style_prices else pd.DataFrame()
            )
            style_attribution(
                all_holdings,
                style_panel,
            ).to_csv(staging / "review_style_attribution.csv", index=False)
        weights = allocations
        combo = combination_board(primary_daily, weights)
        combo.to_csv(staging / "review_combo_marginal.csv", index=False)
        runtime_records = provider.snapshot()["reads"]
        for row, card in zip(strategy_rows, cards):
            if row.get("engineering_status") != "PASS":
                continue
            required_ids = {canonical_dataset_id(str(item.get("logical_name"))) for item in card.data_sources}
            required_ids.update({"stk_limit", "stock_basic", "trade_calendar", "benchmark_csi1000", "universe_csi1000"})
            relevant = [record for record in runtime_records if record["dataset_id"] in required_ids]
            statuses = {record["status"] for record in relevant}
            issues = sorted({issue for record in relevant for issue in record["issues"]})
            row["data_status"] = "BLOCK" if "BLOCK" in statuses else ("WARN" if "WARN" in statuses else "PASS")
            row["data_issues"] = ";".join(issues)
        engineering = pd.DataFrame(strategy_rows)
        engineering.to_csv(staging / "engineering_status.csv", index=False)
        trial_census(cards).to_csv(staging / "trial_census_board.csv", index=False)
        decisions = decision_table(strategy_frame, periods, engineering, primary_scenario=config.primary_scenario)
        decisions.to_csv(staging / "decision_table.csv", index=False)
        # Regime must be calculated from a stable market reference, never from
        # the union of stocks selected by the candidate strategies.
        regime_prices = provider.read("benchmark_csi1000", DataRequest.build(start=config.start, end=config.end)).copy()
        regime_prices["stock_code"] = "CSI1000"
        provider_snapshot = provider.snapshot()
        write_json(staging / "data_snapshot.json", provider_snapshot)
        pd.DataFrame(provider_snapshot["reads"]).to_csv(staging / "data_read_audit.csv", index=False)
        health_frame = pd.DataFrame(provider_snapshot["reads"])
        health_frame["logical_name"] = health_frame["dataset_id"]
        health_frame["issues"] = health_frame["issues"].map(lambda values: ";".join(values))
        health_frame[["logical_name", "status", "date_min", "date_max", "row_count", "issues"]].to_csv(
            staging / "data_health_board.csv", index=False
        )
        pd.DataFrame(provider_snapshot["coverage"]).to_csv(staging / "data_coverage_board.csv", index=False)
        health_status = "BLOCK" if health_frame.status.eq("BLOCK").any() else "PASS"
        snapshot, activation = build_activation(
            regime_prices, decisions, project_root / "config" / "regime" / "activation_policy.example.yaml",
            trade_date=config.end, health_status=health_status,
        )
        snapshot["input_fingerprints"] = [provider_snapshot["snapshot_sha256"]]
        write_json(staging / "regime_snapshot.json", snapshot)
        activation.to_csv(staging / "activation_plan.csv", index=False)
        write_json(staging / "data_read_audit.json", provider_snapshot)
        contract = optional_contract_info()
        metrics_result = optional_calculate_metrics(portfolio.set_index("trade_date")["net_return"])
        if metrics_result is not None:
            write_json(staging / "analysis_v2_metrics.json", metrics_result.__dict__)
        manifest = {
            "schema_version": "admission_manifest/1.1", "run_id": config.run_id, "mode": config.mode,
            "start": config.start, "end": config.end, "sleeve_mode": config.sleeve_mode,
            "strategies": strategy_rows, "primary_scenario": config.primary_scenario,
            "scenarios": [scenario.__dict__ for scenario in scenario_list],
            "periods": config.periods.__dict__, "benchmark_id": config.benchmark_id,
            "pit_contract": {"future_returns_in_signal_layer": False, "signal_schema": "signal_board/1.1"},
            "market_data": {"provider_id": provider.provider_id, "api_version": provider.api_version,
                            "snapshot_sha256": provider_snapshot["snapshot_sha256"],
                            "strict": config.data.strict},
            "analysis_v2": ({"status": "AVAILABLE", "package_version": contract.package_version,
                              "api_version": contract.api_version, "lock_file": "dependency/analysis_v2.lock.yaml",
                              "lock_sha256": sha256_file(project_root / "dependency" / "analysis_v2.lock.yaml")}
                            if contract is not None else {"status": "UNAVAILABLE"}),
            "resolved_config": {"schema_version": config.schema_version, "run_id": config.run_id,
                                "start": config.start, "end": config.end, "primary_scenario": config.primary_scenario,
                                "allocations": [item.__dict__ for item in config.allocations],
                                "config_sha256": __import__("hashlib").sha256(
                                    json.dumps(config.extra, sort_keys=True, default=str).encode()).hexdigest()},
            "runtime_source_sha256": source_tree_hash(project_root / "src"),
            "git": git_state(root), "errors": errors,
        }
        write_json(staging / "manifest.json", manifest)
        write_json(staging / "run_status.json", {"schema_version": "run_status/1.0", "run_id": config.run_id,
                                                   "status": "PARTIAL" if errors else "COMPLETE", "errors": errors})
        publish_run(staging, final)
        # Hash after publishing, then add a final manifest update in place.
        manifest["artifacts"] = artifact_hashes(final)
        write_json(final / "manifest.json", manifest)
        return final
    except Exception as exc:
        write_json(staging / "run_status.json", {"schema_version": "run_status/1.0", "run_id": config.run_id,
                                                   "status": "FAILED", "errors": errors + [str(exc)]})
        raise
