from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from .accounting import daily_pnl
from .artifacts import write_json
from .cards import load_card
from .config import load_config
from .execution import ExecutionConfig, apply_execution
from .market_data import DataRequest, local_provider_from_config
from .market_data.contracts import canonical_dataset_id
from .registry import resolve_registry
from .runner import _weights
from .schema import validate_signals


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): _hash(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }


_STATIC_DATASETS = {"stock_basic", "universe_csi1000"}
_EVENT_DATASETS = {"lhb_detail_summary"}


def _prices(provider, signals: pd.DataFrame, start: str, end: str | None) -> pd.DataFrame:
    codes = signals["stock_code"].drop_duplicates().tolist()
    request = DataRequest.build(start=start, end=end, stock_codes=codes)
    prices = provider.read("stock_daily", request)
    limits = provider.read("stk_limit", request)
    if prices.empty or limits.empty:
        raise RuntimeError("paper session requires stock_daily and stk_limit")
    prices = prices.merge(limits[["stock_code", "trade_date", "up_limit", "down_limit"]],
                          on=["stock_code", "trade_date"], how="left", validate="one_to_one")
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
    return prices


def _paper_context(project_root: Path, specs, weights_text: str | None):
    config_path = project_root / "config" / "admission.yaml"
    config = load_config(config_path) if config_path.exists() else None
    if weights_text:
        weights = _weights(specs, weights_text)
    elif config is not None:
        configured = {item.strategy_id: item.allocation for item in config.allocations}
        weights = {spec.strategy_id: configured.get(spec.strategy_id, spec.default_weight) for spec in specs}
    else:
        weights = {spec.strategy_id: spec.default_weight for spec in specs}
    cards = [load_card(spec.card_path) for spec in specs]
    for spec, card in zip(specs, cards):
        if weights[spec.strategy_id] <= 0:
            raise ValueError(f"paper weight must be positive for {spec.strategy_id}")
        if card.max_portfolio_weight is not None and weights[spec.strategy_id] > card.max_portfolio_weight + 1e-9:
            raise ValueError(f"paper weight exceeds card max for {spec.strategy_id}")
    entry_model = config.primary.entry_model if config is not None else None
    return config, weights, cards, entry_model


def _next_trade_date(provider, date: pd.Timestamp) -> pd.Timestamp:
    benchmark = provider.read("benchmark_csi1000", DataRequest.build(start=str(date.date())))
    if not benchmark.empty:
        dates = pd.to_datetime(benchmark["trade_date"]).sort_values()
        future = dates[dates.gt(date)]
        if not future.empty:
            return future.iloc[0]
    return date + pd.offsets.BDay(1)


def _source_health(provider, cards, date: str) -> pd.DataFrame:
    """Check that every current-day source needed for a new signal is present.

    LHB is event driven: no event on a date is a valid outcome, so it is a
    warning rather than a false hard block.  Its timestamp remains a separate
    PIT warning in the strategy card.
    """
    as_of = pd.Timestamp(date)
    codes = provider.universe("csi1000", date)
    rows: list[dict[str, object]] = []
    for card in cards:
        for item in card.data_sources:
            logical = str(item.get("logical_name", ""))
            dataset_id = canonical_dataset_id(logical)
            if not dataset_id:
                continue
            request = DataRequest.build(start=date, end=date,
                                        stock_codes=codes if dataset_id in {"stock_daily", "daily_basic", "moneyflow", "stk_limit", "industry_pit"} else None)
            try:
                frame = provider.read(dataset_id, request)
                is_event = dataset_id in _EVENT_DATASETS
                is_static = dataset_id in _STATIC_DATASETS
                if is_static:
                    status, reason = "PASS", "static_or_snapshot_source"
                elif is_event and frame.empty:
                    status, reason = "WARN", "no_event_rows_on_trade_date"
                elif frame.empty:
                    status, reason = "BLOCK", "no_rows_for_trade_date"
                else:
                    max_date = pd.to_datetime(frame["trade_date"], errors="coerce").max()
                    status = "PASS" if pd.notna(max_date) and max_date >= as_of else "BLOCK"
                    reason = "current_trade_date_present" if status == "PASS" else "source_stale"
                rows.append({"strategy_id": card.strategy_id, "dataset_id": dataset_id,
                             "logical_name": logical, "trade_date": date, "status": status,
                             "reason": reason, "row_count": int(len(frame))})
            except Exception as exc:
                rows.append({"strategy_id": card.strategy_id, "dataset_id": dataset_id,
                             "logical_name": logical, "trade_date": date, "status": "BLOCK",
                             "reason": f"read_error:{type(exc).__name__}", "row_count": 0})
    return pd.DataFrame(rows)


def _write_rollup(book: Path, *, run_id: str, strategies: list[str]) -> None:
    """Rebuild book-level logs only from immutable session artifacts."""
    sessions = sorted((book / "sessions").glob("trade_date=*"))
    mapping = {
        "signals.parquet": "paper_signal_log.parquet",
        "planned_orders.parquet": "paper_order_log.parquet",
        "fills.parquet": "paper_fill_log.parquet",
        "holdings.parquet": "paper_holdings.parquet",
        "daily_pnl.parquet": "paper_daily_pnl.parquet",
        "data_health.parquet": "paper_data_health.parquet",
    }
    for source, target in mapping.items():
        frames = []
        for session in sessions:
            path = session / source
            if path.exists():
                frame = pd.read_parquet(path)
                if not frame.empty:
                    frames.append(frame)
        output = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        output.to_parquet(book / target, index=False)
    health_path = book / "paper_data_health.parquet"
    health = pd.read_parquet(health_path) if health_path.exists() else pd.DataFrame()
    summary = {
        "session_count": len(sessions),
        "last_trade_date": sessions[-1].name.removeprefix("trade_date=") if sessions else None,
        "blocked_rows": int(health.status.eq("BLOCK").sum()) if not health.empty and "status" in health else 0,
    }
    pd.DataFrame([summary]).to_csv(book / "paper_rollup_summary.csv", index=False)
    write_json(book / "manifest.json", {
        "schema_version": "paper_book/1.0",
        "run_id": run_id,
        "mode": "forward_shadow_paper",
        "strategies": [{"strategy_id": strategy_id} for strategy_id in strategies],
        "live_order_routing": False,
        "summary": summary,
        "artifacts": _artifact_hashes(book),
    })


def paper_preflight(
    root: Path,
    project_root: Path,
    strategy_ids: list[str] | None,
    trade_date: str,
    weights_text: str | None = None,
) -> pd.DataFrame:
    """Return the per-strategy current-day data gate without writing a book."""
    specs = resolve_registry(project_root, strategy_ids)
    config, _, cards, _ = _paper_context(project_root, specs, weights_text)
    if config is None:
        raise RuntimeError("paper preflight requires config/admission.yaml")
    provider = local_provider_from_config(root, project_root, config.data)
    return _source_health(provider, cards, pd.Timestamp(trade_date).strftime("%Y-%m-%d"))


def run_paper_session(
    root: Path,
    project_root: Path,
    strategy_ids: list[str] | None,
    start: str,
    end: str,
    output_root: Path,
    run_id: str,
    weights_text: str | None = None,
    cost: float = 0.0015,
    paper_slippage_bps: float = 5.0,
    capital_base_cny: float = 10_000_000.0,
    min_amount_cny: float = 20_000_000.0,
    max_open_gap: float = 0.07,
    participation_rate: float = 0.02,
) -> Path:
    specs = resolve_registry(project_root, strategy_ids)
    config, weights, cards, configured_entry_model = _paper_context(project_root, specs, weights_text)
    provider = local_provider_from_config(root, project_root, config.data) if config is not None else None
    if provider is None:
        raise RuntimeError("paper session requires config/admission.yaml to define the local data provider")
    out = output_root / run_id
    if out.exists():
        raise FileExistsError(f"paper run directory already exists: {out}")
    out.mkdir(parents=True)
    signal_frames: list[pd.DataFrame] = []
    order_frames: list[pd.DataFrame] = []
    fill_frames: list[pd.DataFrame] = []
    pnl_frames: list[pd.DataFrame] = []
    for spec in specs:
        signals, observations = spec.builder(root, start, end, data_provider=provider)
        if signals.empty:
            continue
        if signals["strategy_id"].nunique() != 1 or signals["strategy_id"].iloc[0] != spec.strategy_id:
            raise ValueError(f"{spec.strategy_id} builder returned an unexpected strategy id")
        if signals["strategy_version"].nunique() != 1 or signals["strategy_version"].iloc[0] != spec.version:
            raise ValueError(f"{spec.strategy_id} builder returned an unexpected strategy version")
        if set(signals["hold_days"].unique()) != {spec.hold_days}:
            raise ValueError(f"{spec.strategy_id}/{spec.version} signal hold_days differ from registry")
        entry_model = configured_entry_model or spec.entry_model
        signals = signals.copy()
        signals["entry_model"] = entry_model
        validate_signals(signals)
        signals["portfolio_weight"] = weights[spec.strategy_id]
        prices = _prices(provider, signals, start, end)
        executions = apply_execution(signals, prices, ExecutionConfig(
            one_way_cost=cost, capital_base_cny=capital_base_cny * weights[spec.strategy_id],
            min_amount_cny=min_amount_cny, max_open_gap=max_open_gap,
            participation_rate=participation_rate, entry_model=entry_model,
        ))
        orders = executions.copy()
        orders["paper_status"] = orders["can_enter"].map({True: "SIMULATED", False: "REJECTED"})
        orders["reference_open"] = orders["entry_open"]
        orders["reference_vwap"] = orders["entry_vwap"]
        orders["model_vs_open_bps"] = (orders["entry_price"] / orders["reference_open"] - 1.0) * 10000.0
        orders["model_vs_vwap_bps"] = (orders["entry_price"] / orders["reference_vwap"] - 1.0) * 10000.0
        orders["paper_fill_price"] = orders["entry_price"] * (1.0 + paper_slippage_bps / 10000.0)
        orders["paper_fill_weight"] = orders["filled_weight"]
        fills = orders[orders["can_enter"]].copy()
        fills["paper_slippage_bps"] = paper_slippage_bps
        paper_executions = executions.copy()
        paper_executions.loc[paper_executions["can_enter"], "entry_price"] = (
            paper_executions.loc[paper_executions["can_enter"], "entry_price"]
            * (1.0 + paper_slippage_bps / 10000.0)
        )
        daily, _ = daily_pnl(paper_executions, prices, cost=cost, max_exit_delay=5)
        daily["paper_run_id"] = run_id
        signal_frames.append(signals)
        order_frames.append(orders)
        fill_frames.append(fills)
        pnl_frames.append(daily)

    if not signal_frames:
        raise RuntimeError("paper session generated no signals")
    signals = pd.concat(signal_frames, ignore_index=True)
    orders = pd.concat(order_frames, ignore_index=True)
    fills = pd.concat(fill_frames, ignore_index=True) if fill_frames else pd.DataFrame()
    pnl = pd.concat(pnl_frames, ignore_index=True) if pnl_frames else pd.DataFrame()
    signals.to_parquet(out / "paper_signal_log.parquet", index=False)
    orders.to_parquet(out / "paper_order_log.parquet", index=False)
    fills.to_parquet(out / "paper_fill_log.parquet", index=False)
    pnl.to_parquet(out / "paper_daily_pnl.parquet", index=False)
    summary = orders.groupby(["strategy_id", "strategy_version"], as_index=False).agg(
        signals=("stock_code", "size"),
        simulated_orders=("can_enter", "sum"),
        rejected_orders=("can_enter", lambda s: int((~s).sum())),
        mean_model_vs_open_bps=("model_vs_open_bps", "mean"),
        mean_model_vs_vwap_bps=("model_vs_vwap_bps", "mean"),
        mean_fill_ratio=("fill_ratio", "mean"),
    )
    summary.to_csv(out / "paper_deviation_summary.csv", index=False)
    manifest = {
        "schema_version": "paper_manifest/1.0",
        "run_id": run_id,
        "mode": "paper_only",
        "created_at": datetime.now().isoformat(),
        "start": start,
        "end": end,
        "strategies": [s.strategy_id for s in specs],
        "weights": weights,
        "execution": {"one_way_cost": cost, "paper_slippage_bps": paper_slippage_bps,
                       "participation_rate": participation_rate, "capital_base_cny": capital_base_cny},
        "live_order_routing": False,
        "artifacts": _artifact_hashes(out),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return out


def run_paper_daily(
    root: Path,
    project_root: Path,
    strategy_ids: list[str] | None,
    trade_date: str,
    history_start: str,
    output_root: Path,
    run_id: str,
    weights_text: str | None = None,
    cost: float = 0.0015,
    paper_slippage_bps: float = 5.0,
    capital_base_cny: float = 10_000_000.0,
    min_amount_cny: float = 20_000_000.0,
    max_open_gap: float = 0.07,
    participation_rate: float = 0.02,
) -> Path:
    """Append one deterministic paper session.

    Signal construction is replayed from a fixed history start so rolling
    features do not depend on how many times the command has been called.
    The persisted session is immutable and duplicate date/config hashes are
    idempotent.
    """
    specs = resolve_registry(project_root, strategy_ids)
    config, weights, cards, configured_entry_model = _paper_context(project_root, specs, weights_text)
    provider = local_provider_from_config(root, project_root, config.data) if config is not None else None
    if provider is None:
        raise RuntimeError("paper daily requires config/admission.yaml to define the local data provider")
    date = pd.Timestamp(trade_date).strftime("%Y-%m-%d")
    root_out = output_root / run_id
    session = root_out / "sessions" / f"trade_date={date}"
    root_out.mkdir(parents=True, exist_ok=True)
    state = root_out / "state.json"
    if state.exists():
        previous_date = pd.Timestamp(json.loads(state.read_text(encoding="utf-8")).get("last_trade_date"))
        if previous_date > pd.Timestamp(date):
            raise ValueError(f"paper trade_date moves backwards: {date} < {previous_date.date()}")
    config_payload = {
        "trade_date": date, "history_start": history_start, "strategies": [s.strategy_id for s in specs],
        "weights": weights, "one_way_cost": cost, "paper_slippage_bps": paper_slippage_bps,
        "participation_rate": participation_rate, "capital_base_cny": capital_base_cny,
        "min_amount_cny": min_amount_cny, "max_open_gap": max_open_gap,
        "entry_model": configured_entry_model, "strategy_versions": {s.strategy_id: s.version for s in specs},
        "card_sha256": {s.strategy_id: c.sha256 for s, c in zip(specs, cards)},
    }
    config_hash = hashlib.sha256(json.dumps(config_payload, sort_keys=True).encode()).hexdigest()
    existing_manifest = session / "manifest.json"
    if existing_manifest.exists():
        existing = json.loads(existing_manifest.read_text(encoding="utf-8"))
        if existing.get("config_sha256") == config_hash:
            _write_rollup(root_out, run_id=run_id, strategies=[spec.strategy_id for spec in specs])
            return session
        raise FileExistsError(f"paper session already exists with another config: {session}")
    session.mkdir(parents=True, exist_ok=False)
    signal_frames: list[pd.DataFrame] = []
    order_frames: list[pd.DataFrame] = []
    fill_frames: list[pd.DataFrame] = []
    pnl_frames: list[pd.DataFrame] = []
    holding_frames: list[pd.DataFrame] = []
    health = _source_health(provider, cards, date)
    health.to_parquet(session / "data_health.parquet", index=False)
    blocked = set(health.loc[health.status.eq("BLOCK"), "strategy_id"].unique()) if not health.empty else set()
    strategy_status: list[dict[str, object]] = []
    for spec in specs:
        if spec.strategy_id in blocked:
            strategy_status.append({"strategy_id": spec.strategy_id, "status": "DATA_BLOCKED",
                                    "reason": ";".join(health.loc[(health.strategy_id.eq(spec.strategy_id)) & health.status.eq("BLOCK"), "reason"].tolist())})
            continue
        signals_all, _ = spec.builder(root, history_start, date, data_provider=provider)
        if signals_all.empty:
            strategy_status.append({"strategy_id": spec.strategy_id, "status": "NO_SIGNAL", "reason": "builder_generated_no_signals"})
            continue
        strategy_status.append({"strategy_id": spec.strategy_id, "status": "READY", "reason": ""})
        entry_model = configured_entry_model or spec.entry_model
        signals_all = signals_all.copy()
        signals_all["entry_model"] = entry_model
        validate_signals(signals_all)
        current_signals = signals_all[signals_all["signal_date"].eq(pd.Timestamp(date))].copy()
        past_signals = signals_all[signals_all["signal_date"].lt(pd.Timestamp(date))].copy()
        if not current_signals.empty:
            current_signals["portfolio_weight"] = weights[spec.strategy_id]
            current_signals["paper_status"] = "PENDING_T_PLUS_1"
            current_signals["planned_entry_date"] = _next_trade_date(provider, pd.Timestamp(date))
            signal_frames.append(current_signals)
            order_frames.append(current_signals.copy())
        if past_signals.empty:
            continue
        prices = _prices(provider, past_signals, history_start, date)
        executions = apply_execution(past_signals, prices, ExecutionConfig(
            one_way_cost=cost, capital_base_cny=capital_base_cny * weights[spec.strategy_id],
            min_amount_cny=min_amount_cny, max_open_gap=max_open_gap,
            participation_rate=participation_rate, entry_model=entry_model,
            scenario_id=f"paper_{entry_model}_{int(cost * 10000)}bp",
        ))
        current_fills = executions[executions["entry_date"].eq(pd.Timestamp(date))].copy()
        current_fills["paper_status"] = current_fills["can_enter"].map({True: "SIMULATED", False: "REJECTED"})
        current_fills["paper_slippage_bps"] = paper_slippage_bps
        current_fills["paper_fill_price"] = current_fills["entry_price"] * (1.0 + paper_slippage_bps / 10000.0)
        paper_executions = executions.copy()
        current_mask = paper_executions["entry_date"].eq(pd.Timestamp(date)) & paper_executions["can_enter"]
        paper_executions.loc[current_mask, "entry_price"] = paper_executions.loc[current_mask, "entry_price"] * (1.0 + paper_slippage_bps / 10000.0)
        daily, holdings = daily_pnl(paper_executions, prices, cost=cost, max_exit_delay=5)
        daily = daily[daily["trade_date"].eq(pd.Timestamp(date))].copy()
        holdings = holdings[holdings["trade_date"].eq(pd.Timestamp(date))].copy()
        if not current_fills.empty:
            fill_frames.append(current_fills)
        if not daily.empty:
            pnl_frames.append(daily)
        if not holdings.empty:
            holding_frames.append(holdings)
    if signal_frames:
        pd.concat(signal_frames, ignore_index=True).to_parquet(session / "signals.parquet", index=False)
        pd.concat(order_frames, ignore_index=True).to_parquet(session / "planned_orders.parquet", index=False)
    else:
        pd.DataFrame().to_parquet(session / "signals.parquet", index=False)
        pd.DataFrame().to_parquet(session / "planned_orders.parquet", index=False)
    pd.concat(fill_frames, ignore_index=True).to_parquet(session / "fills.parquet", index=False) if fill_frames else pd.DataFrame().to_parquet(session / "fills.parquet", index=False)
    pd.concat(pnl_frames, ignore_index=True).to_parquet(session / "daily_pnl.parquet", index=False) if pnl_frames else pd.DataFrame().to_parquet(session / "daily_pnl.parquet", index=False)
    pd.concat(holding_frames, ignore_index=True).to_parquet(session / "holdings.parquet", index=False) if holding_frames else pd.DataFrame().to_parquet(session / "holdings.parquet", index=False)
    summary = pd.DataFrame([{
        "trade_date": date,
        "strategy_count": len(specs),
        "signal_count": sum(len(frame) for frame in signal_frames),
        "simulated_order_count": sum(len(frame) for frame in fill_frames),
        "fill_ratio": float(pd.concat(fill_frames, ignore_index=True)["fill_ratio"].mean()) if fill_frames else 0.0,
    }])
    summary.to_csv(session / "deviation_summary.csv", index=False)
    pd.DataFrame(strategy_status).to_csv(session / "strategy_status.csv", index=False)
    write_json(session / "manifest.json", {
        "schema_version": "paper_session/1.0", "run_id": run_id, "mode": "paper_daily",
        "trade_date": date, "history_start": history_start, "config_sha256": config_hash,
        "live_order_routing": False, "created_at": datetime.now().isoformat(),
        "strategy_status": strategy_status,
        "data_health": {"block_count": int(health.status.eq("BLOCK").sum()) if not health.empty else 0,
                        "warn_count": int(health.status.eq("WARN").sum()) if not health.empty else 0},
        "data_snapshot": provider.snapshot(),
        "artifacts": _artifact_hashes(session),
    })
    state.write_text(json.dumps({"schema_version": "paper_state/1.0", "last_trade_date": date,
                                 "last_session": str(session), "config_sha256": config_hash}, indent=2), encoding="utf-8")
    _write_rollup(root_out, run_id=run_id, strategies=[spec.strategy_id for spec in specs])
    return session
