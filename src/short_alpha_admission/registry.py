from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import yaml

from .strategies import (
    build_e5c,
    VARIANTS as E5C_VARIANTS,
    build_industry_heat_regime,
    build_industry_heat_enhanced,
    build_industry_heat_v4,
    build_lhb_overlay, build_lhb_enhancement,
    build_moneyflow_repair,
    build_structure_repair,
    build_moneyflow_confirm,
    build_flow_netmf_tech,
    build_flow_calm_flow_turn,
)
from .strategies.moneyflow import (
    STRATEGY_VERSION as MONEYFLOW_VERSION,
    STRUCTURE_VERSION,
    MONEYFLOW_CONFIRM_VERSION,
    FLOW_NETMF_TECH_VERSION,
    FLOW_CALM_FLOW_TURN_VERSION,
)


Builder = Callable[[Path, str, Optional[str]], tuple[pd.DataFrame, pd.DataFrame]]


@dataclass(frozen=True)
class StrategySpec:
    """Immutable runtime contract for one registered strategy version."""

    strategy_id: str
    version: str
    builder: Builder
    card_path: Path
    role: str
    default_weight: float
    entry_model: str
    hold_days: int
    metadata: dict[str, object] = field(default_factory=dict)
    uses_market_data_provider: bool = False


def _build_lhb(root: Path, start: str, end: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_lhb_overlay(root, start, end, variant="net_buy_pos")


def _build_lhb_provider(root: Path, start: str, end: str | None, *, data_provider) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_lhb_overlay(root, start, end, variant="net_buy_pos", data_provider=data_provider)

def _build_lhb_enhancement_provider(root: Path, start: str, end: str | None, *, data_provider) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_lhb_enhancement(root, start, end, variant="s_grade", data_provider=data_provider)



def _build_e5c(root: Path, start: str, end: str | None, *, data_provider) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_e5c(root, start, end, data_provider=data_provider)


def _build_industry_heat(root: Path, start: str, end: str | None, *, data_provider) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_industry_heat_regime(root, start, end, data_provider=data_provider)


def _build_industry_heat_v2(root: Path, start: str, end: str | None, *, data_provider) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_industry_heat_enhanced(root, start, end, data_provider=data_provider)


def _build_industry_heat_v3(root: Path, start: str, end: str | None, *, data_provider) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_industry_heat_enhanced(root, start, end, data_provider=data_provider)


def _build_industry_heat_v4(root: Path, start: str, end: str | None, *, data_provider) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_industry_heat_v4(root, start, end, data_provider=data_provider)


def _build_moneyflow(root: Path, start: str, end: str | None, *, data_provider) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_moneyflow_repair(root, start, end, data_provider=data_provider)

def _build_structure(root: Path, start: str, end: str | None, *, data_provider) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_structure_repair(root, start, end, data_provider=data_provider)

def _build_mf_confirm(root: Path, start: str, end: str | None, *, data_provider) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_moneyflow_confirm(root, start, end, data_provider=data_provider)

def _build_flow_netmf(root: Path, start: str, end: str | None, *, data_provider) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_flow_netmf_tech(root, start, end, data_provider=data_provider)

def _build_flow_calm(root: Path, start: str, end: str | None, *, data_provider) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_flow_calm_flow_turn(root, start, end, data_provider=data_provider)

def _make_e5c_variant_builder(variant: str):
    """Create a builder for a specific E5c variant."""
    def _builder(
        root: Path, start: str, end: str | None, *, data_provider,
        capacity_adaptation: bool = False,
        enforce_industry: bool = False,
        regime_map: dict[str, str] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        return build_e5c(root, start, end, data_provider=data_provider,
                         variant=variant,
                         capacity_adaptation=capacity_adaptation,
                         regime_map=regime_map,
                         enforce_industry=enforce_industry)
    _builder.__name__ = f"_build_e5c_variant_{variant}"
    return _builder

def build_registry(project_root: Path) -> dict[str, StrategySpec]:
    cards = project_root / "strategy_cards"
    registry = {
        "e5c": StrategySpec(
            strategy_id="e5c", version="d10_v1", builder=_build_e5c,
            card_path=cards / "e5c.yaml", role="Core", default_weight=0.35,
            entry_model="next_vwap", hold_days=10,
            metadata={"source_quality": "local_artifact", "family": "e5c", "known_at_policy": "T_after_close"},
            uses_market_data_provider=True,
        ),
        "industry_heat": StrategySpec(
            strategy_id="industry_heat", version="tradable_diffusion_v1",
            builder=_build_industry_heat,
            card_path=cards / "industry_heat_tradable_diffusion.yaml", role="Window",
            default_weight=0.25, entry_model="next_vwap", hold_days=3,
            metadata={"source_quality": "local_contract_v1", "family": "industry_heat", "known_at_policy": "T_after_close"},
            uses_market_data_provider=True,
        ),
        "industry_heat_v2": StrategySpec(
            strategy_id="industry_heat", version="tradable_diffusion_v2",
            builder=_build_industry_heat_v2,
            card_path=cards / "industry_heat_tradable_diffusion_v2.yaml", role="Window",
            default_weight=0.0, entry_model="next_vwap", hold_days=3,
            metadata={"source_quality": "local_contract_v1", "family": "industry_heat", "known_at_policy": "T_after_close"},
            uses_market_data_provider=True,
        ),
        "industry_heat_v3": StrategySpec(
            strategy_id="industry_heat", version="tradable_diffusion_v3",
            builder=_build_industry_heat_v3,
            card_path=cards / "industry_heat_tradable_diffusion_v3.yaml", role="Window",
            default_weight=0.0, entry_model="next_vwap", hold_days=3,
            metadata={"source_quality": "local_contract_v1", "family": "industry_heat", "known_at_policy": "T_after_close",
                      "research_evidence": "Corrected backtest Sharpe 1.75 net (2024-01 to 2026-06, CSI1000, 15bps rt cost). No variant beats the simple baseline."},
            uses_market_data_provider=True,
        ),
        "industry_heat_v4": StrategySpec(
            strategy_id="industry_heat", version="tradable_diffusion_v4",
            builder=_build_industry_heat_v4,
            card_path=cards / "industry_heat_tradable_diffusion_v4.yaml", role="Window",
            default_weight=0.0, entry_model="next_vwap", hold_days=3,
            metadata={"source_quality": "local_contract_v1", "family": "industry_heat", "known_at_policy": "T_after_close",
                      "research_evidence": "Regime-gate + moneyflow + resid_mom v4 (2024-01 to 2026-06). Sharpe 0.45 net, 458 signal days/601, total return +18.9%. Superior short-window stability (Sharpe 0.65 in 2025H1 vs baseline -5.4)."},
            uses_market_data_provider=True,
        ),
        "lhb_overlay": StrategySpec(
            strategy_id="lhb_overlay", version="vendor_event_v1", builder=_build_lhb_provider,
            card_path=cards / "lhb_overlay.yaml", role="Overlay", default_weight=0.10,
            entry_model="next_vwap", hold_days=3,
            metadata={"source_quality": "local_contract_v1", "family": "lhb_overlay", "known_at_policy": "T_after_close_assumed_lhb", "pit_status": "assumption_pending_source_timestamp"},
            uses_market_data_provider=True,
        ),
        "lhb_enhancement": StrategySpec(
            strategy_id="lhb_enhancement", version="vendor_event_v1", builder=_build_lhb_enhancement_provider,
            card_path=cards / "lhb_enhancement.yaml", role="Overlay", default_weight=0.0,
            entry_model="next_vwap", hold_days=3,
            metadata={"source_quality": "local_contract_v1", "family": "lhb_enhancement", "known_at_policy": "T_after_close_assumed_lhb", "pit_status": "assumption_pending_source_timestamp", "overlay_semantics": "multiplicative"},
            uses_market_data_provider=True,
        ),

        "moneyflow_repair": StrategySpec(
            strategy_id="moneyflow_repair", version=MONEYFLOW_VERSION, builder=_build_moneyflow,
            card_path=cards / "moneyflow_repair.yaml", role="Window", default_weight=0.30,
            entry_model="next_vwap", hold_days=5,
            metadata={"source_quality": "local_contract_v1", "family": "moneyflow_repair", "known_at_policy": "T_after_close"},
            uses_market_data_provider=True,
        ),
        "structure_repair": StrategySpec(
            strategy_id="structure_repair", version=STRUCTURE_VERSION, builder=_build_structure,
            card_path=cards / "structure_repair.yaml", role="Core", default_weight=0.18,
            entry_model="next_vwap", hold_days=5,
            metadata={
                "source_quality": "local_contract_v1", "family": "moneyflow_family",
                "known_at_policy": "T_after_close",
                "research_evidence": "structure_stable_value_turn Rank IC 0.093, Sharpe 2.23, Turnover 0.048",
            },
            uses_market_data_provider=True,
        ),
        "moneyflow_confirm": StrategySpec(
            strategy_id="moneyflow_confirm", version=MONEYFLOW_CONFIRM_VERSION, builder=_build_mf_confirm,
            card_path=cards / "moneyflow_confirm.yaml", role="Overlay", default_weight=0.03,
            entry_model="next_vwap", hold_days=5,
            metadata={
                "source_quality": "local_contract_v1", "family": "moneyflow_family",
                "known_at_policy": "T_after_close",
                "research_evidence": "moneyflow_only Rank IC 0.005, Sharpe -0.024 — overlay only, not standalone",
            },
            uses_market_data_provider=True,
        ),
        "flow_netmf_tech": StrategySpec(
            strategy_id="flow_netmf_tech", version=FLOW_NETMF_TECH_VERSION, builder=_build_flow_netmf,
            card_path=cards / "flow_netmf_tech.yaml", role="Window", default_weight=0.04,
            entry_model="next_vwap", hold_days=5,
            metadata={
                "source_quality": "local_contract_v1", "family": "moneyflow_family",
                "known_at_policy": "T_after_close",
                "research_evidence": "flow_netmf_tech Rank IC 0.051, Sharpe 2.26, Turnover 0.131 — offensive",
            },
            uses_market_data_provider=True,
        ),
        "flow_calm_flow_turn": StrategySpec(
            strategy_id="flow_calm_flow_turn", version=FLOW_CALM_FLOW_TURN_VERSION, builder=_build_flow_calm,
            card_path=cards / "flow_calm_flow_turn.yaml", role="Overlay", default_weight=0.05,
            entry_model="next_vwap", hold_days=5,
            metadata={
                "source_quality": "local_contract_v1", "family": "moneyflow_family",
                "known_at_policy": "T_after_close",
                "research_evidence": "flow_calm_flow_turn Rank IC 0.085, Sharpe 1.87, Turnover 0.141 — defensive",
            },
            uses_market_data_provider=True,
        ),
    }
    # ── E5c variant specs (方向一) ──
    for vname in [
        "e6_gate", "industry_neutral", "s4_value_trend", "e2_gate",
        "s2_multisource", "a_plus", "value_gate", "vwap_momentum",
        "mom_lowvol_defensive", "e5c_s2_hybrid", "weight_equal", "weight_50_25_25",
    ]:
        vbuilder = _make_e5c_variant_builder(vname)
        registry[f"e5c_{vname}"] = StrategySpec(
            strategy_id=f"e5c_{vname}", version=f"d10_{vname}", builder=vbuilder,
            card_path=cards / "e5c.yaml", role="Core", default_weight=0.0,
            entry_model="next_vwap", hold_days=10,
            metadata={"source_quality": "local_artifact", "family": "e5c", "variant": vname,
                      "known_at_policy": "T_after_close"},
            uses_market_data_provider=True,
        )
    return registry



def _validate_card(spec: StrategySpec, card: dict[str, object]) -> None:
    expected = {
        "signal_definition.hold_days": spec.hold_days,
        "execution.entry_model": spec.entry_model,
        "admission.requested_role": spec.role,
    }
    actual = {
        "signal_definition.hold_days": (card.get("signal_definition") or {}).get("hold_days"),
        "execution.entry_model": (card.get("execution") or {}).get("entry_model"),
        "admission.requested_role": (card.get("admission") or {}).get("requested_role"),
    }
    mismatches = [
        f"{field}: card={actual[field]!r}, registry={value!r}"
        for field, value in expected.items()
        if actual[field] != value
    ]
    if mismatches:
        raise ValueError(f"strategy card mismatch for {spec.strategy_id}: " + "; ".join(mismatches))


def resolve_registry(project_root: Path, strategy_ids: list[str] | None = None) -> list[StrategySpec]:
    registry = build_registry(project_root)
    for spec in registry.values():
        if not spec.card_path.exists():
            raise FileNotFoundError(f"strategy card missing: {spec.card_path}")
        card = yaml.safe_load(spec.card_path.read_text(encoding="utf-8")) or {}
        _validate_card(spec, card)
    selected = list(registry) if strategy_ids is None else strategy_ids
    unknown = sorted(set(selected) - set(registry))
    if unknown:
        raise KeyError(f"unregistered strategies: {', '.join(unknown)}")
    if len(selected) != len(set(selected)):
        raise ValueError("duplicate strategy ids are not allowed")
    return [registry[sid] for sid in selected]
