"""Cumulative research memory, dead-end pruning, and frontier scheduling for QSearch v2.

Turns unattended routine mining into an iterative, compounding loop:
- Tracks every explored expression so compute is never wasted re-testing duplicates.
- Organizes research into explicit economic ``DirectionRecord`` buckets:
  ``unexplored`` -> ``promising`` (iterative deepening) / ``active`` -> ``exhausted`` (pruned).
- Automatically prunes zero-yield dead ends after ``dead_end_zero_yield_limit`` runs
  (or >= ``dead_end_min_candidates`` tested with low score and zero near-misses).
- Accumulates admitted factors across runs into a persistent ``factor_manifest/1.1``.
"""

from __future__ import annotations

import json
import math
import os
import re
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qsearch.engine.manifest import check_release, publish, release_source

RESEARCH_MEMORY_SCHEMA = "qsearch_research_memory/1.0"
VALID_DIRECTION_STATUSES = ("unexplored", "promising", "active", "saturated", "exhausted", "retired")


def normalize_expr_key(expr: str) -> str:
    """Normalize whitespace and casing so trivially equivalent formulas deduplicate."""
    s = (expr or "").strip().lower()
    s = re.sub(r"\s+", "", s)
    return s


def _normalize_regimes(regimes: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    if not regimes:
        return ()
    return tuple(sorted({str(r).strip().upper() for r in regimes if str(r).strip()}))


def _sanitize_direction_id(raw: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]+", "_", (raw or "").strip().lower()).strip("_")
    return clean[:64].rstrip("_") or "direction"


@dataclass
class DirectionRecord:
    """Tracked economic research direction across routine runs."""

    direction_id: str
    title: str
    thesis: str
    mode: str = "unconditional"  # "unconditional" | "conditional_regime"
    target_regimes: list[str] = field(default_factory=list)
    seed_operators: list[str] = field(default_factory=list)
    seed_fields: list[str] = field(default_factory=list)
    status: str = "unexplored"  # unexplored | promising | active | exhausted | retired
    source: str = "seed"  # seed | llm_proposed | manual
    attempts: int = 0
    consecutive_zero_yield_runs: int = 0
    candidates_tested: int = 0
    admitted_count: int = 0
    near_miss_count: int = 0
    best_score: float = 0.0
    best_expression: str = ""
    failure_counts: dict[str, int] = field(default_factory=dict)
    lessons: list[str] = field(default_factory=list)
    last_tried_run: str = ""

    def matches_profile(self, mode: str, target_regimes: tuple[str, ...] | list[str]) -> bool:
        if self.mode != mode:
            return False
        return _normalize_regimes(self.target_regimes) == _normalize_regimes(target_regimes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DirectionRecord:
        status = str(data.get("status", "unexplored")).strip().lower()
        if status not in VALID_DIRECTION_STATUSES:
            status = "active"
        return cls(
            direction_id=str(data["direction_id"]),
            title=str(data.get("title", data["direction_id"])),
            thesis=str(data.get("thesis", "")),
            mode=str(data.get("mode", "unconditional")),
            target_regimes=[str(r).strip().upper() for r in (data.get("target_regimes") or []) if str(r).strip()],
            seed_operators=[str(o).strip() for o in (data.get("seed_operators") or []) if str(o).strip()],
            seed_fields=[str(f).strip() for f in (data.get("seed_fields") or []) if str(f).strip()],
            status=status,
            source=str(data.get("source", "seed")),
            attempts=int(data.get("attempts", 0)),
            consecutive_zero_yield_runs=int(data.get("consecutive_zero_yield_runs", 0)),
            candidates_tested=int(data.get("candidates_tested", 0)),
            admitted_count=int(data.get("admitted_count", 0)),
            near_miss_count=int(data.get("near_miss_count", 0)),
            best_score=float(data.get("best_score", 0.0)),
            best_expression=str(data.get("best_expression", "")),
            failure_counts={str(k): int(v) for k, v in (data.get("failure_counts") or {}).items()},
            lessons=[str(x) for x in (data.get("lessons") or [])],
            last_tried_run=str(data.get("last_tried_run", "")),
        )


@dataclass
class TriedExpressionRecord:
    """Audit ledger entry for a single evaluated candidate expression."""

    expr_key: str
    expression: str
    direction_id: str
    mode: str
    target_regimes: list[str] = field(default_factory=list)
    run_id: str = ""
    route: str = "REJECT"
    admitted: bool = False
    near_miss: bool = False
    score: float = 0.0
    failed_gates: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TriedExpressionRecord:
        return cls(
            expr_key=str(data["expr_key"]),
            expression=str(data.get("expression", "")),
            direction_id=str(data.get("direction_id", "")),
            mode=str(data.get("mode", "unconditional")),
            target_regimes=[str(r).strip().upper() for r in (data.get("target_regimes") or []) if str(r).strip()],
            run_id=str(data.get("run_id", "")),
            route=str(data.get("route", "REJECT")),
            admitted=bool(data.get("admitted", False)),
            near_miss=bool(data.get("near_miss", False)),
            score=float(data.get("score", 0.0)),
            failed_gates=[str(g) for g in (data.get("failed_gates") or [])],
            metrics=dict(data.get("metrics") or {}),
        )


def default_seed_directions() -> list[DirectionRecord]:
    """Curated orthogonal A-share starter frontier across unconditional & regime modes."""
    return [
        DirectionRecord(
            direction_id="dividend_vol_adjusted",
            title="波动率调整股息率（高股息稳健现金流）",
            thesis="高股息率除以波动率/回撤代理，强化纯多头 Q5 在 2x 压力成本下的正超额与低回撤。",
            mode="unconditional",
            target_regimes=[],
            seed_operators=["rank", "div", "add", "ts_std", "ts_mean"],
            seed_fields=["dividend_yield", "returns", "close", "ep"],
        ),
        DirectionRecord(
            direction_id="earnings_yield_vol_stability",
            title="盈利收益率波动稳定性",
            thesis="刻画估值安全边际与盈利价格波动稳定度的比值，寻找与动量/反转低相关的长半衰期因子。",
            mode="unconditional",
            target_regimes=[],
            seed_operators=["rank", "div", "ts_std", "ts_mean", "ema"],
            seed_fields=["ep", "bp", "returns", "turnover_rate_f"],
        ),
        DirectionRecord(
            direction_id="volume_dispersion_microstructure",
            title="成交量相对离散度与微观结构稳定性",
            thesis="衡量成交量相对于自身均值的离散程度与偏度特征，识别机构锁仓与噪声交易退潮。",
            mode="unconditional",
            target_regimes=[],
            seed_operators=["rank", "ts_std", "ts_mean", "div", "negate", "ts_corr"],
            seed_fields=["volume", "amount", "turnover_rate_f", "volume_ratio"],
        ),
        DirectionRecord(
            direction_id="turnover_term_structure",
            title="换手率期限结构斜率",
            thesis="对比短期与中长期换手率/成交活跃度的收敛或扩张，捕捉筹码沉淀与低拥挤度切换。",
            mode="unconditional",
            target_regimes=[],
            seed_operators=["rank", "ts_mean", "ema", "div", "sub", "decay_linear"],
            seed_fields=["turnover_rate_f", "turnover_rate", "volume", "amount"],
        ),
        DirectionRecord(
            direction_id="gap_reversion_liquidity",
            title="隔夜跳空与流动性交互反转",
            thesis="结合开盘隔夜跳空与成交量/价差流动性特征，区分消息驱动真突破与情绪过度高开回落。",
            mode="unconditional",
            target_regimes=[],
            seed_operators=["rank", "ts_shift", "ts_mean", "div", "mul", "ts_corr"],
            seed_fields=["open", "close", "high", "low", "amount", "volume"],
        ),
        DirectionRecord(
            direction_id="vol_of_vol_asymmetry",
            title="波动率的波动率与上下行非对称性",
            thesis="用滚动波动率的变异系数及上下影线/振幅不对称度量尾部风险厌恶溢价。",
            mode="unconditional",
            target_regimes=[],
            seed_operators=["rank", "ts_std", "ts_mean", "div", "sub", "max", "min"],
            seed_fields=["returns", "high", "low", "open", "close"],
        ),
        DirectionRecord(
            direction_id="intraday_tail_skew",
            title="日内价格位置与尾盘承接偏度",
            thesis="刻画收盘相对 VWAP / 日内区间位置的连续分布与量能配合，寻找低相关微观反转。",
            mode="unconditional",
            target_regimes=[],
            seed_operators=["rank", "ts_mean", "ts_corr", "div", "sub", "ts_zscore"],
            seed_fields=["close", "open", "high", "low", "vwap", "volume"],
        ),
        DirectionRecord(
            direction_id="risk_on_liquidity_elasticity",
            title="RISK_ON 流动性弹性与资金承接",
            thesis="在风险偏好扩张期衡量单位成交额变化对应的价格弹性，挖掘非纯市值暴露的进攻型因子。",
            mode="conditional_regime",
            target_regimes=["RISK_ON"],
            seed_operators=["rank", "ts_corr", "ts_delta", "log", "div", "ts_mean"],
            seed_fields=["returns", "amount", "volume", "turnover_rate_f", "volume_ratio"],
        ),
        DirectionRecord(
            direction_id="risk_on_trend_quality",
            title="RISK_ON 低噪声趋势质量",
            thesis="在 RISK_ON 期偏好沿趋势低换手、低波动稳步推进的标的，控制压力期反转毒性。",
            mode="conditional_regime",
            target_regimes=["RISK_ON"],
            seed_operators=["rank", "ts_mean", "ts_std", "div", "ts_delta", "decay_linear"],
            seed_fields=["close", "returns", "turnover_rate_f", "volume", "vwap"],
        ),
        DirectionRecord(
            direction_id="margin_deleveraging_regime",
            title="RISK_OFF/STRESS 两融去杠杆防御",
            thesis="在风险收缩与压力期，融资净买入较低或杠杆余额回落的标的更具抗跌韧性。",
            mode="conditional_regime",
            target_regimes=["RISK_OFF", "STRESS"],
            seed_operators=["negate", "rank", "ts_mean", "ts_delta", "div", "ts_zscore"],
            seed_fields=["margin_net_buy_ratio", "margin_rzye", "margin_rqye", "amount"],
        ),
        DirectionRecord(
            direction_id="risk_off_defensive_cashflow",
            title="RISK_OFF/STRESS 盈利估值安全垫防御",
            thesis="压力态聚焦盈利收益率/股息率与低价位拥挤度的防御组合，检验正 HAC 交互效应。",
            mode="conditional_regime",
            target_regimes=["RISK_OFF", "STRESS"],
            seed_operators=["rank", "div", "mul", "ts_mean", "ts_min", "ts_max"],
            seed_fields=["ep", "bp", "dividend_yield", "close", "low", "high", "log_mktcap"],
        ),
    ]


class ResearchMemory:
    """Persistent cumulative research ledger powering iterative QSearch runs."""

    def __init__(
        self,
        *,
        directions: list[DirectionRecord] | None = None,
        tried_expressions: dict[str, TriedExpressionRecord] | None = None,
        admitted_factors: dict[str, dict[str, Any]] | None = None,
        runs: list[dict[str, Any]] | None = None,
        release_manifests: list[dict[str, Any]] | None = None,
        schema_version: str = RESEARCH_MEMORY_SCHEMA,
    ) -> None:
        self.schema_version = schema_version
        self.directions: dict[str, DirectionRecord] = {}
        for d in (directions if directions is not None else default_seed_directions()):
            self.directions[d.direction_id] = d
        self.tried_expressions: dict[str, TriedExpressionRecord] = dict(tried_expressions or {})
        self.admitted_factors: dict[str, dict[str, Any]] = dict(admitted_factors or {})
        self.runs: list[dict[str, Any]] = list(runs or [])
        # Store each nonempty release with its original digest, independent of the 100-run summary cap.
        self.release_manifests = list(release_manifests or [])

    @classmethod
    def load(cls, path: str | Path) -> ResearchMemory:
        p = Path(path)
        if not p.exists():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))
        directions = [DirectionRecord.from_dict(d) for d in (raw.get("directions") or [])]
        tried_raw = raw.get("tried_expressions") or {}
        if isinstance(tried_raw, list):
            tried = {r["expr_key"]: TriedExpressionRecord.from_dict(r) for r in tried_raw if "expr_key" in r}
        else:
            tried = {k: TriedExpressionRecord.from_dict(v) for k, v in tried_raw.items()}
        admitted = dict(raw.get("admitted_factors") or {})
        runs = list(raw.get("runs") or [])
        return cls(
            directions=directions,
            tried_expressions=tried,
            admitted_factors=admitted,
            runs=runs,
            release_manifests=raw.get("release_manifests"),
            schema_version=str(raw.get("schema_version") or RESEARCH_MEMORY_SCHEMA),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "directions": [d.to_dict() for d in self.directions.values()],
            "tried_expressions": {k: v.to_dict() for k, v in sorted(self.tried_expressions.items())},
            "admitted_factors": dict(sorted(self.admitted_factors.items())),
            "runs": self.runs[-100:],
            "release_manifests": self.release_manifests,
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
        return p

    def _scope_key(self, expr: str, mode: str, target_regimes: tuple[str, ...] | list[str]) -> str:
        norm = normalize_expr_key(expr)
        regs = ",".join(_normalize_regimes(target_regimes))
        return f"{mode}|{regs}|{norm}"

    def has_tried(
        self,
        expr: str,
        mode: str = "unconditional",
        target_regimes: tuple[str, ...] | list[str] = (),
    ) -> bool:
        return self._scope_key(expr, mode, target_regimes) in self.tried_expressions

    def select_next_directions(
        self,
        mode: str,
        target_regimes: tuple[str, ...] | list[str] = (),
        *,
        k: int = 1,
        dead_end_zero_yield_limit: int = 2,  # noqa: ARG002 - kept for caller clarity
    ) -> list[DirectionRecord]:
        """Pick next non-exhausted directions: unexplored -> promising -> active (UCB1)."""
        eligible = [
            d for d in self.directions.values()
            if d.matches_profile(mode, target_regimes) and d.status not in ("exhausted", "saturated", "retired")
        ]
        if not eligible:
            return []

        total_attempts = sum(d.attempts for d in eligible)
        tier_order = {"unexplored": 0, "promising": 1, "active": 2}

        def _rank_key(d: DirectionRecord) -> tuple[int, float, int, str]:
            tier = tier_order.get(d.status, 2)
            ucb = d.best_score + math.sqrt(2.0 * math.log(total_attempts + 2.0) / (d.attempts + 1.0))
            return (tier, -ucb, d.attempts, d.direction_id)

        eligible.sort(key=_rank_key)
        return eligible[: max(1, k)]

    def needs_frontier_expansion(
        self,
        mode: str,
        target_regimes: tuple[str, ...] | list[str] = (),
        *,
        min_available: int = 2,
    ) -> bool:
        avail = sum(
            1
            for d in self.directions.values()
            if d.matches_profile(mode, target_regimes) and d.status == "unexplored"
        )
        return avail < min_available

    def add_proposed_directions(
        self,
        items: list[dict[str, Any]],
        *,
        default_mode: str = "unconditional",
        default_target_regimes: tuple[str, ...] | list[str] = (),
    ) -> list[DirectionRecord]:
        """Register brand-new LLM-proposed directions, skipping collisions with history."""
        existing_titles = {d.title.strip().lower() for d in self.directions.values()}
        added: list[DirectionRecord] = []
        for item in items:
            raw_id = str(item.get("direction_id") or "").strip()
            title = str(item.get("title") or raw_id).strip()
            thesis = str(item.get("thesis") or "").strip()
            if not raw_id or not thesis:
                continue
            did = _sanitize_direction_id(raw_id)
            if did in self.directions or title.lower() in existing_titles:
                continue
            mode = str(item.get("mode") or default_mode).strip()
            if mode not in ("unconditional", "conditional_regime"):
                mode = default_mode
            raw_regs = item.get("target_regimes")
            t_regs = list(_normalize_regimes(raw_regs if raw_regs is not None else default_target_regimes))
            if mode == "unconditional":
                t_regs = []
            elif not t_regs and default_target_regimes:
                t_regs = list(_normalize_regimes(default_target_regimes))
            rec = DirectionRecord(
                direction_id=did,
                title=title,
                thesis=thesis,
                mode=mode,
                target_regimes=t_regs,
                seed_operators=[str(o).strip() for o in (item.get("seed_operators") or []) if str(o).strip()],
                seed_fields=[str(f).strip() for f in (item.get("seed_fields") or []) if str(f).strip()],
                status="unexplored",
                source="llm_proposed",
            )
            self.directions[did] = rec
            existing_titles.add(title.lower())
            added.append(rec)
        return added

    @staticmethod
    def is_near_miss(mode: str, metrics: dict[str, Any]) -> bool:
        """Identify promising near-misses worth iterative deepening (RSI)."""
        if bool(metrics.get("admitted", False)):
            return False
        failed = list(metrics.get("failed_gates") or [])
        if mode == "conditional_regime":
            t_icir = float(metrics.get("target_icir_oos") or 0.0)
            hac_t = float(metrics.get("interaction_tstat") or 0.0)
            allowed_fail = {"C2_hac_interaction_tstat", "C6_block_permutation_null"}
            return t_icir >= 1.50 and hac_t >= 1.80 and set(failed).issubset(allowed_fail)
        icir = abs(float(metrics.get("icir") or 0.0))
        neut_icir = float(metrics.get("neut_icir") or 0.0)
        return (failed == ["gate_batch_fdr"]) or (icir >= 0.70 and neut_icir >= 0.80 and len(failed) <= 1)

    @staticmethod
    def _score_outcome(mode: str, metrics: dict[str, Any]) -> float:
        if mode == "conditional_regime":
            t_icir = max(0.0, float(metrics.get("target_icir_oos") or 0.0))
            hac_t = max(0.0, float(metrics.get("interaction_tstat") or 0.0))
            return round(0.6 * t_icir + 0.4 * hac_t, 6)
        icir = abs(float(metrics.get("icir") or 0.0))
        neut = max(0.0, float(metrics.get("neut_icir") or 0.0))
        return round(0.5 * icir + 0.5 * neut, 6)

    def record_direction_outcome(
        self,
        direction_id: str,
        *,
        run_id: str,
        outcomes: list[dict[str, Any]],
        dead_end_zero_yield_limit: int = 2,
        dead_end_min_candidates: int = 10,
        max_attempts_per_direction: int = 5,
    ) -> dict[str, Any]:
        """Update ledger & direction lifecycle; auto-prune dead ends and cap saturated directions."""
        d = self.directions[direction_id]
        prev_status = d.status
        d.attempts += 1
        d.last_tried_run = run_id

        run_admitted = 0
        run_near_misses = 0
        run_best = d.best_score
        run_best_expr = d.best_expression
        run_failures: dict[str, int] = {}

        for out in outcomes:
            expr = str(out.get("expression", "")).strip()
            if not expr:
                continue
            admitted = bool(out.get("admitted", False))
            failed_gates = [str(g) for g in (out.get("failed_gates") or [])]
            near_miss = self.is_near_miss(d.mode, out)
            score = self._score_outcome(d.mode, out)
            key = self._scope_key(expr, d.mode, d.target_regimes)

            self.tried_expressions[key] = TriedExpressionRecord(
                expr_key=key,
                expression=expr,
                direction_id=direction_id,
                mode=d.mode,
                target_regimes=list(d.target_regimes),
                run_id=run_id,
                route=str(out.get("route", "REJECT")),
                admitted=admitted,
                near_miss=near_miss,
                score=score,
                failed_gates=failed_gates,
                metrics={
                    k: v
                    for k, v in out.items()
                    if k not in ("expression", "manifest_entry", "failed_gates")
                },
            )
            d.candidates_tested += 1
            for g in failed_gates:
                d.failure_counts[g] = d.failure_counts.get(g, 0) + 1
                run_failures[g] = run_failures.get(g, 0) + 1

            if score >= run_best:
                run_best = score
                run_best_expr = expr

            if admitted:
                run_admitted += 1
                d.admitted_count += 1
                fname = str(out.get("name") or out.get("factor_id") or "").strip()
                m_entry = out.get("manifest_entry")
                if fname and isinstance(m_entry, dict):
                    self.admitted_factors[fname] = dict(m_entry)
            elif near_miss:
                run_near_misses += 1
                d.near_miss_count += 1

        d.best_score = round(run_best, 6)
        d.best_expression = run_best_expr

        pruned = False
        saturated = False
        if run_admitted == 0 and run_near_misses == 0:
            d.consecutive_zero_yield_runs += 1
            if d.admitted_count == 0 and d.near_miss_count == 0 and (
                d.consecutive_zero_yield_runs >= dead_end_zero_yield_limit
                or (d.candidates_tested >= dead_end_min_candidates and d.best_score < 0.45)
            ):
                d.status = "exhausted"
                pruned = prev_status != "exhausted"
                top_fail = sorted(d.failure_counts.items(), key=lambda kv: -kv[1])[:3]
                fail_str = ", ".join(f"{k}({v})" for k, v in top_fail) if top_fail else "zero_yield"
                lesson = f"[{run_id}] 自动淘汰死胡同（零准入/零近似命中，best_score={d.best_score:.3f}，主因: {fail_str}）"
                if lesson not in d.lessons:
                    d.lessons.append(lesson)
            elif (d.admitted_count > 0 or d.near_miss_count > 0) and (
                d.consecutive_zero_yield_runs >= dead_end_zero_yield_limit
                or d.attempts >= max_attempts_per_direction
            ):
                d.status = "saturated"
                saturated = prev_status != "saturated"
                lesson = f"[{run_id}] 收益递减自动封存（saturated）：保留历史成果，算力转向新方向"
                if lesson not in d.lessons:
                    d.lessons.append(lesson)
            else:
                d.status = "active"
        else:
            d.consecutive_zero_yield_runs = 0
            if d.attempts >= max_attempts_per_direction:
                d.status = "saturated"
                saturated = prev_status != "saturated"
                lesson = f"[{run_id}] 收益递减自动封存（saturated）：保留历史成果，算力转向新方向"
                if lesson not in d.lessons:
                    d.lessons.append(lesson)
            else:
                d.status = "promising"

        return {
            "direction_id": direction_id,
            "prev_status": prev_status,
            "new_status": d.status,
            "pruned": pruned,
            "saturated": saturated,
            "run_admitted": run_admitted,
            "run_near_misses": run_near_misses,
            "run_best_score": round(run_best, 6),
        }

    def build_prompt_context(
        self,
        mode: str,
        target_regimes: tuple[str, ...] | list[str],
        direction: DirectionRecord | None,
    ) -> tuple[str, str, str]:
        """Return compact ``(focus_direction, existing_summary, avoid_summary)``."""
        if direction is not None:
            focus_lines = [
                f"- direction_id: {direction.direction_id} ({direction.title})",
                f"- 核心假设: {direction.thesis}",
            ]
            if direction.seed_fields:
                focus_lines.append(f"- 推荐字段: {', '.join(direction.seed_fields)}")
            if direction.seed_operators:
                focus_lines.append(f"- 推荐算子: {', '.join(direction.seed_operators)}")
            if direction.best_expression:
                focus_lines.append(f"- 当前最佳表达式 (score={direction.best_score:.3f}): {direction.best_expression}")
            if direction.lessons:
                focus_lines.append(f"- 历史经验: {' | '.join(direction.lessons[-2:])}")
            focus_direction = "\n".join(focus_lines)
        else:
            focus_direction = ""

        admitted_lines = [
            f"- {fid} ({meta.get('route', '')}, dir={meta.get('direction', 1)}): {meta.get('qsearch_expression', '')}"
            for fid, meta in list(sorted(self.admitted_factors.items()))[:20]
        ]
        existing_summary = "\n".join(admitted_lines) if admitted_lines else "暂无已准入因子。"

        avoid_lines: list[str] = []
        exhausted = [
            d for d in self.directions.values()
            if d.status in ("exhausted", "saturated", "retired")
        ]
        for d in exhausted[:10]:
            note = d.lessons[-1] if d.lessons else d.thesis[:80]
            avoid_lines.append(f"- [已淘汰方向] {d.direction_id} ({d.title}): {note}")

        norm_regs = _normalize_regimes(target_regimes)
        recent_tried = [
            r for r in self.tried_expressions.values()
            if r.mode == mode and _normalize_regimes(r.target_regimes) == norm_regs and not r.admitted
        ]
        recent_tried = sorted(recent_tried, key=lambda r: r.score)[:15]
        if recent_tried:
            avoid_lines.append("- 已测试未通过表达式（勿重复输出）:")
            for r in recent_tried[:12]:
                avoid_lines.append(f"  * {r.expression} (fail={r.failed_gates[:2]})")

        avoid_summary = "\n".join(avoid_lines)
        return focus_direction, existing_summary, avoid_summary

    def build_frontier_summary(self) -> str:
        """Compact summary of entire ledger for LLM direction proposal."""
        lines = [
            f"累计已准入因子 ({len(self.admitted_factors)} 个):",
        ]
        for fid, meta in list(sorted(self.admitted_factors.items()))[:20]:
            lines.append(
                f"  - {fid} [{meta.get('route')}] {meta.get('qsearch_expression', '')}"
            )
        lines.append("方向状态台账:")
        for d in self.directions.values():
            lines.append(
                f"  - [{d.status}] {d.direction_id} ({d.mode}, {d.target_regimes}): "
                f"{d.title} | attempts={d.attempts}, admitted={d.admitted_count}, "
                f"near_miss={d.near_miss_count}, best={d.best_score:.3f}"
            )
        return "\n".join(lines)

    def record_release(self, manifest: dict[str, Any]) -> None:
        """Keep original admitted batches. Legacy entries alone never authorize release."""
        check_release(manifest)
        if manifest["factors"] and manifest not in self.release_manifests:
            self.release_manifests.append(deepcopy(manifest))

    def export_cumulative_manifest(
        self,
        output_path: str | Path,
        *,
        factor_compute_commit: str = "",
        factor_evaluation_commit: str = "",
        generated_at: str | None = None,
    ) -> dict[str, Any]:
        """Publish only verified batches admitted under the selected revision pair."""
        source = release_source(factor_compute_commit, factor_evaluation_commit, generated_at)
        factors: dict[str, Any] = {}
        for original in self.release_manifests:
            check_release(original)
            if any(original[key] != source[key] for key in ("factor_compute_commit", "factor_evaluation_commit")):
                continue
            for name, entry in original["factors"].items():
                if name in factors and factors[name] != entry:
                    raise ValueError(f"Conflicting releases for {name!r}")
                factors[name] = deepcopy(entry)
        return publish(factors, source, output_path)

    def summary_stats(self) -> dict[str, Any]:
        by_status: dict[str, int] = {s: 0 for s in VALID_DIRECTION_STATUSES}
        for d in self.directions.values():
            by_status[d.status] = by_status.get(d.status, 0) + 1
        return {
            "directions_total": len(self.directions),
            "directions_by_status": by_status,
            "tried_expressions_total": len(self.tried_expressions),
            "cumulative_admitted_total": len(self.admitted_factors),
            "runs_recorded": len(self.runs),
        }


__all__ = [
    "RESEARCH_MEMORY_SCHEMA",
    "DirectionRecord",
    "ResearchMemory",
    "TriedExpressionRecord",
    "default_seed_directions",
    "normalize_expr_key",
]
