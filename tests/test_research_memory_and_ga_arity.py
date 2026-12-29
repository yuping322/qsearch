"""Tests for GA arity/causality safety, LLM direction prompts, and cumulative ResearchMemory."""

from __future__ import annotations

import json
import random
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from qsearch.core.mining_mode import unconditional_profile
from qsearch.engine.ga import search as ga_mod
from qsearch.engine.llm.client import DeepSeekClient, build_mining_prompt
from qsearch.routine import (
    DirectionRecord,
    MiningRoutine,
    MiningRoutineConfig,
    ResearchMemory,
)


def test_ga_mutation_and_crossover_500_trials_arity_safe() -> None:
    rng = random.Random(20261225)
    random.seed(20261225)
    seeds = [
        "rank(ts_mean(close, 20))",
        "-rank(ts_std(returns, 20) / (ts_mean(returns, 20) + 0.001))",
        "rank(ts_corr(close, volume, 10))",
        "negate(rank(ts_delta(volume, 5)))",
        "rank(div(close, add(abs(ts_std(returns, 60)), 0.01)))",
        "rank(ts_mean(max(open, close), 10))",
        "rank(vpd(close, volume, 10))",
    ]
    theme_ops = {"rank", "zscore", "ts_mean", "ts_std", "ts_rank", "ts_corr", "ts_cov", "add", "sub", "mul", "div"}

    for _ in range(500):
        a = rng.choice(seeds)
        b = rng.choice(seeds)
        m1 = ga_mod._mutate_change_op(a)
        assert ga_mod._validate_expression(m1), f"_mutate_change_op produced invalid: {m1}"
        m2 = ga_mod.theme_weighted_mutation(a, [], all_theme_ops=theme_ops)
        assert ga_mod._validate_expression(m2), f"theme_weighted_mutation produced invalid: {m2}"
        m3 = ga_mod.mutate(a, prob=1.0)
        assert ga_mod._validate_expression(m3), f"mutate produced invalid: {m3}"
        c1, c2 = ga_mod._valid_crossover(a, b)
        assert ga_mod._validate_expression(c1), f"_valid_crossover c1 invalid: {c1}"
        assert ga_mod._validate_expression(c2), f"_valid_crossover c2 invalid: {c2}"

    # Explicitly verify negative lookahead windows and wrong arity are rejected
    assert not ga_mod._validate_expression("ts_shift(close, -1)")
    assert not ga_mod._validate_expression("ts_mean(close, -5)")
    assert not ga_mod._validate_expression("sqrt(close, 20)")
    assert not ga_mod._validate_expression("ts_corr(close, 20)")
    assert not ga_mod._validate_expression("max(open, close, 20)")


def test_find_subtree_boundaries_includes_function_name() -> None:
    expr = "rank(ts_mean(close, 20))"
    bounds = [expr[s:e] for s, e in ga_mod._find_subtree_boundaries(expr)]
    assert "ts_mean(close, 20)" in bounds
    assert "rank(ts_mean(close, 20))" in bounds


def test_build_mining_prompt_includes_direction_rule_and_frontier_context() -> None:
    prof = unconditional_profile(primary_horizon=20, horizons=(20,))
    sys_p, usr_p = build_mining_prompt(
        prof,
        allowed_fields=["close", "volume", "dividend_yield"],
        existing_summary="low_turnover_20d",
        focus_direction="dividend_vol_adjusted",
        avoid_summary="naive_amihud_illiq",
        n=4,
    )
    assert "negate" in sys_p and "direction 必须填 1" in sys_p
    assert "dividend_vol_adjusted" in usr_p
    assert "naive_amihud_illiq" in usr_p
    assert "low_turnover_20d" in usr_p


def test_deepseek_propose_new_directions_parses_json() -> None:
    client = DeepSeekClient(api_key="dummy", max_calls=2)
    mock_resp = json.dumps(
        [
            {
                "direction_id": "tail_skew_reversal",
                "title": "尾部偏度反转",
                "thesis": "捕捉极端收益偏度后的均值回归。",
                "seed_operators": ["rank", "ts_std", "ts_delta"],
                "seed_fields": ["returns", "volume"],
                "mode": "unconditional",
                "target_regimes": [],
            }
        ],
        ensure_ascii=False,
    )
    client._call = MagicMock(return_value=f"```json\n{mock_resp}\n```")  # type: ignore[method-assign]
    out = client.propose_new_directions("memory summary", allowed_fields=["returns", "volume"], n=1)
    assert len(out) == 1
    assert out[0]["direction_id"] == "tail_skew_reversal"
    assert out[0]["target_regimes"] == []


def test_research_memory_dedup_pruning_and_scheduling(tmp_path: Path) -> None:
    d_dead = DirectionRecord(direction_id="dead_dir", title="Dead", thesis="No signal", mode="unconditional")
    d_good = DirectionRecord(direction_id="good_dir", title="Good", thesis="Strong signal", mode="unconditional")
    d_fresh = DirectionRecord(direction_id="fresh_dir", title="Fresh", thesis="Untested", mode="unconditional")
    mem = ResearchMemory(directions=[d_dead, d_good, d_fresh])

    # Unexplored-first scheduling
    first = mem.select_next_directions("unconditional", (), k=1)
    assert first[0].direction_id in {"dead_dir", "fresh_dir", "good_dir"}

    # Zero-yield run 1 -> active; run 2 -> exhausted (pruned!)
    u1 = mem.record_direction_outcome(
        "dead_dir",
        run_id="r1",
        outcomes=[{"name": "f1", "expression": "rank(close + 1)", "admitted": False, "icir": 0.1, "neut_icir": 0.1, "failed_gates": ["gate2_predictive_power"]}],
        dead_end_zero_yield_limit=2,
    )
    assert u1["new_status"] == "active"
    assert mem.has_tried("  RANK( close+1 )  ", "unconditional", ())

    u2 = mem.record_direction_outcome(
        "dead_dir",
        run_id="r2",
        outcomes=[{"name": "f2", "expression": "rank(close + 2)", "admitted": False, "icir": 0.05, "neut_icir": 0.05, "failed_gates": ["gate2_predictive_power"]}],
        dead_end_zero_yield_limit=2,
    )
    assert u2["pruned"] is True
    assert mem.directions["dead_dir"].status == "exhausted"

    # Pruned direction is never selected again
    remaining_ids = {d.direction_id for d in mem.select_next_directions("unconditional", (), k=10)}
    assert "dead_dir" not in remaining_ids

    # Near-miss stays promising
    u_good = mem.record_direction_outcome(
        "good_dir",
        run_id="r2",
        outcomes=[{"name": "fg", "expression": "rank(dividend_yield)", "admitted": False, "icir": 0.76, "neut_icir": 1.26, "failed_gates": ["gate_batch_fdr"]}],
        dead_end_zero_yield_limit=2,
    )
    assert u_good["new_status"] == "promising"

    # Round-trip save/load atomically
    mem_file = tmp_path / "mem.json"
    mem.save(mem_file)
    reloaded = ResearchMemory.load(mem_file)
    assert reloaded.directions["dead_dir"].status == "exhausted"
    assert reloaded.directions["good_dir"].status == "promising"
    assert reloaded.has_tried("rank(close+1)", "unconditional", ())


def test_mining_routine_accumulates_across_consecutive_runs(tmp_path: Path) -> None:
    mem_path = tmp_path / "research_memory.json"
    cum_path = tmp_path / "cumulative_manifest.json"
    cfg = MiningRoutineConfig(
        modes=("unconditional",),
        llm_provider="mock",
        llm_candidates_per_mode=2,
        ga_population=6,
        ga_generations=1,
        horizon=5,
        max_iterations=2,
        output_dir=str(tmp_path / "out"),
        memory_path=str(mem_path),
        cumulative_manifest_path=str(cum_path),
        seed=11,
        dry_run=True,
    )
    res1 = MiningRoutine(cfg).run()
    assert not mem_path.exists() and not cum_path.exists()
    assert Path(res1.summary["memory_path"]).exists()
    assert Path(res1.summary["cumulative_manifest_path"]).exists()
    assert res1.summary["iterations_run"] == 2
    assert len(res1.summary["directions_explored"]) == 2
    assert res1.summary["memory_stats"]["runs_recorded"] == 1

    res2 = MiningRoutine(cfg).run()
    assert res2.summary["memory_stats"]["runs_recorded"] == 2
    assert res2.summary["skipped_duplicate_expressions"] >= 1


def test_repo_seeded_cumulative_manifest_is_archived_not_promoted(tmp_path: Path) -> None:
    ag_contracts = pytest.importorskip("alpha_governor.contracts")
    repo_root = Path(__file__).resolve().parents[1]
    mem_path = repo_root / "state" / "research_memory.json"
    man_path = repo_root / "state" / "legacy" / "cumulative_factor_manifest.json"
    assert mem_path.exists()
    assert man_path.exists()

    mem = ResearchMemory.load(mem_path)
    stats = mem.summary_stats()
    assert stats["cumulative_admitted_total"] >= 7
    assert stats["directions_by_status"]["exhausted"] >= 2
    assert stats["directions_by_status"]["unexplored"] >= 4

    from qsearch.routine.promotion import load_promoted_specs

    with pytest.raises(ValueError):
        ag_contracts.load_factor_metas_from_manifest(man_path, require_gate6_pass=True)
    assert load_promoted_specs(man_path) == ()
    # A new pair of revisions cannot re-certify historical research records.
    legacy = ResearchMemory(admitted_factors=mem.admitted_factors)
    artifact = legacy.export_cumulative_manifest(
        tmp_path / "cum.json", factor_compute_commit="1" * 40, factor_evaluation_commit="2" * 40,
    )
    assert artifact["factors"] == {}
    assert len(legacy.admitted_factors) >= 7


def test_research_memory_saturates_promising_direction_and_expands_unexplored() -> None:
    d_p1 = DirectionRecord(direction_id="p1", title="P1", thesis="Promising 1", mode="unconditional", status="promising", admitted_count=1, attempts=1)
    d_p2 = DirectionRecord(direction_id="p2", title="P2", thesis="Promising 2", mode="unconditional", status="promising", admitted_count=1, attempts=1)
    d_p3 = DirectionRecord(direction_id="p3", title="P3", thesis="Promising 3", mode="unconditional", status="promising", admitted_count=1, attempts=1)
    d_u1 = DirectionRecord(direction_id="u1", title="U1", thesis="Unexplored 1", mode="unconditional", status="unexplored")
    mem = ResearchMemory(directions=[d_p1, d_p2, d_p3, d_u1])

    # Even with 3 promising directions, unexplored < 2 must trigger frontier expansion
    assert mem.needs_frontier_expansion("unconditional", (), min_available=2) is True

    # Two consecutive zero-yield runs saturate a promising direction without losing admitted factors
    mem.admitted_factors["p1_hit"] = {"route": "GATE_ONLY", "direction": 1, "best_horizon": 20, "gate6_pass": True, "qsearch_expression": "rank(close)"}
    u1 = mem.record_direction_outcome(
        "p1",
        run_id="r1",
        outcomes=[{"name": "x1", "expression": "rank(open)", "admitted": False, "icir": 0.1, "neut_icir": 0.1, "failed_gates": ["gate2_predictive_power"]}],
        dead_end_zero_yield_limit=2,
        max_attempts_per_direction=5,
    )
    assert u1["new_status"] == "active"
    u2 = mem.record_direction_outcome(
        "p1",
        run_id="r2",
        outcomes=[{"name": "x2", "expression": "rank(low)", "admitted": False, "icir": 0.1, "neut_icir": 0.1, "failed_gates": ["gate2_predictive_power"]}],
        dead_end_zero_yield_limit=2,
        max_attempts_per_direction=5,
    )
    assert u2["new_status"] == "saturated"
    assert u2["saturated"] is True
    assert "p1_hit" in mem.admitted_factors
    assert "p1" not in {d.direction_id for d in mem.select_next_directions("unconditional", (), k=10)}

    # Hard max_attempts_per_direction cap also saturates even when yielding near-misses
    d_p2.attempts = 4
    u3 = mem.record_direction_outcome(
        "p2",
        run_id="r3",
        outcomes=[{"name": "x3", "expression": "rank(high)", "admitted": False, "icir": 0.78, "neut_icir": 1.1, "failed_gates": ["gate_batch_fdr"]}],
        dead_end_zero_yield_limit=2,
        max_attempts_per_direction=5,
    )
    assert u3["new_status"] == "saturated"
    assert u3["saturated"] is True
    assert "p2" not in {d.direction_id for d in mem.select_next_directions("unconditional", (), k=10)}

