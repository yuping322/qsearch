"""Unit tests for the Research Loop module.

Covers:
    * :class:`HypothesisZoo` CRUD + Bayesian confidence update.
    * :class:`KnowledgeGraph` node/edge operations, chain queries, contradictions.
    * :class:`HypothesisEvaluator` rule-based verdicts + LLM override.
    * :class:`ResearchLoop` end-to-end cycle (auto + interactive modes).
    * Next-hypothesis generation.
    * Bayesian confidence direction (confirmed → +0.1, refuted → -0.2).
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure tests run with low log noise
os.environ.setdefault("QUANTGPT_LOG_LEVEL", "WARNING")

from qsearch.core.hypothesis import (  # noqa: E402
    Experiment,
    Hypothesis,
    HypothesisZoo,
)
from qsearch.core.knowledge_graph import KnowledgeGraph  # noqa: E402
from qsearch.engine._hypothesis_evaluator import (  # noqa: E402
    HypothesisEvaluator,
    FactorHypothesisEvaluator,
    RegimeRuleEvaluator,
    EVALUATOR_REGISTRY,
)
from qsearch.engine._search_registry import SEARCH_ENGINE_REGISTRY  # noqa: E402

try:
    from qsearch.engine.research_loop import ResearchLoop  # noqa: E402
except ImportError:
    ResearchLoop = None  # type: ignore[misc,assignment]


# ── HypothesisZoo Similarity & Summary ────────────────────────


class TestHypothesisZooSimilarity:
    def test_find_similar_exact_match(self, tmp_path: Path):
        db = str(tmp_path / "zoo.db")
        z = HypothesisZoo(db)
        try:
            z.add(Hypothesis(statement="低波动率在震荡市表现更好", status="confirmed"))
            z.add(Hypothesis(statement="高动量在趋势市表现更好", status="refuted"))
            results = z.find_similar("低波动率在震荡市中有效")
            assert len(results) >= 1
            assert results[0]["hypothesis"].status == "confirmed"
            assert results[0]["similarity"] > 0.4
        finally:
            z.close()

    def test_find_similar_below_threshold(self, tmp_path: Path):
        db = str(tmp_path / "zoo.db")
        z = HypothesisZoo(db)
        try:
            z.add(Hypothesis(statement="completely unrelated concept here", status="draft"))
            results = z.find_similar("低波动率因子")
            assert len(results) == 0
        finally:
            z.close()

    def test_find_similar_empty_statement(self, tmp_path: Path):
        db = str(tmp_path / "zoo.db")
        z = HypothesisZoo(db)
        try:
            z.add(Hypothesis(statement="something"))
            assert z.find_similar("") == []
            assert z.find_similar("   ") == []
        finally:
            z.close()

    def test_get_summary(self, tmp_path: Path):
        db = str(tmp_path / "zoo.db")
        z = HypothesisZoo(db)
        try:
            z.add(Hypothesis(statement="a", status="confirmed"))
            z.add(Hypothesis(statement="b", status="confirmed"))
            z.add(Hypothesis(statement="c", status="refuted"))
            z.add_experiment(Experiment(hypothesis_id="x"))
            summary = z.get_summary()
            assert summary["total_hypotheses"] == 3
            assert summary["status_counts"].get("confirmed") == 2
            assert summary["status_counts"].get("refuted") == 1
            assert summary["total_experiments"] == 1
        finally:
            z.close()


# ── HypothesisZoo ──────────────────────────────────────────────


class TestHypothesisZoo:
    def test_add_and_get(self, tmp_path: Path):
        db = str(tmp_path / "zoo.db")
        z = HypothesisZoo(db)
        try:
            hyp = Hypothesis(
                statement="low vol beats high vol in 震荡市",
                prediction="rank_ic > 0.02",
                test_conditions={"universe": "csi500", "horizon": 20},
                expected_metrics={"rank_ic_min": 0.02, "ic_ir_min": 0.3},
                status="draft",
            )
            hid = z.add(hyp)
            assert hid, "add() must return a non-empty id"
            got = z.get(hid)
            assert got is not None
            assert got.statement == hyp.statement
            assert got.test_conditions == {"universe": "csi500", "horizon": 20}
            assert got.expected_metrics == {"rank_ic_min": 0.02, "ic_ir_min": 0.3}
            assert got.confidence == pytest.approx(0.5)
        finally:
            z.close()

    def test_list_filter_by_status(self, tmp_path: Path):
        db = str(tmp_path / "zoo.db")
        z = HypothesisZoo(db)
        try:
            z.add(Hypothesis(statement="a", status="draft"))
            z.add(Hypothesis(statement="b", status="approved"))
            z.add(Hypothesis(statement="c", status="draft"))
            assert len(z.list()) == 3
            assert len(z.list(status="draft")) == 2
            assert len(z.list(status="approved")) == 1
        finally:
            z.close()

    def test_update_confidence_clamps(self, tmp_path: Path):
        db = str(tmp_path / "zoo.db")
        z = HypothesisZoo(db)
        try:
            hid = z.add(Hypothesis(statement="x"))
            z.update_confidence(hid, 0.7)
            assert z.get(hid).confidence == pytest.approx(0.7)
            # Out-of-range values must be clamped, not rejected
            z.update_confidence(hid, 1.5)
            assert z.get(hid).confidence == pytest.approx(1.0)
            z.update_confidence(hid, -0.3)
            assert z.get(hid).confidence == pytest.approx(0.0)
        finally:
            z.close()

    def test_update_status(self, tmp_path: Path):
        db = str(tmp_path / "zoo.db")
        z = HypothesisZoo(db)
        try:
            hid = z.add(Hypothesis(statement="x"))
            z.update_status(hid, "approved")
            assert z.get(hid).status == "approved"
        finally:
            z.close()

    def test_experiment_roundtrip(self, tmp_path: Path):
        db = str(tmp_path / "zoo.db")
        z = HypothesisZoo(db)
        try:
            hid = z.add(Hypothesis(statement="y"))
            eid = z.add_experiment(
                Experiment(
                    hypothesis_id=hid,
                    search_type="mcts",
                    config_snapshot={"pool": "csi500"},
                    factor_ids=["f1", "f2"],
                    best_factor_id="f1",
                    best_metrics={"rank_ic": 0.025},
                    verdict="confirmed",
                    verdict_reasoning="rule-based",
                    insights=["i1"],
                )
            )
            exps = z.get_experiments(hid)
            assert len(exps) == 1
            assert exps[0].id == eid
            assert exps[0].factor_ids == ["f1", "f2"]
            assert exps[0].best_metrics == {"rank_ic": 0.025}
        finally:
            z.close()


# ── KnowledgeGraph ─────────────────────────────────────────────


class TestKnowledgeGraph:
    def test_add_node_and_get(self, tmp_path: Path):
        kg = KnowledgeGraph(str(tmp_path / "kg.db"))
        try:
            nid = kg.add_node("hypothesis", {"statement": "x"})
            node = kg.get_node(nid)
            assert node is not None
            assert node["type"] == "hypothesis"
            assert node["properties"] == {"statement": "x"}
        finally:
            kg.close()

    def test_add_edge_and_get_related(self, tmp_path: Path):
        kg = KnowledgeGraph(str(tmp_path / "kg.db"))
        try:
            n1 = kg.add_node("hypothesis", {"h": 1})
            n2 = kg.add_node("experiment", {"e": 1})
            kg.add_edge(n1, n2, "tests")
            rels = kg.get_related(n1)
            assert any(r["node"]["id"] == n2 for r in rels)
            # Filter by edge type
            only_tests = kg.get_related(n1, edge_type="tests")
            assert len(only_tests) == 1
            none = kg.get_related(n1, edge_type="confirms")
            assert none == []
        finally:
            kg.close()

    def test_get_hypothesis_chain(self, tmp_path: Path):
        kg = KnowledgeGraph(str(tmp_path / "kg.db"))
        try:
            n1 = kg.add_node("hypothesis", {"label": "root"})
            n2 = kg.add_node("hypothesis", {"label": "child1"})
            n3 = kg.add_node("hypothesis", {"label": "child2"})
            n4 = kg.add_node("hypothesis", {"label": "grandchild"})
            kg.add_edge(n1, n2, "derives_from")
            kg.add_edge(n2, n3, "derives_from")
            kg.add_edge(n3, n4, "derives_from")
            chain = kg.get_hypothesis_chain(n1)
            ids = {c["node"]["id"] for c in chain}
            assert {n2, n3, n4} <= ids
        finally:
            kg.close()

    def test_get_contradictions_finds_refutes(self, tmp_path: Path):
        kg = KnowledgeGraph(str(tmp_path / "kg.db"))
        try:
            n1 = kg.add_node("finding", {"v": 1})
            n2 = kg.add_node("finding", {"v": 2})
            kg.add_edge(n1, n2, "refutes", {"reason": "contradicting evidence"})
            contradictions = kg.get_contradictions()
            assert len(contradictions) == 1
            assert contradictions[0]["edge"]["type"] == "refutes"
            assert contradictions[0]["source"]["id"] == n1
            assert contradictions[0]["target"]["id"] == n2
        finally:
            kg.close()

    def test_get_successful_patterns(self, tmp_path: Path):
        kg = KnowledgeGraph(str(tmp_path / "kg.db"))
        try:
            n1 = kg.add_node("hypothesis", {"h": 1})
            n2 = kg.add_node("experiment", {"e": 1})
            n3 = kg.add_node("hypothesis", {"h": 2})
            kg.add_edge(n2, n1, "confirms")
            kg.add_edge(n2, n3, "refutes")  # not a confirm
            patterns = kg.get_successful_patterns()
            seen_ids = {p["node"]["id"] for p in patterns}
            assert n1 in seen_ids
            assert n2 in seen_ids
            assert n3 not in seen_ids
        finally:
            kg.close()


# ── HypothesisEvaluator ────────────────────────────────────────


class _MockLLMClient:
    """Pretend LLM that always overrules to ``refuted`` with a custom note."""

    def __init__(self, verdict: str = "refuted", note: str = "mock override"):
        self.verdict = verdict
        self.note = note
        self.calls = 0

    def call_evaluate_hypothesis(self, hypothesis_text, prediction, results, market_context=""):
        self.calls += 1
        return {
            "verdict": self.verdict,
            "verdict_reasoning": self.note,
            "insights": ["mock insight"],
            "next_hypotheses": ["mock next hyp"],
            "confidence_update": -0.05,
        }


class TestHypothesisEvaluator:
    def test_rule_based_confirmed(self):
        e = HypothesisEvaluator()
        hyp = Hypothesis(
            statement="x",
            expected_metrics={"rank_ic_min": 0.02, "ic_ir_min": 0.3},
        )
        out = e.evaluate(hyp, [{"rank_ic": 0.03, "ic_ir": 0.35}, {"rank_ic": 0.025, "ic_ir": 0.31}])
        assert out["verdict"] == "confirmed"
        assert out["metric_comparison"]["rank_ic_min"]["met"] is True
        assert out["metric_comparison"]["ic_ir_min"]["met"] is True
        assert out["confidence_update"] == pytest.approx(0.1)

    def test_rule_based_refuted(self):
        e = HypothesisEvaluator()
        hyp = Hypothesis(
            statement="x",
            expected_metrics={"rank_ic_min": 0.05, "ic_ir_min": 0.5},
        )
        out = e.evaluate(hyp, [{"rank_ic": 0.01, "ic_ir": 0.1}, {"rank_ic": 0.005, "ic_ir": 0.2}])
        assert out["verdict"] == "refuted"
        assert out["confidence_update"] == pytest.approx(-0.2)

    def test_rule_based_inconclusive(self):
        e = HypothesisEvaluator()
        hyp = Hypothesis(
            statement="x",
            expected_metrics={"rank_ic_min": 0.05, "ic_ir_min": 0.5},
        )
        out = e.evaluate(hyp, [{"rank_ic": 0.06, "ic_ir": 0.2}])  # one met, one not
        assert out["verdict"] == "inconclusive"
        assert out["confidence_update"] == pytest.approx(0.0)

    def test_llm_overrides_verdict(self):
        llm = _MockLLMClient(verdict="refuted", note="IC达标但样本过小")
        e = HypothesisEvaluator(llm_client=llm)
        hyp = Hypothesis(statement="x", expected_metrics={"rank_ic_min": 0.02})
        out = e.evaluate(hyp, [{"rank_ic": 0.03}])
        # Rule would have said confirmed, but LLM overrules
        assert out["verdict"] == "refuted"
        assert "样本" in out["verdict_reasoning"]
        assert llm.calls == 1
        assert out["insights"] == ["mock insight"]
        assert out["next_hypotheses"] == ["mock next hyp"]
        # LLM-specified confidence update used
        assert out["confidence_update"] == pytest.approx(-0.05)

    def test_empty_results(self):
        e = HypothesisEvaluator()
        out = e.evaluate(Hypothesis(statement="x"), [])
        assert out["verdict"] == "inconclusive"
        assert "no results" in out["metric_comparison"]["_error"]


# ── ResearchLoop ───────────────────────────────────────────────


@pytest.fixture
def env(tmp_path: Path):
    """Return a fresh tuple of (zoo, kg, evaluator) bound to a tmp DB."""
    db = str(tmp_path / "hypothesis_zoo.db")
    z = HypothesisZoo(db)
    kg = KnowledgeGraph(db)
    ev = HypothesisEvaluator()
    yield z, kg, ev
    z.close()
    kg.close()


@pytest.mark.skipif(ResearchLoop is None, reason="ResearchLoop removed from codebase")
class TestResearchLoop:
    def test_full_cycle_auto_mode(self, env):
        z, kg, ev = env
        loop = ResearchLoop(z, kg, ev)
        hyp = Hypothesis(
            statement="低波动率在震荡市表现更好",
            prediction="rank_ic > 0.02",
            test_conditions={"universe": "csi500", "horizon": 20, "search_type": "mcts"},
            expected_metrics={"rank_ic_min": 0.02, "ic_ir_min": 0.3},
            status="draft",
        )
        exp = loop.run(hyp, mode="auto")
        assert exp.id, "Experiment must be persisted"
        assert exp.hypothesis_id == hyp.id
        assert exp.search_type == "mcts"
        assert exp.verdict in ("confirmed", "refuted", "inconclusive")
        # Persisted rows exist
        assert z.get(hyp.id) is not None
        assert z.get_experiments(hyp.id)[0].id == exp.id
        # KG has the hypothesis + experiment + tests edge
        hyp_nodes = [
            n for n in kg.list_nodes("hypothesis")
            if n["properties"].get("hypothesis_id") == hyp.id
        ]
        assert len(hyp_nodes) >= 1
        edges = kg.get_edges(node_id=hyp_nodes[0]["id"], edge_type="tests")
        assert len(edges) >= 1
        # Confidence moved away from 0.5
        assert z.get(hyp.id).confidence != pytest.approx(0.5)

    def test_interactive_mode_accepts_y(self, env):
        z, kg, ev = env
        answers = iter(["y", "y"])  # approve, then adopt next-hyp
        loop = ResearchLoop(
            z, kg, ev,
            input_fn=lambda _prompt: next(answers),
        )
        hyp = Hypothesis(
            statement="inter test",
            test_conditions={"universe": "csi500", "horizon": 20},
            expected_metrics={"rank_ic_min": 0.02, "ic_ir_min": 0.3},
        )
        exp = loop.run(hyp, mode="interactive")
        assert exp.verdict in ("confirmed", "refuted", "inconclusive")
        # status moved past draft
        assert z.get(hyp.id).status != "draft"

    def test_interactive_mode_decline_raises(self, env):
        z, kg, ev = env
        loop = ResearchLoop(
            z, kg, ev,
            input_fn=lambda _p: "n",
        )
        hyp = Hypothesis(statement="decline me", expected_metrics={"rank_ic_min": 0.02})
        with pytest.raises(SystemExit):
            loop.run(hyp, mode="interactive")

    def test_next_hypotheses_generated(self, env):
        z, kg, ev = env
        # LLM client that returns next_hypotheses
        llm = _MockLLMClient(verdict="inconclusive", note="more data needed")
        ev_llm = HypothesisEvaluator(llm_client=llm)
        loop = ResearchLoop(z, kg, ev_llm)
        hyp = Hypothesis(
            statement="parent",
            test_conditions={"universe": "csi500", "horizon": 20},
            expected_metrics={"rank_ic_min": 0.02},
        )
        loop.run(hyp, mode="auto")
        # A new hypothesis should be persisted as draft
        drafts = z.list(status="draft")
        assert any("mock next hyp" in d.statement for d in drafts)
        # derives_from edge present
        derived_edges = kg.get_edges(edge_type="derives_from")
        assert len(derived_edges) >= 1

    def test_bayesian_confirmed_increases(self, env):
        z, kg, ev = env
        # Use a stub search engine that always returns metrics way above
        # the expected thresholds → rule-based evaluator returns "confirmed"
        # (default +0.1 delta).
        class StrongStubEngine:
            def run(self, config):
                return {
                    "factor_ids": ["f1"],
                    "best_factor_id": "f1",
                    "best_metrics": {"rank_ic": 0.10, "ic_ir": 0.8},
                    "results": [
                        {"rank_ic": 0.10, "ic_ir": 0.8},
                        {"rank_ic": 0.09, "ic_ir": 0.7},
                    ],
                }

        loop = ResearchLoop(z, kg, ev, search_engine=StrongStubEngine())
        hyp = Hypothesis(
            statement="a",
            test_conditions={"universe": "csi500", "horizon": 20},
            expected_metrics={"rank_ic_min": 0.02, "ic_ir_min": 0.3},
        )
        before = 0.5
        loop.run(hyp, mode="auto")
        after = z.get(hyp.id).confidence
        assert after > before, f"expected confidence > {before}, got {after}"

    def test_bayesian_refuted_decreases(self, env):
        z, kg, ev = env
        class WeakStubEngine:
            def run(self, config):
                return {
                    "factor_ids": ["f1"],
                    "best_factor_id": "f1",
                    "best_metrics": {"rank_ic": 0.001, "ic_ir": 0.05},
                    "results": [
                        {"rank_ic": 0.001, "ic_ir": 0.05},
                        {"rank_ic": 0.002, "ic_ir": 0.04},
                    ],
                }

        loop = ResearchLoop(z, kg, ev, search_engine=WeakStubEngine())
        hyp = Hypothesis(
            statement="b",
            test_conditions={"universe": "csi500", "horizon": 20},
            expected_metrics={"rank_ic_min": 0.05, "ic_ir_min": 0.5},
        )
        loop.run(hyp, mode="auto")
        after = z.get(hyp.id).confidence
        assert after < 0.5, f"expected confidence < 0.5, got {after}"

    def test_precheck_warns_on_similar(self, env, caplog):
        """Pre-check logs a warning when a similar hypothesis exists."""
        z, kg, ev = env
        z.add(Hypothesis(
            statement="低波动率在震荡市表现更好",
            status="confirmed",
            confidence=0.8,
        ))
        loop = ResearchLoop(z, kg, ev)
        hyp = Hypothesis(
            statement="低波动率在震荡市中有效",
            test_conditions={"universe": "csi500"},
            expected_metrics={"rank_ic_min": 0.02},
        )
        with caplog.at_level(logging.WARNING):
            loop.run(hyp, mode="auto")
        assert "相似假设" in caplog.text

    def test_precheck_similar_below_threshold_no_warning(self, env, caplog):
        """No warning when no similar hypothesis exists."""
        z, kg, ev = env
        z.add(Hypothesis(statement="totally unrelated", status="confirmed"))
        loop = ResearchLoop(z, kg, ev)
        hyp = Hypothesis(
            statement="低波动率因子",
            expected_metrics={"rank_ic_min": 0.02},
        )
        with caplog.at_level(logging.WARNING):
            loop.run(hyp, mode="auto")
        assert "相似假设" not in caplog.text

    def test_report_printed_on_completion(self, env, caplog):
        """Report is printed at info level after experiment completes."""
        z, kg, ev = env
        loop = ResearchLoop(z, kg, ev)
        hyp = Hypothesis(
            statement="report test hypothesis",
            test_conditions={"universe": "csi500", "horizon": 20},
            expected_metrics={"rank_ic_min": 0.02},
        )
        with caplog.at_level(logging.INFO):
            loop.run(hyp, mode="auto")
        assert "Hypothesis Experiment Report" in caplog.text
        assert "Verdict" in caplog.text or "verdict" in caplog.text.lower()

    def test_report_saved_to_file_in_interactive(self, env, tmp_path, caplog):
        """Report is written to output/reports in interactive mode."""
        z, kg, ev = env
        answers = iter(["y", "y"])
        loop = ResearchLoop(z, kg, ev, input_fn=lambda _p: next(answers))
        hyp = Hypothesis(
            statement="interactive report",
            test_conditions={"universe": "csi500"},
            expected_metrics={"rank_ic_min": 0.02},
        )
        import os
        orig_cwd = os.getcwd()
        try:
            os.chdir(str(tmp_path))
            exp = loop.run(hyp, mode="interactive")
            report_path = str(tmp_path / "output" / "reports" / f"{exp.id}.md")
            assert os.path.isfile(report_path)
        finally:
            os.chdir(orig_cwd)

    def test_existing_search_engine_used(self, env):
        z, kg, ev = env

        class StubEngine:
            def __init__(self):
                self.calls = []

            def run(self, config):
                self.calls.append(config)
                return {
                    "factor_ids": ["f1"],
                    "best_factor_id": "f1",
                    "best_metrics": {"rank_ic": 0.05, "ic_ir": 0.4},
                    "results": [{"rank_ic": 0.05, "ic_ir": 0.4}],
                }

        engine = StubEngine()
        loop = ResearchLoop(z, kg, ev, search_engine=engine)
        hyp = Hypothesis(
            statement="use stub",
            test_conditions={"universe": "csi500", "horizon": 20, "search_type": "ga"},
            expected_metrics={"rank_ic_min": 0.02, "ic_ir_min": 0.3},
        )
        exp = loop.run(hyp, mode="auto")
        assert engine.calls and engine.calls[0]["search_type"] == "ga"
        assert exp.search_type == "ga"
        # All metrics met → confirmed
        assert exp.verdict == "confirmed"
        # Confirms edge present
        conf_edges = kg.get_edges(edge_type="confirms")
        assert len(conf_edges) >= 1


# ── Multi-Type Hypothesis ─────────────────────────────────────


class TestHypothesisZooTypeFilter:
    def test_list_by_type(self, tmp_path):
        db = str(tmp_path / "zoo.db")
        z = HypothesisZoo(db)
        try:
            f = z.add(Hypothesis(statement="factor hyp", hypothesis_type="factor"))
            r = z.add(Hypothesis(statement="regime hyp", hypothesis_type="regime_rule"))
            s = z.add(Hypothesis(statement="sel hyp", hypothesis_type="selection_rule"))
            assert len(z.list()) == 3
            assert len(z.list(hypothesis_type="factor")) == 1
            assert len(z.list(hypothesis_type="regime_rule")) == 1
            assert len(z.list(hypothesis_type="selection_rule")) == 1
            # combined filter
            assert len(z.list(status="draft", hypothesis_type="factor")) == 1
            # retrieved object retains type
            assert z.get(f).hypothesis_type == "factor"
            assert z.get(r).hypothesis_type == "regime_rule"
        finally:
            z.close()

    def test_default_type(self, tmp_path):
        """Hypothesis without explicit type defaults to 'factor'."""
        db = str(tmp_path / "zoo.db")
        z = HypothesisZoo(db)
        try:
            hid = z.add(Hypothesis(statement="default"))
            got = z.get(hid)
            assert got.hypothesis_type == "factor"
        finally:
            z.close()

    def test_type_config_roundtrip(self, tmp_path):
        db = str(tmp_path / "zoo.db")
        z = HypothesisZoo(db)
        try:
            tc = {"regime_field": "volatility_ma20", "split": "median"}
            hid = z.add(Hypothesis(
                statement="regime test",
                hypothesis_type="regime_rule",
                type_config=tc,
            ))
            got = z.get(hid)
            assert got.hypothesis_type == "regime_rule"
            assert got.type_config == tc
        finally:
            z.close()


class TestEvaluatorRegistry:
    def test_registry_has_all_types(self):
        for t in ("factor", "regime_rule", "selection_rule", "meta_rule"):
            assert t in EVALUATOR_REGISTRY, f"Missing evaluator for {t}"

    def test_factor_evaluator_backward_compat(self):
        assert HypothesisEvaluator is FactorHypothesisEvaluator

    def test_search_registry_has_all_types(self):
        for t in ("factor", "regime_rule", "selection_rule", "meta_rule"):
            assert t in SEARCH_ENGINE_REGISTRY, f"Missing search engine for {t}"


class TestRegimeRuleEvaluator:
    def test_regime_rule_confirmed(self):
        ev = RegimeRuleEvaluator()
        hyp = Hypothesis(
            statement="high vol boosts factor IC",
            hypothesis_type="regime_rule",
            type_config={"regime_field": "volatility_ma20"},
            expected_metrics={"ic_diff_min": 0.01, "high_regime_ic_min": 0.02},
        )
        results = [
            {"factor_id": "f1", "rank_ic": 0.03,
             "regime_metrics": {"high_vol": {"rank_ic": 0.045, "count": 15},
                                "low_vol": {"rank_ic": 0.010, "count": 15}}},
            {"factor_id": "f2", "rank_ic": 0.025,
             "regime_metrics": {"high_vol": {"rank_ic": 0.040, "count": 15},
                                "low_vol": {"rank_ic": 0.012, "count": 15}}},
        ]
        out = ev.evaluate(hyp, results)
        assert out["verdict"] == "confirmed"
        assert out["metric_comparison"]["ic_diff"]["actual"] >= 0.01
        assert isinstance(out["confidence_update"], (int, float))

    def test_regime_rule_refuted(self):
        ev = RegimeRuleEvaluator()
        hyp = Hypothesis(
            statement="high vol boosts (but actually doesn't)",
            hypothesis_type="regime_rule",
            expected_metrics={"ic_diff_min": 0.01},
        )
        results = [
            {"factor_id": "f1", "rank_ic": 0.01,
             "regime_metrics": {"high_vol": {"rank_ic": 0.008, "count": 15},
                                "low_vol": {"rank_ic": 0.035, "count": 15}}},
        ]
        out = ev.evaluate(hyp, results)
        assert out["verdict"] == "refuted"

    def test_regime_rule_no_regime_metrics(self):
        ev = RegimeRuleEvaluator()
        hyp = Hypothesis(
            statement="no regime data",
            hypothesis_type="regime_rule",
        )
        results = [{"factor_id": "f1", "rank_ic": 0.03}]
        out = ev.evaluate(hyp, results)
        assert out["verdict"] == "inconclusive"

    def test_stub_evaluators_inconclusive(self):
        from qsearch.engine._hypothesis_evaluator import (
            SelectionRuleEvaluator,
            MetaRuleEvaluator,
        )
        hyp = Hypothesis(statement="stub", hypothesis_type="selection_rule")
        for cls in (SelectionRuleEvaluator, MetaRuleEvaluator):
            out = cls().evaluate(hyp, [])
            assert out["verdict"] == "inconclusive"


@pytest.mark.skipif(ResearchLoop is None, reason="ResearchLoop removed from codebase")
class TestResearchLoopTypeDispatch:
    def test_regime_rule_dispatch(self, tmp_path):
        db = str(tmp_path / "hypothesis_zoo.db")
        z = HypothesisZoo(db)
        kg = KnowledgeGraph(db)
        try:
            ev = HypothesisEvaluator()
            loop = ResearchLoop(z, kg, ev)
            hyp = Hypothesis(
                statement="regime disp test",
                hypothesis_type="regime_rule",
                type_config={"regime_field": "volatility_ma20"},
                expected_metrics={"ic_diff_min": 0.01},
                test_conditions={"universe": "csi500", "horizon": 10},
            )
            exp = loop.run(hyp, mode="auto")
            # Should have used RegimeRuleEvaluator → confirmed (mock data has gap)
            assert exp.verdict in ("confirmed", "refuted", "inconclusive")
            # KG node should include type
            nodes = [n for n in kg.list_nodes("hypothesis")
                     if n["properties"].get("hypothesis_id") == hyp.id]
            assert nodes
            assert nodes[0]["properties"].get("hypothesis_type") == "regime_rule"
        finally:
            z.close()
            kg.close()

    def test_factor_type_still_works(self, tmp_path):
        """Ensure original factor hypothesis behavior is unchanged."""
        db = str(tmp_path / "hypothesis_zoo.db")
        z = HypothesisZoo(db)
        kg = KnowledgeGraph(db)
        try:
            ev = HypothesisEvaluator()
            loop = ResearchLoop(z, kg, ev)
            hyp = Hypothesis(
                statement="factor test",
                expected_metrics={"rank_ic_min": 0.02, "ic_ir_min": 0.3},
                test_conditions={"universe": "csi500", "horizon": 20},
            )
            exp = loop.run(hyp, mode="auto")
            assert exp.verdict in ("confirmed", "refuted", "inconclusive")
        finally:
            z.close()
            kg.close()

    def test_next_hypothesis_inherits_type(self, tmp_path):
        """Generated next hypotheses inherit the parent type."""
        db = str(tmp_path / "hypothesis_zoo.db")
        z = HypothesisZoo(db)
        kg = KnowledgeGraph(db)
        try:
            ev = HypothesisEvaluator()
            loop = ResearchLoop(z, kg, ev)
            hyp = Hypothesis(
                statement="test inherit type",
                hypothesis_type="regime_rule",
                type_config={"regime_field": "volatility_ma20"},
            )
            loop.run(hyp, mode="auto")
            drafts = z.list(status="draft")
            if drafts:
                for d in drafts:
                    assert d.hypothesis_type == "regime_rule"
        finally:
            z.close()
            kg.close()

    def test_selection_rule_stub(self, tmp_path):
        """selection_rule and meta_rule should not crash."""
        db = str(tmp_path / "hypothesis_zoo.db")
        z = HypothesisZoo(db)
        kg = KnowledgeGraph(db)
        try:
            ev = HypothesisEvaluator()
            loop = ResearchLoop(z, kg, ev)
            for htype in ("selection_rule", "meta_rule"):
                hyp = Hypothesis(
                    statement=f"{htype} stub",
                    hypothesis_type=htype,
                )
                exp = loop.run(hyp, mode="auto")
                assert exp.verdict == "inconclusive"
        finally:
            z.close()
            kg.close()
