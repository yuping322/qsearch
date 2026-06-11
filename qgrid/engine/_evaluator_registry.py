"""Evaluator protocol and type-dispatch registry.

Each hypothesis type maps to an evaluator class that implements
:class:`HypothesisEvaluatorProtocol`.  The registry is populated at import
time by the evaluator modules that register themselves.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class HypothesisEvaluatorProtocol(Protocol):
    """All type-specific evaluators must satisfy this protocol.

    The single public method is ``evaluate(hypothesis, results)``,
    which returns the standard evaluation envelope dict.
    """

    def evaluate(self, hypothesis: Any, results: list[dict]) -> dict:
        ...


EVALUATOR_REGISTRY: dict[str, type] = {}
"""Maps ``hypothesis_type`` → evaluator *class*.

The Research Loop instantiates the class on demand, passing it the
``llm_client`` (and optionally a ``data_provider``).
"""
