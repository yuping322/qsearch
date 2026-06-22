"""Methodology — unified research methodology for qsearch.

This package formalizes the research methodology derived from 55 research
directions into a reusable, composable framework. It provides:

- Factor taxonomy (taxonomy.py)
- Search strategy decision tree (search_strategy.py)
- Evaluation protocol (evaluation_protocol.py)
- Portfolio methodology (portfolio_methodology.py)

Usage::

    from qsearch.methodology import FactorTaxonomy, SearchStrategy, EvaluationProtocol
"""

from qsearch.methodology.taxonomy import FactorTaxonomy, FactorCategory, ResearchDirection
from qsearch.methodology.search_strategy import SearchStrategy, SearchStrategyDecisionTree, SearchEngineType
from qsearch.methodology.evaluation_protocol import EvaluationProtocol, EvaluationStage, StageThreshold
from qsearch.methodology.portfolio_methodology import PortfolioMethodology, AllocationMethod, PortfolioMethodologyBuilder

__all__ = [
    "FactorTaxonomy", "FactorCategory", "ResearchDirection",
    "SearchStrategy", "SearchStrategyDecisionTree", "SearchEngineType",
    "EvaluationProtocol", "EvaluationStage", "StageThreshold",
    "PortfolioMethodology", "AllocationMethod", "PortfolioMethodologyBuilder",
]
