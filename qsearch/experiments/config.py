"""Experiments config — re-export of the canonical ExperimentConfig.

Re-exports :class:`ExperimentConfig` from the core WQ config so that
``import qsearch.experiments.config`` provides the public surface that
the broader config test suite expects.
"""
from qsearch.core.config.wq import ExperimentConfig

__all__ = ["ExperimentConfig"]
