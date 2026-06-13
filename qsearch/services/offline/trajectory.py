"""Backward-compat re-export — trajectory analysis moved to qsearch.lib._trajectory."""
from qsearch.lib._trajectory import TrajectoryMetrics, analyze_trajectory  # noqa: F401

__all__ = ["TrajectoryMetrics", "analyze_trajectory"]
