"""QuantGPT Strategy Layer — 因子挖掘 + 管理管线。

用法:
    # 统一因子目录
    from qgrid.strategy import FactorCatalog
    catalog = FactorCatalog()
    catalog.discover().classify_all()
    catalog.print_report()

    # 多池子管线
    from qgrid.strategy import MultiPoolPipeline
    pipeline = MultiPoolPipeline()
    pipeline.configure().discover().run()

    # 监控
    from qgrid.strategy import FactorMonitor
    monitor = FactorMonitor()
    report = monitor.check_all()
    FactorMonitor.report(report)

    # 已有 API
    results = run_mining(factors, pool="csi500", horizon=5)
"""

from qgrid.strategy._config import MiningConfig, FactorSpec, normalize_factors
from qgrid.strategy._grading import grade_aplus, grade_simple
from qgrid.strategy._reporting import print_summary, save_json, export_yaml
from qgrid.strategy._runner import run_mining, MiningResult
from qgrid.strategy._selector import select_diverse, screen_candidates, merge_portfolio

__all__ = [
    "MiningConfig", "FactorSpec", "MiningResult", "run_mining",
    "grade_aplus", "grade_simple",
    "print_summary", "save_json", "export_yaml",
    "select_diverse", "screen_candidates", "merge_portfolio",
]

# ── Registry + YAML Loader ──
from qgrid.strategy._registry import FactorRegistry, RegistryEntry
from qgrid.strategy._loader import load_yaml, list_groups

__all__ += ["FactorRegistry", "RegistryEntry", "load_yaml", "list_groups"]

# ── Master Catalog ──
from qgrid.strategy._master import FactorCatalog, FactorDef, FactorStyle, LifecycleStatus, EvalSnapshot

__all__ += ["FactorCatalog", "FactorDef", "FactorStyle", "LifecycleStatus", "EvalSnapshot"]

# ── Pipeline ──
from qgrid.strategy._pipeline import MultiPoolPipeline, EvalConfig, MultiPoolResult, PipelineReport

__all__ += ["MultiPoolPipeline", "EvalConfig", "MultiPoolResult", "PipelineReport"]

# ── Monitor ──
from qgrid.strategy._monitor import FactorMonitor, FactorHealth, MonitorReport

__all__ += ["FactorMonitor", "FactorHealth", "MonitorReport"]

# ── Universe ──
from qgrid.strategy._universe import FactorUniverse, FactorEvalSummary, UniverseReport

__all__ += ["FactorUniverse", "FactorEvalSummary", "UniverseReport"]
