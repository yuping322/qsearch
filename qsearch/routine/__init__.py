"""qsearch.routine — 例行调度器包

将 Governor Phase 1-4 + Layer 7 (PortfolioBuilder) + Layer 8 (Monitor/Feedback)
合并为统一的每日/每周/每月例行程序。

用法:
  python -m qsearch.routine daily                # 端到端每日
  python -m qsearch.routine weekly               # 端到端每周
  python -m qsearch.routine monthly              # 端到端每月
  python -m qsearch.routine governor-daily       # Governor 专用每日
  python -m qsearch.routine governor-weekly      # Governor 专用每周
  python -m qsearch.routine governor-monthly     # Governor 专用每月
  python -m qsearch.routine auto                 # 自动检测到期任务
  python -m qsearch.routine status               # 查看运行状态
  python -m qsearch.routine daemon               # 守护模式
  python -m qsearch.routine setup-cron           # 生成 crontab
"""

from qsearch.routine._governor import GovernorRoutine
from qsearch.routine._e2e import EndToEndRoutine
from qsearch.routine._online import OnlineRoutine

__all__ = [
    "GovernorRoutine",
    "EndToEndRoutine",
    "OnlineRoutine",
]
