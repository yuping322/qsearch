"""production — QuantGPT 生产管线适配层

薄适配层，将 QuantGPT 的生产管线配置映射到 qsearch 已有能力。
不包含核心算法代码，全部复用 qsearch 已有模块。

用法:
  qsearch prod init     — 确认因子迁移状态
  qsearch prod weekly   — 周度选股 (复用 EndToEndRoutine)
  qsearch prod monthly  — 月度权重优化 (复用 EndToEndRoutine)
  qsearch prod daily    — 每日监控 (复用 DailyOrchestrator)
  qsearch prod decay    — 因子衰减检查 (复用 DecayMonitor)
  qsearch prod oos      — 样本外验证 (复用 purged_walk_forward_cv)
  qsearch prod status   — 管线状态检查

架构原则:
  - 零侵入 qsearch 核心模块
  - 所有胶水代码仅在此目录内
  - 核心能力全部委托给 qsearch.portfolio / qsearch.governor / qsearch.monitor 等
"""
