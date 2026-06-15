# QSearch Agent 工作守则

## 文档管理 — SSOT 原则

任何架构/设计信息只在一个 `.md` 文件中定义。修改时遵循以下映射：

| 内容 | 唯一位置 |
|------|---------|
| 分层架构（各层职责、允许的依赖） | `docs/QSEARCH_ARCHITECTURE.md §3` |
| 关键设计决策 | `docs/QSEARCH_ARCHITECTURE.md §8.7` |
| Layer 7/8 详细设计 | `docs/QSEARCH_ARCHITECTURE.md §8.5` / `§8.6` |
| 增量/补充设计 | `docs/QSEARCH_DEEP_DESIGN.md`（仅增量，不重复架构文档） |
| E2E 例行流程设计 | `docs/E2E_ARCHITECTURE.md`（仅增量，不重复架构文档） |
| ADR 决策 | `docs/adr/` 下对应文件 |
| Agent 快速上手上文 | `CONTEXT.md`（精简，不重复架构文档内容） |
| Routine 调度器说明 | `qsearch/routine/README.md` |
| 术语表 / 领域语言 | `CONTEXT.md §语言` |

**禁止复制粘贴**：引用其他文档时使用交叉引用（`详见 docs/X.md §Y`），不重复粘贴内容。

## 代码清理

- 已确认无引用方的 deprecated shim 直接删除
- 删除 shim 后同步更新 `CONTEXT.md` 中的状态标注和相关 ADR
- 不提交运行时生成的报告文件（`output/*.md`、`FACTOR_INVENTORY.md` 等）

## 修改检查清单

修改代码或文档前自查：
1. 这个信息是否已在别处定义？（查上面的 SSOT 映射表）
2. 如果已有，用交叉引用代替复制粘贴
3. 如果是新信息，写入正确的唯一位置

## strategy/ 遗留层审计结果（2026-06-14）

| 文件 | 行数 | 外部引用 | 状态 |
|------|------|---------|------|
| `_monitor.py` | 399 | 无 | **可删除** — 与 `monitor/` 重复 |
| `_pipeline.py` | 358 | 无 | **可删除** — 与 `pipeline/` 重复 |
| `_registry.py` | 126 | 无 | **可删除** — 与 `engine/zoo` 重复 |
| `_config.py` | — | 无 | 评估中 |
| `_correlation.py` | — | 无 | 评估中 |
| `_grading.py` | — | 无 | 评估中 |
| `_loader.py` | — | 无 | 评估中 |
| `_master.py` | — | 无 | 评估中 |
| `_reporting.py` | — | 无 | 评估中 |
| `_runner.py` | — | 无 | 评估中 |
| `_selector.py` | — | 无 | 评估中 |
| `_tier.py` | — | CLI (`cli/tier.py`) | **保留** |
| `_tier_pipeline.py` | 679 | CLI (`cli/tier.py`) | **保留** |
| `_universe.py` | — | 无 | 评估中 |

**清理计划**: 确认 `_monitor.py` / `_pipeline.py` / `_registry.py` 无功能差异后删除。
