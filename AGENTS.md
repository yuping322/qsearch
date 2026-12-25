# QSearch v2 Agent 工作守则

## 仓库定位与边界

`qsearch` 是 **A 股因子发现与研究引擎**，只保留单一主干分支 `main`。历史遗留单仓模块与研究分支已归档至 tag `archive/pre-refactor-20261225`。

职责边界（严格单向依赖）：
- 数据底座：`quant-data-platform` (`qdata`，通过 `QDATA_ROOT` 读取；未入湖的候选另类数据通过 `qsearch.data.StagingDataProvider` 临时叠加与筛选)
- 数学原语：`quant-core`
- 无条件因子准入裁判：`factor-evaluation`（6/7-Gate）
- 条件因子准入与治理：`alpha-governor`（4 轴因果 regime + C1–C6 门禁，消费 `factor_manifest/1.1`）
- 组合优化与短周期准入：`factor-portfolio-engine` / `short-alpha-admission`（已拆出，不在本仓库内）

## 核心架构

- `qsearch/data/` — `QDataProvider` + `StagingDataProvider`（pre-`qdata` PIT overlay）+ `DynamicFieldCatalog`
- `qsearch/core/` — `field_registry`、`operators`、`regime`（零 I/O 严格因果 4 轴 regime）、`mining_mode`（`MiningProfile` SSOT）、`high_attack_profile`
- `qsearch/lib/` — 表达式解析（默认 `strict_causal=True`，支持 per-run `extra_fields`）与纯计算工具
- `qsearch/engine/` — `GASearch`（支持无条件 / 条件 regime 双模式）、`conditional_evaluator`、`fe_admission_bridge`（导出 `factor_manifest/1.1`）、`alt_data_screener`、`llm/`（DeepSeek 客户端，含 `max_calls` 预算上限与熔断）
- `qsearch/routine/` — `MiningRoutine`（无人值守 DeepSeek + GA + 因果审计 + 准入 + manifest 导出）
- `qsearch/cli/` — `qsearch routine` / `qsearch screen-alt` / `qsearch doctor`

## 安全与提交红线

- 严禁打印或提交 `DEEPSEEK_API_KEY`、`TUSHARE_TOKEN` 或任何凭证、缓存、运行产物。
- 严禁绕过 `strict_causal=True` 与 Gate 0 因果扰动审计。
- 不修改全球 SSOT `field_registry` 来塞入临时另类字段；统一走 `DynamicFieldCatalog` + `extra_fields`。
- 提交前必须通过：
  - AST 内部 import 检查（0 SyntaxErrors, 0 missing `qsearch.*` imports）
  - `ruff check`（v2 核心模块与新测试）
  - `pytest -q -m "not slow"`
