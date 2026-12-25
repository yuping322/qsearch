# QSearch v2 — A 股量化因子发现引擎

QSearch v2 专注 **因子发现、严格因果校验、另类数据源入湖前筛选、以及自动化例行挖掘**，向 `factor-evaluation`、`factor-compute` 与 `alpha-governor` 导出标准 `factor_manifest/1.1` 契约。

## 四大核心能力

1. **单主干精简架构（`main`）**：已清理全部历史研究分支及已拆出模块（`strategy/`、`portfolio/`、`production/`、`governor/`、`monitor/`、`wq/`、`api/` 等），归档快照见 tag `archive/pre-refactor-20261225`。
2. **普通因子 vs 条件因子分离挖掘**：
   - `unconditional`（目标路由 `MAIN_POOL`）：全周期无条件截面 Alpha，走 `factor-evaluation` 6/7-Gate 硬准入。
   - `conditional_regime`（目标路由 `CONDITIONAL_REGIME`）：基于零磁盘 I/O 的严格因果 4 轴 regime 标签（`RISK_ON` / `NEUTRAL` / `RISK_OFF` / `STRESS`），在目标状态下按 ICIR + interaction lift + off-regime floor 打分，走 `alpha-governor` C1–C6 门禁。
3. **另类数据源先验后合（Pre-`qdata` Staging）**：
   - `StagingDataProvider` 将本地临时 Parquet 另类数据严格 PIT 对齐（周末前向对齐、`release_timing` 滞后、`available_ts` fail-closed 拦截）后叠加到 `qdata` 底表；
   - `DynamicFieldCatalog` 以单次 run 作用域向表达式解析器、GA 和 LLM 暴露候选字段，绝不污染全局 `field_registry`；
   - `screen_before_mining()` 复用 `alt_data_screener` 输出 `qdata_promotion_proposal/1.0`。
4. **DeepSeek + GitHub Actions 例行挖掘**：
   - `qsearch/routine/` 实现无人值守闭环（数据加载 → 4 轴 regime → DeepSeek 预算受限生成 → GA 演化 → Gate 0 因果审计 → 准入 → 导出 `factor_manifest.json` / `routine_summary.json` / `routine_report.md`）。
   - `.github/workflows/routine-mining.yml` 支持每周定时运行及 `workflow_dispatch` 手动触发。

## 相关文档

- `docs/branch_research_triage.md` — 历史研究分支分流说明
- `docs/short_alpha_admission_migration.md` — `short-alpha-admission` 拆分记录
- `examples/alt_data_screen_config.example.json` — 另类数据筛选配置示例
