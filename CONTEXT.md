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
5. **FC 代表性因子有效性例行监控**：
   - `qsearch/routine/factor_monitor.py` + `qsearch monitor-factors` 编排只读上游包（`factor-compute` / `factor-evaluation` / `alpha-governor` + `qsearch.core.regime`），评估多窗口 RankIC、ΔIC Welch 检验、Top-Q 超额、因果生命周期、拥挤度分位与 4 轴市场状态表现。
   - `.github/workflows/routine-factor-monitor.yml` 每周六运行：先用 `rclone lsf` 只列最新交易日分片，若数据日未变且无新晋因子则**整体跳过**（不下载、不计算）；湖数据用 `actions/cache` 增量拉取；结果状态存 `actions/cache`，报告开头给出「与上次对比」（状态恶化/改善、新纳入、近6月IC显著变动），数据未变的因子复用旧行不重算。输出至 `$GITHUB_STEP_SUMMARY` 与 Actions Artifact。
   - **挖掘→监控闭环**：挖掘侧去重/死路剪枝由 `qsearch/routine/memory.py` 的 `ResearchMemory`（`state/research_memory.json`）负责；每次准入的因子累积在 `state/cumulative_factor_manifest.json`。监控通过 `--promoted-file`（`qsearch/routine/promotion.py`）读取该清单，把能用 OHLCV 面板求值的表达式因子以 `family=mined` 自动并入监控（用到换手/融资等监控没有的字段则跳过）。监控自身不做挖掘，只重评清单内的因子。
   - 注意：`vwap` 字段在湖数据上以典型价 `(high+low+close)/3` 近似（湖内无单位一致的后复权 VWAP）。

## 相关文档

- `docs/branch_research_triage.md` — 历史研究分支分流说明
- `docs/short_alpha_admission_migration.md` — `short-alpha-admission` 拆分记录
- `examples/alt_data_screen_config.example.json` — 另类数据筛选配置示例
- `configs/fc_representative_factors.yaml` — FC 代表性因子监控清单
