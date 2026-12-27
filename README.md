# QSearch v2

A 股量化因子发现与自动化研究引擎（单一 `main` 分支）。

- **数据层**：`quant-data-platform` (`qdata`) + `StagingDataProvider`（未入湖另类数据临时 PIT 叠加与筛选）
- **评估与治理契约**：`factor-evaluation`（无条件 `MAIN_POOL` 6/7-Gate）+ `alpha-governor`（4 轴因果 regime + 条件因子 C1–C6，`factor_manifest/1.1`）
- **自动化挖掘**：DeepSeek LLM（带 `max_calls` 预算上限与熔断）+ GA 演化 + GitHub Actions 定时工作流

## 快速开始

```bash
# 安装核心与开发依赖
pip install -e ".[qdata,evaluation,governor,dev]"

# 环境与契约自检（不会打印任何密钥）
python -m qsearch doctor

# 运行例行挖掘 dry-run 冒烟（无需 QDATA_ROOT / DEEPSEEK_API_KEY）
python -m qsearch routine --mode all --target-regimes "RISK_ON;RISK_OFF,STRESS" --llm mock --dry-run

# 接入真实数据与 DeepSeek 正式运行
export QDATA_ROOT=/path/to/qdata
export DEEPSEEK_API_KEY=sk-...
python -m qsearch routine --mode all --llm deepseek --llm-budget 12 --output-dir artifacts/routine

# 筛选未入湖的本地 Parquet 另类数据源
python -m qsearch screen-alt --config examples/alt_data_screen_config.example.json
```

## GitHub Actions 自动化

- `.github/workflows/ci.yml`：推送/PR 到 `main` 时执行 AST import 审计、`ruff check` 与 `pytest`。
- `.github/workflows/routine-mining.yml`：每周六 09:00（UTC+8）自动运行并支持手动触发，输出 `routine_report.md` 至 Step Summary 并上传 `factor_manifest.json` 产物。
  - 需在仓库 Settings 中配置 Secret `DEEPSEEK_API_KEY`；如需正式连接数据湖，再配置 Variable `QDATA_ROOT`（未配置时自动降级为 `--dry-run` 冒烟）。

## 历史归档

重构前的完整历史代码与研究分支快照已保存在 annotated tag `archive/pre-refactor-20261225`。

## qdata v2

在项目环境执行 `python -m pip install -r requirements-qdata.txt`，安装与 `routine-lake-v2-r1` 一致的固定版本。
将 `QDATA_ROOT` 指向包含 `snapshots/CURRENT` 和 `canonical/` 的库根目录。可用 `QDATA_SNAPSHOT_ID` 固定具体快照，跨进程复现时请显式指定。发布指针或清单损坏时停止读取。
同一 DataProvider 内固定快照。未发布 daily_basic 时用 stock_valuation，市值转为万元，仅保留当日已公布的记录。不会用普通换手率冒充自由流通换手率。
