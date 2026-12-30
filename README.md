# QSearch v2

A 股量化因子发现与自动化研究引擎（单一 `main` 分支）。

- **数据层**：`quant-data-platform` (`qdata`) + `StagingDataProvider`（未入湖另类数据临时 PIT 叠加与筛选）
- **评估与治理契约**：`factor-evaluation`（无条件 `MAIN_POOL` 6/7-Gate）+ `alpha-governor`（4 轴因果 regime + 条件因子 C1–C6，`factor_manifest/1.1`）
- **自动化挖掘**：DeepSeek LLM（带 `max_calls` 预算上限与熔断）+ GA 演化 + GitHub Actions 定时工作流

## 快速开始

```bash
# 安装核心与开发依赖
python -m pip install -r requirements-research.txt -e ".[qdata,evaluation,governor,monitor,dev]"
python -m pip check
# 核实安装来源后为当前 shell 设置两个版本变量
pins=$(python scripts/verify_research_install.py) || exit 1
while IFS= read -r pin; do export "$pin"; done <<< "$pins"

# 环境与契约自检（不会打印任何密钥）
python -m qsearch doctor

# 运行例行挖掘 dry-run 冒烟（无需 QDATA_ROOT / DEEPSEEK_API_KEY）
python -m qsearch routine --mode all --target-regimes "RISK_ON;RISK_OFF,STRESS" --llm mock --dry-run

# 接入真实数据与 DeepSeek 正式运行
export QDATA_ROOT=/path/to/qdata
# 在 shell 或凭据管理器中设置 DEEPSEEK_API_KEY
# 本地示例使用与当前部署完全一致的两个干净源码目录
export QSEARCH_FACTOR_COMPUTE_COMMIT="$(git -C ../factor-compute rev-parse HEAD)"
export QSEARCH_FACTOR_EVALUATION_COMMIT="$(git -C ../factor-evaluation rev-parse HEAD)"
python -m qsearch doctor
python -m qsearch routine --mode all --llm deepseek --llm-budget 12 --output-dir artifacts/routine

# 筛选未入湖的本地 Parquet 另类数据源
python -m qsearch screen-alt --config examples/alt_data_screen_config.example.json
```

## 正式清单与历史研究

正式运行需要 `QSEARCH_FACTOR_COMPUTE_COMMIT` 和 `QSEARCH_FACTOR_EVALUATION_COMMIT` 两个完整的 40 位 Git 提交号。调用导出函数时也可显式传入。部署方应从实际使用的锁定版本取值。`doctor` 的 `release_pins_valid` 只检查格式，不验证安装来源。正式导出携带有时区的时间戳、Gate 0 审计证据以及 FE 计算的 `manifest_sha256`。摘要用于检测内容变更，不能证明数据来源。

- `--dry-run` 返回 `release_status=preview`。预览写到运行目录的 `factor_manifest.preview.json`，试验记忆和累计预览位于输出目录的 `preview/`。正式记忆和清单不受影响。
- 正式运行写入 `factor_manifest.json`。有准入记录时状态为 `released`。有效执行但没有准入记录时为 `no_admissions`，本轮清单为空。准入引擎异常时运行失败，不把基础设施错误计为研究方向失败。
- `cumulative_admitted_total` 统计研究记忆，`cumulative_released_total` 只统计通过校验且与当前两个版本一致的记录。未进入正式清单的名称见 `withheld_from_release`。原始七条记录仍在 `state/research_memory.json`，早期清单原样存入 `state/legacy/cumulative_factor_manifest.json`。其来源缺失，需要从原始数据重新评估，不能通过补写当前提交号或摘要来恢复资格。
- 单个无条件批次的 `QSearchAdmissionReport.export_factor_manifest()` 仍委托 FE 输出 1.0。联合导出 `export_factor_manifest_v1_1()` 沿用相同的方向、期限和 Gate 6 判定。条件因子必须同时通过 C1–C6。监测器只接收通过检查且可在行情面板重算的排名因子。
- 表达式使用严格解析、未来行扰动和多个历史截点复算。自定义 callable 对每个历史日期执行截断回放，适合小型、可确定性重算的程序。预计算矩阵仅能作为同名表达式或 callable 的交叉核对输入。上游仍须保证每个输入字段在当日确已可见，回放不能识别原始数据中的事后修订。
- 四轴行情不足时保留缺失状态，条件因子不得将这些日期视作中性市况。监测输出以 `UNAVAILABLE` 标识缺失日期。

## GitHub Actions 自动化

- `.github/workflows/ci.yml`：推送/PR 到 `main` 时执行 AST import 审计、`ruff check` 与 `pytest`。
- `.github/workflows/routine-mining.yml`：每周六 09:00（UTC+8）自动运行并支持手动触发，输出 `routine_report.md` 至 Step Summary 并上传 `factor_manifest.json` 产物。
  - 使用挂载的 `QDATA_ROOT`，或使用 Secret `RCLONE_CONF` 从 `GDRIVE_LAKE_PATH` 同步 FullA 已提交快照。托管执行机校验分区摘要，保留完整复权锚点，挖掘最近 730 个自然日的全 A 股行情。
  - 已配置 `DEEPSEEK_API_KEY` 且预算为正时使用 DeepSeek 辅助生成候选，否则仅运行遗传算法。缺少数据或没有实际试验时任务失败。挖掘与监控仅在手动指定 `dry_run=true` 时使用模拟数据。

## 历史归档

重构前的完整历史代码与研究分支快照已保存在 annotated tag `archive/pre-refactor-20261225`。

## qdata v2

在项目环境执行 `python -m pip install -r requirements-qdata.txt`，安装与研究工作流一致的固定版本。
将 `QDATA_ROOT` 指向包含 `snapshots/CURRENT` 和 `canonical/` 的库根目录。可用 `QDATA_SNAPSHOT_ID` 固定具体快照，跨进程复现时请显式指定。发布指针或清单损坏时停止读取。
同一 DataProvider 内固定快照。未发布 daily_basic 时用 stock_valuation，市值转为万元，仅保留当日已公布的记录。不会用普通换手率冒充自由流通换手率。
