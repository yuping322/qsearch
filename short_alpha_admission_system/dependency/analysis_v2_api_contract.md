# analysis_v2 Short Alpha API Contract 1.0

## 1. 约束

- 下游只允许从 `analysis_v2.integrations.short_alpha` 导入。
- 上层代码只接收本项目 dataclass/DataFrame schema。
- 每次调用在 manifest 记录 dependency commit、artifact hash、bridge contract version 和 fallback 状态。
- import 或 contract 失败时不得静默切换实现。

## 2. 锁定入口

```python
from analysis_v2.integrations.short_alpha import (
    SHORT_ALPHA_API_VERSION,
    calculate_metrics,
    estimate_market_impact,
    estimate_trade_capacity_from_factor,
    NeutralizationPipeline,
    OverfittingDetector,
    FDRController,
    WalkForwardConfig,
)
```

当前锁定：package `2.0.1`，API `1.0`。

## 3. 第一版接口

### `get_contract_info()`

返回：`package_version`、`git_commit`、`artifact_sha256`、`bridge_contract_version`、`fallback_used`。

### `calculate_metrics(daily_returns, annualization=252)`

输入为按交易日升序、无重复索引的日收益序列。返回年化收益、波动、Sharpe、最大回撤、胜率、样本数。空值处理必须在 contract 中固定。

### 容量与冲击

输入必须至少包含日期、股票、目标交易金额、ADV、波动和价格。返回逐单 fill ratio、impact cost、reason code 及策略汇总。

### 中性化

输入必须携带日期、股票、原始信号和可用暴露。返回残差信号、回归状态、缺失处理和每天样本量。

### 过拟合与 FDR

输入为 trial census 声明范围内的全部已完成试验，而非仅保留候选。返回 search count、FDR/PBO/DSR 类统计、阈值、census 完整性和 decision evidence。若只有总数而没有逐试验指标，接口必须返回 `summary_only/insufficient_sample/blocked`，不得伪造精确 PBO/DSR/FDR。

### Walk-forward 与执行辅助

开放 `WalkForwardConfig`、`PurgedWalkForwardConfig`、对应 backtest 函数，以及价格限制、成交量可行性和市场冲击函数。

PIT builder 暂不进入 1.0，因为它需要 optional `exchange_calendars`；短周期工程先使用自己的 PIT 规则。

## 4. 明确不开放

- 不向上层返回 analysis_v2 内部类实例；
- 不允许 bridge 读取 strategy card 或决定 Promote；
- 不允许 bridge 修改信号；
- 不允许用 `analysis_v2/data_cache` 的默认路径作为隐式输入；
- 不把 analysis_v2 的全量 `backtesting/evaluation` 当作稳定 API。

## 5. 升级规则

- qsearch 不使用 `analysis_v2>=2.0`；
- 只安装 lock 文件记录的 wheel/hash；
- analysis_v2 后续 main 变化不会影响当前项目；
- 升级必须形成新 wheel、新 SHA256，并跑 contract tests；
- API 1.x 不允许删除或改变现有名称语义；破坏性变化必须升 API 2.0。
