# analysis_v2 Bridge API Contract v1

## 1. 约束

- 只有 `qsearch.short_alpha_admission.integrations.analysis_v2_bridge` 可以 import `analysis_v2`。
- 上层代码只接收本项目 dataclass/DataFrame schema。
- 每次调用在 manifest 记录 dependency commit、artifact hash、bridge contract version 和 fallback 状态。
- import 或 contract 失败时不得静默切换实现。

## 2. 第一版接口

### `version_info()`

返回：`package_version`、`git_commit`、`artifact_sha256`、`bridge_contract_version`、`fallback_used`。

### `calculate_metrics(daily_returns, annualization=252)`

输入为按交易日升序、无重复索引的日收益序列。返回年化收益、波动、Sharpe、最大回撤、胜率、样本数。空值处理必须在 contract 中固定。

### `estimate_capacity(orders, market, config)`

输入必须至少包含日期、股票、目标交易金额、ADV、波动和价格。返回逐单 fill ratio、impact cost、reason code 及策略汇总。

### `neutralize_exposure(panel, exposures, config)`

输入必须携带日期、股票、原始信号和可用暴露。返回残差信号、回归状态、缺失处理和每天样本量。

### `evaluate_overfitting(trials, config)`

输入为所有已登记试验，而非仅保留候选。返回 search count、FDR/PBO/DSR 类统计、阈值和 decision evidence。

## 3. 明确不开放

- 不向上层返回 analysis_v2 内部类实例；
- 不允许 bridge 读取 strategy card 或决定 Promote；
- 不允许 bridge 修改信号；
- 不允许用 `analysis_v2/data_cache` 的默认路径作为隐式输入；
- 不把 analysis_v2 的全量 `backtesting.__init__` 当作稳定 API。
