# 资金流修复最终对照与缺口

这份文档把当前能硬证的结论和还缺的最后一层证据放在一起。

---

## 1. 已经足够硬的结论

### 1.1 裸 `mf_rev` 不成立

证据来自 `output/d1d3_alpha_poc/candidate_factor_board.csv` 和 `event_study_report.csv`：

- D1 IC 约 `0.0102`
- D3 IC 约 `0.0045`
- D5 IC 约 `0.0052`
- `mf_rev_top10pct` 的 D1 / D3 / D5 事件收益都为负

结论：

- 裸 moneyflow 背离不能当主策略

### 1.2 结构化 moneyflow 修复是有希望的

来自 `output/multi_direction_mining/moneyflow_csi1000_h5.json`：

- `flow_stable_value_turn`
  - `rank_ic = 0.088256`
  - `sharpe = 1.8404`
  - `turnover = 0.0697`
- `flow_calm_flow_turn`
  - `rank_ic = 0.081171`
  - `sharpe = 1.2754`
- `flow_netmf_tech`
  - `rank_ic = 0.051297`
  - `sharpe = 2.2566`

结论：

- moneyflow 不是没用
- 但必须和低波、VWAP 稳态、低拥挤、价值/稳定结构绑定

### 1.3 纯价格修复能做，但更弱

来自 `output/price_only_eval_fast/csi1000_h5_2025-01-01_2025-06-30_summary.json`：

- `anti_mom_decay_repair`
  - `rank_ic = 0.059397`
  - `sharpe = 0.4327`

结论：

- 纯价格修复是有效基线
- moneyflow 修复需要证明自己能提供增量

### 1.4 E5c 仍然是顺势入口，不是 moneyflow 的替代物

来自 `output/beta_alpha_regime_results.json` 和相关 E5c 文档：

- `E5c` 全样本 Sharpe 为负
- 但在部分 gate 窗口里有明显正向

结论：

- `E5c` 是顺势窗口
- moneyflow 修复是错杀修复窗口
- 两者角色不同，理论上可互补

---

## 2. 当前最像样的保留名单

### 主候选

- `flow_stable_value_turn`

### 补充候选

- `flow_calm_flow_turn`
- `flow_netmf_tech`

### 修复补充

- `turnover_reverse`
- `rev3`
- `ind_rev`

### 基线 / 对照

- `anti_mom_decay_repair`
- `E5c`

### 放弃主路线

- `mf_rev`

---

## 3. 为什么现在还不能直接封口

虽然主方向已经很明确，但还缺最后一层严格验证：

1. `flow_*` 和 `E5c` 的同口径日度相关性
2. `flow_*` 和 `E5c` 的回撤重叠
3. `flow_*` 和 `E5c` 的持仓重叠
4. `flow_stable_value_turn` 相对 `anti_mom_decay_repair` 的成本后增量

当前仓库里已有：

- overlap map
- non-overlap D3 结果
- 各类 proxy 证据

但还没有把这四项整理成一张最终终审表。

---

## 4. 现成证据支持的读法

### 4.1 修复侧是窗口型，不是全天候

来自 overlap 统计：

- 平均 duplicate rate 低
- 平均 Jaccard 低
- 2024 活跃度更强，但仍明显依赖状态

这说明：

- 修复策略不是天天开仓型
- 它更像窗口型策略

### 4.2 短周期 spine 本身是可用的

从 non-overlap D3 结果看：

- `focused_beta_mom5_limit_hot_low_turnover`
- `mean_excess` 明显为正
- `sharpe_excess` 在 3.5 以上

这说明：

- 当前短周期结构不是空架子
- 修复侧策略放到这个 spine 里是有意义的

---

## 5. 最终判断

现在可以负责任地说：

- `flow_stable_value_turn` 是当前最可信的 moneyflow 修复主候选
- `mf_rev` 应该退出主路线
- `E5c` 继续作为顺势入口
- moneyflow 修复应该作为 `E5c` 的反向补位窗口，而不是替代品

但要把这条线完全封口，还差最后的同口径互补性终审。

