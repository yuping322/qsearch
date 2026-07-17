# 结构化 Moneyflow 修复继续深挖判断

这份文档回答当前最关键的问题：

> 现在是不是已经到最优结果了？这条线还有没有值得继续挖的深度？

结论很明确：还有空间，而且不是靠继续扩 50 个新因子。真正要挖的是“什么时候有效、谁在贡献、是否有独立增量、能否补 E5c 弱区”。

---

## 1. 当前不是最优，只是第一条可信主线

现在已经完成的收敛是：

- `mf_rev` 这种裸 moneyflow 背离基本证伪。
- `flow_stable_value_turn` 成为 moneyflow 修复线当前主候选。
- 这条线不再是单一资金流，而是：
  - moneyflow
  - 低估值
  - 价量稳定
  - 低波
  - 低拥挤
  - 小市值

这一步很重要，但还不能说已经最优。

原因是：我们现在看到的收益，可能不是 moneyflow 自己赚出来的，而是低波、低换手、低估值、小市值这些结构层在赚钱。moneyflow 更可能只是一个确认层。

---

## 2. 当前最硬的结果

### 2.1 `flow_stable_value_turn`

来源：`output/multi_direction_mining/moneyflow_csi1000_h5.json`

主版本：

- `rank_ic = 0.088256`
- `ic_ir = 0.2895`
- `sharpe = 1.8404`
- `turnover = 0.0697`
- 失败模式：资金流反转时会偏慢

公式：

```text
rank(zscore(net_mf_vol)
  + zscore(negate(pb))
  + zscore(negate(ts_corr(close, volume, 20)))
  + zscore(negate(ts_std(returns, 20)))
  + zscore(negate(turnover_rate_f))
  + zscore(negate(circ_mv)))
```

持有期结果：

- Hold 3D mean: `0.000858`
- Hold 3D sharpe: `1.109`
- Hold 3D win rate: `0.530`
- 2022 / 2023 弱，2024 / 2025 / 2026 强

这说明它是一个可以继续推进的候选，但不是稳定全市场全天候 alpha。

### 2.2 价格修复基线 `anti_mom_decay_repair`

来源：`output/price_only_eval_fast/csi1000_h5_2025-01-01_2025-06-30_summary.json`

- `rank_ic = 0.059397`
- `sharpe = 0.4327`
- `turnover = 0.0435`

含义：

- 纯价格修复已经有正向效果。
- `flow_stable_value_turn` 比它强，但还不能直接证明 moneyflow 有独立贡献。
- 必须做同口径 residual / ablation。

### 2.3 不含 moneyflow 的结构版本更强，这是一个重要提醒

来源：`output/multi_direction_mining/regime_csi1000_h5.json`

`regime_stable_value_turn`：

- `rank_ic = 0.090787`
- `ic_ir = 0.2830`
- `sharpe = 1.8303`
- `turnover = 0.0447`

公式：

```text
rank(zscore(negate(pb))
  + zscore(negate(ts_corr(close, volume, 20)))
  + zscore(negate(ts_std(returns, 20)))
  + zscore(negate(turnover_rate_f))
  + zscore(negate(circ_mv)))
```

这个版本去掉了 `net_mf_vol`，但 IC 并不弱，甚至略高。

所以当前不能说：

> moneyflow 是主贡献。

更可信的说法是：

> 结构修复层本身很强，moneyflow 是否有增量还没定案。

---

## 3. Regime 切分后的方向

来源：`output/regime_analysis/daily_ics_all_factors.parquet`

### 3.1 资金流层

`net_inflow_20`：

- panic: `0.007454`
- optimism: `0.006740`
- 2021 为负，2022-2026 多数为正，2026 最强

`net_inflow_5`：

- panic: `0.008403`
- optimism: `-0.006685`
- 2024 强，2025 弱，2026 回升

解释：

- 20 日资金流更像稳定确认层。
- 5 日资金流明显挑窗口，在乐观状态反而可能失效。
- 资金流更适合做修复确认，不适合裸信号。

### 3.2 结构层

`low_vol_20`：

- panic: `0.050978`
- optimism: `0.052630`

`low_turnover_20`：

- panic: `0.047149`
- optimism: `0.047236`

`pb_inv`：

- panic: `0.068014`
- optimism: `0.066022`

`turnover_reverse`：

- panic: `0.067237`
- optimism: `0.067898`

解释：

- 结构层比 moneyflow 更稳定。
- 低波、低拥挤、低估值、换手反转，是当前收益的重要来源。
- 这条线的核心不该叫“裸资金流”，更应该叫“低拥挤结构修复 + 资金确认”。

### 3.3 跨资产状态

按 `ca_composite` 四分位：

- `net_inflow_20` 在 `Q1_lowCA` 和 `Q4_highCA` 更强。
- `net_inflow_5` 在 `Q3` / `Q4_highCA` 更强，在 `Q1` / `Q2` 为负。
- `low_vol_20`、`low_turnover_20`、`turnover_reverse` 在 `Q4_highCA` 更强。

这说明：

- 状态不是简单 panic / optimism 二分。
- 更像是：压力极端、修复扩散、低拥挤回补这几类窗口更有效。
- 下一步需要把状态拆成成交额、涨停退潮、指数回撤、低波修复、行业扩散后回吐，而不是只用一个 `regime` 标签。

---

## 4. 成分拆解的当前判断

当前边际贡献排序，基于现有证据可以暂定为：

1. 低估值 / 低 PB：强，且跨 regime 稳定。
2. 低拥挤 / 换手反转：强，且很像短周期修复来源。
3. 低波 / 价量稳定：强，但 2026 有走弱迹象。
4. 小市值：有贡献，在 panic 强于 optimism，但 2026 走弱。
5. moneyflow：有方向，但单独强度弱，短流挑窗口，长流更稳。

因此，`flow_stable_value_turn` 当前最合理的解释不是：

> 资金流背离修复很强。

而是：

> 在低估值、低拥挤、低波、价量稳定的小票结构里，资金流可以作为修复确认。

---

## 5. 残差检验还没有最终完成

更新：已经补了一版同引擎的 ablation / residual 快速验证，脚本和输出在：

- [scripts/moneyflow_residual_ablation.py](../scripts/moneyflow_residual_ablation.py)
- [output/moneyflow_residual_ablation/ablation_residual_report.md](../output/moneyflow_residual_ablation/ablation_residual_report.md)
- [output/moneyflow_residual_ablation/ablation_residual_metrics.csv](../output/moneyflow_residual_ablation/ablation_residual_metrics.csv)
- [output/moneyflow_residual_ablation/ablation_residual_yearly_ic.csv](../output/moneyflow_residual_ablation/ablation_residual_yearly_ic.csv)

口径：

- universe: `csi1000`
- period: `2021-01-01` to `2026-07-03`
- horizon: `5`
- delay: `1`
- metric_path: 全部为 `full`

重要限制：

- moneyflow 相关字段只有 `669` 个可评估交易日，主要从 2023 年后段开始。
- 结构层、价格修复层有约 `1311-1317` 个可评估交易日。
- 所以这次 residual 是“moneyflow 可用期内”的同口径验证，不是完整 2021-2022 的最终定论。

新增结果：

| factor | Rank IC | Sharpe | Turnover | 解释 |
|---|---:|---:|---:|---|
| `flow_stable_value_turn` | `0.086799` | `1.9574` | `0.0716` | 含 moneyflow 的主版本 |
| `structure_stable_value_turn` | `0.093217` | `2.2277` | `0.0477` | 不含 moneyflow 的结构版 |
| `moneyflow_only` | `0.005469` | `-0.0241` | `0.2967` | 裸资金流基本无效 |
| `moneyflow_low_turnover` | `0.066087` | `1.1311` | `0.1653` | 资金流必须叠低拥挤才像样 |
| `anti_mom_decay_repair` | `0.056853` | `0.7980` | `0.0675` | 纯价格修复基线 |
| `full_resid_price_repair` | `0.079181` | `2.4329` | `0.0961` | 剔除价格修复后仍强 |
| `full_resid_structure` | `0.020765` | `0.3002` | `0.2887` | 剔除结构层后只剩弱增量 |
| `moneyflow_resid_structure` | `0.003238` | `0.1142` | `0.2985` | 裸 moneyflow 剔除结构后几乎没了 |
| `flow_netmf_tech_resid_structure` | `-0.000638` | `0.1756` | `0.1501` | 进攻版剔除结构后无 IC |

这组结果把判断往前推了一步：

1. `flow_stable_value_turn` 明显不是价格修复换皮，剔除 `anti_mom_decay_repair` 后 Rank IC 仍有 `0.079181`。
2. 但它很大程度上是结构层在赚钱，因为不含 moneyflow 的 `structure_stable_value_turn` 更强。
3. 剔除结构层后，主版本只剩 `0.020765` 的 residual Rank IC，刚好在“可能有边际增量”的低位门槛附近。
4. 裸 `moneyflow_only` 基本没用，且 turnover 极高。
5. `moneyflow_low_turnover` 明显变好，说明 moneyflow 只有和低拥挤结构绑定后才有价值。

因此，当前的残差结论应修正为：

> moneyflow 不是主驱动；结构层是主驱动。moneyflow 可能有一层很薄的确认增量，但不能单独作为 alpha，只适合做结构修复候选里的确认/加权项。

在这版同口径验证之前，证据能支持：

- `flow_stable_value_turn` 明显强于 `anti_mom_decay_repair` 的已知结果。
- 纯价格修复存在，所以必须拿它做基线。
- 不含 moneyflow 的结构版已经很强，所以 moneyflow 增量不能靠肉眼判断。

现在仍不能支持：

- moneyflow 残差后仍然一定有效。
- `flow_stable_value_turn` 的收益主要来自 moneyflow。

下一轮必须做三张表：

1. `flow_stable_value_turn` vs `anti_mom_decay_repair` 同口径 IC / return / turnover。
2. `flow_stable_value_turn` 对价格修复、低 PB、低波、低换手、小市值做横截面残差后的 IC。
3. 去掉 `net_mf_vol`、只留结构层、只留 moneyflow 的 ablation 表。

判定标准：

- 如果 residual IC 仍然大于 `0.015-0.020`，moneyflow 有增量。
- 如果 residual IC 归零，但结构版仍强，就把 moneyflow 降级为确认层。
- 如果只留 moneyflow 无效，就不要再把它当主因子。

---

## 6. 和 E5c 的关系

来源：`output/beta_alpha_regime_results.json`

`E5c`：

- 全样本 alpha_all sharpe: `-0.480`
- bottom gate sharpe: `1.028`
- top gate sharpe: `-1.153`
- middle gate sharpe: `-0.998`

这说明 E5c 自身就是窗口型策略，不是全天候策略。

补充：已经完成一版同口径 E5c 弱区补位验证，脚本和输出在：

- [scripts/moneyflow_e5c_complement.py](../scripts/moneyflow_e5c_complement.py)
- [output/moneyflow_e5c_complement/moneyflow_e5c_complement_report.md](../output/moneyflow_e5c_complement/moneyflow_e5c_complement_report.md)
- [output/moneyflow_e5c_complement/moneyflow_by_e5c_bucket.csv](../output/moneyflow_e5c_complement/moneyflow_by_e5c_bucket.csv)
- [output/moneyflow_e5c_complement/moneyflow_e5c_daily_corr.csv](../output/moneyflow_e5c_complement/moneyflow_e5c_daily_corr.csv)

口径：

- universe: `csi1000`
- horizon: `3`
- delay: `1`
- E5c gate: `factor_basis_mom_ic + factor_basis_mtrend_lowvol`
- E5c alpha: `factor_basis_ic_sma20`
- moneyflow / structure side: 日度 top/bottom 20% long-short

E5c 自身分桶：

| E5c bucket | n_days | mean | Sharpe | max drawdown |
|---|---:|---:|---:|---:|
| top | `242` | `-0.000933` | `-1.153` | `-0.278` |
| middle | `724` | `-0.000744` | `-0.998` | `-0.619` |
| bottom | `241` | `0.001167` | `1.028` | `-0.123` |
| all | `1208` | `-0.000408` | `-0.480` | `-0.726` |

这说明当前这版 E5c 的“强 gate”并不是好窗口，反而 bottom bucket 才有效。也就是说，E5c 本身不是单调顺势门控，更像反向/修复窗口里更好。

`flow_stable_value_turn` 在 E5c 分桶里的表现：

| E5c bucket | n_days | mean | Sharpe | win rate | max drawdown |
|---|---:|---:|---:|---:|---:|
| top | `123` | `0.004650` | `3.380` | `0.634` | `-0.176` |
| middle | `352` | `0.005668` | `4.931` | `0.648` | `-0.168` |
| bottom | `138` | `0.002058` | `1.327` | `0.587` | `-0.200` |
| all_overlap | `613` | `0.004651` | `3.579` | `0.631` | `-0.339` |

`structure_stable_value_turn` 更稳，完整覆盖 E5c bucket：

| E5c bucket | n_days | mean | Sharpe | win rate | max drawdown |
|---|---:|---:|---:|---:|---:|
| top | `242` | `0.003503` | `2.786` | `0.599` | `-0.200` |
| middle | `724` | `0.005260` | `4.512` | `0.630` | `-0.237` |
| bottom | `241` | `0.003416` | `2.531` | `0.610` | `-0.181` |
| all_overlap | `1207` | `0.004540` | `3.708` | `0.620` | `-0.321` |

日度收益相关性：

| pair | corr |
|---|---:|
| `flow_stable_value_turn` vs `E5c_alpha` | `-0.294` |
| `structure_stable_value_turn` vs `E5c_alpha` | `-0.214` |
| `flow_netmf_tech` vs `E5c_alpha` | `-0.111` |
| `flow_calm_flow_turn` vs `E5c_alpha` | `-0.326` |

这组结果支持一个比原假设更强的判断：

> 结构化修复线不仅能补 E5c 弱区，而且和 E5c 日度收益明显错开。它更像 E5c 的反向组合腿，而不是 E5c 的一个过滤器。

但也要注意：

- `flow_stable_value_turn` 因 moneyflow 数据覆盖限制，只在 `613` 个 overlap 日里比较。
- `structure_stable_value_turn` 覆盖 `1207` 天，证据更完整。
- 因此，组合层最稳的候选可能不是“含 moneyflow 的主版本”，而是“结构修复主腿 + moneyflow 确认加权”。

当前最有价值的组合假设已经从：

- E5c 做强势 / 热度扩散 / 涨停低换手窗口。
- `flow_stable_value_turn` 做退潮后、低拥挤、低波修复窗口。
- `flow_netmf_tech` 做进攻修复版。
- `flow_calm_flow_turn` 做防守修复版。

修正为：

- E5c 当前更适合作为一条独立窗口策略，不应简单理解成“top gate 越高越好”。
- 结构修复可以作为 E5c 的反向组合腿，优先在 E5c top/middle 这种 E5c 自身弱区提供收益。
- 含 moneyflow 的版本可作为结构修复的确认层，而不是唯一主腿。

下一轮如果要工程化，要看：

1. 两者持仓重叠。
2. 两者回撤重叠。
3. 轮动规则是否比单独持有更好。
4. 交易成本和容量后的组合收益是否仍然成立。

---

## 7. 更进攻 / 防守版本

### 7.1 主版本

`flow_stable_value_turn`

- 定位：主修复候选
- 优点：IC 高，Sharpe 高，解释完整
- 缺点：偏慢，moneyflow 增量未定案，2022 / 2023 弱

### 7.2 进攻版

`flow_netmf_tech`

- `rank_ic = 0.051297`
- `ic_ir = 0.3574`
- `sharpe = 2.2566`
- `turnover = 0.1308`

解释：

- IC 不如主版本，但 Sharpe 更高。
- turnover 明显更高，更像进攻型短周期修复。
- 适合在修复窗口刚启动、资金流和价量结构同步改善时试。

缺点：

- 成本更敏感。
- 容易在趋势爆发或资金假流入时迟钝。
- 容量可能比主版本更小。

### 7.3 防守版

`flow_calm_flow_turn`

- `rank_ic = 0.081171`
- `ic_ir = 0.2234`
- `sharpe = 1.2754`
- `turnover = 0.1331`

解释：

- 更强调长波低、VWAP 稳态、低拥挤、小市值。
- 适合不追强、只做平静修复。

缺点：

- 爆量主升段会钝化。
- turnover 并不低，成本要重新压测。
- 可能和结构层高度重叠。

### 7.4 结构基线

`regime_stable_value_turn`

- 定位：不含 moneyflow 的结构修复基线
- 用途：检验 moneyflow 是否真有增量

这不是要替代 moneyflow，而是必须拿来做诚实对照。

---

## 8. 最值得继续挖的 5 个问题

### Q1：什么状态下有效？

优先切：

- 成交额扩张 / 收缩
- 涨停扩散 / 退潮
- 指数 5D / 20D 回撤
- 波动率从高位回落
- 行业热度扩散后的回吐
- E5c top / middle / bottom gate

目标不是找所有市场都有效，而是找“能开仓的窗口”。

### Q2：moneyflow 是否有残差增量？

优先做：

- 去掉价格修复后的 residual IC
- 去掉结构层后的 residual IC
- moneyflow-only / structure-only / full 的 ablation

这是当前最关键的真假分界线。

### Q3：和 E5c 是否错开？

优先做：

- E5c 弱区收益
- 回撤重叠
- 持仓重叠
- 简单轮动组合

如果能补 E5c 弱区，即使单独不完美，也值得进入策略库。

### Q4：进攻版是否能提高弹性？

优先做：

- `flow_netmf_tech` 在修复窗口内单独评估
- 成本压测
- 空仓率 / 选股数 / 容量

它可能不是更稳，但可能更适合作为小仓位进攻模块。

### Q5：防守版是否能降低回撤？

优先做：

- `flow_calm_flow_turn` 在高波回落和低拥挤环境下评估
- 和主版本做组合
- 看是否减少 2022 / 2023 弱期亏损

---

## 9. 当前可信结论

### 已证伪

- `mf_rev`

裸 moneyflow 背离不够强，不能作为主策略。

### Promote

- `flow_stable_value_turn`

但要强调：Promote 的是“结构化修复候选”，不是“moneyflow 单因子”。

### Watch

- `flow_netmf_tech`
- `flow_calm_flow_turn`
- `regime_stable_value_turn`

### Baseline

- `anti_mom_decay_repair`
- `regime_stable_value_turn`
- `E5c`

---

## 10. 一句话结论

当前方向还有深入空间，而且空间很明确：不是再找更多因子，而是把 `flow_stable_value_turn` 拆成状态、结构和资金流三层。现在最可信的判断是：它是一条可推进的短周期修复主线，但 moneyflow 尚未证明是主贡献；真正的下一步，是用 residual 和 E5c 弱区补位来决定它是主策略、辅助策略，还是结构修复的一个确认开关。
