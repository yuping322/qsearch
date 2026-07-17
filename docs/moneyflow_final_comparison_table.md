# 资金流修复最终对照表

这份表只保留当前能直接读出的核心数值，方便做最终判断。

---

## 1. 主候选与对照

| 角色 | 名称 | 关键指标 | 备注 |
|---|---|---|---|
| Promote | `flow_stable_value_turn` | `rank_ic=0.088256`, `sharpe=1.8404`, `turnover=0.0697` | 当前 moneyflow 修复主候选 |
| Watch | `flow_calm_flow_turn` | `rank_ic=0.081171`, `sharpe=1.2754`, `turnover=0.1331` | 偏稳态补充 |
| Watch | `flow_netmf_tech` | `rank_ic=0.051297`, `sharpe=2.2566`, `turnover=0.1308` | Sharpe 高，但 IC 低于主候选 |
| Baseline | `anti_mom_decay_repair` | `rank_ic=0.059397`, `sharpe=0.4327`, `turnover=0.0435` | 纯价格修复基线 |
| Gate entry | `E5c` | `D3 mean_excess=0.00204`, `D3 sharpe=1.611`, `D5 sharpe=1.707` | 顺势入口 |
| Reject | `mf_rev` | `D3 IC=0.0045`, `mf_rev_top10pct D3 mean_ret=-0.0020` | 裸 moneyflow 背离不成立 |

---

## 2. `flow_stable_value_turn` 的两个版本

| 版本 | rank_ic | ic_ir | sharpe | turnover | 解读 |
|---|---:|---:|---:|---:|---|
| A | 0.088256 | 0.2895 | 1.8404 | 0.0697 | 含小市值过滤，最强版本 |
| B | 0.082485 | 0.2377 | 1.6139 | 0.0759 | 去掉小市值过滤后仍然很强 |

说明：

- 主逻辑稳定
- 不是单字段偶然冒头
- 这是当前最适合推进的 moneyflow 修复形态

---

## 3. 和 E5c 的关键信息

| 项目 | 数值 | 解读 |
|---|---:|---|
| E5c 全样本 Sharpe | -0.480 | 说明不是全天候强 |
| E5c 全样本 IC | 0.0292 | 有信号，但全样本收益不强 |
| E5c Bottom gate Sharpe | 1.028 | 门控有窗口效应 |
| E5c Top gate Sharpe | -1.153 | 好窗口判断仍不够准 |

说明：

- E5c 不是 moneyflow 修复的替代物
- 更像顺势入口，但门控还需继续修
- moneyflow 修复更适合做反向补位

---

## 4. 当前结论

1. `flow_stable_value_turn` 是当前最值得进策略库的候选
2. `anti_mom_decay_repair` 继续作为纯价格修复基线
3. `E5c` 继续作为顺势入口
4. `mf_rev` 可以退出主路线

---

## 5. 最后的推荐顺序

1. `flow_stable_value_turn`
2. `flow_calm_flow_turn`
3. `flow_netmf_tech`
4. `anti_mom_decay_repair`
5. `E5c`

