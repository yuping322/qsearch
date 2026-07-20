# 进攻性策略弹药盘点与迁移计划

日期：`2026-07-20`。目标：为 20% 年化的高进攻定位补足策略货架。

本文盘点四个来源的全部进攻性候选，按证据强度分级，并给出分波次迁移计划。所有外部数字都是**来源仓库自报的研究/回测值**，迁入后必须按本系统统一口径（T+1 VWAP、15bp、可成交性过滤、trial census）重算，重算结果才是正式结论。

## 0. 为什么需要外部弹药

当前正式四策略 2021-2026 统一口径：E5c `-8.4%`、行业热度 `+0.9%`、资金流修复 `+8.1%`、LHB `-58.9%`（已暂停），组合为负。与 20% 目标差距不是调参能弥补的，必须引入新的独立收益机制。

## 1. 来源与可达性

| 来源 | 位置 | 可达性 |
|---|---|---|
| analysis_v2 | `yuping322/analysis_v2` | 可访问，已有 pinned wheel v2.0.1 + bridge |
| QuantGPT | `yuping322/quantgpt` | 可访问 |
| jk2bt-main | `mycomgroup/stock-website-crawler/jk2bt-main/strategies` | 原仓库跨 owner，当前会话无法直接访问；但其 7 个策略已被 analysis_v2 完整消化（`docs/jk2bt_factors_design.md` + `factors/jk2bt.py` + `factors/capital_gain_overhang.py`），迁移不被阻塞 |
| qsearch 内部 | 本仓库各研究分支 | 直接可用 |

## 2. 弹药清单

### Tier 1 — 有 OOS 证据，P0 立项迁入

| # | 候选 | 来源 | 自报证据 | 与现有货架的互补性 | 主要迁移缺口 |
|---|---|---|---|---|---|
| T1-1 | **Cascade / PRC**（regime 转移预测 override + 10d 条件化因子基底） | analysis_v2 `scripts/prc_predictive_cascade.py`、`prc_multi_signal_ensemble.py`、`docs/research/research_findings_consolidated.md` | OOS 2024-2026：Sharpe 2.66、年化 34.5%、MDD -7.4%；转移预测 AUC 0.82；基底 Phase 3 OOS Sharpe 1.80、年化 29.6% | 回撤特征全场最优；现有策略在风险收缩期全部失效，Cascade 恰好以预测 regime 转移为核心 | 研究脚本形态，依赖 `data_cache/temp/research` 中间产物；CSI300 12 特征管道与 LogisticRegression 训练需产品化并冻结 |
| T1-2 | **CGO 处置效应（方向修正版）** | jk2bt via analysis_v2 `factors/capital_gain_overhang.py`（真实 turnover 加权版） | Top-30/20d/0.8bp：2025 全年 +19.3%、2026H1 +39.7%、均值 +29.5%、Sharpe 1.85 | 2026H1 逆势走强——正好补现有策略共同的风险收缩短板；与 CPV/TeamCoin 完全正交 | 回测口径过于理想（0.8bp）；需换 CSI1000 域重测；数据只需日线 OHLCV+turnover，qsearch 本地 Tushare 已覆盖 |
| T1-3 | **rolling_ic_fusion_v5_clean** | qsearch 内部，已有 SHADOW 策略卡 | 2024-03~2026-06：年化 ~25.6%、Sharpe 1.09、MDD -19.6% | 已在 candidates book，激活成本最低 | 已知风险：F3 低波因子近 60 日 IC 转负（-0.142），需先补 IC 衰减监控再给权重 |
| T1-4 | **QuantGPT OOS 因子组（CSI1000/5d）** | quantgpt `docs/knowledge/oos_validation_v3_results.json` | 7 窗口 walk-forward、方向一致性 1.0：`corr_close_vol` OOS rank-IC 0.054/Sharpe 2.45；`short_term_rev` OOS Sharpe 1.32；`vol_rel_mean` OOS Sharpe 1.70 | 域完全对口（CSI1000、5d 持有）；表达式极简，无过拟合复杂度 | 因子级证据而非策略级：无成本/可成交性建模，需组装成 `csi1000_short_cycle_v1` 组合策略后按统一口径回测 |

### Tier 2 — 高收益但高回撤或证据有缺口，P1 作为进攻 sleeve

| # | 候选 | 来源 | 自报证据 | 定位与约束 |
|---|---|---|---|---|
| T2-1 | **C7 / RAMA + F2 融合** | analysis_v2 `strategies/production/c7.py`、`docs/strategy_fusion_plan.md` | F2（P6+C7+P7）2018-2025 全 A：年化 +72.3%、Sharpe 1.856、MDD -63.5%；C7 单项 +78.4%/1.698/MDD -80.1% | 收益全场最高、回撤远超实盘可接受范围；只能以 5-10% 小权重 sleeve 进入并接受 activation 强约束；F2 的分散收益部分来自 P7 负收益当尾部对冲，机制脆弱，需在统一口径下复核 |
| T2-2 | **P6 低波稳定** | analysis_v2（第二工资 V1，4 因子） | 2018-2025 全 A：年化 +41.7%、Sharpe 1.186、MDD -42.8% | 名为低波实为进攻；需先做风格归因，确认与底层红利低波底仓不重复暴露 |
| T2-3 | **TeamCoin 条件动量** | jk2bt via analysis_v2 `factors/jk2bt.py` | 唯一 A 级 IC（IC_IR +1.34 @5d、Pos 57%）；独立回测仅 +8.1%/0.63 | 不做独立策略；作为增强因子并入 E5c 族或 T1-4 因子组（jk2bt 设计文档同样建议并入 C7 第六家族） |
| T2-4 | **S5@Top1-2% 线性加权** | qsearch `跨分支最优组合_v7_最终推荐.json` | Top2%：年化 17.9%、Sharpe 0.86、MDD -21.6%，OOS-2025 +19.7%；Top1%：22.1% 但 OOS-2026 -21.5% | qsearch 内部信号链路现成；OOS-2026 走弱是主要疑点，迁入后按分年/分 regime 健康表评估；采用 Top2% 版本，不用附带 look-ahead 止损的 47% 变体 |
| T2-5 | **f7_f15_resonance_v8** | 已在 candidates book（5% 权重） | IS 年化 ~28%；T+1 修正后 Sharpe 仅 0.2-0.4；高 Beta，2026 熊市 -24% | 牛市弹药，保持 MA200 gate（v8 内建），依赖 forward 证据说话，不加权重 |

### Tier 3 — 有潜力的方向，P2 研究组装

| # | 方向 | 来源 | 状态 |
|---|---|---|---|
| T3-1 | **事件/打板族**（涨停生态延续、炸板反转、集合竞价） | analysis_v2 `factors/defense_event.py`、`factors/events.py`、`ml/v3/rules/event_trading_rules.py` | 因子与规则层代码齐备、无回测；正好对应 `NEXT_STAGE_BLUEPRINT.md` §2.2 自定的 P0 候选族 |
| T3-2 | **龙虎榜截面 DT Alpha** | analysis_v2 P3 信号（IC=0.13、IR=10.5）；quantgpt v8 组合亦有 `lhb_total_net` 表达式 | 与已证伪的 LHB 事件跟随不同：截面打分而非事件持有；须以全新事件定义走独立准入，不得覆盖既有失败结论 |
| T3-3 | **情绪×因子双维度 regime** | analysis_v2（HIGH_VOL×euphoria Sharpe 5.04 等组合状态） | 不是策略，是 activation/regime 研究素材，喂给 gate 的 research_counterfactual 流程 |
| T3-4 | **CPV 价量相关（分钟线版）** | jk2bt via analysis_v2 | 日线版 B-；分钟线版预期 IC_IR 2+，等分钟数据源 |
| T3-5 | **QuantGPT 挖矿引擎接入** | quantgpt Evolution Engine + MCP 工具链 | 不是策略是工厂；中期接入作为 CSI1000 短周期因子的持续产线，产出走 T1-4 同一条组装路径 |

### 反面清单 — 明确不碰

| 项 | 原因 |
|---|---|
| M6_积极Alpha | 宣称 17.6%/0.883，真实回测 4.17%/0.237（MF 代理值虚高）；保留为对照样本 |
| Alpha191 top3（jk2bt） | 本地验证 C~D 级，负 IC 显著 |
| QuantGPT 学术复现 43 策略 | 通过率 56%，通过者 Sharpe 普遍 <0.7，进攻性不足 |
| LHB 事件跟随（现 lhb_overlay 口径） | 统一口径 -58.9% 已证伪；0bp 下仍为负 |
| S5 附带止损的 47% 年化变体 | 已确认 look-ahead 偏差 |
| 防御性变体卡（`e5c_mom_lowvol_defensive`、`small_cap_div_lowvol`、`e5c_value_defensive` 等） | 与模块高进攻定位冗余（底层已有债券+红利底仓），建议归档腾出 paper 容量 |

## 3. 迁移计划

全部按 `STRATEGY_IMPORT_GUIDE.md` 执行：外部冻结公式与 trial census → 迁入包（`import_package/`）→ 本系统统一 execution/accounting 重算 → candidates paper book 观察。任何来源数字不直接采信。

### Wave 0 — 本周，零新代码

1. `forward_paper_candidates_v1` 中给 `rolling_ic_fusion_v5_clean` 从 SHADOW 转小额 ACTIVE（建议 5%），前提是先补 F3 IC 60 日滚动监控项；
2. 归档防御性变体策略卡；
3. forward book 从 2026-07-20 起正常记账，60 天计时不因迁入工作中断。

### Wave 1 — 2-4 周，低摩擦迁入（数据全部已本地化）

| 候选 | 关键动作 | 数据前提 |
|---|---|---|
| T1-2 CGO | 从 analysis_v2 真实 CGO 实现冻结公式；建 `strategy_cards/cgo_disposition_v1.yaml` + 迁入包；CSI1000 域、D5/D10 双版本统一重测 | 日线 + turnover_ratio，本地 Tushare 已有 |
| T1-4 QuantGPT 因子组 | 三表达式（corr_close_vol / short_term_rev / vol_rel_mean）+ TeamCoin（T2-3）组装为 `csi1000_short_cycle_v1`，等权或 IC 加权；trial census 记录 QuantGPT 挖矿的搜索规模 | 日线 OHLCV，已有 |
| T2-4 S5@Top2% | 信号链路在 qsearch `fusion_S5_*` 分支，整理为正式模块迁入 | 已有 |

Wave 1 完成判据：三个候选各自出统一口径的 admission run + 分年/分 regime 健康表，达标者进 candidates book。

### Wave 2 — 4-8 周，重工程迁入

| 候选 | 关键动作 |
|---|---|
| T1-1 Cascade | 最大工程量：12 个 CSI300 滚动特征管道产品化；LogisticRegression 训练冻结（固定训练窗口与系数快照，禁止在线重训后直接用于准入）；P2 溢价率/P6 加速度数据源接入 data catalog 并记录 producer 指纹；先跑 admission 回测，再进 candidates paper |
| T2-1 C7 sleeve | 走 pinned wheel 升级流程（新 wheel → contract tests → run diff）；因子缓存按 `ANALYSIS_V2_REUSE_MAP.md` §11 做 data catalog 显式配置；权重上限 10%，activation 强约束 |
| T2-2 P6 | 先风格归因（对底仓红利低波的暴露重叠检查），通过后同 C7 流程 |

### Wave 3 — 8 周以后，产线与新族

1. T3-1 事件/打板族：按 NEXT_STAGE_BLUEPRINT P0 定义组装，独立 daily PnL，不依赖行业热度 gate；
2. T3-5 QuantGPT 挖矿引擎接入，形成"挖矿 → OOS 验证 → 组装 → 准入"的持续弹药产线；
3. T3-2 龙虎榜截面、T3-4 CPV 分钟线视数据就绪推进。

## 4. 20% 目标的组合数学（保守推算）

经验规则：外部研究数字迁入统一口径后通常打 4-6 折（M6 案例为 4 折以下；jk2bt 的 0.8bp 成本换 15bp 后亦会显著缩水）。按 5 折粗估：

| sleeve | 自报年化 | 打折后预期 | 假设权重 | 贡献 |
|---|---:|---:|---:|---:|
| Cascade | 34.5% | ~17% | 30% | 5.1% |
| CGO | 29.5% | ~15% | 20% | 3.0% |
| csi1000_short_cycle_v1 | （因子级） | ~12% | 15% | 1.8% |
| rolling_ic_v5 | 25.6% | ~13% | 10% | 1.3% |
| S5@Top2% | 17.9% | ~12% | 10% | 1.2% |
| 资金流修复（现有） | 8.1% | 8% | 10% | 0.8% |
| C7 sleeve | 72.3% | ~25%（高波动） | 5% | 1.3% |
| 现金/行业热度 | — | — | ~0-5% | ~0.1% |
| **合计** | | | 100% | **~14.6%** |

**结论：即使 Tier 1 全部存活，保守口径下组合约 15%，到 20% 还需以下至少一项成立**——(a) Cascade 的 regime override 在统一口径下保住 25%+；(b) CGO 的 2026 逆势特征持续；(c) Wave 3 事件/打板族贡献一条 15%+ 的新 sleeve；(d) 对存活组合在低回撤验证后适度使用杠杆（当前制度外，需另立规则）。因此迁移计划按"宁多勿缺"原则一次立项 Tier 1 全部四条 + Tier 2 三条，用 candidates paper book 汰弱留强，而不是预先只押一两条。

## 5. 风险与纪律

1. 本文所有外部数字未经统一口径重算前，不进入任何正式结论；
2. 60 天 forward paper 门槛、fail-closed activation、`current_production_eligible` 规则不因"补弹药"松动；
3. trial census 不完整的候选（尤其 QuantGPT 挖矿产物，搜索规模巨大）必须按 schema 降级过拟合证据，DSR/PBO/FDR 不得假装精确；
4. jk2bt 原仓库当前不可直接访问，若 analysis_v2 的消化版与原实现有出入，以迁入包中冻结的公式为准并在 evidence_summary 中声明来源差异；
5. 每波迁入不修改既有策略公式，不与框架改动混在同一批提交。
