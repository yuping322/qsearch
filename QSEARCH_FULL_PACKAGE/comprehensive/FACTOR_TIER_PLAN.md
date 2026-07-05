# 因子分层管理方案

> 基于当前代码库全面诊断后制定的分层治理策略
> 日期: 2026-06-13

---

## 一、现状诊断

### 1.1 因子来源与数量

| 来源 | 因子数 | 说明 |
|------|--------|------|
| `governor.db` 的 `factor_definitions` 表 | **2,303** 条定义 | 单一真相来源 |
| 其中来自 6 个主要 YAML 文件 | ~1,323 个原始定义 | factors.yaml(436) + factors_master.yaml(560) + research_factors.yaml(145) + new_factors_comprehensive.yaml(124) + research_core_factors.yaml(12) + factor_templates_gap.yaml(46) |
| 来自 alpha_zoo 快照导入 | ~270 个 | 多次 DB 导入，大量重复 |
| 来自 theme_eval 导入 | 436 个 | 一次性的评估结果入库 |
| 来自 active_factors 导入 | 49 个 | 在线信号因子 |
| `active_factors` 表 | 203 条 (45 L1 + 19 L2 + 139 L3) | 各 pool 分列的在线信号集合 |

**结果**: 定义库 2,303 个，但扣除表达式重复和参数变体后，**有效独立因子估计约 800-1,000 个**。

### 1.2 当前分层状况 (factor_tier 表)

| 层级 | 数量 | 占比 | 质量 |
|------|------|------|------|
| **L1 (生产)** | 21 | 0.5% | 7 个真正有效的波动率因子 + 14 个 sharpe=0/ic=0 的假 L1 |
| **L2 (候选)** | 29 | 0.7% | 跨池验证指标全 0 (promote_watch checkpoint bug) |
| **L3 (观察)** | 757 | 18.6% | 大杂烩，缺乏统一的评估标准 |
| **L4 (库存)** | 2,259 | 55.4% | 所有待评估因子的堆放区 |
| **DEPRECATED** | 1,008 | 24.7% | 已废弃，但其中只有 ~17 个确实有害 |

> 注意: factor_tier 共 4,074 行，每个因子可能有多行记录（历史晋升/降级），按最新 tier 去重后约 2,300 个活跃分层记录。

### 1.3 核心问题

#### 问题 1: L1 名不副实
21 个 L1 因子中 14 个的 `best_sharpe=0.0`、`best_ic=0.0`、`ic_half_life=0.0`，是被 mock 数据或默认值顶上去的。真正有意义的只有 7 个波动率类因子：
- `c2_adv20_vol_20` (sharpe=1.38)
- `cs_decay_close_vol` (sharpe=1.25)
- `c8_adv120_vol` (sharpe=1.18)
- `c19_obv_vol_20` (sharpe=0.81)
- `anti_beta_market_corr` (sharpe=0.72)
- `b4_adv60_neut_vol` (sharpe=0.71)

**风格极度偏科**：全是波动率类，没有动量、成长、质量、情绪类因子。

#### 问题 2: L2 跨池验证未真实执行
`promote_watch()` 方法使用 `run_mining(fast_mode=True, checkpoint=True)`，但 checkpoint 缓存导致不同 pool/horizon 组合返回完全相同的评估结果，导致 `cross_pool_sharpe_std=0`。29 个 L2 因子的跨池指标全部为 0。

#### 问题 3: Atlas 从未构建
`atlas_entries` 表 0 行。意味着 L2→L1 晋升的第三个条件（3+ regime 下有效）永远无法满足。

#### 问题 4: Momentum conviction_score 偏低
当前最高的 conviction_score 约 0.42（`ts_mean(returns, 10)`），距离 L1 晋升所需的 0.6 阈值还有差距。

#### 问题 5: 因子来源碎片化
29 个不同的 source_file 来源，包括各种不再存在的旧 DB 快照。许多导入已经过时。

#### 问题 6: 模板因子膨胀未处理
`factor_templates_gap.yaml` 的 46 个因子只是参数扫描变体的一部分，类似的参数扫描产物可能还有更多未归类的变体。

---

## 二、四层金字塔分层框架

```
         ┌──────────┐
         │  L1 生产  │  ← 实盘在用，持续监控
        ┌┤  20-50 个  ├┐       Sharpe ≥ 0.5, IC half-life > 20d
        │└──────────┘│         3+ regime 验证, conviction ≥ 0.6
       ┌┤  L2 候选   ├┐       ← 跨池验证通过，可升级
       ││  50-150 个  ││       Sharpe ≥ 0.5, 跨池 Std < 0.3
       │└──────────┘│         Tover < 0.5, 3+ pool
      ┌┤  L3 观察   ├┐       ← 有初步信号，需进一步验证
      ││ 200-500 个  ││       Sharpe ≥ 0.3 或 |IC| ≥ 0.02
      │└──────────┘│         单一 pool 已评估
     ┌┤  L4 库存   ├┐       ← 定义存在但未评估/已失效
     ││ 300-500 个  ││       不做日常计算，仅做挖掘候选池
     │└──────────┘│
     └─────────────┘
```

### 各层定义与计算范围

| 层级 | 计算量 | IC 跟踪 | 跨池验证 | Regime 分析 | 实盘信号 |
|------|--------|---------|---------|------------|---------|
| L1 | 每日全量 | 每日 | 每周 | 每月 | 是 |
| L2 | 每日全量 | 每日 | 每月 | 不通过 | 可选，受控 |
| L3 | 每日单 pool IC | 每日 | 不通过 | 不通过 | 否 |
| L4 | 不计算 | 不跟踪 | 不通过 | 不通过 | 否 |

---

## 三、生命周期状态机

```
         ┌─────────────────────────────────────────┐
         │                                         │
         ▼                                         │
    ┌────────┐  评估通过   ┌────────┐  跨池验证   ┌────────┐
    │ Pending│ ────────→  │ Watch  │ ────────→  │Candidate│
    │ (L4)   │            │ (L3)   │            │ (L2)    │
    └────────┘            └────────┘            └────────┘
         ▲                    │                     │
         │                    │ 衰减/翻转            │ 时序验证
         │                    ▼                     ▼
         │              ┌──────────┐          ┌──────────┐
         └──────────────│ Deprecated│←────────│Production│
                        │ (失效)    │  衰减    │ (L1)     │
                        └──────────┘          └──────────┘
```

### 晋升/降级阈值

| 方向 | 条件 | 备注 |
|------|------|------|
| **L4→L3** | 任一 pool full 评估，Sharpe ≥ 0.3 **或** \|IC\| ≥ 0.02 | 对于大 pool (csi1000) IC 阈值可降低至 0.014 |
| **L3→L2** | 3+ pool (hs300/csi500/csi1000) 验证，Sharpe ≥ 0.5，跨池 Std < 0.3，TO < 0.5 | **前提**: 修复 checkpoint bug |
| **L2→L1** | 60 天 IC half-life > 20，3+ regime 有效，conviction ≥ 0.6 | **前提**: 构建 atlas |
| **L1→L2** | IC 连续 20 天衰减 **或** conviction < 0.3 | 自动降级，暂停实盘 |
| **L2→L3** | 跨池 Sharpe 降至 < 0.3 **或** turnover > 0.7 | 自动降级 |
| **L3→L4** | 连续 60 天无 positive 信号 **或** Sharpe < 0 | 归档回库存 |
| **→DEPRECATED** | Sharpe < -0.3 **或** IC 持续为负 | 加入黑名单，不再评估 |

### 降级保护机制

为避免因短期市场波动导致因子被误降级，所有降级操作设置**冷却期**：

- L1→L2: 连续 20 天衰减才触发（已实现）
- L2→L3: 需跨池验证确认，单 pool 表现差不会触发
- L3→L4: 连续 60 天无信号才归档

---

## 四、当前代码库中已存在的管线组件

### 4.1 已实现但有问题

| 组件 | 文件 | 状态 | 问题 |
|------|------|------|------|
| `TierPipeline.evaluate_pending()` | `qsearch/strategy/_tier_pipeline.py` | ✅ 可用 | L4→L3 逻辑正确 |
| `TierPipeline.promote_watch()` | 同上 | ⚠️ 有 bug | checkpoint 缓存导致跨池指标无效 |
| `TierPipeline.validate_candidate()` | 同上 | ⚠️ 不可用 | 依赖 atlas_entries，但 atlas 为 0 |
| `TierPipeline.check_decay_and_demote()` | 同上 | ✅ 可用 | L1→L2 / L2→L3 逻辑正确 |
| `MomentumComputer` | `qsearch/governor/factor_momentum.py` | ✅ 可用 | conviction/velocity 已计算 |
| `AtlasBuilder` | `qsearch/governor/regime_atlas.py` | ⚠️ 未测试 | `build_atlas()` 从未被调用 |
| Tier CLI | `qsearch/pipeline/governor/main.py` | ✅ 可用 | `tier evaluate/promote/validate/demote/status` |

### 4.2 已知 bug 清单

1. **promote_watch checkpoint bug**: `fast_mode=True` + `checkpoint=True` 导致 `run_mining` 返回缓存结果，不同 pool/horizon 的 sharpe 完全一致。修复方向：
   - 关掉 checkpoint: `mining_config.checkpoint = False`
   - 或降低 `max_sharpe_std` 阈值至 0.5 作为临时措施

2. **DataProvider is None**: 125 个左右的复杂因子（如 `gdhs_change_pct`、`goodwill_net_profit` 等跨表字段）DataProvider 返回 None，只能回退到 priority 3 的实时 IC 计算。

3. **csi1000 零 IC 数据**: `momentum_entries` 中 csi1000 的每日 IC 全是 0，影响跨池验证。

4. **conviction_score maxes at ~0.42**: 离 L1 所需 0.6 差距大，可能需：
   - 积累更多 IC 数据
   - 或调低阈值至 0.45 等

5. **atlas_entries 为 0**: `AtlasBuilder.build_atlas()` 从未被调用。需先选择一小批 L2 因子试跑验证。

---

## 五、清理与修复实施步骤

### Phase 1: 数据清洗（优先级最高，1-2 天）

**目标**: 清理 governor.db 中的重复/退化数据，建立可信的分层清单。

1. **修复 L1 假因子**（半天）
   - 将 14 个 `best_sharpe=0` 且无 IC 数据的"假 L1"降级为 L4
   - 确认 7 个真实波动率因子保持 L1
   - 结果: L1 从 21 个降到 7 个真实因子

2. **合并重复的 factor_definitions**（半天）
   - 按 `normalized_expr` 去重，删除同一表达式的多条定义
   - 保留 source_file 最早的记录
   - 估计从 2,303 压缩到 1,500-1,800

3. **清理 DEGENERATE 无效因子**（半天）
   - 用 `TierPipeline.clean_degenerate_factors(min_ic_days=10)` 清理没有 IC 数据的退化因子
   - 再按 `best_sharpe < -0.3` 将有害因子统一标记 DEPRECATED
   - 结果: DEPRECATED 从 1,008 精简到真正有害的 ~50 个

4. **压缩 YAML 模板因子**（1 天）
   - 对 `factor_templates_gap.yaml` 和类似参数扫描变体做算子家族聚类
   - 同算子结构不同参数的，只保留最优参数版本
   - 估计从 ~46 个压缩到 ~15 个

### Phase 2: 修复评估管线（2-3 天）

**目标**: 让 L3→L2 和 L2→L1 的晋升通道真正跑通。

5. **修复 promote_watch checkpoint bug**（半天）
   - 在 `_tier_pipeline.py` 中将 checkpoint 设为 False
   - 或添加 `force=True` 参数跳过缓存
   - 验证: 不同 pool 应有不同的 sharpe 值

6. **构建初始 Atlas**（1 天）
   - 从 L2 候选因子里选 5-10 个最好的（如 `north_flow_intensity`、`earnings_surprise_roe`）
   - 调 `AtlasBuilder.build_atlas()` 试跑验证
   - 成功后扩展到全部 L2 因子

7. **跑动量数据补全**（半天）
   - 为最近导入的 121 个新因子（research_factors、core_factors 等）补充 momentum_entries
   - 确保 csi1000 也有 IC 数据

### Phase 3: 首次晋升跑通（1-2 天）

**目标**: 完成第一次全链路晋升，产出可信的分层结果。

8. **L4→L3 批量评估**
   - 从当前 2,259 个 L4 因子中选 csi500 单 pool 快速评估
   - 按 batch_size=50 分批跑，每批约 2-3 分钟
   - 目标: 晋升 ~200-300 个到 L3

9. **L3→L2 跨池验证**
   - 修复 checkpoint bug 后跑 promote_watch
   - 先过滤 Sharpe ≥ 0.3 的 L3 因子
   - 目标: 晋升 ~30-80 个到 L2

10. **L2→L1 首次晋升**
    - 基于已有 momentum_entries 的 conviction + atlas 验证
    - 目标: 晋升 3-5 个到 L1（多元化，不全是波动率）

### Phase 4: 日常运营自动化（1 天）

11. **集成到 governor routine**
    - 在 `run_governor_routine` 中增加每日 tier 检查
    - 自动记录降级并发送 alert

12. **建立周报管道**
    - 扩展 `tier status` 命令输出分层报表
    - 增加趋势图表（各层级数量变化、晋升/降级统计）

---

## 六、预期效果

| 指标 | 当前 | Phase 1 后 | Phase 3 后 | 稳定期目标 |
|------|------|-----------|-----------|----------|
| L1 生产因子 | 21 (7 个真实) | 7 | 10-15 | **20-50** |
| L2 候选因子 | 29 (0 个有效) | 0-10 | 40-80 | **50-150** |
| L3 观察因子 | 757 | 600 | 400-600 | **200-500** |
| L4 库存因子 | 2,259 | 800-1,200 | 500-800 | **300-500** |
| DEPRECATED | 1,008 | ~50 | ~100 | 随发现增加 |
| 日常计算因子数 | 全部 ~2,300 | L1~200 | **L1+L2 ~250** | **~250** |
| 风格覆盖率 | 仅波动率 | 波动率 | 波动率+动量 | 5+ 风格 |

---

## 七、风险与缓解

| 风险 | 概率 | 影响 | 缓解 |
|------|------|------|------|
| `run_mining` checkpoint 修复耗时 | 高 | 中 | 先用 `fast_mode=True` + `checkpoint=False` |
| csi1000 无 IC 数据 | 中 | 高 | 将 `min_pools` 降为 2，先不要求 csi1000 |
| Atlas 构建太慢 | 中 | 中 | 先挑 5-10 个因子试跑，成功后 L2 全量并行 |
| conviction_score 太低达不到 0.6 | 高 | 中 | 临时调低至 0.45，同时积累更多数据 |
| 清理时误删有效因子 | 低 | 高 | 每次清理前备份 governor.db，可回滚 |

---

## 八、快速启动

如果想立即开始，按这个顺序跑：

```bash
# 1. 备份当前库
cp governor.db governor.db.backup

# 2. 查看当前分层报告
python -m qsearch.pipeline.governor.main tier status

# 3. 修复 L1 假因子（清理 14 个 sharpe=0 的）
# 需要手动打 patch 或通过 reset_tiers 脚本

# 4. 清理退化因子
python -m qsearch.strategy._tier_pipeline

# 5. 修复 checkpoint bug → 跑 promote_watch
# 修改 _tier_pipeline.py 中 checkpoint=False

# 6. 构建 atlas（先 5-10 个因子试跑）
python -m qsearch.governor.main atlas build \
  --factors-file /tmp/l2_trial_factors.txt \
  --pools hs300,csi500,csi1000

# 7. L4→L3 批量评估
python -m qsearch.pipeline.governor.main tier evaluate \
  --pool csi500 --batch-size 50

# 8. L3→L2 跨池验证
python -m qsearch.pipeline.governor.main tier promote

# 9. L2→L1 验证
python -m qsearch.pipeline.governor.main tier validate
```

---

## 附录: 当前因子家族分布

> 基于 factor_definitions 的 family 字段统计

| 家族 | 数量 | 占比 | 层级分布 |
|------|------|------|---------|
| 波动率 (volatility) | ~200 | 9% | L1 大部分进入 |
| 动量 (momentum) | ~180 | 8% | L2/L3 |
| 情绪 (sentiment) | ~150 | 6% | L3 |
| 质量 (quality) | ~120 | 5% | L3 |
| 资金流 (money_flow) | ~100 | 4% | L2 候选 |
| 成长 (growth) | ~80 | 3% | L3 |
| 价值 (value) | ~60 | 3% | L3 |
| 因子组合 (composite) | ~40 | 2% | L2/L3 |
| 其他/未知 | ~1,370 | 60% | L4 |

---

## 附录 B: QuantGPT 最佳因子导入 (2026-06-13)

### 导入概况

从 QuantGPT 的 `all_best_factors.json` (共 1,115 个因子) 精选 **20 个最有潜力因子**，导入到 `factors_master.yaml` 和 `governor.db`。

### 分层分配

| 层级 | 数量 | 说明 |
|------|------|------|
| **L1** | 7 | MPC/资金流(3) + 质量/价值/盈利(3) + CSI500跨池最佳(1) — Sharpe 8.0-10.0 |
| **L2** | 3 | 行业中性ROE成长 + 流动比率反转 + 价值/小盘/资金流 — Sharpe 3.6-9.8 |
| **L3** | 7 | MPC×PE复合 + ROE/BPS动量 + 资金流反转 — Sharpe 3.1-9.9 |
| **L4** | 3 | 涨跌停换手 + 价值低换手 + 低换手率 — Sharpe 1.7-2.7 |

### 新增因子列表 (20个)

| 因子名 | Tier | Sharpe | 风格 | 表达式 |
|--------|------|--------|------|--------|
| `qg_mpc_margin_mom_13` | L1 | 10.00 | MPC | `rank(-1 * ts_corr(ts_delta(margin_buy_amount,13), ts_sum(returns,13),10))` |
| `qg_quality_val_combo` | L1 | 10.00 | 质量+价值 | `rank(rank(rank(-1*ts_corr(ts_delta(current_ratio,10),ts_sum(returns,10),5))) + rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))))` |
| `qg_mpc_price_conv_5` | L1 | 9.57 | MPC | `rank(-1 * ts_corr(ts_delta(margin_buy_amount,5), ts_delta(close,5),8))` |
| `qg_bps_val_mom` | L1 | 8.92 | 价值+成长 | `rank(rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))) + rank(rank(rank(netprofit_yoy)*rank(-skew(close,25)))))` |
| `qg_current_ratio_bps_csi500` | L1 | 8.85 | 质量 | CSI500跨池(流动比率+BPS) |
| `qg_roe_mom_20` | L1 | 8.43 | 盈利动量 | `rank(-1 * ts_corr(ts_delta(roe,20), ts_sum(returns,20),5))` |
| `qg_mpc_margin_mom_5` | L1 | 8.03 | MPC | 短周期MPC融资动量 |
| `qg_current_ratio_rev` | L2 | 9.83 | 流动性反转 | `rank(-1 * ts_corr(ts_delta(current_ratio,10), ts_sum(returns,10),5))` |
| `qg_roe_growth_combo` | L2 | 9.67 | 盈利+成长 | 行业中性ROE+净利润增速 |
| `qg_val_size_mf` | L2 | 3.62 | 价值+资金流 | `rank(rank(-pb)*rank(-market_cap)*rank(net_mf_vol))` |
| `qg_mpc_pe_combo` | L3 | 9.88 | MPC×估值 | `rank(rank((-1*ts_corr(...)) * rank(-pe))` |
| `qg_roe_bps_mom_add` | L3 | 9.43 | ROE+BPS | ROE动量+BPS动量相加 |
| `qg_indneut_current_ratio_bps` | L3 | 8.71 | 行业中性 | 流动比率+BPS行业中性化 |
| `qg_roe_bps_mom_mul` | L3 | 7.50 | ROE×BPS | 相乘版本 |
| `qg_roe_netprofit_combo` | L3 | 5.45 | 盈利+成长 | h=20长周期版本 |
| `qg_fb_mf_reversal` | L3 | 3.48 | 资金流反转 | 净资金流×收益负值 |
| `qg_pv_mf_price_div` | L3 | 3.10 | 资金流偏离 | 净资金流×价格下跌 |
| `qg_lt_turnover` | L4 | 2.69 | 涨跌停 | 涨停×低换手 |
| `qg_ac_low_turnover` | L4 | 1.83 | 低换手 | 纯低换手率因子 |
| `qg_val_turnover` | L4 | 1.67 | 价值 | PB低估×低换手 |

### 源文件

- `factors_master.yaml` — 7 个新 group (`qg_mpc_margin`, `qg_quality_value_l1`, `qg_csi500_best`, `qg_roe_growth_l2`, `qg_composite_l3`, `qg_composite_l3_mul`, `qg_alt_factors`)
- `governor.db` — `factor_definitions` + `factor_tier` 表已更新
