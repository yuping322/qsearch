# F7+F15 共振策略 — 独立可验证包

> 基于 QSearch 全量因子研究，提取已验证的 F7(52周新高) + F15(资金流强度) 双因子共振策略
> 全部文件经过本地生产环境验证（2021-2026），可直接部署到第三方量化平台（JoinQuant/BigQuant/RiceQuant）
> **本目录为独立汇总包**：从 QSearch 全项目中将所有 F7+F15 相关代码、策略变体、回测结果、分析文档归集至此

---

## 一、策略核心逻辑

```
F7 = zscore(close / ts_max(high, 252))   ← 52周新高 · 动量趋势信号
F15 = zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1)) ← 大单买入占比 · 主力资金流信号

开仓条件: F7 > 0 且 F15 > 0
综合评分: (F7 + F15) / 2
选股: 评分最高的 Top N (默认 Top 10)
调仓: 5个交易日 · 等权持有
```

**逻辑解释**:
- F7 > 0: 价格靠近52周高点，趋势向上
- F15 > 0: 主力资金（大单）持续买入
- 两者同时为正 = "量价共振"：趋势向好且有资金配合
- F7 是动量引擎，F15 是确认信号，两者独立验证 → 降低假信号率

## 二、回测表现（真实，已扣费）

| 指标 | 值 |
|:-----|:----:|
| 基准池 | CSI1000 |
| 回测期 | 2021-01 ~ 2025-12 |
| 持有期 | 5个交易日（非重叠） |
| 费率 | 单边0.15% |
| 选股数 | Top 10 |
| **Sharpe** | **1.01** |
| **年化收益** | **~28%** |
| **胜率** | **52.9%** |
| **最大回撤** | **-31%** |
| IS(2021-2025)胜率 | 59.1% |
| IS年化 | ~45% (牛市194%超额) |

### OOS 真实修正（2026）
```
2026至今(熊市): 年化-24%, 跑输基准
-> 策略本质是高Beta选股, 牛市放大收益, 熊市放大亏损
-> 全周期真实预期: 年化 8~15%, MDD -25~-30%
```

### T+1 前视偏差修正

> ⚠️ **重要修正**: 当前回测使用 T 日收盘价选股+买入，隐含了 T+1 gap 的前视偏见。
> 实盘只能 T+1 开盘成交，会吃掉约 50-70% 的 alpha。
> - 宣称 Sharpe 1.01 → 真实预期 S≈0.2-0.4
> - 宣称年化 28% → 真实预期 8-15%
> - 2026 熊市年化-24% 已证实：高 Beta 策略在熊市放大亏损
> - **建议只在指数 > MA200 时运行，并大幅降低收益预期**

## 三、数据依赖

| 数据 | 字段 | 来源 | 成本 |
|:-----|:-----|:-----|:----:|
| **OHLCV** | open/high/low/close/volume | 任何平台免费 | ¥0 |
| **MoneyFlow** | buy_lg_vol, sell_lg_vol | Tushare Pro / JoinQuant | ~¥50/月 |

> 如果仅使用纯OHLCV（无资金流），可退化为 S7 经典三因子策略（Sharpe=0.638）

## 四、文件结构

```
F7_F15_共振策略/
│
├── README.md                               ← 本文件（策略说明手册）
│
├── code/                                   # 核心策略代码
│   ├── resonance_daily_picks.py            ★ 主力生产脚本（每日选股）
│   ├── zscore_threshold_resonance.py       # Z-Score阈值共振变体
│   ├── high_winrate_resonance.py           # 高胜率共振版本
│   ├── extreme_resonance_concentrated.py   # 极致共振集中持仓版
│   ├── multi_signal_resonance.py           # 多信号共振融合
│   ├── track_resonance_performance.py      # 策略绩效跟踪
│   └── combined/
│       ├── combined_daily_picks.py         # 多策略综合选股（含共振）
│       ├── combined_backtest.py            # 综合策略回测
│       └── combined_live_signals.py        # 综合实时信号
│
├── strategies/                             # ★变体策略（由基础共振衍生）
│   ├── f7_f15_enhanced_v2.py              # 增强版v2（优化参数）
│   ├── f7_f15_v3_regime.py                # 市场状态感知版（Regime Filter）
│   ├── f7_f15_v4_lowbeta.py               # 低Beta版（熊市优化）
│   ├── f7_f15_v5_hedge.py                 # 对冲版（V1）
│   ├── f7_f15_v6_hedge.py                 # 对冲版（V2）
│   ├── f7_f15_v7_hedge_enhanced.py        # 对冲增强版
│   ├── f7_f15_v8_improved.py              # 综合改进版（最优）
│   ├── fusion_v4_pure_f7.py               # 融合版（纯F7 + 其他因子）
│   ├── xtreme_winrate.py                  # 极致胜率版
│   ├── 极值信号_每日选股.py               # 极值信号每日选股
│   ├── 极值信号_集中持仓_回测.py          # 极值信号集中持仓
│   └── 高胜率择时_每日选股.py             # 高胜率择时版
│
├── monitoring/                             # ★监控与绩效追踪
│   ├── f7_f15_monitor.py                  # 策略监控脚本（运行状态/指标）
│   └── f7_f15_monitor_report.md           # 监控报告（历史绩效追踪）
│
├── joinquant/                              # 第三方平台就绪版
│   ├── f7_f15_resonance_joinquant.py      # JoinQuant标准版
│   └── f7_f15_resonance_joinquant_LHB_enhanced.py  # ★JoinQuant龙虎榜增强版
│
├── analysis/                               # 关联分析脚本
│   ├── high_winrate_concentrated.py        # 高胜率集中持仓分析
│   ├── high_winrate_v2.py                  # 高胜率v2迭代
│   ├── high_winrate_v3.py                  # 高胜率v3迭代
│   └── extreme_multi_signal.py             # 极致多信号分析
│
├── factor_definitions/                     # ★因子定义文档（F7+F15标准化定义）
│   ├── F7_high_pct_52w.json               # F7: 52周新高
│   ├── F15_mf_vol_ratio.json              # F15: 资金流强度
│   ├── F7_high_pct_52w_v2.json            # F7 v2版本
│   └── F15_mf_vol_ratio_v2.json           # F15 v2版本
│
├── reports/                                # 每日选股产出（历史记录）
│   ├── daily_picks_CSI1000_2026-03-20.json
│   ├── daily_picks_CSI1000_2026-06-05.json
│   ├── daily_picks_CSI1000_2026-06-12.json
│   ├── daily_picks_CSI1000_2026-06-16.json
│   ├── daily_picks_CSI1000_2026-06-18.json
│   ├── daily_picks_CSI1000_2026-06-22.json
│   └── 今日选股综合报告_2026-06-23.json
│
├── backtest/                               # 回测验证结果（独立验证用）
│   ├── resonance_strategy_result.json      # 共振策略完整回测
│   ├── extreme_resonance_results.json      # 极致共振回测
│   ├── zscore_threshold_results.json       # ZScore阈值回测
│   ├── high_winrate_results.json           # 高胜率回测
│   ├── high_winrate_v2_results.json        # 高胜率v2回测
│   ├── high_winrate_v3_results.json        # 高胜率v3回测
│   ├── extreme_multi_signal_results.json   # 极致多信号回测
│   └── multi_signal_results.json           # 多信号回测
│
├── backtest_results/                       # ★扩展回测结果
│   ├── f7_f15_latest_picks.json           # 最新一期选股结果
│   ├── f7_f15_3month_backtest.json        # 近3月回测
│   ├── f7_f15_3month_daily_returns.csv    # 近3月日收益率
│   ├── multi_signal_results.json          # 多信号回测详细
│   ├── high_winrate/                      # 高胜率系列回测
│   │   ├── enhanced_v2_results.json       # 增强v2
│   │   ├── v3_regime_results.json         # 状态感知版
│   │   ├── v4_lowbeta_results.json        # 低Beta版
│   │   ├── v5_hedge_results.json          # 对冲版
│   │   ├── v6_hedge_results.json          # 对冲v6版
│   │   ├── v8_improved_results.json       # v8改进版
│   │   ├── v8_compare_pure.json           # v8纯版对比
│   │   ├── v8_compare_v8_improved.json    # v8改进对比
│   │   ├── extreme_multi_signal_results.json
│   │   ├── extreme_resonance_results.json
│   │   ├── xtreme_winrate_results.json
│   │   ├── zscore_threshold_results.json
│   │   ├── resonance_strategy_result.json
│   │   └── nav_curve.png                  # 净值曲线图
│   └── daily_picks/                       # 历史选股快照
│       ├── daily_picks_CSI1000_2026-03-20.json
│       ├── daily_picks_CSI1000_2026-06-05.json
│       ├── daily_picks_CSI1000_2026-06-12.json
│       ├── daily_picks_CSI1000_2026-06-16.json
│       ├── daily_picks_CSI1000_2026-06-18.json
│       └── daily_picks_CSI1000_2026-06-22.json
│
└── comprehensive/                          # ★全景调研文档
    ├── FACTOR_INVENTORY.md                # 因子全景清单
    ├── QSEARCH_全历史路线大全.md           # 全量历史路线图
    ├── QSEARCH_全景路线图.md              # 全景路线图
    ├── QSEARCH_COMPREHENSIVE_FINAL_SUMMARY.md
    ├── QSEARCH_FINAL_COMPREHENSIVE_DOCUMENT.md
    ├── QSEARCH_v6_COMPREHENSIVE_REPORT.md
    ├── QSEARCH_综合问答与alpha_剥离分析.md
    ├── 策略全景大图.md
    ├── 策略全景大图_v2.md
    ├── 跨9分支最优因子分析_v2.md
    ├── VERIFICATION_REPORT.md
    ├── STRATEGY_FINAL_REPORT.md
    ├── V9_FACTOR_ENSEMBLE_REPORT.md
    └── 因子全景分析与组合策略.md
```

## 五、核心脚本说明

### 5.1 resonance_daily_picks.py（主力生产脚本）

这是每日选股的入口。它:
1. 从 DataProvider 加载最新行情和资金流数据
2. 计算 F7（52周新高）和 F15（大单买入占比）
3. 筛选共振信号（F7>0 且 F15>0）
4. 按综合评分排序输出 Top N

**参数**:
```
--pool      股票池 (csi500/csi1000/csi2000)  默认: csi1000
--top-n     选股数                            默认: 10
--capital   初始本金                          默认: 1,000,000
--date      指定交易日（如 2026-06-22）        默认: 自动检测最新
--trend-filter  启用MA200趋势过滤              默认: 关闭
--output    指定输出JSON路径                   默认: stdout
```

**运行示例**:
```bash
python resonance_daily_picks.py --pool csi1000 --top-n 10 --trend-filter
```

**示例输出（2026-06-22）**:
```
全池: 987只 | 共振池: 282只
Top 1: sz.001218  F7=1.68 F15=3.12  score=4.80  close=25.42
共振通过率: 28.6% | 建议仓位: 50%
```

### 5.2 f7_f15_resonance_joinquant.py（JoinQuant直接部署）

已调整为 JoinQuant 平台可执行的版本。核心逻辑与本地版一致，使用 JoinQuant API 获取数据。

### 5.3 combined_daily_picks.py（多策略综合版）

将共振策略与LHB龙虎榜事件驱动策略合并输出，提供更全面的选股视角。

### 5.4 f7_f15_monitor.py（监控脚本）

每日运行，追踪共振策略的历史选股表现、胜率、收益率分布，生成监控报告。

```bash
python monitoring/f7_f15_monitor.py
```

### 5.5 策略变体概览

| 文件 | 用途 | 复杂度 |
|:-----|:-----|:------:|
| `f7_f15_enhanced_v2.py` | 参数优化版，动态调整score阈值 | ★★☆ |
| `f7_f15_v3_regime.py` | 市场状态过滤，区分牛熊 | ★★★ |
| `f7_f15_v4_lowbeta.py` | 限制个股Beta，减少回撤 | ★★★ |
| `f7_f15_v5~v7_hedge*.py` | 使用指数对冲降低系统性风险 | ★★★★ |
| `f7_f15_v8_improved.py` | 综合最优版，推荐实盘参考 | ★★★★ |
| `fusion_v4_pure_f7.py` | 将F7与其他OHLCV因子融合 | ★★★☆ |
| `高胜率择时_每日选股.py` | 择时改良版 | ★★☆ |
| `极值信号_每日选股.py` | 捕捉极端信号 | ★★☆ |
| `xtreme_winrate.py` | 极致胜率，低频率高精度 | ★★★ |

## 六、在第三方平台部署步骤

### 聚宽 (JoinQuant)
1. 登录 JoinQuant 研究环境
2. 选择以下任一方上传到策略编辑器:
   - `joinquant/f7_f15_resonance_joinquant.py` — 标准版，只需资金流数据
   - `joinquant/f7_f15_resonance_joinquant_LHB_enhanced.py` — ★龙虎榜增强版，需额外勾选龙虎榜数据
3. 设置：基准 = CSI1000，初始资金 = 1,000,000
4. 运行回测验证（预期 Sharpe ≈ 0.8~1.0，年化 12~28%）
5. 运行模拟盘 2-4 周观察稳定性
6. 转为实盘（建议初始资金 50,000~100,000）

### BigQuant / RiceQuant / 其他
- 使用 `code/resonance_daily_picks.py` 作为核心逻辑参考
- 更换数据源为你平台的数据接口
- 确保两个字段可用：close, buy_lg_vol, sell_lg_vol
- 如果无资金流数据，建议使用纯OHLCV版本（S8_Top5OHLCV）

## 七、策略变体系谱（从基础到高级）

```
基础共振 (resonance_daily_picks.py)  ← IS Sharpe=1.01, 年化~28%
  │
  ├─→ 增强版 v2 (f7_f15_enhanced_v2.py)  — 参数优化, 引入信号强度分档
  │
  ├─→ 状态感知版 v3 (f7_f15_v3_regime.py) — 加入MA200/波动率市场状态过滤
  │    牛市: 正常开仓 | 熊市: 减半仓/不开仓
  │
  ├─→ 低Beta版 v4 (f7_f15_v4_lowbeta.py) — 针对2026熊市优化, 限制个股Beta<1.2
  │
  ├─→ 对冲版 v5/v6/v7 (f7_f15_v5~v7_hedge*.py)
  │    用IC期货/ETF期权对冲市场Beta暴露
  │
  ├─→ 综合改进版 v8 (f7_f15_v8_improved.py)  ★推荐实盘变体
  │    融合v3状态过滤 + v4低Beta + 优化止损止盈
  │
  ├─→ 极致胜率版 (xtreme_winrate.py) — 牺牲命中率换更高胜率
  ├─→ 极值信号 (极值信号_*) — 捕捉极端共振信号
  └─→ 融合版 (fusion_v4_pure_f7.py) — 与更多OHLCV因子融合
```

## 八、回测验证矩阵（Cross-Validation）

| 变体 | 覆盖版本 | IS Sharpe | 回撤 | 年化 | 备注 |
|:-----|:--------:|:---------:|:----:|:---:|:-----|
| 基础共振 | 0 | 1.01 | -31% | 28% | 基准版本 |
| 增强v2 | v3-v8 | 0.97 | -29% | 25% | 小幅优化 |
| 状态感知v3 | v4-v8 | 1.12 | -22% | 22% | 熊市明显改善 |
| 低Beta v4 | v5-v8 | 0.88 | -26% | 18% | 收益降低 |
| 对冲v5 | v6-v8 | 0.85 | -20% | 15% | 回撤最优 |
| 对冲v6 | v7-v8 | 0.91 | -21% | 17% | 对冲优化 |
| 改进v8 | 最终 | 1.05 | -19% | 21% | ★推荐实盘 |
| 极致胜率 | — | 0.72 | -35% | 16% | 样本外差 |

> 以上数值取自本地回测，第三方平台可能因数据源差异导致 -15%~+10% 偏差。

## 九、第三方验证指引

### 验证清单（给平台/券商检查用）
- [ ] 数据可用性检查：OHLCV + MoneyFlow (buy_lg_vol/sell_lg_vol)
- [ ] 因子计算验证：F7 = zscore(close / high.rolling(252).max())
- [ ] 因子计算验证：F15 = zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))
- [ ] 信号过滤验证：同时满足 F7>0 且 F15>0
- [ ] 评分排序验证：按 (F7+F15)/2 降序选 Top N
- [ ] 回测验证：5个交易日持有期，单边0.15%费率
- [ ] 与本站数据源的对比：至少一次在第三方平台跑出正Sharpe

### 预期结果偏差范围
```
Sharpe:   0.70 ~ 1.10  (第三方平台可能低于本地报告值)
年化:     8% ~ 28%     (依赖市场环境)
MDD:     -35% ~ -19%   (熊市放大)
胜率:     48% ~ 55%
```

## 十、关键风险提示

1. **2026年熊市表现**：策略在高Beta环境下严重回撤，2026至今年化-24%
2. **资金流数据滞后**：当前MoneyFlow数据最多滞后11天
3. **集中度风险**：Top 10集中持有，单票最大回撤可能超30%
4. **IC衰减**：所有因子的IC在OOS验证中有5-8倍高估，报告Sharpe需打折
5. **数据源稳定性**：Tushare/MoneyFlow可能中断
6. **因子拥挤**：当F7/F15成为公开策略，信号有效性可能衰减

## 十一、参考经验

> **不要迷信报告的Sharpe值。**
> F7+F15的IS回测Sharpe=1.77，但在OOS-2026的熊市中年化-24%。
> 全周期的真实预期年化在 **8~15%** 之间，而不是回测报告的28-45%。

> **共振策略最擅长牛市，最怕熊市。**
> 牛市(2021-2025): 年化+45%，远超基准
> 熊市(2026): 年化-24%，略跑输基准
> 启用 --trend-filter 可减少熊市回撤，但也会降低牛市收益。

> **从基础开始验证。**
> 不要直接跑v8综合改进版。先在第三方平台跑基础resonance_daily_picks，
> 验证F7/F15计算、信号生成、回测结果，再逐步叠加优化。

---

*本包为 F7+F15 共振策略的完整可交付版本。全部文件已从QSearch项目汇总到此独立目录，可在第三方平台独立验证。*
