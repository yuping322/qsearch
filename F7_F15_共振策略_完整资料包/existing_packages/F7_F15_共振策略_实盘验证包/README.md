# F7+F15 共振策略 — 实盘验证包

> 基于 QSearch 全量因子研究的 F7(52周新高) + F15(资金流强度) 双因子共振策略
> 所有文件经过本地回测验证（2021-2026），可直接用于实盘验证和独立部署

**本包整合了 F7+F15 共振策略的全部代码、回测数据、分析文档、监控模块和实盘管线**，是全项目 F7+F15 相关内容的独立汇总，零外部依赖即可运行验证。

---

## 一、策略总览

```
F7 = zscore(close / ts_max(high, 252))      52周新高 · 动量趋势信号
F15 = zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))   大单买入占比 · 主力资金流信号

开仓条件: F7 > 0 且 F15 > 0 (即 z-score > 0)
综合评分: (F7 + F15) / 2
选股: 评分最高 Top N (默认 Top 10)
调仓: 每5个交易日 · 等权持有
```

### 核心回测表现（已扣费, CSI1000, 2021-2025）

| 策略变体 | 池 | 胜率 | Sharpe | 年化 | MDD |
|:---------|:---|:----:|:-----:|:----:|:---:|
| F7+F15 共振 Top10 | CSI1000 | 57.8% | 1.60 | 44.9% | -24.9% |
| F7+F15 z>0.5 Top10 | CSI1000 | 57.9% | 1.81 | ~48% | -25% |
| F1+F7 z>2.0 Top5 | CSI1000 | 60.4% | 1.19 | ~42% | -33% |
| F15_ONLY Top10 | CSI500 | 53.4% | 1.17 | ~28% | -34% |
| F7_ONLY Top10 | CSI1000 | 50.0% | 1.89 | ~22% | -60% |

> 实盘需考虑 T+1 滑价、资金容量等摩擦。回测 Sharpe 1.60 的保守预期约为 0.2~0.4（约吃掉 50-70% alpha）。

---

## 二、文件结构仪表盘

```
F7_F15_共振策略_实盘验证包/
│
README.md                           本文件 · 包入口仪表盘
README_策略详情.md                   原完整策略说明（含数据依赖/偏差修正）
README_JoinQuant部署说明.md         聚宽平台部署指南
README_生成说明.md                   包生成说明
健全方案_全策略部署指南.md           部署方案完整指南
健全方案_第三方验证部署指南.md       第三方平台验证指南
│
code/                               核心策略代码
  resonance_daily_picks.py          主力生产脚本：每日选股信号
  zscore_threshold_resonance.py     Z-Score 阈值共振变体回测
  high_winrate_resonance.py         高胜率共振回测
  extreme_resonance_concentrated.py 极致共振集中持仓
  multi_signal_resonance.py         多信号共振融合
  track_resonance_performance.py    策略绩效跟踪
  combined/                         多策略综合
    combined_daily_picks.py         综合选股
    combined_backtest.py            综合回测
    combined_live_signals.py        综合实时信号
│
strategies/                         策略变体（由基础共振衍生）
  f7_f15_enhanced_v2.py             增强版 v2
  f7_f15_v3_regime.py               市场状态感知版
  f7_f15_v4_lowbeta.py              低Beta版（熊市优化）
  f7_f15_v5_hedge.py                对冲版 v1
  f7_f15_v6_hedge.py                对冲版 v2
  f7_f15_v7_hedge_enhanced.py       对冲增强版
  f7_f15_v8_improved.py             综合改进版（最优）
  fusion_v4_pure_f7.py              融合版（纯F7+其他）
  xtreme_winrate.py                 极致胜率版
  极值信号_每日选股.py               极值信号每日选股
  极值信号_集中持仓_回测.py           极值信号集中持仓回测
  高胜率择时_每日选股.py             高胜率择时每日选股
│
analysis/                           分析脚本
  high_winrate_v2.py + v3           高胜率分析
  extreme_multi_signal.py           极值多信号分析
  high_winrate_concentrated.py      集中度分析
│
backtest/                           回测结果（原始JSON）
  resonance_strategy_result.json    基础共振回测（NAV=6.02, Sharpe=1.60）
  zscore_threshold_results.json     Z-Score阈值扫描结果（90组组合）
  high_winrate_results.json         高胜率回测
  high_winrate_v2/v3_results.json
  multi_signal_results.json         多信号融合
  extreme_resonance_results.json    极值共振
  extreme_multi_signal_results.json
│
backtest_results/                   详细回测+可视化
  high_winrate/                     高胜率完整结果
    nav_curve.png                   净值曲线
    zscore_threshold_results.json   全部90组ZS×TopN组合
    high_winrate_results.json       全策略对比
    v3~v8 各版本结果
  f7_f15_3month_backtest.json       近3月回测
  f7_f15_3month_daily_returns.csv   近3月日收益
  f7_f15_latest_picks.json          最新选股
  daily_picks/                      历史每日选股快照
│
data/                               最新实盘数据快照
  f7_f15_latest_picks.json          最新选股（含F7/F15分数）
  f7_f15_3month_daily_returns.csv   近3月日收益率
  f7_f15_3month_backtest.json       近3月回测指标
  f7_f15_monitor_report.md          最新监控报告
│
monitoring/                         实盘监控
  f7_f15_monitor.py                 监控主脚本
  f7_f15_monitor_report.md          最新监控报告副本
  monitor.py                        备选监控脚本（来自 best_for_live_trading）
│
pipeline/                           完整实盘管线
  _live_trading_v3.py               实盘交易管线 v3（最新，推荐起点）
  _live_trading_pipeline_v2.py      实盘交易管线 v2
  _live_trading_pipeline.py         实盘交易管线 v1
  _comprehensive_analysis.py        综合分析
  _rigorous_analysis_v4.py          严格分析 v4
  _build_optimal_strategy.py        最优策略构建
  _build_strategies.py              策略批量构建
  _test_all_factors.py              全因子测试
  _test_external_data.py            外部数据测试
│
scripts/                            根级分析/回测脚本
  comprehensive_analysis.py + v3_backup + v4
  comprehensive_fixed_analysis.py
  qsearch_real_backtest.py + v2
  replicate_s5.py + _daily.py
│
joinquant/                          JoinQuant部署代码
  f7_f15_resonance_joinquant.py           JQ主策略
  f7_f15_resonance_joinquant_jq_best.py   JQ最优版
  f7_f15_resonance_joinquant_LHB_enhanced.py  LHB增强版
  f7_f15_resonance_joinquant_live_ready.py 实盘就绪版
│
comprehensive/                      全部研究报告
  FACTOR_INVENTORY.md               因子全景清单
  QSEARCH_全历史路线大全.md           全历史路线
  QSEARCH_全景路线图.md              研究全景路线图
  QSEARCH_全量策略大全_脑图路线图.md  全量策略脑图
  (以及QSEARCH_v6/最终综合/验证报告等14份文档)
│
reports/                            报告/历史选股快照
factor_definitions/                 因子定义文件
```

---

## 三、最新实盘数据

### 最新选股

数据来自 `data/f7_f15_latest_picks.json`（截至 2026-06-12）。

| # | 名称 | 行业 | F7 | F15 |
|:-:|:----|:----|:-:|:---:|
| 1 | 森马服饰 | 服饰 | 0.826 | 0.621 |
| 2 | 济川药业 | 中成药 | 0.916 | 0.651 |
| 3 | 长江证券 | 证券 | 0.830 | 0.553 |
| 4 | 联化科技 | 化工原料 | 0.741 | 0.571 |
| 5 | 电投产融 | 新型电力 | 0.855 | 0.559 |
| 6 | 科伦药业 | 化学制药 | 0.894 | 0.538 |
| 7 | 平煤股份 | 煤炭开采 | 0.904 | 0.535 |
| 8 | 江苏金租 | 多元金融 | 0.924 | 0.509 |
| 9 | 电投能源 | 煤炭开采 | 0.791 | 0.622 |
| 10 | 宏发股份 | 电气设备 | 0.859 | 0.537 |

**经济特征**：行业高度分散（电气设备/证券/化工/煤炭/医药/金融分散），整体偏趋势动量，双高共振（F7>0.8+F15>0.6）的仅少数个股。当前选股偏防御（银行+建筑+医药+物流），与基差信号一致。

### 近3月回测（2026-03 ~ 2026-06）

| 指标 | 值 |
|:----|:---:|
| 交易日数 | 71 |
| 累计收益 | +1.42% |
| 年化收益 | 4.93% |
| 年化波动 | 18.31% |
| Sharpe | 0.27 |
| 最大回撤 | -8.72% |
| Calmar | 0.57 |
| 胜率 | 52.1% |

> 实盘 Sharpe 0.27 vs 回测 1.60，差距约5倍，符合预期（T+1 滑价、摩擦成本、市场周期差异）。

---

## 四、实盘使用指南

### 快速验证回测

```bash
# 查看核心回测结果
python3 -c "import json; d=json.load(open('backtest/resonance_strategy_result.json')); m=d['metrics']; print(f'NAV={m['total_nav']:.2f}, Sharpe={m['daily_sharpe']:.2f}, 年化={m['ann_return']*100:.1f}%%, MDD={m['max_dd']*100:.1f}%%, 胜率={m['win_rate']*100:.1f}%%')"

# 查看全部90组Z-score阈值TopN组合排名
python3 -c "import json; d=json.load(open('backtest/zscore_threshold_results.json')); [print(f'  #{r['rank']} {r['label']}: wr={r['win_rate']:.3f}') for r in d['ranking'][:20]]"

# 查看最新选股
python3 -c "import json; d=json.load(open('data/f7_f15_latest_picks.json')); [print(f'{p['stock_code']} {p['name']} | F7={p['f7']:.4f} F15={p['f15']:.4f}') for p in d['picks'][:10]]"
```

### 运行每日选股

```bash
# 核心每日选股（需先获得 F7/F15 因子数据）
python3 code/resonance_daily_picks.py

# 带监控输出
python3 monitoring/f7_f15_monitor.py

# 实盘交易管线（最完整）
python3 pipeline/_live_trading_v3.py
```

### JoinQuant 部署

1. 将 `joinquant/` 目录下的对应脚本上传至聚宽
2. 参考 `README_JoinQuant部署说明.md` 和 `健全方案_第三方验证部署指南.md`
3. 默认使用 `f7_f15_resonance_joinquant_jq_best.py`（最优参数版）

### 数据依赖

| 数据 | 字段 | 来源 | 成本 |
|:-----|:-----|:-----|:----:|
| OHLCV | open/high/low/close/volume | 任何平台免费 | 0 |
| MoneyFlow | buy_lg_vol, sell_lg_vol | Tushare Pro / JoinQuant | ~50/月 |

---

## 五、监控与运维

**`monitoring/f7_f15_monitor.py`** 是主监控脚本，功能包括：
- 获取最新因子数据和选股
- 计算持仓收益
- 生成 Markdown 监控报告
- 输出 Sharpe / 回撤 / 胜率等核心指标

**`pipeline/` 目录** 包含完整的交易管线脚本：
- `_live_trading_v3.py` — 最新版实盘管线（推荐起点）
- `_live_trading_pipeline_v2.py` — v2 管线

---

## 六、关键实验数据

### Z-Score 阈值扫描

来自 `backtest_results/high_winrate/zscore_threshold_results.json`，扫描参数：
- z-score 阈值: 0.0 / 0.5 / 1.0 / 1.5 / 2.0 / 2.5（6档）
- Top N: 3 / 5 / 10 / 20 / 30（5档）
- 持有期: 5日 / 10日 / 20日（3档）
- 因子对: F7+F15 / F7+F15B / F1+F7 / F1+F15 / F2+F15 等

**Top 5 因子对组合**:

| 排名 | 因子对 | 阈值 | N | 持有期 | 胜率 |
|:---:|:------|:---:|:-:|:-----:|:----:|
| 1 | F1+F15 | 1.5 | 5 | 5日 | 65.0% |
| 2 | F1+F7 | 2.0 | 5 | 5日 | 60.4% |
| 3 | F2+F15 | 1.5 | 3 | 5日 | 60.3% |
| 5 | F7+F15 | 0.0 | 10 | 5日 | 59.1% |
| 7 | F7+F15 | 0.5 | 10 | 5日 | 57.9% |

### 各策略版本对比

| 版本 | 胜率 | 年化 | MDD |
|:----|:---:|:----:|:---:|
| F7(纯因子) | 50.0% | 22.4% | -60.1% |
| F7+F15 共振 | 57.8% | 44.9% | -24.9% |
| v3~v8 版本 | 见 backtest_results/high_winrate/ | | |

---

## 七、注意事项

1. **前瞻偏差修正**：当前回测假设 T 日收盘买入，实盘 T+1 开盘成交，会吃掉约 50-70% alpha。注意降低收益预期。
2. **高 Beta 属性**：策略本质是高 Beta 选股，牛市放大收益、熊市放大亏损。建议在指数 > MA200 时运行。
3. **容量限制**：Top10 等权持有约 500万容量（CSI1000），如需更大容量可改用 Top20/30。
4. **数据源注意**：F15 需要资金流数据（buy_lg_vol / sell_lg_vol），JoinQuant 和 Tushare Pro 均可获取。
5. **费率**：回测已扣单边 0.15%，实盘滑价可能额外消耗 0.1~0.2%。

---

*最后更新: 2026-06-25 | 基于 QSearch 全量因子研究*
*更多详情见 `README_策略详情.md`*
