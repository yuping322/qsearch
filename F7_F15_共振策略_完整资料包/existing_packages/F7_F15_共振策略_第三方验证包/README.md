# F7+F15 共振策略 — 第三方验证包（全仓库整合版）

> 基于 QSearch 全量因子研究的 **F7(52周新高) + F15(资金流强度)** 双因子共振策略
> **全仓库 F7+F15 相关文件整合版** — 从 repo 多个分散目录集中到此包，可直接交给第三方平台验证和实盘
> 所有文件经过本地回测验证（2021-2026）

**本包整合了 QSearch 项目下所有 F7+F15 相关的代码、回测数据、分析文档、监控模块和实盘管线**，文件来源包括：
- `F7_F15_共振策略_实盘验证包/`（主包）
- `strategies/`（根目录策略脚本）
- `best_for_live_trading/f7_f15_monitor/`（最优配置监控）
- `fusion_S5_v8_lhb_v3_ICfilter/`（F15 双排序 Alpha 策略）
- 仓库根目录（全策略大全、因子清单、部署指南）

> **实盘前提**：所有回测假设 T 日收盘买入。实盘需 T+1 开盘成交，预计吃掉 50-70% alpha。
> 建议在 JoinQuant 上用 T+1 开盘价 + 0.15%% 费率重跑全周期后再实盘。

---

## 一、策略逻辑

```
F7 = zscore(close / ts_max(high, 252))      52周新高 · 动量趋势信号
F15 = zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))   大单买入占比 · 主力资金流信号

开仓条件: F7 > 0 且 F15 > 0 (即 z-score > 0)
综合评分: (F7 + F15) / 2
选股: 评分最高 Top N (默认 Top 10)
调仓: 每5个交易日 · 等权持有
```

---

## 二、文件结构

```
F7_F15_共振策略_第三方验证包/
│
README.md                           本文件（第三方验证版）
README_策略详情.md                   原完整策略说明
README_JoinQuant部署说明.md         聚宽平台部署指南
README_生成说明.md                   README 生成说明
健全方案_全策略部署指南.md           部署方案完整指南（T+1修正版）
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
strategies/                         策略变体（共振衍生 + 独立 Alpha）
  f7_f15_enhanced_v2.py             增强版 v2
  f7_f15_v3_regime.py               市场状态感知版
  f7_f15_v4_lowbeta.py              低Beta版（熊市优化）
  f7_f15_v5_hedge.py                对冲版 v1
  f7_f15_v6_hedge.py                对冲版 v2
  f7_f15_v7_hedge_enhanced.py       对冲增强版
  f7_f15_v8_improved.py             综合改进版（最优）
  fusion_v4_pure_f7.py              融合版（纯F7）
  fusion_s1s3s4.py                  融合 S1/S3/S4
  fusion_v2.py                      融合版 v2
  fusion_v3.py                      融合版 v3
  xtreme_winrate.py                 极致胜率版
  strategy_f15_rev5_dualsort.py     **F15+REV5 双排序 Alpha**（独立策略）
  极值信号_每日选股.py              极值信号每日选股
  极值信号_集中持仓_回测.py          极值信号集中持仓回测
  高胜率择时_每日选股.py            高胜率择时每日选股
│
backtest/                           回测结果（原始 JSON）
  resonance_strategy_result.json    基础共振回测（NAV=6.02, Sharpe=1.60, 扣费）
  zscore_threshold_results.json     90组Z-score阈值×TopN×持有期扫描
  extreme_resonance_results.json    极致共振结果
  high_winrate_results.json/v2/v3   高胜率系列
  multi_signal_results.json         多信号融合
  extreme_multi_signal_results.json 极值多信号
│
backtest_results/                   结构化回测结果
  f7_f15_3month_backtest.json       近3月回测
  f7_f15_3month_daily_returns.csv   近3月日收益曲线
  f7_f15_latest_picks.json          最新选股
  multi_signal_results.json         多信号融合
  daily_picks/                      每日选股历史（CSI1000, 2026-03~06）
  high_winrate/                     高胜率系列全部回测（含 nav_curve.png）
  nav_curve/                        NAV 曲线
│
data/                               运行时数据
  f7_f15_3month_backtest.json       近3月回测
  f7_f15_3month_daily_returns.csv   日收益
  f7_f15_latest_picks.json          最新选股
  f7_f15_monitor_report.md          监控报告
│
monitoring/                         监控模块
  f7_f15_monitor.py                 主监控脚本
  monitor_best.py                   最佳实盘监控脚本（from best_for_live_trading）
  f7_f15_monitor_report.md          已生成报告
  config.json                       M6 Alpha 配置（F7=0.30, F15=0.30）
  README_best_for_live.md           最佳实盘说明
  scripts/
    daily_run.sh                    每日运行脚本
    run_backtest.sh                 回测运行脚本
│
joinquant/                          JoinQuant 聚宽平台部署
  f7_f15_resonance_joinquant.py     基础版
  f7_f15_resonance_joinquant_LHB_enhanced.py  LHB 龙虎榜增强版
  f7_f15_resonance_joinquant_jq_best.py       最优参数版（**推荐起点**）
  f7_f15_resonance_joinquant_live_ready.py    实盘就绪版
│
factor_definitions/                 因子定义文件
  F7_high_pct_52w.json              F7 因子：close / 252日高点
  F15_mf_vol_ratio.json             F15 因子：大单买入比
  *_v2.json                         增强版本
│
comprehensive/                      全景分析文档（16篇）
  策略全景大图.md + v2              策略全景大图
  QSEARCH_全量策略大全_脑图路线图.md   脑图路线图
  QSEARCH_遍历全策略_完整输出.md       全策略遍历记录
  FACTOR_INVENTORY.md               QSearch 全量因子清单
  QSEARCH_全景路线图.md              全景路线图
  QSEARCH_全历史路线大全.md           全历史路线
  QSEARCH_综合问答与alpha_剥离分析.md  Alpha 分析
  QSEARCH_v6_COMPREHENSIVE_REPORT.md 综合报告
  QSEARCH_FINAL_COMPREHENSIVE_DOCUMENT.md 最终综合文档
  QSEARCH_COMPREHENSIVE_FINAL_SUMMARY.md 综合最终摘要
  STRATEGY_FINAL_REPORT.md           策略最终报告
  V9_FACTOR_ENSEMBLE_REPORT.md       因子集成报告
  VERIFICATION_REPORT.md             验证报告
  因子全景分析与组合策略.md           因子分析
  跨9分支最优因子分析_v2.md           跨分支最优因子分析
│
pipeline/                           交易管线
  _live_trading_v3.py               最新实盘管线（推荐起点）
  _rigorous_analysis_v4.py          严谨分析 v4
  _build_optimal_strategy.py        最优策略构建
  _build_strategies.py              策略构建
  _comprehensive_analysis.py        综合分析
  _test_all_factors.py              因子测试
  _test_external_data.py            外部数据测试
│
analysis/                           分析脚本
  high_winrate_v2.py + v3           高胜率分析
  high_winrate_concentrated.py      集中度分析
  extreme_multi_signal.py           极值多信号分析
│
scripts/                            辅助脚本
  comprehensive_analysis.py         全景分析
  comprehensive_analysis_v4.py      全景分析 v4
  qsearch_real_backtest.py + v2     真实回测
  replicate_s5.py + _daily.py       S5 复制分析
  comprehensive_fixed_analysis.py   修正分析
│
reports/                            历史报告/选股 JSON
  daily_picks_CSI1000_*.json        历史选股
  今日选股综合报告_*.json            综合报告


---

## 三、策略表现

### 核心回测表现（已扣费, 2021-2025）

| 策略变体 | 池 | 胜率 | Sharpe | 年化 | MDD |
|:---------|:---|:----:|:-----:|:----:|:---:|
| F7+F15 共振 Top10 | CSI1000 | 57.8% | 1.60 | 44.9% | -24.9% |
| F7+F15 z>0.5 Top10 | CSI1000 | 57.9% | 1.81 | ~48% | -25% |
| F1+F7 z>2.0 Top5 | CSI1000 | 60.4% | 1.19 | ~42% | -33% |
| F15_ONLY Top10 | CSI500 | 53.4% | 1.17 | ~28% | -34% |
| F7_ONLY Top10 | CSI1000 | 50.0% | 1.89 | ~22% | -60% |
| **F15+REV5 DualSort (5日)** | CSI500 | — | **0.658** | 18.18% | -45.95% |
| **F15+REV5 DualSort (10日)** | CSI500 | — | **0.641** | 23.92% | -45.95% |

> 实盘需考虑 T+1 滑价、资金容量等摩擦。回测 Sharpe 1.60 的保守预期约为 0.2~0.4（约吃掉 50-70% alpha）。
> 详见 `comprehensive/` 下 16 篇分析文档。

### 第三方验证预期（T+1 修正展望）

| 优先级 | 策略 | 回测 Sharpe | 预期(T+1) | 依赖 | 说明 |
|:------:|:-----|:----------:|:---------:|:-----|:-----|
| P0 | **F7+F15 共振 + MA200 过滤** | 1.60 | ~0.3-0.4 | OHLCV+MF | 当前相对最佳 |
| P1 | **F15+REV5 DualSort (5日)** | 0.658 | ~0.2-0.3 | OHLCV+MF | 独立 F15 Alpha |
| P2 | **F7+F15 LHB 增强** | — | ~0.2-0.3 | OHLCV+MF+LHB | 需龙虎榜数据 |

---

## 四、第三方验证指南

### 推荐验证流程

1. **JoinQuant 优先**：上传 `joinquant/f7_f15_resonance_joinquant_jq_best.py`，回测 2020-2026 全周期
2. **对照基准**：将结果与 `backtest/resonance_strategy_result.json` 比对（基准 S=1.60 已扣费）
3. **T+1 修正**：JoinQuant 回测时使用 T+1 开盘价 + 0.15%% 费率
4. **预期验证**：T+1 修正后 Sharpe 应在 0.2~0.6 区间；若低于 0.2 则需排查因子/数据/逻辑问题
5. **扩展验证**：验证 F15+REV5 DualSort、F7+F15 LHB 增强等其他变体
6. **一致性校验**：使用 `backtest/zscore_threshold_results.json` 中的 90 组参数进行基线比对

### 平台对比

| 平台 | 免费回测 | JoinQuant 代码 | MoneyFlow 数据 |
|:-----|:--------:|:--------------:|:--------------:|
| **JoinQuant (聚宽)** | ✅ | ✅ 原生 | ✅ 免费 |
| BigQuant | ✅ | ❌ 需移植 | ✅ |
| 米筐 (RiceQuant) | ✅ | ❌ 需移植 | ✅ |
| 掘金量化 | 免费版本 | ❌ 需移植 | ✅ |

### 快速验证命令

```bash
# 查看核心回测结果
python3 -c "import json; d=json.load(open('backtest/resonance_strategy_result.json')); m=d['metrics']; print(f'NAV={m["total_nav"]:.2f}, Sharpe={m["daily_sharpe"]:.2f}, 年化={m["ann_return"]*100:.1f}%%, MDD={m["max_dd"]*100:.1f}%%, 胜率={m["win_rate"]*100:.1f}%%')"

# 查看全部90组Z-score阈值TopN排名
python3 -c "import json; d=json.load(open('backtest/zscore_threshold_results.json')); [print(f'  #{r["rank"]} {r["label"]}: wr={r["win_rate"]:.3f}') for r in d['ranking'][:10]]"

# 查看最新选股
python3 -c "import json; d=json.load(open('data/f7_f15_latest_picks.json')); [print(f'{p["stock_code"]} {p["name"]} | F7={p["f7"]:.4f} F15={p["f15"]:.4f}') for p in d['picks'][:10]]"

# 查看近3月日收益统计
python3 -c "import pandas as pd; df=pd.read_csv('data/f7_f15_3month_daily_returns.csv', index_col=0, parse_dates=True); print(df.describe()); print(f'Sharpe={df.iloc[:,0].mean()/df.iloc[:,0].std()*16**0.5:.2f}')"
```

---

## 五、实盘运行

```bash
# 核心每日选股（需先获得 F7/F15 因子数据）
python3 code/resonance_daily_picks.py

# 带监控输出
python3 monitoring/f7_f15_monitor.py

# 实盘交易管线（最完整）
python3 pipeline/_live_trading_v3.py

# 独立 Alpha 策略
cd strategies && python3 strategy_f15_rev5_dualsort.py
```

### 数据依赖

| 数据 | 字段 | 来源 | 成本 |
|:-----|:-----|:-----|:----:|
| OHLCV | open/high/low/close/volume | 任何平台免费 | 0 |
| MoneyFlow | buy_lg_vol, sell_lg_vol | Tushare Pro / JoinQuant | ~50元/月 |
| LHB 龙虎榜 | buy/sell amount | Tushare Pro / JoinQuant | 包含在Pro中 |

> **⚠️ F15 数据依赖**：F15 因子计算需要 `buy_lg_vol` / `sell_lg_vol`（大单买入/卖出的股数）。
> JoinQuant 平台免费提供此数据（`get_money_flow` 接口），其他平台可能需额外订阅 Tushare Pro（约50元/月）。

---

## 六、关键实验数据

### Z-Score 阈值扫描 Top 10

来自 `backtest/zscore_threshold_results.json`，扫描参数：z-score 0.0~2.5（6档）× Top N 3/5/10/20/30（5档）× 持有期 5/10/20日（3档）

| 排名 | 因子对 | 阈值 | N | 持有期 | 胜率 |
|:---:|:------|:---:|:-:|:-----:|:----:|
| 1 | F1+F15 | 1.5 | 5 | 5日 | 65.0% |
| 2 | F1+F7 | 2.0 | 5 | 5日 | 60.4% |
| 3 | F2+F15 | 1.5 | 3 | 5日 | 60.3% |
| 4 | F1+F15 | 1.0 | 5 | 5日 | 59.3% |
| 5 | F7+F15 | 0.0 | 10 | 5日 | 59.1% |
| 6 | F1+F7 | 1.5 | 5 | 5日 | 57.9% |
| 7 | F7+F15 | 0.5 | 10 | 5日 | 57.9% |
| 8 | F1+F15 | 1.0 | 10 | 5日 | 57.8% |
| 9 | F1+F7 | 1.5 | 3 | 5日 | 57.5% |
| 10 | F7+F15B | 0.0 | 10 | 5日 | 56.5% |

### 各策略版本对比

| 版本 | 胜率 | 年化 | MDD |
|:----|:---:|:----:|:---:|
| F7(纯因子) | 50.0% | 22.4% | -60.1% |
| F7+F15 共振 | 57.8% | 44.9% | -24.9% |
| v3~v8 版本 | 见 backtest_results/high_winrate/ | | |
| F15+REV5 DualSort | — | 18~24% (5/10日) | -45.95% |

---

## 七、注意事项

1. **T+1 偏差**：所有回测假设 T 日收盘买入。实盘需 T+1 开盘成交，预计吃掉 50-70% alpha。**务必在第三方平台重跑验证**。
2. **S5 低波动动量**：T+1 修正后 Sharpe=0.044，已判定为不推荐方向（详见 `健全方案_全策略部署指南.md`）。
3. **MoneyFlow 数据成本**：F15 因子依赖资金流数据（~50元/月），JoinQuant 免费。使用其他平台时需确认数据可用。
4. **高 Beta 属性**：策略本质是高 Beta 选股，牛市放大收益、熊市放大亏损。建议叠加 CSI1000 > MA200 过滤器。
5. **容量限制**：Top10 等权持有约 500万容量（CSI1000），如需更大容量可改用 Top20/30。
6. **费率**：回测已扣单边 0.15%，实盘滑价可能额外消耗 0.1~0.2%。

---

## 附录 A：全仓库 F7+F15 文件整合来源

| 来源 | 文件类型 | 整合去向 |
|:-----|:---------|:---------|
| `F7_F15_共振策略_实盘验证包/` | 全部文件 | 本包基座（完整复制） |
| `best_for_live_trading/f7_f15_monitor/` | 配置+脚本+监控 | `monitoring/config.json`, `monitoring/scripts/`, `monitoring/monitor_best.py` |
| `fusion_S5_v8_lhb_v3_ICfilter/strategy_f15_rev5_dualsort.py` | F15 独立策略 | `strategies/strategy_f15_rev5_dualsort.py` |
| `QSEARCH_遍历全策略_完整输出.md`（根目录） | 全策略遍历 | `comprehensive/` |
| `健全方案_全策略部署指南.md`（根目录） | 部署方案（T+1修正版） | 根目录同名文件 |

> 仓库中 `QSEARCH_FULL_PACKAGE/`、`output/`、`live_trading_package/` 下的 F7+F15 文件均为本包内容的副本，未重复添加。

---

## 附录 B：文件分类速查

| 用途 | 关键文件 | 说明 |
|:-----|:---------|:-----|
| **入门阅读** | `README_策略详情.md` | 策略完整说明 |
| **核心逻辑** | `code/resonance_daily_picks.py` | 日频选股主力脚本 |
| **基础回测** | `backtest/resonance_strategy_result.json` | S=1.60, NAV=6.02, 已扣费 |
| **参数扫描** | `backtest/zscore_threshold_results.json` | 90组参数对比 |
| **版本对比** | `backtest_results/high_winrate/` | v3~v8 全版本回测 |
| **JoinQuant 部署** | `joinquant/f7_f15_resonance_joinquant_jq_best.py` | 最优参数版（推荐） |
| **F15 独立策略** | `strategies/strategy_f15_rev5_dualsort.py` | DualSort S=0.658 |
| **全景分析** | `comprehensive/QSEARCH_全量策略大全_脑图路线图.md` | 策略地图 |
| **第三方部署** | `健全方案_第三方验证部署指南.md` | 完整指南 |
| **监控运维** | `monitoring/f7_f15_monitor.py` | 运行监控 |
| **实盘管线** | `pipeline/_live_trading_v3.py` | 最新实盘管线 |
| **数据集市** | `data/` | 运行时数据/监控报告 |

---

*最后更新: 2026-06-25 | 基于 QSearch 全量因子研究*
*更多详情见 `comprehensive/` 目录下 16 篇分析文档*
