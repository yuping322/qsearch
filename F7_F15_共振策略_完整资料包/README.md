# F7 + F15 共振策略 — 完整资料包

> 生成: 2026-06-25 | 数据源: QSearch 全仓库汇总
> 用途: 第三方平台（JoinQuant/BigQuant/RiceQuant）独立验证 + 实盘

---

## 资料包结构

```
F7_F15_共振策略_完整资料包/
├── README.md                   ← 本文件
│
├── code/                       ← 23个独立策略代码脚本（核心）
│   ├── f7_f15_enhanced_v2.py   ← v2 增强版
│   ├── f7_f15_v3_regime.py     ← v3 市场状态感知
│   ├── f7_f15_v4_lowbeta.py    ← v4 低Beta优化
│   ├── f7_f15_v5_hedge.py      ← v5 对冲版
│   ├── f7_f15_v6_hedge.py      ← v6 对冲版迭代
│   ├── f7_f15_v7_hedge_enhanced.py  ← v7 对冲增强
│   ├── f7_f15_v8_improved.py   ← v8 最终优化版
│   ├── fusion_v4_pure_f7.py    ← Rolling IC v4 纯F7版
│   ├── high_winrate_resonance.py     ← 高胜率共振
│   ├── high_winrate_concentrated.py  ← 高胜率集中
│   ├── xtreme_winrate.py             ← 极端胜率
│   ├── multi_signal_resonance.py     ← 多信号共振
│   ├── extreme_resonance_concentrated.py  ← 极端共振集中
│   ├── zscore_threshold_resonance.py ← Z-score 阈值共振
│   ├── resonance_daily_picks.py      ← 每日选股
│   ├── track_resonance_performance.py← 表现追踪
│   ├── f7_f15_monitor.py             ← 监控脚本
│   ├── 极值信号_每日选股.py           ← 极值信号每日选股
│   ├── 极值信号_集中持仓_回测.py       ← 极值信号集中回测
│   ├── 高胜率择时_每日选股.py         ← 高胜率择时选股
│   └── ... (共23个脚本)
│
├── strategies/                 ← 附加策略副本（来自live_trading_package）
├── strategies/combined/        ← 组合策略回测
│
├── joinquant/                  ← JoinQuant 就绪脚本
│   ├── f7_f15_resonance_joinquant.py          ← 基础版
│   └── (完整版见 existing_packages/F7_F15_共振策略_第三方验证包/joinquant/)
│
├── monitor/                    ← 实时监控脚本 + 回测结果
│   ├── monitor.py
│   ├── config.json
│   ├── output/                ← 3个月回测, 每日选股, 绩效报告
│   └── scripts/               ← 每日运行/回测shell脚本
│
├── factor_definitions/         ← F7(52周新高) + F15(资金流强度) 因子定义
│   ├── F7_high_pct_52w.json       ← v1定义
│   ├── F7_high_pct_52w_v2.json    ← v2定义
│   ├── F15_mf_vol_ratio.json      ← v1定义
│   └── F15_mf_vol_ratio_v2.json   ← v2定义
│
├── backtest_results/           ← 3个月回测结果
├── data/                       ← 监控数据/每日选股
├── analysis/                   ← 分析脚本（占位）
├── reports/                    ← 第三方报告 + 监控报告
│
├── comprehensive/              ← 全局性调研文档（11大分支全覆盖）
│   ├── QSEARCH_全量策略大全_脑图路线图.md   ← 完整路线图
│   ├── QSEARCH_全历史路线大全.md           ← 全历史调研
│   ├── 健全方案_全策略部署指南.md           ← 部署方案
│   ├── FACTOR_INVENTORY.md                ← 因子清单
│   └── ... (共10份全景文档)
│
├── existing_packages/          ← 原 F7_F15 完整打包
│   ├── F7_F15_共振策略_实盘验证包/
│   └── F7_F15_共振策略_第三方验证包/
│
├── verification_package/       ← live_trading_package 内嵌的完整独立验证包
│
└── live_trading_package/       ← live_trading_package 的 F7+F15 切片
```

---

## 策略版本演进

| 版本 | 文件名 | 核心改进 | 依赖数据 |
|:----:|:-------|:---------|:---------|
| v1 | (monitor版) | F7+F15双因子等权 | OHLCV+MF |
| v2 | f7_f15_enhanced_v2.py | 参数优化+选股阈值 | OHLCV+MF |
| v3 | f7_f15_v3_regime.py | 市场状态感知(牛熊切换) | OHLCV+MF |
| v4 | f7_f15_v4_lowbeta.py | 低Beta优化, 减回撤 | OHLCV+MF |
| v5 | f7_f15_v5_hedge.py | IF对冲版 | OHLCV+MF+期货 |
| v6 | f7_f15_v6_hedge.py | 对冲参数调优 | OHLCV+MF+期货 |
| v7 | f7_f15_v7_hedge_enhanced.py | 对冲增强+动态敞口 | OHLCV+MF+期货 |
| v8 | f7_f15_v8_improved.py | **最终版**: 全部优化集成 | OHLCV+MF |

## 核心因子

| 因子 | ID | 方向 | IS Sharpe | 逻辑 |
|:----|:---|:----|:--------:|:-----|
| **F15** 资金流强度 | mf_vol_ratio | 看多 | 0.645 | 大单净买入量/成交量 |
| **F7** 52周新高 | high_pct_52w | 看多 | 0.501 | 现价/过去252日最高价 |

## 第三方验证指南

1. 前往 JoinQuant/BigQuant/RiceQuant 平台
2. 导入 `joinquant/f7_f15_resonance_joinquant.py`
3. 设置: 每日轮动, Top10-20%选股, 持有5天
4. 使用 **T+1开盘价买入, T+5开盘价卖出**
5. 添加 MA200 趋势过滤（仅在 CSI1000 > MA200 时交易）
6. 比较结果与 `monitor/output/report.md` 中的 IS 数据

## 关键发现

- IS Sharpe = 1.01, 年化 ~28%, 但 **2026熊市年化 -24%**
- 加入 **MA200趋势过滤** 后估计可提升至年化 15-22%, MDD -15~-18%
- 需要 **MoneyFlow 资金流数据** (~¥50/月 Tushare Pro)
- **不承诺实盘 Sharpe > 0.5**, 所有数字为纸面估计

---

## 原始位置索引

本包里所有文件来自以下原始位置（非破坏性拷贝）：

| 源位置 | 本包位置 |
|:-------|:---------|
| `strategies/*.py` (23个F7+F15脚本) | `code/` |
| `best_for_live_trading/f7_f15_monitor/` | `monitor/` |
| `best_for_live_trading/joinquant_ready/` | `joinquant/` |
| `live_trading_package/utils/F7_F15_共振策略_完整独立验证包/` | `verification_package/` |
| `factor/releases/*/factors/F7_*,F15_*` | `factor_definitions/` |
| `output/f7_f15_monitor_report.md` | `reports/` |
| `F7_F15_共振策略_实盘验证包/` | `existing_packages/` |
| `F7_F15_共振策略_第三方验证包/` | `existing_packages/` |
| 根目录10份全景MD文档 | `comprehensive/` |
