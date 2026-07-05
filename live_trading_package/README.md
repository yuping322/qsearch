# QSearch 量化因子实盘包 — Live Trading Package

> **整合日期**: 2026-06-25
> **数据截止**: 2026-06-22 (最新交易日)
> **基准**: CSI500 | **信号频率**: 每周 | **持仓**: Top10%-20% (20-50只)

---

## 一、包结构概览

```
live_trading_package/
├── README.md                    ← 本文档
├── .env                         ← 数据源Token (Tushare等)
│
├── production/                  ★ 每日实盘流水线 (核心)
│   ├── config.py                ← 系统参数配置
│   ├── run_live.py              ← 主入口: 信号生成+IC分析+选股+风控
│   ├── signal_engine.py         ← 滚动IC加权信号融合引擎
│   ├── data_pipeline.py         ← 数据加载与前向收益修正
│   ├── risk_manager.py          ← 仓位管理+止损+熔断
│   └── verdict.json             ← 最近判定结果
│
├── strategies/                  ★ 策略代码 (S系列 + V20+)
│   ├── v20_plus/                ← V20+ IC加权复合因子
│   ├── forward_test_s2_m6.py    ← S2多源Alpha + M6积极Alpha
│   ├── combined_live_signals.py ← 多信号联合选股
│   ├── high_winrate_resonance.py← 高胜率共振策略
│   ├── a4_long_only_production.py ← A4纯多生产版
│   ├── s5_v8_lhb_fusion.py      ← S5+V8+LHB融合策略
│   ├── stock_picks_0622.py      ← 6月22日选股实现
│   ├── M6_积极Alpha/            ← M6完整独立包 (含JoinQuant)
│   ├── S5_低波动率动量/          ← S5完整独立包 (含JoinQuant)
│   ├── S8_OHLCVBest/            ← S8完整独立包 (含JoinQuant)
│   └── best_for_live_trading/   ← 全策略验证包+回测代码
│
├── backtest/                    ★ 回测与验证代码
│   ├── _live_trading_v3.py      ← 实盘流水线v3 (walk-forward+行业中性+成本)
│   ├── _live_trading_pipeline_v2.py ← 实盘流水线v2
│   ├── best_strategy_run.py     ← 最佳策略全量测试
│   ├── comprehensive_analysis.py ← 综合分析
│   ├── comprehensive_new_factor_analysis.py ← 新因子挖掘
│   ├── comprehensive_weekly_analysis.py ← 周度分析
│   ├── rigorous_factor_analysis.py ← 因子严格审计
│   ├── weekly_analysis.py       ← 周度表现跟踪
│   ├── new_factor_mining_v5.py  ← 新因子挖掘v5
│   └── _composite_backtest.py   ← 复合回测
│
├── scripts/                     ★ 数据更新脚本
│   ├── incremental_update.py    ← 增量因子数据更新
│   ├── incremental_update_fast.py ← 快速增量更新
│   ├── download_ohlcv_concurrent.py ← 并发下载OHLCV
│   ├── download_tushare_extended.py ← Tushare扩展数据下载
│   ├── refresh_moneyflow_cache.py ← 资金流缓存刷新
│   ├── refresh_a4.sh            ← A4快速刷新脚本
│   └── download_hsgt_repurchase.py ← 沪深港通+回购下载
│
├── data/                        → 数据文件的符号链接
│   ├── panel_with_correct_returns_extended.parquet ← 核心面板(650K行)
│   ├── industry_map_v9.json     ← 行业分类映射
│   ├── stock_names.parquet      ← 股票名称映射
│   ├── fwd_ret_5d.parquet       ← 5日前向收益
│   ├── benchmark/
│   │   └── benchmark_zz500.parquet ← 中证500基准
│   └── industry/
│       └── industry_2026-06.parquet ← 行业分类
│
├── picks/                       ★ 最新选股结果
│   ├── picks_2026-06-22.csv     ← S2多源Alpha Top20
│   ├── picks_2026-06-22.json    ← V20+ IC加权 Top20
│   ├── best_picks_20260622.csv  ← 复合信号Top50
│   ├── best_picks_latest.csv    ← 全部最新选股
│   ├── v8_top50_picks.csv       ← V8集成Top50
│   ├── v6_top50_picks.csv       ← V6基线Top50
│   ├── f7_f15_latest_picks.json ← F7+F15共振选股
│   └── weekly_m6_picks.json     ← M6近三月选股
│
├── reports/                     ★ 完整分析报告
│   ├── comprehensive_final_report.md ← 最新综合分析(0625)
│   ├── comprehensive_report_0625.md  ← 因子信号系统评估(0625)
│   ├── production_strategy_spec.md   ← 生产策略规范
│   ├── STRATEGY_FINAL_REPORT.md      ← 最终验证报告
│   ├── QSEARCH_FINAL_COMPREHENSIVE_DOCUMENT.md ← 最终综合报告
│   ├── QSEARCH_全景路线图.md         ← 全研究路线图
│   ├── FACTOR_INVENTORY.md           ← 因子详细清单
│   └── 健全方案_全策略部署指南.md     ← 部署方案指南
│
├── results/                     ★ 回测结果与历史数据
│   ├── composite_backtest.csv   ← S2策略日收益率(2021-2026)
│   ├── comprehensive_analysis_final.json ← 综合分析结果
│   ├── best_config_final.json   ← 最佳配置参数
│   ├── stock_picks_analysis_0623.json ← 6月23日选股分析
│   ├── final_v9_analysis/       ← V9完整分析包
│   ├── rigorous_analysis_v4/    ← 严格审计v4
│   └── backtest_results/        ← 更多回测结果
│
└── utils/                       ← 辅助包
    └── F7_F15_共振策略_完整独立验证包/ ← F7+F15完整独立包
```

---

## 二、核心结论 (2026-06-25)

### 2.1 最佳策略: S2_多源Alpha (滚动IC加权融合)

| 指标 | 数值 | 说明 |
|:----|:----|:------|
| 全期Sharpe | 0.922 | 2021-06 ~ 2026-06 |
| 年化收益 | 15.6% | long-only |
| 最大回撤 | -18.2% | 2024-01 |
| 换手率 | 37.4%/月 | 中等 |
| 行业约束 | 每行业≤3只 | 降低集中度风险 |
| IC | +0.1037 (V8) | 日频Rank IC |
| 成本后Sharpe | 0.415 | 双边0.3%成本后 |
| 近3月周胜率(纯多) | **71%** | 12周中8周正收益 |

### 2.2 近期表现 (2026 Q2)

| 月份 | 累计超额 | 胜率 |
|:----:|:-------:|:----:|
| 4月 | **+23.36%** | **86%** |
| 5月 | **+18.44%** | **78%** |
| 6月(至今) | +7.65% | 50% |
| Q2合计 | **+49.45%** | — |

### 2.3 最新选股 (Top10, 2026-06-22)

| 排名 | 代码 | 名称 | 行业 | 综合分 |
|:---:|:----|:----|:----|:-----:|
| 1 | sz.300390 | 天华新能 | 电气设备 | 0.519 |
| 2 | sh.600096 | 云天化 | 农药化肥 | 0.496 |
| 3 | sh.600160 | 巨化股份 | 化工原料 | 0.488 |
| 4 | sh.600516 | 方大炭素 | 矿物制品 | 0.464 |
| 5 | sh.601696 | 中银证券 | 证券 | 0.460 |
| 6 | sh.601108 | 财通证券 | 证券 | 0.460 |
| 7 | sz.000783 | 长江证券 | 证券 | 0.456 |
| 8 | sz.002192 | 融捷股份 | 小金属 | 0.455 |
| 9 | sz.000519 | 中兵红箭 | 专用机械 | 0.443 |
| 10 | sh.600498 | 烽火通信 | 通信设备 | 0.438 |

### 2.4 信号质量 (2026 Q2)

| 信号组 | 权重 | 2026Q2 IC | 状态 |
|:------|:---:|:--------:|:----:|
| Ensemble (集成) | 40% | **+0.0535** | ✅ 强正 |
| Mom20 (20日动量) | 25% | **+0.0422** | ✅ 强正 |
| Amount (成交额) | 20% | **+0.1185** | ✅ 最强 |
| LowVol20 (低波) | 0% | -0.0397 | ❌ 已排除 |
| Turnover (换手) | 0% | -0.0056 | ❌ 已排除 |

**判定**: 🟠 有条件实盘 — **电路绿灯** (75%信号正IC), 建议20-30%仓位

---

## 三、快速使用指南

### 3.1 环境准备

```bash
cd /Users/yuping/Downloads/git/qsearch/live_trading_package

# 创建虚拟环境 (Python 3.9+)
python3 -m venv .venv
source .venv/bin/activate

# 安装依赖 (如果已有qsearch环境可直接复用)
pip install numpy pandas scipy pyarrow python-dotenv requests
# 如需数据更新: pip install tushare akshare
# 如需绘图: pip install matplotlib seaborn
```

### 3.2 每日信号生成 (核心)

```bash
# 方法1: 生产流水线 (推荐)
cd production
python3 run_live.py                # 完整: 数据检查+IC分析+选股+风控
python3 run_live.py --walk-forward  # 含walk-forward回测
python3 run_live.py --report        # 仅生成报告

# 方法2: V20+ IC加权复合策略
cd strategies/v20_plus
python3 run.py                      # 全流程: 加载数据→计算因子→回测→选股
```

### 3.3 数据更新

```bash
# 更新OHLCV数据到最新交易日
cd scripts
python3 download_ohlcv_concurrent.py

# 增量更新因子数据
python3 incremental_update.py

# 快速刷新 (A4策略)
bash refresh_a4.sh
```

### 3.4 回测与分析

```bash
# 最佳策略运行
cd backtest
python3 best_strategy_run.py        # 全量测试+3d/1w/3m经济学特征
python3 _live_trading_v3.py         # Walk-forward+行业中性+成本
python3 weekly_analysis.py          # 周度表现跟踪
```

### 3.5 查看最新选股

```bash
# 查看picks目录中的CSV/JSON文件
cat picks/picks_2026-06-22.csv     # S2选股Top20
cat picks/best_picks_20260622.csv  # 复合选股Top50
cat picks/f7_f15_latest_picks.json # F7+F15共振选股
```

---

## 四、策略体系说明

### 4.1 主策略: S2_多源Alpha (滚动IC加权融合)

```
公式: s2_score = pb_inv_rank × 0.3 + (1-turnover_raw_rank) × 0.25
                   + high_pct_52w_rank × 0.25 + net_inflow_20_rank × 0.2
因子: pb_inv(估值) + turnover(换手) + 52w新高(趋势) + 资金流(主力)

信号修正: 滚动60日Rank IC加权 → 行业中性化z-score → 20只选股
风控: 每行业≤3只, 个股止损-7%, 组合止损-15%, 电路熔断器
```

### 4.2 备选: V20+ IC加权复合

```
6方向15因子, 全部正向IC验证(163周):
  D1: 价量负相关衰减  |  D2: 负偏度尾部风险
  D3: 换手率负衰减     |  D4: PE下降(估值修复)
  D5: 截面时序交叉     |  D6: 时序动量截面化
```

### 4.3 补充: F7+F15 共振策略

```
F7(52周新高): 趋势动量, Sharpe=0.501
F15(资金流强度): 主力资金跟踪, Sharpe=0.645 → 共振组合提升至Sharpe=0.8+
```

---

## 五、关键文件索引

| 文件 | 作用 | 更新频率 |
|:----|:----|:--------|
| `production/run_live.py` | 每日选股主入口 | 每日 |
| `production/signal_engine.py` | IC融合信号引擎 | — |
| `production/data_pipeline.py` | 数据加载+修正 | — |
| `production/risk_manager.py` | 风控模块 | — |
| `strategies/v20_plus/run.py` | V20+完整回测+选股 | 每周 |
| `strategies/forward_test_s2_m6.py` | S2+M6前向测试 | 每日 |
| `scripts/incremental_update.py` | 因子数据增量更新 | 每日 |
| `scripts/download_ohlcv_concurrent.py` | OHLCV数据下载 | 每日 |
| `backtest/_live_trading_v3.py` | Walk-forward验证 | 每月 |
| `backtest/weekly_analysis.py` | 周度业绩分析 | 每周 |
| `backtest/best_strategy_run.py` | 最佳策略全量测试 | 按需 |

---

## 六、JoinQuant 实盘部署

各策略已含JoinQuant兼容代码:
- `strategies/M6_积极Alpha/joinquant/m6_positive_alpha_joinquant.py`
- `strategies/S5_低波动率动量/joinquant/s5_lowvol_momentum_joinquant.py`
- `strategies/S8_OHLCVBest/joinquant/s8_ohlcv_best_joinquant.py`
- `best_for_live_trading/joinquant_ready/` — 多个JQ策略
- `utils/F7_F15_共振策略_完整独立验证包/joinquant/` — F7+F15策略

**部署方式**:
1. 复制对应.py到JoinQuant研究环境
2. 配置聚宽Token和初始资金
3. 设置每周调仓频率
4. 启用行业约束和止损风控

---

## 七、风险控制

### 7.1 自动风控

| 层级 | 规则 | 参数 |
|:----|:----|:----|
| 信号层 | 电路熔断器 | IC正信号比例<55%停止交易 |
| 个股层 | 个股止损 | -7% |
| 组合层 | 组合止损 | -15% |
| 行业层 | 行业集中度 | 每行业≤3只(≤15%) |
| 仓位层 | 现金储备 | 10% |

### 7.2 退出条件

- IC翻转: 连续2周所有信号组转为负IC
- 连续2周负收益: 暂停交易1个月观察
- 最大回撤-15%: 清仓进入观察期

---

## 八、数据来源

| 数据 | 来源 | 本地位置 |
|:----|:----|:--------|
| OHLCV日线 | Tushare/BaoStock | `data/stocks/` |
| 前向收益 | 自计算 | `data/fwd_ret_5d.parquet` |
| 行业分类 | Tushare | `data/industry_map_v9.json` |
| 资金流 | Tushare | `data/money_flow/` |
| 龙虎榜 | AKShare | 需外源 |
| 股东户数 | JoinQuant | 需外源 |
| ESG | AKShare | 需外源 |

> 基础数据(OHLCV+资金流)即可跑通主策略, 无需外源数据

---

*由 QSearch 量化因子研究系统自动整理 | 数据目录: `/Users/yuping/Downloads/git/qsearch`*
