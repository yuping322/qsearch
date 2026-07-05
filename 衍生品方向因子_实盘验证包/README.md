# V9衍生品方向因子 — 实盘验证包 v2.0

## 概述

基于 **V9衍生品方向因子** 的 CSI500 选股策略。
核心逻辑：使用 IF基差、50ETF期权PCR、QVIX等跨资产信号的**条件Beta**，对纯因子进行方向性增强，
然后通过**行业中性化**提取选股信号，输出Top 30%股票。

**最新分析日期**: 2026-06-25
**数据范围**: 2021-01-04 ~ 2026-06-22 (1322交易日, 497只CSI500成分股)

## 核心结论

| 信号 | Avg IC | IR | IC>0率 | 评估 |
|------|--------|----|--------|------|
| mega_ensemble (翻转后) | **0.053** | 0.305 | 60.6% | 最佳，但微弱 |
| ensemble_stock (翻转后) | 0.022 | 0.148 | 57.8% | 接近噪声 |
| ens_ind_demean (翻转后) | 0.017 | 0.190 | 58.6% | 接近噪声 |

**2026年IC已转负，因子失效迹象明显。建议仅用10-20%测试仓位。**

## 目录结构

```
衍生品方向因子_实盘验证包/
├── README.md                    ← 本文件
├── docs/
│   └── comprehensive_report.md  ← 完整分析报告 (修正版 v2.0)
├── code/
│   ├── run_analysis.py          ← 全量回测分析
│   ├── daily_stock_picks_v9.py  ← 每日选股主程序
│   └── requirements.txt
├── scripts/
│   ├── batch_download_data.py   ← 数据下载 (需Tushare token)
│   ├── mine_cross_asset_v9.py   ← V9因子挖掘引擎
│   ├── mine_cross_asset_v9_run.py ← V9因子运行脚本
│   ├── fix_v9_panel.py          ← 面板fwd_ret修复
│   └── update_all.py            ← 全流程一键更新
├── results/
│   ├── latest_selection.csv     ← 最新选股 (ens_ind_demean)
│   ├── latest_selection_0622.csv
│   └── selection_log.csv        ← 历史选股日志
├── output/
│   └── analysis_results.json    ← 可机读分析结果
└── archive_old/
    ├── comprehensive_analysis.py
    └── scheme_comparison.py
```

## 快速开始

### 依赖
```bash
pip install numpy pandas scipy pyarrow
```
(或使用 qsearch 项目的 .venv)

### 运行全量分析
```bash
python code/run_analysis.py              # 全量分析
python code/run_analysis.py --save       # 保存结果到JSON
python code/run_analysis.py --quick      # 仅最新选股
```

### 每日选股
```bash
# 行业中性化选股 (默认)
python code/daily_stock_picks_v9.py

# 使用mega_ensemble信号 (IC最佳: 0.053)
python code/daily_stock_picks_v9.py --signal mega_ensemble

# 指定日期
python code/daily_stock_picks_v9.py --date 2026-06-22
```

### 一键更新
```bash
python scripts/update_all.py            # 全量分析+选股
python scripts/update_all.py --quick    # 仅选股
```

### 下载新数据 (需Tushare token)
```bash
TUSHARE_TOKEN=your_token python scripts/batch_download_data.py --max-stocks 100
```

## 最新选股 (2026-06-22)

### ens_ind_demean (行业中性化) Top 5
  | # | 代码 | 行业 | 信号 |
  |---|------|------|------|
  | 1 | sz.300390 | 电气设备 | 2.64 |
  | 2 | sz.000155 | 新型电力 | 2.17 |
  | 3 | sz.000519 | 专用机械 | 2.09 |
  | 4 | sh.600498 | 通信设备 | 2.07 |
  | 5 | sh.601991 | 火力发电 | 2.07 |


### 选中股票近期表现
| 周期 | 回报 |
|------|------|
| 近1日 | +2.76% |
| 近3日 | +1.41% |
| 近5日 | +4.23% |
| 近20日 | +2.01% |

## 信号对比

### ens_ind_demean (行业中性化)
- **IC**: 0.017 (全周期)
- **风格**: 高动量+高换手率+高量价相关性
- **Top 10**: 天华新能、川能动力、中兵红箭等
- **行业**: 分布均衡 (电气设备/证券/半导体各~5%)

### mega_ensemble (推荐)
- **IC**: **0.053** (全周期, 3x优于ens_ind_demean)
- **风格**: 低动量+低换手率 (反趋势/价值倾向)
- **Top10**: 达安基因、飞马国际、欧普照明等
- **行业**: 略偏电气设备(8.7%)

## 逐年IC (ensemble_stock, 翻转后)

| 年份 | IC | IR | IC>0率 | 趋势 |
|------|-------|----|--------|------|
| 2021 | 0.027 | 0.177 | - | ✅ |
| 2022 | 0.039 | 0.309 | - | ✅ |
| 2023 | 0.021 | 0.159 | - | ⚠️ |
| 2024 | -0.001 | -0.005 | - | ❌ 失效 |
| 2025 | 0.039 | 0.284 | - | ✅ 恢复 |
| 2026 | -0.007 | -0.051 | - | ❌ 再失效 |

## 因子框架 (4层)

1. **纯因子层** (8个): strev1/strev5/mom20/lowvol20/turnover/amount/vpretcorr20/closema20
2. **条件Beta层** (24个): 纯因子 × (if_basis / qvix_300 / pcr_50etf)
3. **Ensemble融合** (4个): v9_ensemble_stock/ca/all + v9_mega_ensemble
4. **行业中性化** (1个): ens_ind_demean

## 跨资产数据源
| 数据 | 来源 | 含义 |
|------|------|------|
| if_basis | 万得IF基差 | 期货升贴水 |
| qvix_300 | 中证指数 | 隐含波动率 |
| pcr_50etf | 万得PCR | 看跌/看涨比 |

## 风险警示
1. **因子已衰减**: 2026年IC转负(-0.007)
2. **超额为零**: ETF Overlay年化超额0.0%, IR=0.00
3. **风格Beta风险**: 选股偏动量/换手率，非纯Alpha
4. **不建议当前环境直接实盘**

---

*衍生品方向因子_实盘验证包 v2.0 (修正版) | 修正日期: 2026-06-25*
