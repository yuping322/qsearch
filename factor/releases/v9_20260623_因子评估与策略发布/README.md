# v9 因子评估与策略发布

> 因子池: CSI500 (46 因子, 1321 交易日 × 497 股票)
> 生成: 2026-06-23 12:28
> 框架: analysis_v2.evaluation.Evaluator (QualityGate + FactorScorer + IC_IR)

## 目录结构

```
releases/v9_20260623_因子评估与策略发布/
├── README.md
├── comprehensive_analysis.json           # 综合分析
├── factor_ranking.csv                    # 因子评分排名
├── best_strategy.json                    # 最优策略
├── strategy_performance.csv              # 策略绩效表
├── csv/
│   ├── factor_ranking_raw.csv
│   └── strategy_performance_raw.csv
├── factors/
│   ├── top_factors.json
│   ├── all_46_factors.json
│   └── clusters.json
├── strategies/
│   └── all_strategies.json
└── daily_data/
    ├── FACTOR_SIGNALS_CSI500.parquet     # 因子信号
    └── FACTOR_DAILY_RAW.csv              # 因子均值时序
