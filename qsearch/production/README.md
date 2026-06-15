# QuantGPT 生产管线适配层

将 QuantGPT 的生产管线能力融入 qsearch 生态的薄适配层。

## 设计原则

- **零侵入**：不修改 qsearch 任何核心模块
- **全部复用**：核心能力全部委托给 qsearch 已有模块
- **薄适配**：胶水代码仅在此目录内，总量约 300 行

## 使用方法

```bash
# 查看状态
cd /Users/fengzhi/Downloads/git2/qsearch
python3 -m qsearch.cli prod status

# 确认因子迁移
python3 -m qsearch.cli prod init

# 周度选股 (每周五收盘后)
python3 -m qsearch.cli prod weekly

# 月度权重优化 (每月1号)
python3 -m qsearch.cli prod monthly

# 每日监控 (每个交易日收盘后)
python3 -m qsearch.cli prod daily

# 因子衰减检查
python3 -m qsearch.cli prod decay

# 样本外验证
python3 -m qsearch.cli prod oos
```

## 模块对应关系

| 子命令 | 原 QuantGPT 模块 | 复用的 qsearch 能力 |
|--------|-----------------|-------------------|
| `init` | factor_refinery.py | migrate_quantgpt_factors.py + Governor ingestion |
| `weekly` | weekly_picker.py | EndToEndRoutine.run_weekly + PortfolioBuilder |
| `monthly` | rolling_train.py | EndToEndRoutine.run_monthly + AdaptiveEnsemble |
| `daily` | monitor_dashboard.py | DailyOrchestrator.run_daily_close |
| `decay` | monitor_dashboard.py --check-decay | DecayMonitor.run_check |
| `oos` | oos_validate.py | hybrid._purged_cv.purged_walk_forward_cv |
| `status` | run_all.sh status | pipeline_status() 新写薄函数 |

## 目录结构

```
qsearch/production/
├── __init__.py           # 包定义
├── cli.py                # CLI 入口 (argparse)
├── pipeline.py           # 编排逻辑 (委托给 qsearch 已有能力)
├── README.md             # 本文件
├── config/               # QuantGPT 原始配置（只读参考）
│   ├── core_factors.json       # 22个精选因子
│   └── portfolio_config.json   # 权重与风控参数
```

## 数据输出

```
output/                   # qsearch 标准输出目录
production_data/          # 管线运行时数据
├── current_holdings.json # 当前持仓
├── oos_report.json       # OOS 报告
├── trade_log.json        # 交易日志
├── monitor/latest_report.json  # 最新监控
├── picks/                # 选股记录
└── orders/               # 交易指令
```
