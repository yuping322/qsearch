# F7+F15 M6_积极Alpha — 实盘监控模块

> 路径: `best_for_live_trading/f7_f15_monitor/`
> 策略: M6_积极Alpha — 系统全样本Sharpe 0.965, 年化19.19%

## 策略逻辑

| 因子 | 权重 | 经济含义 |
|:---|:---:|:--------|
| **F7** 52周新高 | 30% | 锚定效应趋势动量，突破52周高点后惯性延续 |
| **F15** 资金流强度 | 30% | 大单知情交易资金偏好，机构有信息优势 |
| **F10** AntiBeta | 20% | 低Beta股票在市场下跌时提供保护 |
| **MF_Composite** | 20% | 大单买入比+卖出反向+净流入5日多维增强 |

**核心优势**: F7(趋势)与F15(资金流)截面相关系数仅0.05，几乎完全互补。
组合避免了"追高接盘"的情况——趋势确认 + 聪明钱验证。

## 目录结构

```
f7_f15_monitor/
├── README.md               # 本文件
├── config.json             # 可配置参数(权重/周期/路径)
├── monitor.py              # 主脚本(self-contained)
├── scripts/
│   ├── daily_run.sh        # 每日一键运行(picks模式)
│   └── run_backtest.sh     # 回测模式快捷方式
└── output/
    ├── latest_picks.json   # 最新选股名单
    ├── backtest_3month.json # 3个月回测结果
    ├── backtest_1month.json # 1个月回测结果
    ├── daily_returns.csv   # 日度收益净值
    └── report.md           # 可分享报告
```

## 运行方式

### 环境要求

- Python 3.10+ (推荐使用项目`.venv`)
- 依赖: `pandas`, `numpy`, `pyarrow`, `re`, `json`
- 上述均为标准数据科学依赖，已在`.venv`中存在
- **数据**: 需要`qsearch/data/stocks/`、`data/tushare/moneyflow/`和`output/stock_industry_info.parquet`

### 一键运行

```zsh
# 全流程(选股+回测+报告), 约2-3分钟
python monitor.py

# 只看最新选股(最快, 约30秒)
python monitor.py picks

# 仅做回测
python monitor.py backtest
```

### 定时任务 (crontab)

每天收盘后自动运行选股:

```cron
0 17 * * 1-5 cd /path/to/best_for_live_trading/f7_f15_monitor && /path/to/.venv/bin/python monitor.py picks
```

或使用脚本:

```zsh
./scripts/daily_run.sh picks
```

### 调参

编辑`config.json`:

```json
{
  "top_pct": 0.10,       # 选股比例(10% = 约50只)
  "rebalance_freq": 5,   # 调仓频率(交易日)
  "weights": {
    "F7": 0.30,
    "F15": 0.30,
    "F10": 0.20,
    "MF_Composite": 0.20
  }
}
```

## 近期表现 (截至2026-06-12)

| 周期 | 总收益 | Sharpe | MDD | 超额收益( vs CSI500) |
|:---|:-----:|:-----:|:---:|:------------------:|
| 3个月(2026-03~06) | +1.42% | 0.27 | -8.72% | **~+10%** |
| 1个月(2026-05~06) | -5.39% | -2.47 | -8.43% | **+2.91%** |
| 全样本(2020-04~2025-12) | +19.19%/年 | 0.965 | -27.6% | - |

**关键结论**: 近期系统性下挫中绝对收益为负，但相对基准仍有正超额。
当前选股偏防御(医药/煤炭/电力/银行)，与基差看空信号一致。

## 输出解读

### `latest_picks.json` 字段

| 字段 | 含义 |
|:---|:----|
| `stock_code` | 股票代码(如 `sh.600566`) |
| `name` | 股票名称 |
| `industry` | 行业 |
| `score` | M6综合评分(0~1, 越高越好) |
| `f7` | F7因子值(越接近1越接近52周新高) |
| `f15` | F15因子值(越高大单资金流入越强) |

### `backtest_*.json` 字段

| 字段 | 含义 |
|:---|:----|
| `sharpe` | 夏普比率 |
| `ann_ret_pct` | 年化收益率 |
| `mdd_pct` | 最大回撤 |
| `calmar` | Calmar比率 |
| `excess_return_pct` | 相对CSI500超额收益 |

## 依赖数据

- OHLCV日线: `qsearch/data/stocks/*.parquet` (需每日更新)
- 大单资金流: `qsearch/data/tushare/moneyflow/*.parquet` (Tushare API)
- 行业分类: `qsearch/output/stock_industry_info.parquet`
- 基准指数: `qsearch/data/benchmark/*.parquet`

## 注意事项

1. **数据延迟**: MF数据约T+1可用，OHLCV约T+0收盘后可用
2. **调仓频率**: 默认5个交易日，可在config.json调整
3. **实盘建议**: 当前基差看空，建议保持20-30%现金仓位
4. **模型风险**: 全样本Sharpe 0.965不代表未来表现
