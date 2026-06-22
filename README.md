# QSearch — 量化因子研究与搜索平台

## 核心设计原则

1. **任何回测结果在没有 OOS 验证之前都视为随机噪声**
2. **K < 10 的组合直接标记为过拟合，不纳入分析**
3. **单一生产配置，版本化，无竞品** — `qsearch/production/config/portfolio_config.json`
4. **新因子上线必须经过 3 窗口 Walk-Forward OOS 验证**
5. **连续 3 个月 OOS 为负的因子自动下线**
6. **方法论错误比参数错误更致命** — 先验证假设，再调参数
7. **前视偏差是硬错误** — 任何回测必须使用 as-of 日期, 禁止用未来数据填充

## 弯路记录 (QuantGPT 教训)

| 弯路 | 教训 | 现在的防御 |
|------|------|-----------|
| Alpha Zoo 42 阶挖掘 → 0 个生产因子 | 纯 in-sample 高 Sharpe 在搜索算法下是必然结果 | OOS 门禁 + pipeline P6 验证 |
| K=3 幻象追逐 → +734% 超额 | K<10 是过拟合信号 | K≥10 硬保护 |
| 43 个互相竞争的最优配置 | 版本控制应由 git 完成 | 单一 `portfolio_config.json` |
| 21 个策略版本 (hybrid v1-10 + stable v0-11) | 方法论确定后所有变体可归一 | 一种因子加权方法 (OOS Sharpe) |
| Beta Rotation 9 个版本 → α=0 | 先做诊断再投入工程 | 诊断实验先行 |

## 架构快速索引

```
qsearch/
├── production/          ← 唯一生产入口
│   ├── pipeline.py      ← 周度选股 + OOS 门禁
│   └── config/
│       └── portfolio_config.json  ← 唯一配置 SSOT
├── core/                ← 共享语义层
├── engine/              ← 搜索/评估/验证
├── portfolio/           ← 组合构建 (Layer 7)
├── monitor/             ← 执行监控 (Layer 8)
├── governor/            ← 因子治理 (Phase 1-4)
├── pipeline/            ← 智能管线 (P0-P7)
└── strategy/ (废弃)     ← 遗留 shim, 已被各模块替代
```

详见 `docs/QSEARCH_ARCHITECTURE.md` 和 `CONTEXT.md`。
