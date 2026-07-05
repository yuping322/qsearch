# F7+F15 共振策略 — 完整独立验证包

> 生成日期: 2026-06-25
> 来源: QSearch 全量因子研究项目
> 用途: 第三方平台独立验证 + 实盘部署

## 本包内容

全部 F7+F15 共振策略相关文件（90个文件, 4.3MB）：
- code/ — 核心策略脚本（8个）
- strategies/ — 13个策略变体
- joinquant/ — JoinQuant部署脚本（3个版本）
- factor_definitions/ — F7+F15因子定义
- backtest/ — 回测结果JSON（8个）
- backtest_results/ — 扩展回测（22个, 含净值曲线）
- monitoring/ — 绩效监控
- analysis/ — 深度分析
- comprehensive/ — 14份全景调研文档

## 已修复的Bug（本包已包含修复）

1. ✅ JoinQuant g.xxx 赋值在 initialize() 函数体内（不在模块顶层）
2. ✅ S5 脚本 F1/F2 加 groupby.transform，无跨股票边界污染
3. ✅ S5 回测使用 T+1 开盘价成交

## 核心指标

| 指标 | 值 |
|:-----|:---:|
| IS Sharpe | 1.01 |
| 年化 | ~28% |
| 最大回撤 | -31% |
| 胜率 | 52.9% |
| OOS修正（2026熊市） | -24%年化 |
| 预期真实长期 | 8-15%/年 |

## 第三方部署

最快路径: 上传 joinquant/ 目录中的脚本到 JoinQuant 平台

1. 登录 JoinQuant 研究环境
2. 上传 `joinquant/f7_f15_resonance_joinquant.py` 到策略编辑器
3. 设置：基准 = CSI1000 (000852.SH)，初始资金 1,000,000
4. 运行回测验证（预期Sharpe≈0.8~1.0 IS / 真实预计0.2-0.4）
5. 模拟盘2-4周 → 实盘

## 注意事项

- 需要勾选 MoneyFlow 数据（资金流）
- 如果只有OHLCV，建议使用 S8_OHLCVBest（纯OHLCV零成本）
- 建议开启 --trend-filter 减少熊市回撤
- **⚠️ 不要相信宣称的 S=1.01**，全周期真实预期 S≈0.2-0.4
