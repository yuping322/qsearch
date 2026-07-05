# QSearch JoinQuant 策略集

可直接部署到聚宽 (JoinQuant) 平台的 10 个量化策略。覆盖单因子、多因子融合、LHB事件驱动、跨算子复合等方向。

| # | 文件 | 方向 | Sharpe | 行数 | 简介 |
|---|------|------|--------|------|------|
| 1 | `f7_f15_resonance.py` | F7+F15 共振 + LHB | ~0.83 | 531 | **旗舰策略** — CSI1000, F7动量+F15资金流共振 + 龙虎榜增强，含完整风控 |
| 2 | `rolling_ic_fusion_v4.py` | IC加权融合 | 0.760* | 82 | **综合Alpha最优** — F7+F15+F3 固定权重(基于v4-best平均IC), *原版滚动IC Sharpe |
| 3 | `fusion_s5_v8_lhb.py` | 三层融合 | **0.647** | 741 | S5核心+v8增强+LHB事件三层融合，含完整风控体系 |
| 4 | `s5_lowvol_momentum.py` | 低波动动量增强 | **0.787** | 184 | **S5增强版** — 52周新高+低波动+动量+VWAP偏离+可选资金流，含止损 |
| 5 | `s4_ohlcv.py` | 纯OHLCV最优 | **0.522** | 74 | **零数据成本** — 52周新高+AntiBeta+VWAP偏离+60/20日低波动, 每月调仓 |
| 6 | `f15_moneyflow.py` | F15 资金流强度 | 0.393 | 66 | 大单买入强度单因子，需聚宽资金流数据权限 |
| 7 | `f7_52w_high.py` | F7 52周新高 | 0.379 | 64 | 动量突破单因子，纯OHLCV，零数据成本 |
| 8 | `m6_positive_alpha.py` | M6 积极Alpha | 0.237 | 85 | 多因子积极Alpha，偏高换手，2026年需调整因子权重 |
| 9 | `v8_s2_multi_alpha.py` | V8/S2多源Alpha | **1.954/0.836** | 85 | **全项目最高Sharpe** — 4因子IC加权: pb_inv+换手负+新高+资金流 |
| 10 | `v20_alpha_system.py` | V20+ Alpha系统 | **0.823** | 233 | 6方向15因子IC加权复合, 行业分散约束, 净Sharpe=0.823 |

## 使用方式

1. 登录 [JoinQuant](https://www.joinquant.com) 研究环境
2. 创建策略，将对应 .py 文件内容复制到策略编辑器中
3. 设置回测参数（初始资金、滑点、频率）
4. 部分策略需聚宽高级数据权限 `from jqdata import get_money_flow`

## 策略选择建议

| 需求 | 推荐 |
|------|------|
| 追求综合最高Alpha | `rolling_ic_fusion_v4.py` (S=0.760*, 固定权重简化) |
| 追求稳定实盘 | `f7_f15_resonance.py` (多版本验证, 含完整风控) |
| 追求零数据成本 | `s4_ohlcv.py` (S=0.522) 或 `f7_52w_high.py` |
| 追求低换手防御 | `s5_lowvol_momentum.py` (S=0.787, 5日调仓) |
| 追求最高Sharpe | `v8_s2_multi_alpha.py` (S=1.954/0.836, 需资金流+PB数据) |
| 追求因子多样性 | `v20_alpha_system.py` (S=0.823, 6方向15因子, 行业分散) |

## 来源说明

| 策略 | 来源 |
|------|------|
| `f7_f15_resonance.py` | `F7_F15_共振策略_实盘验证包/joinquant/` 531行全功能版 |
| `rolling_ic_fusion_v4.py` | 新增，依据 `rolling_ic_fusion_v4_best/` 最优参数编写(固定权重版本) |
| `fusion_s5_v8_lhb.py` | `fusion_S5_v8_lhb/joinquant_ready.py` 741行完整版 |
| `s5_lowvol_momentum.py` | `best_for_live_trading/joinquant_ready/s5_joinquant.py` 增强版替换原弱版 |
| `s4_ohlcv.py` | `best_for_live_trading/joinquant_ready/s4_ohlcv_joinquant.py` 新增 |
| `f15_moneyflow.py` | 新增，依据因子分析单因子最优参数 |
| `f7_52w_high.py` | 新增，依据因子分析单因子最优参数 |
| `m6_positive_alpha.py` | `M6_积极Alpha/joinquant/` 标准JQ版本 |
| `v8_s2_multi_alpha.py` | 新增，基于 `rolling_ic_fusion_v4_best/` + `v8_fusion_corrected` 最优参数 |
| `v20_alpha_system.py` | 新增，基于 `v20_plus_standalone/` 6方向15因子系统 |

## 策略对照：三条推荐路线

| 路线 | 对应文件 | Sharpe | 说明 |
|------|---------|:------:|------|
| A: V8多源Alpha + rolling_ic_fusion_v4 | `v8_s2_multi_alpha.py` + `rolling_ic_fusion_v4.py` | 1.954/0.760 | 最高Sharpe双引擎 |
| B: S2多源Alpha | `v8_s2_multi_alpha.py` | 0.836(test) | 严格OOS验证通过 |
| C: S4/S8纯OHLCV | `s4_ohlcv.py` | 0.522 | 零数据成本底仓 |

## 排除确认

以下已逐项验证，非重复或非高价值方向：

- **S8 OHLCV** — 被 `s4_ohlcv.py` (S=0.522 vs 0.223) 取代
- **原S5低版** — 被增强版 (S=0.787 vs 0.044) 取代
- **fusion_S5_v8_lhb_v3_ICfilter** — 与 base 版 JQ 脚本完全一致 (diff 无差异)
- **衍生品方向因子** — IC=0.02 且 2026 已转负，无效
- **derivatives_lowvol_v11** — 全因子 Sharpe=-0.20，无 JQ 脚本
- **ic_weighted_fusion** — 无策略代码，仅结果目录
- **rolling_ic_fusion v1/v2/v3/v3p/v5** — 全部被 v4_best 超越
- **F7+F15 变体 (LHB/live/第三方/完整包)** — 全部被 531行全功能版覆盖
