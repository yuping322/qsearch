# 行业热度策略最终定位表

这页只做一件事：把行业热度 beta+alpha 和现有主线放到同一个坐标系里。

## 1. 当前定位

### Legacy baseline

- beta gate: `beta_mom5 + limit_hot`
- alpha: `low_turn_strong`
- 备选 alpha: `pullback_strong`
- 主持有期: D3

### Current research skeleton

- beta gate: `diffusion`
- alpha: `low_turn_strong`
- 备选 alpha: `pullback_strong`
- 主持有期: D3 / D5

## 2. 现成证据

- legacy baseline 的最强组合年均 `mean_excess` 约 `0.0219`
- legacy baseline 的最强组合年均 Sharpe 约 `3.80`
- legacy baseline 的最强组合最大回撤约 `-38.18%`
- legacy baseline 的最强组合年均容量约 `2.55` 亿元

## 3. 行业热度状态

- `diffusion`: mean_ind_excess `0.0131`, up_ratio `0.781`, limit_up `1.71`, dispersion `0.034`
- `climax`: mean_ind_excess `0.0042`, up_ratio `0.532`, limit_up `3.24`, dispersion `0.049`
- `ignition`: mean_ind_excess `0.0023`, up_ratio `0.365`, limit_up `0.68`, dispersion `0.042`
- `retreat`: mean_ind_excess `-0.0098`, up_ratio `0.340`, limit_up `0.89`, dispersion `0.041`

## 4. 因子层

- `low_turn_strong` / `ind_alpha_3d`: mean_rank_ic `0.0548`
- `pullback_strong` / `ind_alpha_3d`: mean_rank_ic `0.0256`
- `moneyflow_hold` / `ind_alpha_3d`: mean_rank_ic `-0.0523`
- `low_turn_strong_5d` / `ind_alpha_5d`: mean_rank_ic `0.0392`
- `pullback_strong_5d` / `ind_alpha_5d`: mean_rank_ic `0.0241`
- `moneyflow_hold_5d` / `ind_alpha_5d`: mean_rank_ic `-0.0400`

## 5. 和 E5c 的位置关系

- E5c 仍然是更成熟的主线候选
- 行业热度策略是更像“板块 beta + 板块内 alpha”的进攻型备选
- 当前没有证据支持它已经能稳定替代 E5c
- 也没有证据支持它是纯噪声
- 现有 proxy 对照显示，两条线收益曲线不像同一条，但压力期重叠仍偏高，所以更适合做“旁路进攻入口”，不是完全分散的对冲器

## 6. 和涨停/LHB 的位置关系

- 它比涨停/LHB 更有容量潜力
- 它不是靠少数事件票，而是靠板块扩散
- 但它的窗口感和回撤集中度仍然存在

## 7. 继续 or 停止

### 继续的条件
- `diffusion` 明显优于 `retreat`
- `low_turn_strong` 继续保持正向
- 弱年份的回撤能再压一点
- 容量能比事件票更稳地放大

### 停止的条件
- `retreat` 仍然大面积进场
- `low_turn_strong` 在更多年份失效
- 回撤和 E5c 的重叠继续很高，且无法降低

## 8. 当前结论

这条线已经可以作为正式候选保留，但它的身份是“进攻型备选”，不是主仓核心。

补一句更直白的话：

- 它不是能稳定压住所有行情的万能策略
- 但它确实比涨停 / LHB 更有容量想象
- 现阶段最合理的用法，是把它固定成一个 `diffusion` gate + `low_turn_strong / pullback_strong` 的二级进攻入口
