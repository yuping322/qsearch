# 行业热度 beta+alpha 证据矩阵

这页只做一件事：把“这条线是否可信”拆成可核对的证据项，避免只靠感觉下结论。

## 1. 结论先行

当前判断：

- **可信**
- **但只可信为窗口型进攻策略**
- **不可信为全天候主仓策略**

## 2. 证据矩阵

### A. 行业 beta gate 是否成立

要求：

- 先找热板块
- 再用行业状态做门控

证据：

- `docs/industry_heat_final_positioning.md`
- `docs/industry_heat_final_decision.md`
- `docs/industry_heat_truthfulness_memo.md`

判断：

- **已支持**
- `diffusion` 明显优于 `retreat`
- 这说明热板块不是假信号

### B. 板块内 alpha 是否成立

要求：

- 只在热行业里选股
- D3 / D5 行业内超额为正

证据：

- `docs/industry_heat_final_positioning.md`
- `docs/industry_heat_final_decision.md`
- `docs/industry_heat_requirements_to_evidence.md`

判断：

- **已支持**
- `low_turn_strong` 和 `pullback_strong` 都是正向的
- `low_turn_strong` 是当前最干净的主 alpha 候选

### C. 这是不是只是 beta 包装

要求：

- 行业选对和行业内选对要分开
- 不能把 beta 误当 alpha

证据：

- `docs/industry_heat_requirements_to_evidence.md`
- `docs/industry_heat_truthfulness_memo.md`

判断：

- **部分支持**
- gate 和 alpha 已经分层
- 但执行级证据还不够完整

### D. 容量是否优于事件票

要求：

- 比涨停 / LHB 更有容量想象

证据：

- `docs/industry_heat_strategy_compare_card.md`
- `docs/industry_heat_final_positioning.md`
- `docs/industry_heat_compromise_map.md`

判断：

- **已支持**
- 但仍是“更有容量可能”，不是无限容量

### E. 是否能和 E5c 互补

要求：

- 相关性不要太高
- 回撤不要高度重叠

证据：

- `docs/industry_heat_compromise_map.md`
- `docs/industry_heat_final_positioning.md`
- `docs/industry_heat_requirements_to_evidence.md`

判断：

- **方向性支持**
- 但互补性还不够强
- 更像旁路进攻入口，不像完全分散的对冲器

### F. 是否适合升主仓

要求：

- 弱年稳定
- 回撤更低
- 选股数更宽
- 与 E5c 的重叠更低

证据：

- `docs/industry_heat_final_decision.md`
- `docs/industry_heat_compromise_map.md`
- `docs/industry_heat_truthfulness_memo.md`

判断：

- **不支持**
- 这条线仍然是窗口型

## 3. 目前最稳的表达

最稳的说法不是“它能替代谁”，而是：

> 先判断哪个行业正在扩散，然后只在这些行业里做 alpha 选股。

对应到当前实现，就是：

- `diffusion` 做 beta gate
- `low_turn_strong` 做主 alpha
- `pullback_strong` 做备选 alpha
- `HSGT / moneyflow / margin_detail` 做确认和风控

## 4. 当前缺口

还缺的不是方向，而是更硬的执行级证据：

- T+1 真实执行确认
- 弱年收口
- 容量压测
- 与 E5c 的最终互补性终审

## 5. 最终判断

这条线已经够格进入“保留候选库”。

它的最佳身份是：

- 热板块里的进攻窗口
- 行业 beta gate + 行业内 alpha rank
- 不是主仓替代品

