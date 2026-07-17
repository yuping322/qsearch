# 行业热度 beta+alpha 收口决策表

这份表只做一件事: 把“热板块 + 行业内选股”这条线收成可以执行的版本, 不再继续扩因子。

## 1. 当前结论

这条线是可信的, 但它的定位是:

- 热板块里的进攻窗口
- 行业 beta gate + 行业内 alpha rank
- 窗口型策略, 不是全天候主仓

它不适合被定义为:

- 全市场稳定主仓
- E5c 的直接替代品
- 低回撤低共振的长期核心策略

## 2. 已验证且建议保留

### Beta gate

- `diffusion`

### 行业内 alpha

- `low_turn_strong`
- `pullback_strong`

### 持有周期

- D3 为主

### 核心市场状态

- `diffusion` 优于 `retreat`

## 3. 已确认不主推

- `moneyflow_hold` 做主因子
- `beta_mom5_gate` 做主攻 alpha
- 把 `THS` 提到第一主输入
- 继续无限扩因子池
- 把这条线包装成低回撤稳定主仓

## 4. 证据摘要

### 行业热度层

现有回测已经显示 `diffusion` 状态整体优于 `retreat`, 并且不是只靠单一年份贡献。

### 行业内 alpha 层

候选池里最稳定的 retained alpha 是:

- `low_turn_strong`
- `pullback_strong`

而 `moneyflow_hold` 和旧的 `beta_mom5_gate` 口径都不支持升主线。

### THS 层

当前本地缓存里的 THS 成分更偏全 A / 风格层, 不足以承担真正的题材扩散主验证, 因此只能放辅助位。

## 5. 还值得补的数据

只补三类确认层:

1. `HSGT`
2. `moneyflow`
3. `margin_detail`

它们的目标不是重写主逻辑, 而是看能不能:

- 降低弱年回撤
- 提高可承载容量
- 降低和 E5c 的回撤重叠

## 6. 下一步只做三件事

1. 弱年能不能通过 gate 降损
2. 容量能不能再抬一点
3. 和 E5c 的回撤重叠能不能继续压低

## 7. 当前最小可行版本

- 申万二级行业热度
- heat score = 行业超额 + 上涨家数占比 + 成交额放大 + 涨停数量
- 每天选 top 5 热行业
- 行业内用 `low_turn_strong + pullback_strong`
- 持有 D3 / 5D
- 和 E5c 做相关性与回撤重叠比较

## 8. 一句话结论

**热板块先行, 板块内挑强, 别把它做成全市场裸选股。**
