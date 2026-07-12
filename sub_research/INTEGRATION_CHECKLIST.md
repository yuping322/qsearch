# 子调研接入检查表

## 1. 交付完整性

- [ ] integration manifest 存在且 schema 可识别
- [ ] manifest 文件都存在且 fingerprint 一致
- [ ] research card 和 strategy card 存在
- [ ] 复跑命令、git SHA、dirty 状态和环境已记录
- [ ] 不依赖隐式 latest 或个人机器相邻目录

## 2. 信号契约

- [ ] strategy/version/date/code 主键唯一
- [ ] `known_at <= decision_at < entry_at`
- [ ] 权重、side、hold_days、entry model 合法
- [ ] proxy/vendor return 未伪装成 validated/live
- [ ] 错误行落 rejection 文件，未静默丢弃

## 3. 研究纪律

- [ ] 固定假设早于结果
- [ ] 所有试验进入 registry
- [ ] search_count 包含失败版本
- [ ] validation 后未继续改策略
- [ ] lockbox 只运行一次；重开已登记新版本和原因

## 4. 收益会计

- [ ] 收益从独立行情重建
- [ ] T+1 entry、涨跌停、停牌、ST、gap、fill 已处理
- [ ] D3/D5/D10 使用 tranche/holding/daily PnL
- [ ] 成本按真实成交和换手扣除
- [ ] benchmark 和 excess 定义明确

## 5. 主框架复核

- [ ] ExternalSignalAdapter 可读取
- [ ] 主框架重算 daily PnL 成功
- [ ] research/framework diff 已生成
- [ ] 重大差异有 reason code
- [ ] 候选未自动改变默认组合
- [ ] 最终标签来自主框架证据
