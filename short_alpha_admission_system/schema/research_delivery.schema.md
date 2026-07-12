# Research Delivery Schema 1.0

## 1. Artifact Bundle

策略候选必须交付：strategy/research card、input/integration manifest、统一 signal、rejections、对照 daily PnL、metrics/yearly/cost/tradability 表、memo 和测试结果。

主框架以 `integration_manifest.json` 为入口，不扫描文件名。

## 2. source_quality

| 值 | 定义 | 最大可达标签 |
|---|---|---|
| `proxy` | 公式或收益由近似字段代替 | Watch |
| `research` | 信号可复现但 PIT/执行未完整 | Watch |
| `validated` | PIT、执行、资金会计、固定验证均通过 | Promote candidate |
| `paper` | 经过实时 paper 对照 | 可申请 shadow |
| `live` | 有真实成交记录 | 可申请规模调整 |

## 3. 接入原则

子调研提供的 daily PnL 是对照结果；主框架读取 signal 后独立重算收益。两者不一致时生成 diff，未解释前不得 Promote。

## 4. DataBlocked

DataBlocked 仍需交付已完成文件、缺失数据字段/日期/权限、替代方案为何不可靠、解除 blocker 后的确切复跑命令。不能只交一段“数据不足”的文字。
