# Review Packet Schema 1.0

## 1. 定位

Review packet 是 immutable admission run 的只读派生展示物。它不重新读取原始行情、不重新执行策略、不修改源 run 的 manifest、decision 或 PnL。

源文件必须先通过 `manifest.json` 和 artifact hash 校验。缺少正式 review artifact 时，页面输出 `data_blocked`，不得用展示层猜测。

## 2. 目录

```text
reviews/{packet_id}/
  index.html
  strategy/{strategy_id}.html
  execution.html
  overlap.html
  data_quality.html
  data/views.json
  assets/review.css
  assets/review.js
  review_manifest.json
  review_notes.jsonl
```

## 3. 共同字段

每个 view 必须携带：

```text
report_version
source.run_id
source.manifest_sha256
source.mode
source.start
source.end
generated_at
status: ok|partial|warning|data_blocked|data_missing
```

每个指标同时标明来源 artifact。展示层允许做净值重基、回撤序列、滚动窗口和统计聚合，但不得改变正式 PnL 或产生第二套收益口径。

## 4. 模式标签

```text
BACKTEST
HISTORICAL_REPLAY
FORWARD_PAPER
```

模式不得混合绘制而不标识。paper 与 backtest 日期不一致时，对比必须显示为 unavailable。

## 5. 缺失处理

```text
status: data_blocked
reason: <具体缺少的 artifact 或 PIT 证据>
```

空值不能只显示为空白。页面必须给出“缺什么、影响哪个结论、如何补齐”。
