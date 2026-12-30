
### 试验分母与时间隔离

每次运行保留 `trial_ledger.json`。每批按表达式原文合并实际送到 GA 计算的个体、生成候选和送审候选，保留重复尝试明细、落选列表、送审映射、方向、种子和评估状态。无条件 FE 接收本次运行相同 profile 截至该批的尝试计数之和作为 total_trials。不同批次可能重复，历史尝试没有完整记录。条件准入只记录分母，不声称已做全历史多重检验。导出的单次和累计清单含标准 manifest_sha256。

默认使用同一段行情，标记 shared_window。要隔离搜索和评估，可用全新输出目录、单个模式和一个 profile，设置 `holdout_sessions` 或 CLI `--holdout-sessions`。评估只使用末尾指定交易日，搜索与评估中间留出持有期加一日，避免标签跨界。隔离运行不允许复用记忆文件、多轮反馈或预筛选的叠加数据。记录的 chronological_split 只证明本轮按时间分开，不证明研究者此前没有接触过这段数据。合成数据始终单列。

每个批次送审前追加 research-events.jsonl，演练只写 research-events.preview.jsonl。按表达式分别统计 GA、生成、送审三个阶段的出现次数，取三者最大值计入分母。同一表达式原样交接一次只算一次，同阶段重复搜索继续计数。空批计一次。unique_expressions 单独保留同批去重数。条件研究仍不声明完成历史多重检验。事件只导出来源、运行与批次编号、次数、证据摘要及事件摘要；与 factor-rsi 的 --external-events 及 QSR reconcile 兼容。GA 返回前进程死亡或未记录的历史需单独核账。
