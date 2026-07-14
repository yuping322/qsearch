# Review Note Schema 1.0

批注是独立、追加式的人工审阅记录，不修改 immutable run。

```text
note_id: string, required, unique
run_id: string, required
strategy_id: string|null
page_scope: index|strategy|execution|overlap|data_quality
reviewer: string, required
created_at: timezone-aware datetime, required
action: COMMENT|APPROVE_FOR_PAPER|KEEP_WATCHING|REDUCE|PAUSE|MARK_DATA_BLOCKED|REQUEST_RESEARCH
reason_codes: string[]
comment: string, required
valid_until: date|null
supersedes_note_id: string|null
source_manifest_sha256: string, required
```

不提供原地编辑和删除。修改意见追加新记录，并通过 `supersedes_note_id` 指向旧记录。批注不自动修改 activation plan。
