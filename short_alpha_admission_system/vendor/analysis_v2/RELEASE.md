# analysis_v2 Locked Release

```text
package version: 2.0.1
short-alpha API: 1.0
source branch: codex/analysis-v2-short-alpha-v2.0.1
source tag: v2.0.1
source commit: befafac075435132fee4ff38640d0c25f77e0cfb
parent commit: a7e55576245b34614cabe35b4cd65a1887a6aacc
wheel: analysis_v2-2.0.1-py3-none-any.whl
sha256: d259f6383448c75c8fcff63a125547b39f366a0617d125e8a66cf726d31ed6b7
```

Verification:

- 50 targeted API/evaluation/walk-forward tests passed on Python 3.12.12;
- 107 backtesting, evaluation, and integration tests passed on the merged main branch;
- clean source worktree without `data_cache` imports successfully;
- wheel extraction/install smoke imports `analysis_v2.integrations.short_alpha`;
- a fresh Python 3.12 environment installed all declared wheel dependencies;
- stable API imports without optional `matplotlib` or `sklearn`;
- package reports `2.0.1`, contract reports API `1.0`;
- metrics smoke result matches the source-tree contract result.

Downstream code must import only from `analysis_v2.integrations.short_alpha` and verify the wheel hash before installation.
