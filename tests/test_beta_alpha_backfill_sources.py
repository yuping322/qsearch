from __future__ import annotations

import pandas as pd

from scripts.backfill_beta_alpha_sources import _target_ths_indices


def test_target_ths_indices_matches_beta_keywords(tmp_path) -> None:
    tushare_root = tmp_path / "tushare"
    ths_index_dir = tushare_root / "ths_index"
    ths_index_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"index_code": "885756.TI", "name": "芯片概念"},
            {"index_code": "886033.TI", "name": "共封装光学(CPO)"},
            {"index_code": "886015.TI", "name": "创新药"},
            {"index_code": "883927.TI", "name": "高股息股"},
            {"index_code": "882001.TI", "name": "安徽"},
        ]
    ).to_parquet(ths_index_dir / "static.parquet", index=False)

    targets = _target_ths_indices(tushare_root)

    assert {"index_code", "name", "beta_id", "matched_keywords"}.issubset(targets.columns)
    assert "882001.TI" not in set(targets["index_code"])
    assert "semiconductor" in set(targets.loc[targets["index_code"] == "885756.TI", "beta_id"])
    assert "ai_compute_communication" in set(targets.loc[targets["index_code"] == "886033.TI", "beta_id"])
    assert "pharma_innovation" in set(targets.loc[targets["index_code"] == "886015.TI", "beta_id"])
    assert "dividend_defense" in set(targets.loc[targets["index_code"] == "883927.TI", "beta_id"])
