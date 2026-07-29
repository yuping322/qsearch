from __future__ import annotations

import pandas as pd

from scripts.download_lhb_akshare import _dedupe_events, _event_dedupe_keys


def test_lhb_event_identity_preserves_reasons_and_replaces_vendor_corrections() -> None:
    frame = pd.DataFrame(
        {
            "代码": ["000001", "000001", "000001"],
            "上榜日": pd.to_datetime(["2026-07-28"] * 3),
            "上榜原因": ["日涨幅偏离值达7%", "日涨幅偏离值达7%", "日换手率达20%"],
            "龙虎榜净买额": [100.0, 120.0, 50.0],
        }
    )

    assert _event_dedupe_keys(frame) == ["代码", "上榜日", "上榜原因"]
    result = _dedupe_events(frame).sort_values("上榜原因").reset_index(drop=True)

    assert len(result) == 2
    assert set(result["上榜原因"]) == {"日涨幅偏离值达7%", "日换手率达20%"}
    assert result.loc[result["上榜原因"].eq("日涨幅偏离值达7%"), "龙虎榜净买额"].item() == 120.0
