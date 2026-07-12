"""Build a simple source-to-role matrix for the industry-heat strategy.

This is a planning aid: it maps each supplementary data source to the layer
where it is most useful in the strategy.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "industry_heat_assets"


@dataclass
class SourceRole:
    source: str
    layer: str
    role: str
    priority: str
    integration_note: str


SOURCES = [
    SourceRole(
        source="THS theme/index + member",
        layer="Main signal",
        role="Theme diffusion / breadth / candidate universe",
        priority="P0",
        integration_note="Use to replace the too-coarse industry gate with a topic-level gate.",
    ),
    SourceRole(
        source="HSGT north/south",
        layer="Main signal",
        role="Market regime gate / external confirmation",
        priority="P0",
        integration_note="Use as a market-wide risk-on filter and capital flow confirmation.",
    ),
    SourceRole(
        source="Stock moneyflow",
        layer="Alpha confirmation",
        role="Absorption / accumulation / turnover confirmation",
        priority="P0",
        integration_note="Use inside hot sectors to confirm low-turnover strength and pullback repair.",
    ),
    SourceRole(
        source="Margin detail",
        layer="Alpha confirmation",
        role="Leverage participation / crowdedness",
        priority="P1",
        integration_note="Use to tell whether the sector is being chased with leverage.",
    ),
    SourceRole(
        source="Earnings forecast",
        layer="Fundamental confirmation",
        role="Pre-announcement acceleration",
        priority="P1",
        integration_note="Use to separate pure theme pumps from sectors with real earnings momentum.",
    ),
    SourceRole(
        source="Earnings express",
        layer="Fundamental confirmation",
        role="Follow-through validation",
        priority="P1",
        integration_note="Use to verify forecast and exclude one-off spikes.",
    ),
    SourceRole(
        source="Financial indicators",
        layer="Quality filter",
        role="Quality / leverage / profitability / efficiency",
        priority="P1",
        integration_note="Use as a stable filter inside strong sectors, not as a short-cycle alpha trigger.",
    ),
    SourceRole(
        source="LHB detail",
        layer="Event filter",
        role="Catalyst / short-window confirmation",
        priority="P2",
        integration_note="Use to identify event tickets inside a hot sector rather than as a base layer.",
    ),
    SourceRole(
        source="Keyword/news feed",
        layer="Event filter",
        role="Sentiment / catalyst overlay",
        priority="P2",
        integration_note="Use sparsely as a sentiment layer for specific names or sectors.",
    ),
    SourceRole(
        source="Block trade",
        layer="Event filter",
        role="Institutional exchange hint",
        priority="P2",
        integration_note="Use as a low-frequency sanity check, not a primary signal.",
    ),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(s) for s in SOURCES])
    df.to_csv(OUT / "industry_heat_source_matrix.csv", index=False)
    (OUT / "industry_heat_source_matrix.json").write_text(
        json.dumps([asdict(s) for s in SOURCES], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

