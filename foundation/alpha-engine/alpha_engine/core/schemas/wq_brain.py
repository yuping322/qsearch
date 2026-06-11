"""WQ BRAIN (US market, WorldQuant) schemas — separate from A-share."""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from alpha_engine.core.constants import (
    VALID_REGIONS_WQ, VALID_UNIVERSES_WQ, VALID_NEUTRALIZATIONS_WQ, VALID_WQ_ACCOUNTS,
    EXPRESSION_MAX_LEN, TAG_MAX_LEN, DECAY_MIN, DECAY_MAX,
    TRUNCATION_MIN, TRUNCATION_MAX, MAX_COMBINATIONS_WQ, MAX_BATCH_ALPHA_IDS,
)

WQRegion = Literal["USA"]
WQUniverse = Literal["TOP3000", "TOP1000", "TOP500", "TOP200"]
WQNeutralization = Literal["MARKET", "SUBINDUSTRY", "INDUSTRY", "SECTOR", "NONE"]
WQDelay = Literal[0, 1]
WQAccount = Literal["primary", "alt"]


class WQBrainSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: str = Field(..., min_length=1, max_length=EXPRESSION_MAX_LEN, description="FASTEXPR 因子表达式")
    tag: str = Field(..., min_length=1, max_length=TAG_MAX_LEN, description="提交标签")
    region: WQRegion = Field("USA")
    universe: WQUniverse = Field("TOP3000")
    delay: WQDelay = Field(1)
    decay: int = Field(0, ge=DECAY_MIN, le=DECAY_MAX)
    neutralization: WQNeutralization = Field("SUBINDUSTRY")
    truncation: float = Field(0.08, ge=TRUNCATION_MIN, le=TRUNCATION_MAX)
    auto_submit: bool = Field(False)
    account: WQAccount = Field("primary")
    session_id: str | None = Field(None)


class WQBrainBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: str = Field(..., min_length=1, max_length=EXPRESSION_MAX_LEN)
    tag: str = Field(..., min_length=1, max_length=TAG_MAX_LEN)
    regions: list[WQRegion] = Field(default_factory=lambda: ["USA"], min_length=1)
    delays: list[WQDelay] = Field(default_factory=lambda: [1], min_length=1)
    universes: list[WQUniverse] = Field(default_factory=lambda: ["TOP3000"], min_length=1)
    neutralizations: list[WQNeutralization] = Field(default_factory=lambda: ["SUBINDUSTRY"], min_length=1)
    decay: int = Field(0, ge=DECAY_MIN, le=DECAY_MAX)
    truncation: float = Field(0.08, ge=TRUNCATION_MIN, le=TRUNCATION_MAX)
    auto_submit: bool = Field(False)
    account: WQAccount = Field("primary")
    session_id: str | None = Field(None)

    @model_validator(mode="after")
    def _cap_combinations(self):
        total = (
            len(self.regions) * len(self.delays) *
            len(self.universes) * len(self.neutralizations)
        )
        if total > MAX_COMBINATIONS_WQ:
            raise ValueError(f"组合数 {total} 超过上限 {MAX_COMBINATIONS_WQ}")
        return self


class BatchSubmitByIdRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    alpha_ids: list[str] = Field(..., min_length=1, max_length=50)
    account: WQAccount = Field("primary")


class BatchAlphaStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    alpha_ids: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_ALPHA_IDS)


class BatchFinalizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    alpha_ids: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_ALPHA_IDS)
    account: WQAccount = Field("primary")
