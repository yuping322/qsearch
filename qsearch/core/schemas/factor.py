"""Factor values computation request — cross-sectional factor scores."""
from __future__ import annotations
from pydantic import BaseModel, Field, field_validator
from qsearch.core.constants import EXPRESSION_MAX_LEN
from qsearch.core.schemas.a_share import AShareUniverse, _validate_universe_as
from qsearch.core.schemas.common import DateRange
from qsearch.core.defaults import DEFAULT_UNIVERSE_AS


class FactorValuesRequest(DateRange, BaseModel):
    expression: str = Field(..., min_length=1, max_length=EXPRESSION_MAX_LEN)
    universe: str = Field(DEFAULT_UNIVERSE_AS)
    session_id: str | None = Field(None)

    _v_universe = field_validator("universe")(_validate_universe_as)
