"""Reusable types and base classes for all schema domains."""
from __future__ import annotations
from datetime import datetime
import re
from typing import Any
from pydantic import BaseModel, ConfigDict, Field, GetCoreSchemaHandler, field_validator, model_validator
from pydantic_core import core_schema

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate_date_format(cls, v):
    if v is None or v == "":
        return v
    if not _DATE_RE.match(v):
        raise ValueError("日期格式必须为 YYYY-MM-DD")
    try:
        datetime.strptime(v, "%Y-%m-%d")
    except ValueError:
        raise ValueError(f"无效日期: {v}")
    return v


class _BoundedInt(int):
    """Base class for int subtypes with [lo, hi] bounds.

    Uses Pydantic v2's ``__get_pydantic_core_schema__`` so that JSON-schema
    generation (required by FastMCP tool registration) works in addition to
    runtime validation. The custom validator also yields a descriptive error
    message when bounds are violated.
    """
    lo: int = 0
    hi: int = 0

    @classmethod
    def _check(cls, v: int) -> int:
        if not (cls.lo <= v <= cls.hi):
            raise ValueError(f"value must be in [{cls.lo}, {cls.hi}]")
        return v

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return core_schema.no_info_after_validator_function(
            cls._check,
            core_schema.int_schema(ge=cls.lo, le=cls.hi),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda x: int(x), return_schema=core_schema.int_schema()
            ),
        )


class HoldingPeriod(_BoundedInt):
    """1..60 day holding period."""
    lo = 1
    hi = 60


class NGroups(_BoundedInt):
    """2..20 quantile groups."""
    lo = 2
    hi = 20


class DateRange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_date: str = Field("", description="YYYY-MM-DD; 空=自动")
    end_date: str = Field("", description="YYYY-MM-DD; 空=今天")
    _v_start = field_validator("start_date")(validate_date_format)
    _v_end = field_validator("end_date")(validate_date_format)

    @model_validator(mode="after")
    def _validate_date_order(self):
        if self.start_date and self.end_date and self.start_date != "" and self.end_date != "":
            if self.start_date > self.end_date:
                raise ValueError(f"start_date ({self.start_date}) 不能晚于 end_date ({self.end_date})")
        return self
