"""Pydantic-Settings for QUANTGPT_* and WQ_* environment variables.

Falls back to a plain dataclass when pydantic_settings is not installed so
that ``import qsearch.core`` (and any module that transitively imports it)
does not break in environments where the optional dependency is missing.
"""
try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
    _HAS_PYDANTIC_SETTINGS = True
except ImportError:  # pragma: no cover - exercised only without pydantic_settings
    BaseSettings = object  # type: ignore[assignment,misc]
    SettingsConfigDict = None  # type: ignore[assignment]
    _HAS_PYDANTIC_SETTINGS = False


if _HAS_PYDANTIC_SETTINGS:
    class QuantGPTSettings(BaseSettings):
        model_config = SettingsConfigDict(env_prefix="QUANTGPT_", env_file=".env", extra="ignore")
        max_active_tasks: int = 100
        max_total_tasks: int = 10000
        task_ttl_seconds: int = 3600
        task_timeout_seconds: int = 600
        sse_timeout_seconds: int = 300
        max_sse_connections: int = 1000
        rate_limit_per_minute: int = 50
        max_prompt_length: int = 500
        max_report_files: int = 200
        max_date_range_years: int = 10


    class WQBrainSettings(BaseSettings):
        model_config = SettingsConfigDict(env_prefix="WQ_", env_file=".env", extra="ignore")
        finalize_interval: int = 300
        finalize_max_wait: int = 7200
else:
    from dataclasses import dataclass

    @dataclass
    class QuantGPTSettings:  # type: ignore[no-redef]
        max_active_tasks: int = 100
        max_total_tasks: int = 10000
        task_ttl_seconds: int = 3600
        task_timeout_seconds: int = 600
        sse_timeout_seconds: int = 300
        max_sse_connections: int = 1000
        rate_limit_per_minute: int = 50
        max_prompt_length: int = 500
        max_report_files: int = 200
        max_date_range_years: int = 10

    @dataclass
    class WQBrainSettings:  # type: ignore[no-redef]
        finalize_interval: int = 300
        finalize_max_wait: int = 7200


settings = QuantGPTSettings()
wq_settings = WQBrainSettings()
