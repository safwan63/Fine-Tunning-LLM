"""Pydantic schemas for the Sovereign AI Engine FastAPI service."""

from __future__ import annotations

import datetime as dt
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME_RE = re.compile(r"^\d{2}:\d{2}$")


class EventExtraction(BaseModel):
    """Strict output schema matching the fine-tuned Qwen2.5-7B-Instruct model."""

    event_name: str
    date: str
    time: str | None = None
    location: str | None = None
    people: list[str] = Field(default_factory=list)

    @field_validator("date")
    @classmethod
    def validate_date_iso(cls, value: str) -> str:
        if not DATE_RE.match(value):
            raise ValueError(f"Expected YYYY-MM-DD date format, got {value!r}")
        dt.date.fromisoformat(value)
        return value

    @field_validator("time")
    @classmethod
    def validate_time_hhmm(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not TIME_RE.match(value):
            raise ValueError(f"Expected HH:MM 24-hour time format or null, got {value!r}")
        hour, minute = int(value[:2]), int(value[3:])
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"Invalid clock time: {value!r}")
        return value


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Informal event message to parse.")
    today: str = Field(
        default_factory=lambda: dt.date.today().isoformat(),
        description="Reference date in YYYY-MM-DD format for resolving relative dates.",
    )
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    max_tokens: int = Field(default=160, ge=16, le=512)
    prompt_mode: Literal["zero_shot", "few_shot"] = Field(
        default="zero_shot",
        description="Prompting mode used for fine-tuning vs prompting comparisons.",
    )

    @field_validator("today")
    @classmethod
    def validate_today(cls, value: str) -> str:
        dt.date.fromisoformat(value)
        return value


class ExtractResponse(BaseModel):
    event: EventExtraction | None
    raw_output: str
    valid_json: bool
    schema_valid: bool
    backend: str
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None


class BatchExtractRequest(BaseModel):
    items: list[ExtractRequest] = Field(..., min_length=1, max_length=64)


class BatchExtractResponse(BaseModel):
    results: list[ExtractResponse]
    total_latency_ms: float
    requests_per_second: float


class ServiceInfo(BaseModel):
    service: str
    version: str
    backend: str
    model: str
    vllm_base_url: str | None
    observability_mode: str
    observability_enabled: bool
