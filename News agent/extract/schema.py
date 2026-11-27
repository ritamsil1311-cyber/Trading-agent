"""Pydantic schema the extraction LLM must satisfy."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class EventType(str, Enum):
    order_win = "order_win"
    results = "results"
    fundraise = "fundraise"
    rating_change = "rating_change"
    regulatory = "regulatory"
    management_change = "management_change"
    dividend_or_corporate_action = "dividend_or_corporate_action"
    other = "other"


class KeyNumbers(BaseModel):
    """All amounts in INR crore. null when not stated in the source."""
    model_config = ConfigDict(extra="forbid")
    order_value_cr: float | None = None
    revenue_cr: float | None = None
    profit_cr: float | None = None
    guidance: str | None = None
    # Exact substrings from the source that the numbers above were read from, e.g. "Rs 1,234 crore".
    number_sources: list[str] = Field(default_factory=list)


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    symbol: str
    event_type: EventType
    numbers: KeyNumbers
    sentiment: int = Field(ge=-2, le=2)
    evidence_quote: str = Field(max_length=400)


def json_schema() -> dict:
    """Strict JSON schema for output_config.format (additionalProperties false, all required)."""
    num = {"type": ["number", "null"]}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["symbol", "event_type", "numbers", "sentiment", "evidence_quote"],
        "properties": {
            "symbol": {"type": "string"},
            "event_type": {"type": "string", "enum": [e.value for e in EventType]},
            "numbers": {
                "type": "object",
                "additionalProperties": False,
                "required": ["order_value_cr", "revenue_cr", "profit_cr", "guidance", "number_sources"],
                "properties": {
                    "order_value_cr": num, "revenue_cr": num, "profit_cr": num,
                    "guidance": {"type": ["string", "null"]},
                    "number_sources": {"type": "array", "items": {"type": "string"}},
                },
            },
            "sentiment": {"type": "integer", "enum": [-2, -1, 0, 1, 2]},
            "evidence_quote": {"type": "string"},
        },
    }
