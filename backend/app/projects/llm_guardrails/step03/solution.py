import re
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

POLICY_ID_PATTERN = re.compile(r"^POL-[A-Z]+-\d{2}$")


class TicketTriage(BaseModel):
    """Strict Pydantic schema contract for structured LLM triage outputs."""

    model_config = ConfigDict(extra="forbid")

    category: Literal["billing", "security", "account", "technical", "general"]
    priority: Literal["low", "medium", "high", "critical"]
    policy_id: str
    confidence: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    summary: str = Field(..., min_length=10, max_length=300)

    @field_validator("policy_id", mode="before")
    @classmethod
    def validate_policy_id(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("policy_id must be a string")
        normalized = value.strip().upper()
        if not POLICY_ID_PATTERN.match(normalized):
            raise ValueError(
                "policy_id must match format POL-<CATEGORY>-<NN>, e.g. POL-REFUND-01"
            )
        return normalized

    @field_validator("confidence", mode="before")
    @classmethod
    def reject_boolean_confidence(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("confidence must be a float between 0.0 and 1.0, not bool")
        return value

    @field_validator("summary", mode="before")
    @classmethod
    def strip_summary(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value


def validate_triage_payload(payload: dict[str, Any]) -> TicketTriage:
    """Validate an unstructured dictionary against the TicketTriage schema."""
    return TicketTriage.model_validate(payload)


if __name__ == "__main__":
    sample = {
        "category": "billing",
        "priority": "medium",
        "policy_id": "POL-REFUND-01",
        "confidence": 0.94,
        "summary": "Customer requests a refund for a verified duplicate invoice charge.",
    }
    triage = validate_triage_payload(sample)
    assert triage.category == "billing"
    assert triage.confidence == 0.94
    print(triage.model_dump())
