import re
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class TicketTriage(BaseModel):
    """Strict Pydantic schema contract for structured LLM triage outputs."""

    # TODO: Configure model_config = ConfigDict(extra="forbid") and declare:
    # - category: Literal["billing", "security", "account", "technical", "general"]
    # - priority: Literal["low", "medium", "high", "critical"]
    # - policy_id: str matching ^POL-[A-Z]+-\d{2}$
    # - confidence: float in [0.0, 1.0] (rejecting bool and NaN/Inf)
    # - summary: stripped str with 10..300 characters
    pass


def validate_triage_payload(payload: dict[str, Any]) -> TicketTriage:
    """Validate an unstructured dictionary against the TicketTriage schema."""
    # TODO: Validate payload using TicketTriage.model_validate(payload)
    raise NotImplementedError("Implement validate_triage_payload")


if __name__ == "__main__":
    sample = {
        "category": "billing",
        "priority": "medium",
        "policy_id": "POL-REFUND-01",
        "confidence": 0.94,
        "summary": "Customer requests a refund for a verified duplicate invoice charge.",
    }
    print(validate_triage_payload(sample).model_dump())
