import json
import re
from typing import Any, Callable, Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

POLICY_ID_PATTERN = re.compile(r"^POL-[A-Z]+-\d{2}$")


class TicketTriage(BaseModel):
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
            raise ValueError("policy_id must match POL-<CATEGORY>-<NN>")
        return normalized

    @field_validator("confidence", mode="before")
    @classmethod
    def reject_boolean_confidence(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("confidence must be a float, not bool")
        return value

    @field_validator("summary", mode="before")
    @classmethod
    def strip_summary(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


def extract_json_block(raw_text: str) -> str:
    """Strip markdown code fences or prose around a JSON object."""
    # TODO: Remove ```json ... ``` fences or extract substring between first '{' and last '}'.
    raise NotImplementedError("Implement extract_json_block")


def parse_with_repair(
    prompt: str,
    generator: Callable[[str], str],
    max_retries: int = 2,
) -> dict[str, Any]:
    """Call generator, parse JSON into TicketTriage, and retry with error feedback.

    Returns:
        {
            "parsed": dict,       # TicketTriage.model_dump()
            "attempts": int,      # 1-based attempts used
            "repaired": bool,     # True if attempts > 1
            "errors": list[str],  # validation/parse errors from failed attempts
        }
    """
    # TODO: Loop up to max_retries + 1 attempts. Extract JSON, validate TicketTriage,
    # and on JSONDecodeError or ValidationError append feedback to the prompt before retrying.
    raise NotImplementedError("Implement parse_with_repair")


if __name__ == "__main__":
    replies = iter(
        [
            '```json\n{"category":"billing","priority":"medium","policy_id":"POL-BILLING-02","confidence":1.4,"summary":"Short"}\n```',
            '{"category":"billing","priority":"medium","policy_id":"POL-BILLING-02","confidence":0.9,"summary":"Mid-cycle seat downgrade qualifies for prorated credit."}',
        ]
    )
    result = parse_with_repair("Triage downgrade ticket", lambda _p: next(replies))
    print(result)
