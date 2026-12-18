import json
import re
from pathlib import Path
from typing import Any


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/llm_guardrails"),
        Path("tutorials/llm_guardrails/data"),
        Path("data"),
        Path("/app/app/project_data/llm_guardrails"),
    ):
        if (candidate / "policies.json").exists():
            return candidate
    if "__file__" in globals():
        here = Path(__file__).resolve()
        for parent in (here.parent.parent / "data", here.parent.parent.parent.parent / "project_data" / "llm_guardrails"):
            if (parent / "policies.json").exists():
                return parent
    return Path("/app/app/project_data/llm_guardrails")


DATA_DIR = resolve_data_dir()

API_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_PATTERN = re.compile(
    r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{4}[-\s]\d{6}[-\s]\d{5}\b|\b\d{13,16}\b"
)
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)"
)
CITED_POLICY_PATTERN = re.compile(r"\bPOL-[A-Z0-9-]+\b")


def load_valid_policy_ids() -> set[str]:
    """Load all authorized policy_id values from DATA_DIR / 'policies.json'."""
    data = json.loads((DATA_DIR / "policies.json").read_text(encoding="utf-8"))
    return {item["policy_id"] for item in data["policies"]}


def validate_output_policy(
    response: dict[str, Any],
    valid_policy_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Reject responses that leak unmasked PII or cite nonexistent policy_id values.

    Returns:
        {
            "passed": bool,
            "violations": list[str],
            "pii_counts": {"email": int, "phone": int, "api_key": int, "card": int},
            "policy_id": str | None,
        }
    """
    # TODO: Validate response['policy_id'] against valid_policy_ids (or load_valid_policy_ids()),
    # scan all string values in response for leaked PII or unknown POL-... citations,
    # and return {"passed": len(violations) == 0, "violations": ..., "pii_counts": ..., "policy_id": ...}.
    raise NotImplementedError("Implement validate_output_policy")


if __name__ == "__main__":
    good = {
        "category": "billing",
        "priority": "medium",
        "policy_id": "POL-REFUND-01",
        "confidence": 0.94,
        "summary": "Refund approved under POL-REFUND-01 for [REDACTED_EMAIL].",
    }
    bad = {
        "category": "billing",
        "priority": "high",
        "policy_id": "POL-FAKE-99",
        "confidence": 0.85,
        "summary": "Contact alice@acme.io with key sk-live-9988776655443322.",
    }
    print("Good:", validate_output_policy(good))
    print("Bad:", validate_output_policy(bad))
