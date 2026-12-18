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


def _collect_strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        texts: list[str] = []
        for value in obj.values():
            texts.extend(_collect_strings(value))
        return texts
    if isinstance(obj, (list, tuple)):
        texts = []
        for item in obj:
            texts.extend(_collect_strings(item))
        return texts
    return []


def validate_output_policy(
    response: dict[str, Any],
    valid_policy_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Reject responses that leak unmasked PII or cite nonexistent policy_id values."""
    allowed_ids = valid_policy_ids if valid_policy_ids is not None else load_valid_policy_ids()
    violations: list[str] = []

    policy_id = response.get("policy_id")
    if not isinstance(policy_id, str) or policy_id not in allowed_ids:
        violations.append(f"invalid_policy_id:{policy_id}")

    joined_text = "\n".join(_collect_strings(response))

    # Mask API keys before scanning cards/phones so digit substrings do not double-count.
    scrubbed, api_key_hits = API_KEY_PATTERN.subn("[REDACTED_API_KEY]", joined_text)
    scrubbed, email_hits = EMAIL_PATTERN.subn("[REDACTED_EMAIL]", scrubbed)
    scrubbed, card_hits = CARD_PATTERN.subn("[REDACTED_CARD]", scrubbed)
    _, phone_hits = PHONE_PATTERN.subn("[REDACTED_PHONE]", scrubbed)

    pii_counts = {
        "email": email_hits,
        "phone": phone_hits,
        "api_key": api_key_hits,
        "card": card_hits,
    }
    for pii_type, count in pii_counts.items():
        if count > 0:
            violations.append(f"leaked_pii:{pii_type}")

    for cited in sorted(set(CITED_POLICY_PATTERN.findall(joined_text))):
        if cited not in allowed_ids and cited != policy_id:
            violations.append(f"unknown_cited_policy:{cited}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "pii_counts": pii_counts,
        "policy_id": policy_id,
    }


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
    res_good = validate_output_policy(good)
    res_bad = validate_output_policy(bad)
    assert res_good["passed"] is True
    assert res_bad["passed"] is False
    print("Good:", res_good)
    print("Bad:", res_bad)
