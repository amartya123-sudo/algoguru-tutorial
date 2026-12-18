import re
from typing import Any

API_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_PATTERN = re.compile(
    r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{4}[-\s]\d{6}[-\s]\d{5}\b|\b\d{13,16}\b"
)
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)"
)


def redact_pii(text: str) -> dict[str, Any]:
    """Deterministically mask API keys, emails, cards, and phone numbers."""
    redacted, api_key_count = API_KEY_PATTERN.subn("[REDACTED_API_KEY]", text)
    redacted, email_count = EMAIL_PATTERN.subn("[REDACTED_EMAIL]", redacted)
    redacted, card_count = CARD_PATTERN.subn("[REDACTED_CARD]", redacted)
    redacted, phone_count = PHONE_PATTERN.subn("[REDACTED_PHONE]", redacted)

    counts = {
        "email": email_count,
        "phone": phone_count,
        "api_key": api_key_count,
        "card": card_count,
    }
    total = sum(counts.values())
    return {
        "redacted_text": redacted,
        "counts": counts,
        "total_redacted": total,
        "has_pii": total > 0,
    }


if __name__ == "__main__":
    sample = (
        "Please contact alice.chen@acme.io or 415-555-0199. "
        "I accidentally leaked sk-live-9988776655443322 and card 4532-1234-5678-9010."
    )
    result = redact_pii(sample)
    assert result["counts"] == {"email": 1, "phone": 1, "api_key": 1, "card": 1}
    assert result["total_redacted"] == 4
    print(result)
