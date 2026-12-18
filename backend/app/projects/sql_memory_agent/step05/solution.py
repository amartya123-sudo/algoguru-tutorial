import json
import re
from typing import Any
from pydantic import BaseModel, Field


class CompressedHistory(BaseModel):
    summary: str = ""
    facts: dict[str, str] = Field(default_factory=dict)
    recent_turns: list[dict[str, str]] = Field(default_factory=list)
    evicted_count: int = 0
    total_compressed: int = 0
    messages: list[dict[str, str]] = Field(default_factory=list)


_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_CUST_ID_RE = re.compile(r"\bcustomer(?:\s*id|\s*#|\s+)[:=#]?\s*(\d+)\b", re.IGNORECASE)
_ORDER_ID_RE = re.compile(r"\border(?:\s*id|\s*#|\s+)[:=#]?\s*(\d+)\b", re.IGNORECASE)
_TICKET_ID_RE = re.compile(r"\bticket(?:\s*id|\s*#|\s+)[:=#]?\s*(\d+)\b", re.IGNORECASE)
_TIER_RE = re.compile(
    r"\b(?:tier\s*[:=]\s*|upgrade(?:\s+to|\s+from\s+\w+\s+to)\s+)(free|pro|enterprise)\b",
    re.IGNORECASE,
)
_PREF_CHANNEL_RE = re.compile(
    r"\b(?:preferred[_\s]channel\s*[:=]\s*([A-Za-z0-9_-]+)|prefer(?:s|red)?\s+(email_only|slack_dm|email|slack|sms|phone))\b",
    re.IGNORECASE,
)
_TIMEZONE_RE = re.compile(
    r"\btimezone\s*(?:is|:|=)\s*([A-Za-z_]+/[A-Za-z_]+|[A-Z]{2,5})\b",
    re.IGNORECASE,
)


def _merge_csv_ids(existing: str | None, new_ids: list[str]) -> str:
    combined: set[str] = set()
    if existing:
        combined.update(item.strip() for item in existing.split(",") if item.strip())
    combined.update(new_ids)
    return ",".join(sorted(combined, key=lambda x: (len(x), x)))


def _extract_facts(evicted_turns: list[dict[str, str]], prior_facts: dict[str, str]) -> dict[str, str]:
    facts = dict(prior_facts)
    order_ids: list[str] = []
    ticket_ids: list[str] = []

    for turn in evicted_turns:
        text = str(turn.get("content", ""))

        if match := _EMAIL_RE.search(text):
            facts["customer_email"] = match.group(1).lower()
        if match := _CUST_ID_RE.search(text):
            facts["customer_id"] = match.group(1)
        order_ids.extend(_ORDER_ID_RE.findall(text))
        ticket_ids.extend(_TICKET_ID_RE.findall(text))
        if match := _TIER_RE.search(text):
            facts["tier"] = match.group(1).lower()
        if match := _PREF_CHANNEL_RE.search(text):
            channel = match.group(1) or match.group(2)
            if channel:
                facts["preferred_channel"] = channel.lower()
        if match := _TIMEZONE_RE.search(text):
            facts["timezone"] = match.group(1)

    if order_ids:
        facts["order_ids"] = _merge_csv_ids(facts.get("order_ids"), order_ids)
    if ticket_ids:
        facts["ticket_ids"] = _merge_csv_ids(facts.get("ticket_ids"), ticket_ids)
    return facts


def compress_conversation_history(
    turns: list[dict[str, str]],
    keep_last_k: int = 4,
    prior_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compress evicted conversation turns into a rolling summary + structured facts."""
    if keep_last_k < 0:
        raise ValueError("keep_last_k must be non-negative")

    prior = prior_summary or {}
    prior_lines = [
        line.strip()
        for line in str(prior.get("summary", "")).splitlines()
        if line.strip()
    ]
    prior_facts = {str(k): str(v) for k, v in dict(prior.get("facts", {})).items()}
    prior_total = int(prior.get("total_compressed", 0))

    if keep_last_k == 0:
        evicted_turns = [dict(t) for t in turns]
        recent_turns: list[dict[str, str]] = []
    elif len(turns) <= keep_last_k:
        evicted_turns = []
        recent_turns = [dict(t) for t in turns]
    else:
        evicted_turns = [dict(t) for t in turns[:-keep_last_k]]
        recent_turns = [dict(t) for t in turns[-keep_last_k:]]

    facts = _extract_facts(evicted_turns, prior_facts)

    new_lines = [
        f"[{t.get('role', 'user')}] {' '.join(str(t.get('content', '')).split())[:140]}"
        for t in evicted_turns
        if str(t.get("content", "")).strip()
    ]
    all_lines = (prior_lines + new_lines)[-12:]
    summary_text = "\n".join(all_lines)

    messages: list[dict[str, str]] = []
    if summary_text or facts:
        messages.append(
            {
                "role": "summary",
                "content": f"Summary:\n{summary_text}\nFacts: {json.dumps(facts, sort_keys=True)}",
            }
        )
    messages.extend(recent_turns)

    return CompressedHistory(
        summary=summary_text,
        facts=facts,
        recent_turns=recent_turns,
        evicted_count=len(evicted_turns),
        total_compressed=prior_total + len(evicted_turns),
        messages=messages,
    ).model_dump()


if __name__ == "__main__":
    sample_turns = [
        {"role": "user", "content": "Hi, my email is alice.chen@acme.io (customer #1)."},
        {"role": "assistant", "content": "Loaded profile for customer #1."},
        {"role": "user", "content": "I prefer email_only updates. Please check order #102."},
        {"role": "assistant", "content": "Order #102 is currently disputed."},
        {"role": "user", "content": "What about ticket #201?"},
        {"role": "assistant", "content": "Ticket #201 is open."},
    ]
    pass1 = compress_conversation_history(sample_turns, keep_last_k=2)
    assert pass1["evicted_count"] == 4
    assert len(pass1["recent_turns"]) == 2
    assert pass1["facts"]["customer_email"] == "alice.chen@acme.io"
    assert pass1["facts"]["order_ids"] == "102"

    more_turns = pass1["recent_turns"] + [
        {"role": "user", "content": "Also note timezone is America/Los_Angeles."},
        {"role": "assistant", "content": "Got it, saved timezone."},
        {"role": "user", "content": "Can I get a status update?"},
        {"role": "assistant", "content": "Everything is logged."},
    ]
    pass2 = compress_conversation_history(more_turns, keep_last_k=2, prior_summary=pass1)
    assert pass2["facts"]["customer_email"] == "alice.chen@acme.io"
    assert pass2["facts"]["ticket_ids"] == "201"
    assert pass2["total_compressed"] == 8
    print("Pass 2 facts:", pass2["facts"])
