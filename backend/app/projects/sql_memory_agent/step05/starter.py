from typing import Any


def compress_conversation_history(
    turns: list[dict[str, str]],
    keep_last_k: int = 4,
    prior_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compress evicted conversation turns into a rolling summary + structured facts.

    Args:
        turns: Chronological list of {"role": ..., "content": ...} turns.
        keep_last_k: Number of most-recent raw turns to preserve verbatim (>= 0).
        prior_summary: Optional previous output dict from compress_conversation_history
            whose summary, facts, and total_compressed are carried forward.

    Returns:
        {
            "summary": str,
            "facts": dict[str, str],
            "recent_turns": list[dict[str, str]],
            "evicted_count": int,
            "total_compressed": int,
            "messages": list[dict[str, str]],
        }
    """
    # TODO:
    # 1. Split turns into evicted_turns and recent_turns (keeping last keep_last_k verbatim; handle keep_last_k == 0!).
    # 2. Extract deterministic structured facts (customer_id, customer_email, order_ids, ticket_ids, tier, preferred_channel, timezone) from evicted_turns and merge with prior_summary["facts"].
    # 3. Append concise digests of evicted_turns onto prior_summary["summary"] and build prompt-ready "messages".
    raise NotImplementedError("Implement compress_conversation_history")


if __name__ == "__main__":
    sample_turns = [
        {"role": "user", "content": "Hi, my email is alice.chen@acme.io (customer #1)."},
        {"role": "assistant", "content": "Loaded profile for customer #1."},
        {"role": "user", "content": "I prefer email_only updates. Please check order #102."},
        {"role": "assistant", "content": "Order #102 is currently disputed."},
        {"role": "user", "content": "What about ticket #201?"},
        {"role": "assistant", "content": "Ticket #201 is open."},
    ]
    print(compress_conversation_history(sample_turns, keep_last_k=2))
