import math
from typing import Any


def estimate_message_tokens(message: dict[str, str]) -> int:
    """Deterministic token estimate: 4 framing tokens + ceil((len(role) + len(content)) / 4)."""
    role = str(message.get("role", ""))
    content = str(message.get("content", ""))
    return 4 + math.ceil((len(role) + len(content)) / 4)


class SlidingWindowMemory:
    """Short-term conversation buffer that pins the system prompt and enforces max_tokens."""

    def __init__(self, system_prompt: str, max_tokens: int = 400) -> None:
        # TODO: Store pinned system prompt and max_tokens, validating that the system prompt fits.
        raise NotImplementedError("Implement SlidingWindowMemory.__init__")

    def add_message(self, role: str, content: str) -> None:
        """Append a non-system turn and evict oldest turns until total_tokens() <= max_tokens."""
        # TODO: Reject role == "system", append turn, and evict oldest turns within token budget.
        raise NotImplementedError("Implement SlidingWindowMemory.add_message")

    def total_tokens(self) -> int:
        """Return total estimated tokens across pinned system prompt and retained turns."""
        # TODO: Sum estimate_message_tokens over get_context_messages().
        raise NotImplementedError("Implement SlidingWindowMemory.total_tokens")

    def get_context_messages(self) -> list[dict[str, str]]:
        """Return pinned system message followed by retained recent turns in chronological order."""
        # TODO: Return [{"role": "system", "content": self.system_prompt}, *retained_turns].
        raise NotImplementedError("Implement SlidingWindowMemory.get_context_messages")


if __name__ == "__main__":
    mem = SlidingWindowMemory("You are a concise SQL support assistant.", max_tokens=140)
    for idx in range(10):
        mem.add_message("user", f"Turn {idx}: please check order #{100 + idx} status.")
    ctx = mem.get_context_messages()
    print("Context length:", len(ctx), "Total tokens:", mem.total_tokens())
