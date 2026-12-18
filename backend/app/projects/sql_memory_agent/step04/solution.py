import math
from typing import Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool", "summary"]
    content: str


def estimate_message_tokens(message: dict[str, str]) -> int:
    """Deterministic token estimate: 4 framing tokens + ceil((len(role) + len(content)) / 4)."""
    role = str(message.get("role", ""))
    content = str(message.get("content", ""))
    return 4 + math.ceil((len(role) + len(content)) / 4)


class SlidingWindowMemory:
    """Short-term conversation buffer that pins the system prompt and enforces max_tokens."""

    def __init__(self, system_prompt: str, max_tokens: int = 400) -> None:
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")

        sys_msg = ChatMessage(role="system", content=system_prompt).model_dump()
        if estimate_message_tokens(sys_msg) > max_tokens:
            raise ValueError("max_tokens is too small to fit the pinned system prompt")

        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self._history: list[dict[str, str]] = []
        self.evicted_count = 0

    def _system_message(self) -> dict[str, str]:
        return {"role": "system", "content": self.system_prompt}

    def add_message(self, role: str, content: str) -> None:
        """Append a non-system turn and evict oldest turns until total_tokens() <= max_tokens."""
        if role == "system":
            raise ValueError("Cannot add a 'system' message; system prompt is pinned at initialization")

        msg = ChatMessage(role=role, content=str(content)).model_dump()
        self._history.append(msg)

        while len(self._history) > 1 and self.total_tokens() > self.max_tokens:
            self._history.pop(0)
            self.evicted_count += 1

        if self._history and self.total_tokens() > self.max_tokens:
            sys_tokens = estimate_message_tokens(self._system_message())
            available = self.max_tokens - sys_tokens
            last = self._history[-1]
            role_len = len(last["role"])
            min_turn_tokens = 4 + math.ceil(role_len / 4)
            if available < min_turn_tokens:
                self._history.pop()
                self.evicted_count += 1
            else:
                max_chars = max(0, (available - 4) * 4 - role_len)
                last["content"] = last["content"][:max_chars]

    def total_tokens(self) -> int:
        """Return total estimated tokens across pinned system prompt and retained turns."""
        return sum(estimate_message_tokens(m) for m in self.get_context_messages())

    def get_context_messages(self) -> list[dict[str, str]]:
        """Return pinned system message followed by retained recent turns in chronological order."""
        return [self._system_message(), *[dict(m) for m in self._history]]

    def clear(self) -> None:
        self._history.clear()


if __name__ == "__main__":
    mem = SlidingWindowMemory("You are a concise SQL support assistant.", max_tokens=140)
    for idx in range(10):
        mem.add_message("user", f"Turn {idx}: please check order #{100 + idx} status.")
    ctx = mem.get_context_messages()
    assert ctx[0]["role"] == "system"
    assert mem.total_tokens() <= 140
    assert mem.evicted_count > 0
    assert "Turn 9" in ctx[-1]["content"]
    print("Context length:", len(ctx), "Total tokens:", mem.total_tokens(), "Evicted:", mem.evicted_count)
