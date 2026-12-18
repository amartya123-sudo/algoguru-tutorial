from typing import Any


class AgentMemory:
    """Maintains a pinned system prompt plus a sliding window of recent turns."""

    def __init__(self, system_prompt: str, max_history: int = 6) -> None:
        self.system_prompt = system_prompt
        self.max_history = max_history
        self._history: list[dict[str, str]] = []

    def add_message(self, role: str, content: str) -> None:
        """Append a conversation message and trim old turns beyond max_history."""
        # TODO: Append {"role": role, "content": content} and enforce max_history
        raise NotImplementedError("Implement add_message")

    def get_context_messages(self) -> list[dict[str, str]]:
        """Return pinned system prompt followed by bounded conversation history."""
        # TODO: Return [{"role": "system", "content": self.system_prompt}, *self._history]
        raise NotImplementedError("Implement get_context_messages")


if __name__ == "__main__":
    mem = AgentMemory("You are an Ops Agent.", max_history=4)
    for i in range(6):
        mem.add_message("user", f"Question {i}")
    print("Context messages:", mem.get_context_messages())
