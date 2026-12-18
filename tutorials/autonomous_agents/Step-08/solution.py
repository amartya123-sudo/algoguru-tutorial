class AgentMemory:
    """Maintains a pinned system prompt plus a sliding window of recent turns."""

    def __init__(self, system_prompt: str, max_history: int = 6) -> None:
        self.system_prompt = system_prompt
        self.max_history = max_history
        self._history: list[dict[str, str]] = []

    def add_message(self, role: str, content: str) -> None:
        """Append a conversation message and trim old turns beyond max_history."""
        self._history.append({"role": role, "content": content})
        if len(self._history) > self.max_history:
            self._history = self._history[-self.max_history :]

    def get_context_messages(self) -> list[dict[str, str]]:
        """Return pinned system prompt followed by bounded conversation history."""
        return [{"role": "system", "content": self.system_prompt}, *self._history]


if __name__ == "__main__":
    mem = AgentMemory("You are an Ops Agent.", max_history=4)
    for i in range(6):
        mem.add_message("user", f"Question {i}")

    ctx = mem.get_context_messages()
    assert len(ctx) == 5
    assert ctx[0]["role"] == "system"
    assert ctx[1]["content"] == "Question 2"
    assert ctx[-1]["content"] == "Question 5"
    print("Context messages:", ctx)
