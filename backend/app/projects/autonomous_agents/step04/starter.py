import json
import urllib.request
from typing import Any, Callable


def build_system_prompt(
    role_name: str, role_goal: str, schemas: list[dict[str, Any]]
) -> str:
    """Build a structured ReAct system prompt with available tool schemas."""
    # TODO: Return a clear system prompt naming the role, goal, JSON schema rules,
    # and serialized tool schemas.
    raise NotImplementedError("Implement build_system_prompt")


class LocalLLMClient:
    """Client for local Ollama /api/chat with optional offline transport hook."""

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.transport = transport

    def chat(self, messages: list[dict[str, str]]) -> str:
        """Send messages to Ollama /api/chat at temperature=0 and return text."""
        # TODO: Build request payload {"model": self.model, "messages": messages, "stream": False, "options": {"temperature": 0}}
        # Use self.transport(payload) if provided, else POST via urllib.request.
        raise NotImplementedError("Implement LocalLLMClient.chat")


if __name__ == "__main__":
    prompt = build_system_prompt("Analyst", "Compute SLA error rates", [{"name": "calculate"}])
    client = LocalLLMClient(
        transport=lambda p: {"message": {"content": '{"thought":"ok","final_answer":"ready"}'}}
    )
    print("Prompt length:", len(prompt))
    print("Response:", client.chat([{"role": "system", "content": prompt}]))
