import json
import urllib.request
from typing import Any, Callable


def build_system_prompt(
    role_name: str, role_goal: str, schemas: list[dict[str, Any]]
) -> str:
    """Build a structured ReAct system prompt with available tool schemas."""
    tools_json = json.dumps(schemas, indent=2)
    return (
        f"You are the {role_name} agent.\n"
        f"Goal: {role_goal}\n\n"
        "Respond ONLY with a single valid JSON object in one of these two formats:\n"
        '1) Tool call: {"thought": "...", "action": "<tool_name>", "action_input": {...}}\n'
        '2) Final answer: {"thought": "...", "final_answer": "..."}\n\n'
        f"Available tools:\n{tools_json}\n"
    )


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
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0},
        }
        if self.transport is not None:
            data = self.transport(payload)
        else:
            req = urllib.request.Request(
                url=f"{self.base_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))

        return str(data["message"]["content"])


if __name__ == "__main__":
    captured_payloads: list[dict[str, Any]] = []

    def mock_transport(payload: dict[str, Any]) -> dict[str, Any]:
        captured_payloads.append(payload)
        return {"message": {"content": '{"thought":"ok","final_answer":"ready"}'}}

    prompt = build_system_prompt(
        "Analyst", "Compute SLA error rates", [{"name": "calculate"}]
    )
    client = LocalLLMClient(transport=mock_transport)
    reply = client.chat([{"role": "system", "content": prompt}])

    assert "calculate" in prompt
    assert captured_payloads[0]["options"]["temperature"] == 0
    assert "ready" in reply
    print("Prompt length:", len(prompt))
    print("Response:", reply)
