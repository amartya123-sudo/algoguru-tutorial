import json
import re
from dataclasses import dataclass
from typing import Any


class ActionParseError(ValueError):
    """Raised when an LLM response cannot be parsed into a valid agent action."""


@dataclass
class ToolCall:
    thought: str
    action: str
    action_input: dict[str, Any]


@dataclass
class FinalAnswer:
    thought: str
    answer: str


def _extract_json_text(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.search(
        r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL
    )
    if fence_match:
        return fence_match.group(1).strip()

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return cleaned[first_brace : last_brace + 1]
    return cleaned


def parse_agent_action(
    raw_text: str, allowed_tools: set[str]
) -> ToolCall | FinalAnswer:
    """Parse raw LLM output into a validated ToolCall or FinalAnswer."""
    if not raw_text or not raw_text.strip():
        raise ActionParseError("LLM output was empty")

    json_text = _extract_json_text(raw_text)
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ActionParseError(f"Invalid JSON action output: {exc}") from exc

    if not isinstance(payload, dict):
        raise ActionParseError("Parsed action must be a JSON object")

    thought = str(payload.get("thought", "")).strip()

    if "final_answer" in payload and payload["final_answer"] is not None:
        return FinalAnswer(thought=thought, answer=str(payload["final_answer"]))

    action = payload.get("action")
    action_input = payload.get("action_input")

    if not isinstance(action, str) or not action.strip():
        raise ActionParseError(
            "Action JSON must include either 'final_answer' or a non-empty 'action'"
        )
    if action not in allowed_tools:
        raise ActionParseError(
            f"Tool '{action}' is not allowed. Available tools: {sorted(allowed_tools)}"
        )
    if not isinstance(action_input, dict):
        raise ActionParseError("'action_input' must be a JSON object")

    return ToolCall(thought=thought, action=action, action_input=action_input)


if __name__ == "__main__":
    raw_tool = '```json\n{"thought": "Check metrics", "action": "query_metrics", "action_input": {"month": "2026-11"}}\n```'
    parsed = parse_agent_action(raw_tool, {"query_metrics", "calculate"})
    assert isinstance(parsed, ToolCall)
    assert parsed.action == "query_metrics"

    raw_final = '{"thought": "Done", "final_answer": "SLA breached at 0.30%"}'
    final = parse_agent_action(raw_final, {"query_metrics"})
    assert isinstance(final, FinalAnswer)

    print("Parsed ToolCall:", parsed)
    print("Parsed FinalAnswer:", final)
