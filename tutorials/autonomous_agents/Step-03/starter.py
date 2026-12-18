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


def parse_agent_action(
    raw_text: str, allowed_tools: set[str]
) -> ToolCall | FinalAnswer:
    """Parse raw LLM output into a validated ToolCall or FinalAnswer."""
    # TODO: Remove ```json fences if present, json.loads(), validate keys and allowed_tools
    raise NotImplementedError("Implement parse_agent_action")


if __name__ == "__main__":
    raw_tool = '```json\n{"thought": "Check metrics", "action": "query_metrics", "action_input": {"month": "2026-11"}}\n```'
    parsed = parse_agent_action(raw_tool, {"query_metrics", "calculate"})
    print("Parsed:", parsed)
