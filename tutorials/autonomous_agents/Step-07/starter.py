import json
from typing import Any


def run_resilient_agent(
    query: str, llm: Any, tools: dict[str, Any], max_steps: int = 5
) -> dict[str, Any]:
    """Run an agent loop that converts parse and tool errors into observations."""
    # TODO: Handle json.JSONDecodeError, KeyError, TypeError, and ValueError
    # without crashing, feeding 'ToolError: ...' back to the LLM.
    raise NotImplementedError("Implement run_resilient_agent")


if __name__ == "__main__":
    responses = iter(
        [
            '{"thought":"wrong args","action":"calculate","action_input":{"expression":"3600 / 0"}}',
            '{"thought":"fix denominator","action":"calculate","action_input":{"expression":"(3600 / 1200000) * 100"}}',
            '{"thought":"done","final_answer":"Recovered and calculated 0.3%"}',
        ]
    )

    class RecoveringLLM:
        def chat(self, messages: list[dict[str, str]]) -> str:
            return next(responses)

    def safe_div(expression: str) -> dict[str, float]:
        if "/ 0" in expression:
            raise ValueError("Division by zero is not allowed")
        return {"result": 0.3}

    print(run_resilient_agent("Calculate error pct", RecoveringLLM(), {"calculate": safe_div}))
