import json
from typing import Any


def run_resilient_agent(
    query: str, llm: Any, tools: dict[str, Any], max_steps: int = 5
) -> dict[str, Any]:
    """Run an agent loop that converts parse and tool errors into observations."""
    state: dict[str, Any] = {
        "query": query,
        "messages": [{"role": "user", "content": query}],
        "observations": [],
        "step_count": 0,
        "error_recoveries": 0,
        "final_answer": None,
    }

    while state["final_answer"] is None and state["step_count"] < max_steps:
        state["step_count"] += 1
        raw_reply = llm.chat(state["messages"])
        state["messages"].append({"role": "assistant", "content": raw_reply})

        action_name = "unknown"
        try:
            parsed = json.loads(raw_reply.strip())
            if not isinstance(parsed, dict):
                raise ValueError("Action output must be a JSON object")

            if "final_answer" in parsed and parsed["final_answer"] is not None:
                state["final_answer"] = str(parsed["final_answer"])
                return state

            action_name = str(parsed["action"])
            action_input = parsed.get("action_input", {})
            if action_name not in tools:
                raise ValueError(f"Unknown tool '{action_name}'")
            if not isinstance(action_input, dict):
                raise ValueError("'action_input' must be an object")

            result = tools[action_name](**action_input)
            state["observations"].append(
                {
                    "step": state["step_count"],
                    "tool": action_name,
                    "result": result,
                    "is_error": False,
                }
            )
            state["messages"].append(
                {"role": "user", "content": f"Observation: {json.dumps(result)}"}
            )
        except Exception as exc:
            state["error_recoveries"] += 1
            err_msg = f"ToolError: {exc}. Fix your JSON or arguments and try again."
            state["observations"].append(
                {
                    "step": state["step_count"],
                    "tool": action_name,
                    "error": str(exc),
                    "is_error": True,
                }
            )
            state["messages"].append({"role": "user", "content": err_msg})

    return state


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

    res = run_resilient_agent(
        "Calculate error pct", RecoveringLLM(), {"calculate": safe_div}
    )
    assert res["error_recoveries"] == 1
    assert res["observations"][0]["is_error"] is True
    assert res["observations"][1]["is_error"] is False
    assert "0.3%" in res["final_answer"]
    print("Recovered cleanly:", res["final_answer"])
