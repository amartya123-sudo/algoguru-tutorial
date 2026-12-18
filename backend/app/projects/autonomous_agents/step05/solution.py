import json
from typing import Any


def parse_simple_action(raw_text: str) -> dict[str, Any]:
    return json.loads(raw_text.strip())


def run_single_step(
    state: dict[str, Any], llm: Any, tools: dict[str, Any]
) -> dict[str, Any]:
    """Execute one Thought -> Action -> Observation cycle and update state."""
    state["step_count"] += 1
    raw_reply = llm.chat(state["messages"])
    state["messages"].append({"role": "assistant", "content": raw_reply})

    parsed = parse_simple_action(raw_reply)
    if "final_answer" in parsed and parsed["final_answer"] is not None:
        state["final_answer"] = str(parsed["final_answer"])
        return state

    action = parsed["action"]
    action_input = parsed.get("action_input", {})
    if action not in tools:
        raise ValueError(f"Unknown tool: {action}")

    result = tools[action](**action_input)
    state["observations"].append(
        {"step": state["step_count"], "tool": action, "args": action_input, "result": result}
    )
    state["messages"].append(
        {"role": "user", "content": f"Observation: {json.dumps(result)}"}
    )
    return state


if __name__ == "__main__":
    class StubLLM:
        def chat(self, messages: list[dict[str, str]]) -> str:
            return '{"thought": "compute", "action": "calculate", "action_input": {"expression": "100 - 99.7"}}'

    state = {
        "messages": [{"role": "user", "content": "What is 100 - 99.7?"}],
        "observations": [],
        "step_count": 0,
        "final_answer": None,
    }
    tools = {"calculate": lambda expression: {"result": round(100 - 99.7, 4)}}
    updated = run_single_step(state, StubLLM(), tools)

    assert updated["step_count"] == 1
    assert len(updated["observations"]) == 1
    assert updated["observations"][0]["result"]["result"] == 0.3
    assert updated["messages"][-1]["content"].startswith("Observation:")
    print("Updated state:", updated)
