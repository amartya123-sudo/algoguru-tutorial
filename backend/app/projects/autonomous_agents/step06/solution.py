import json
from typing import Any


def run_react_agent(
    query: str, llm: Any, tools: dict[str, Any], max_steps: int = 6
) -> dict[str, Any]:
    """Run a multi-hop ReAct agent loop with max_steps and duplicate-call guards."""
    state: dict[str, Any] = {
        "query": query,
        "messages": [{"role": "user", "content": query}],
        "observations": [],
        "step_count": 0,
        "final_answer": None,
        "stopped_reason": None,
    }
    last_signature: tuple[str, str] | None = None

    while state["final_answer"] is None and state["step_count"] < max_steps:
        state["step_count"] += 1
        raw_reply = llm.chat(state["messages"])
        state["messages"].append({"role": "assistant", "content": raw_reply})
        parsed = json.loads(raw_reply.strip())

        if "final_answer" in parsed and parsed["final_answer"] is not None:
            state["final_answer"] = str(parsed["final_answer"])
            state["stopped_reason"] = "completed"
            return state

        action = parsed["action"]
        action_input = parsed.get("action_input", {})
        signature = (action, json.dumps(action_input, sort_keys=True))

        if signature == last_signature:
            state["stopped_reason"] = "duplicate_loop"
            state["final_answer"] = (
                "Stopped safely: detected repeated identical tool call."
            )
            return state
        last_signature = signature

        result = tools[action](**action_input)
        state["observations"].append(
            {"step": state["step_count"], "tool": action, "args": action_input, "result": result}
        )
        state["messages"].append(
            {"role": "user", "content": f"Observation: {json.dumps(result)}"}
        )

    if state["final_answer"] is None:
        state["stopped_reason"] = "max_steps"
        state["final_answer"] = "Stopped safely: reached maximum step limit."
    return state


if __name__ == "__main__":
    responses = iter(
        [
            '{"thought":"need policy","action":"search_docs","action_input":{"query":"SLA"}}',
            '{"thought":"need metrics","action":"query_metrics","action_input":{"month":"2026-11","region":"us-east"}}',
            '{"thought":"done","final_answer":"Error rate 0.30% breaches 0.10% SLA."}',
        ]
    )

    class ScriptedLLM:
        def chat(self, messages: list[dict[str, str]]) -> str:
            return next(responses)

    tools = {
        "search_docs": lambda query: {"sla_max_error_pct": 0.10},
        "query_metrics": lambda month, region: {"error_pct": 0.30},
    }
    result = run_react_agent("Did us-east breach SLA?", ScriptedLLM(), tools)
    assert result["stopped_reason"] == "completed"
    assert result["step_count"] == 3
    assert len(result["observations"]) == 2

    class InfiniteLoopLLM:
        def chat(self, messages: list[dict[str, str]]) -> str:
            return '{"thought":"repeat","action":"search_docs","action_input":{"query":"SLA"}}'

    loop_result = run_react_agent("Loop test", InfiniteLoopLLM(), tools, max_steps=5)
    assert loop_result["stopped_reason"] == "duplicate_loop"
    print("Multi-hop result:", result["final_answer"])
    print("Loop guard result:", loop_result["stopped_reason"])
