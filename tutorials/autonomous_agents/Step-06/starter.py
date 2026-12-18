import json
from typing import Any


def run_react_agent(
    query: str, llm: Any, tools: dict[str, Any], max_steps: int = 6
) -> dict[str, Any]:
    """Run a multi-hop ReAct agent loop with max_steps and duplicate-call guards."""
    # TODO: Initialize state with messages, observations, step_count=0, final_answer=None,
    # stopped_reason=None. Loop up to max_steps, detect repeated consecutive calls,
    # and return the completed state.
    raise NotImplementedError("Implement run_react_agent")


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
    print(run_react_agent("Did us-east breach SLA?", ScriptedLLM(), tools))
