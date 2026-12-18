import json
from typing import Any


def parse_simple_action(raw_text: str) -> dict[str, Any]:
    return json.loads(raw_text.strip())


def run_single_step(state: dict[str, Any], llm: Any, tools: dict[str, Any]) -> dict[str, Any]:
    """Execute one Thought -> Action -> Observation cycle and update state."""
    # TODO:
    # 1. Increment state['step_count']
    # 2. Call llm.chat(state['messages']) and append assistant message
    # 3. Parse JSON; if 'final_answer' in parsed, set state['final_answer'] and return state
    # 4. Otherwise run tools[action](**action_input), append to state['observations'],
    #    and append {'role': 'user', 'content': f'Observation: {json.dumps(result)}'}
    raise NotImplementedError("Implement run_single_step")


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
    print("Updated state:", updated)
