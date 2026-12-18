def validate(namespace):
    run_single_step = namespace.get("run_single_step")
    assert callable(run_single_step), "Define 'run_single_step'."
    class StubLLM:
        def chat(self, messages):
            return '{"thought": "compute", "action": "calculate", "action_input": {"expression": "100 - 99.7"}}'
    state = {
        "messages": [{"role": "user", "content": "What is 100 - 99.7?"}],
        "observations": [],
        "step_count": 0,
        "final_answer": None,
    }
    tools = {"calculate": lambda expression: {"result": 0.3}}
    try:
        updated = run_single_step(state, StubLLM(), tools)
        assert updated.get("step_count") == 1, "Increment step_count by 1."
        assert len(updated.get("observations", [])) == 1, "Record the tool output in state['observations']."
        assert updated["messages"][-1]["content"].startswith("Observation:"), "Append formatted Observation message."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Single step failed: {exc}") from exc
    return "Nice! Single Thought -> Action -> Observation step works."
