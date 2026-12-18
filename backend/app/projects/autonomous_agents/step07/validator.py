def validate(namespace):
    run_resilient_agent = namespace.get("run_resilient_agent")
    assert callable(run_resilient_agent), "Define 'run_resilient_agent'."
    replies = iter([
        '{"thought":"bad","action":"calculate","action_input":{"expression":"1 / 0"}}',
        '{"thought":"fixed","action":"calculate","action_input":{"expression":"3600 / 12000"}}',
        '{"thought":"done","final_answer":"Recovered 0.3%"}',
    ])
    class RecoveringLLM:
        def chat(self, messages):
            return next(replies)
    def safe_calc(expression):
        if "/ 0" in expression:
            raise ValueError("Division by zero")
        return {"result": 0.3}
    try:
        res = run_resilient_agent("Calc", RecoveringLLM(), {"calculate": safe_calc})
        assert res.get("error_recoveries", 0) >= 1, "Must record error recovery when tool raises."
        assert res.get("observations")[0].get("is_error") is True, "First observation must have is_error=True."
        assert "0.3" in str(res.get("final_answer", "")), "Agent must recover and complete final_answer."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Error recovery validation failed: {exc}") from exc
    return "Excellent! Error-as-observation self-correction verified."
