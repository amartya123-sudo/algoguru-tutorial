def validate(namespace):
    run_react_agent = namespace.get("run_react_agent")
    assert callable(run_react_agent), "Define 'run_react_agent'."
    replies = iter([
        '{"thought":"step1","action":"search_docs","action_input":{"query":"SLA"}}',
        '{"thought":"step2","action":"query_metrics","action_input":{"month":"2026-11","region":"us-east"}}',
        '{"thought":"done","final_answer":"Error rate 0.30% breaches 0.10% SLA."}',
    ])
    class ScriptedLLM:
        def chat(self, messages):
            return next(replies)
    class LoopLLM:
        def chat(self, messages):
            return '{"thought":"repeat","action":"search_docs","action_input":{"query":"SLA"}}'
    tools = {
        "search_docs": lambda query: {"sla": 0.10},
        "query_metrics": lambda month, region: {"error_pct": 0.30},
    }
    try:
        res = run_react_agent("Did us-east breach SLA?", ScriptedLLM(), tools)
        assert res.get("step_count") == 3 and res.get("stopped_reason") == "completed", "Multi-hop ReAct loop must finish in 3 steps."
        loop_res = run_react_agent("Loop", LoopLLM(), tools, max_steps=5)
        assert loop_res.get("stopped_reason") in ("duplicate_loop", "max_steps"), "Loop guard must stop repeated tool calls."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"ReAct loop validation failed: {exc}") from exc
    return "Great! Multi-hop ReAct loop and duplicate-call guard verified."
