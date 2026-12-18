import json

def validate(namespace):
    create_scoped_tools = namespace.get("create_scoped_tools")
    run_multi_agent_workflow = namespace.get("run_multi_agent_workflow")
    assert callable(create_scoped_tools), "Define 'create_scoped_tools'."
    assert callable(run_multi_agent_workflow), "Define 'run_multi_agent_workflow'."
    class SeqLLM:
        def __init__(self, replies):
            self._it = iter(replies)
        def chat(self, messages):
            return next(self._it)
    try:
        scoped = create_scoped_tools({"search_docs": lambda: 1, "calculate": lambda: 2}, {"search_docs"})
        assert list(scoped.keys()) == ["search_docs"], "create_scoped_tools must isolate permitted tools only."
        planner = SeqLLM([json.dumps({"tasks": [
            {"id": 1, "goal": "Find SLA threshold", "role": "researcher"},
            {"id": 2, "goal": "Compute Nov us-east error rate", "role": "analyst"},
        ]})])
        researcher = SeqLLM([
            '{"thought":"search","action":"search_docs","action_input":{"query":"SLA error rate"}}',
            '{"thought":"done","final_answer":"Max error rate is 0.10%."}',
        ])
        analyst = SeqLLM([
            '{"thought":"metrics","action":"query_metrics","action_input":{"month":"2026-11","region":"us-east"}}',
            '{"thought":"calc","action":"calculate","action_input":{"expression":"(3600 / 1200000) * 100"}}',
            '{"thought":"done","final_answer":"Nov us-east error rate is 0.30%."}',
        ])
        critic = SeqLLM(['{"approved": true, "feedback": "Verified."}'])
        out = run_multi_agent_workflow("Check Nov us-east SLA", planner, researcher, analyst, critic)
        assert out.get("approved") is True, "Workflow output must be approved by Critic."
        assert [t["role"] for t in out.get("trace", [])] == ["researcher", "analyst"], "Trace must show researcher -> analyst handoff."
        assert "0.30%" in out.get("final_answer", ""), "Final answer must report computed 0.30% error rate."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Multi-agent workflow validation failed: {exc}") from exc
    return "Excellent! End-to-end multi-agent handoff and least-privilege scoping verified."
