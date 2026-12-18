import json

def validate(namespace):
    create_plan = namespace.get("create_plan")
    execute_plan = namespace.get("execute_plan")
    assert callable(create_plan) and callable(execute_plan), "Define 'create_plan' and 'execute_plan'."
    class StubPlanner:
        def chat(self, messages):
            return json.dumps({
                "tasks": [
                    {"id": 1, "goal": "Find SLA", "role": "researcher"},
                    {"id": 2, "goal": "Calc error", "role": "analyst"},
                ]
            })
    runners = {
        "researcher": lambda goal, prior: "SLA is 0.10%",
        "analyst": lambda goal, prior: f"0.30% after {len(prior)} prior step",
    }
    try:
        plan = create_plan("Check SLA and error rate", StubPlanner())
        assert len(plan) == 2 and all(t.get("status") == "pending" for t in plan), "create_plan must normalize tasks as pending."
        done = execute_plan(plan, runners)
        assert all(t.get("status") == "completed" for t in done), "execute_plan must mark every task completed."
        assert "1 prior step" in done[1]["output"], "Pass prior outputs to subsequent role runners."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Planner-Executor validation failed: {exc}") from exc
    return "Awesome! Plan-and-Execute decomposition workflow verified."
