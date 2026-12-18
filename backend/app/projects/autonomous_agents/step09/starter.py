import json
from typing import Any, Callable


def create_plan(query: str, planner_llm: Any) -> list[dict[str, Any]]:
    """Ask the planner LLM to decompose query into ordered role-assigned tasks."""
    # TODO: Call planner_llm.chat(...) and return normalized task list with status='pending'
    raise NotImplementedError("Implement create_plan")


def execute_plan(
    tasks: list[dict[str, Any]],
    role_runners: dict[str, Callable[[str, list[dict[str, Any]]], str]],
) -> list[dict[str, Any]]:
    """Execute each planned task with its assigned role runner and track outputs."""
    # TODO: Run role_runners[task['role']](task['goal'], completed_results),
    # mark task['status'] = 'completed', and attach task['output'].
    raise NotImplementedError("Implement execute_plan")


if __name__ == "__main__":
    class StubPlanner:
        def chat(self, messages: list[dict[str, str]]) -> str:
            return json.dumps({
                "tasks": [
                    {"id": 1, "goal": "Lookup SLA threshold", "role": "researcher"},
                    {"id": 2, "goal": "Compute Nov us-east error rate", "role": "analyst"},
                ]
            })

    plan = create_plan("Check SLA policy and compute Nov us-east error rate", StubPlanner())
    runners = {
        "researcher": lambda goal, prior: "SLA limit is 0.10% error rate",
        "analyst": lambda goal, prior: f"Computed 0.30% error rate (prior: {len(prior)} items)",
    }
    print("Completed plan:", execute_plan(plan, runners))
