import json
from typing import Any, Callable


def create_plan(query: str, planner_llm: Any) -> list[dict[str, Any]]:
    """Ask the planner LLM to decompose query into ordered role-assigned tasks."""
    raw = planner_llm.chat(
        [
            {
                "role": "system",
                "content": 'Decompose the request into JSON: {"tasks":[{"id":1,"goal":"...","role":"researcher|analyst"}]}',
            },
            {"role": "user", "content": query},
        ]
    )
    payload = json.loads(raw.strip())
    tasks = []
    for idx, item in enumerate(payload.get("tasks", []), start=1):
        tasks.append(
            {
                "id": item.get("id", idx),
                "goal": item["goal"],
                "role": item["role"],
                "status": "pending",
                "output": None,
            }
        )
    return tasks


def execute_plan(
    tasks: list[dict[str, Any]],
    role_runners: dict[str, Callable[[str, list[dict[str, Any]]], str]],
) -> list[dict[str, Any]]:
    """Execute each planned task with its assigned role runner and track outputs."""
    completed_outputs: list[dict[str, Any]] = []
    for task in tasks:
        role = task["role"]
        if role not in role_runners:
            raise ValueError(f"No runner registered for role '{role}'")
        output = role_runners[role](task["goal"], completed_outputs)
        task["output"] = output
        task["status"] = "completed"
        completed_outputs.append(
            {"id": task["id"], "role": role, "goal": task["goal"], "output": output}
        )
    return tasks


if __name__ == "__main__":
    class StubPlanner:
        def chat(self, messages: list[dict[str, str]]) -> str:
            return json.dumps(
                {
                    "tasks": [
                        {"id": 1, "goal": "Lookup SLA threshold", "role": "researcher"},
                        {
                            "id": 2,
                            "goal": "Compute Nov us-east error rate",
                            "role": "analyst",
                        },
                    ]
                }
            )

    plan = create_plan(
        "Check SLA policy and compute Nov us-east error rate", StubPlanner()
    )
    runners = {
        "researcher": lambda goal, prior: "SLA limit is 0.10% error rate",
        "analyst": lambda goal, prior: f"Computed 0.30% error rate (prior: {len(prior)} items)",
    }
    completed = execute_plan(plan, runners)
    assert all(t["status"] == "completed" for t in completed)
    assert "prior: 1 items" in completed[1]["output"]
    print("Completed plan:", completed)
