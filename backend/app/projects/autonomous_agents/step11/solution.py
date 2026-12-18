import ast
import json
import operator
from pathlib import Path
from typing import Any


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/autonomous_agents"),
        Path("tutorials/autonomous_agents/data"),
        Path("data"),
    ):
        if (candidate / "runbooks").exists():
            return candidate
    if "__file__" in globals():
        return Path(__file__).resolve().parent.parent / "data"
    return Path("/app/app/project_data/autonomous_agents")


DATA_DIR = resolve_data_dir()


def search_docs(query: str) -> dict[str, Any]:
    keywords = [w.strip(".,?!").lower() for w in query.split() if len(w.strip()) > 2]
    matches = []
    for path in sorted((DATA_DIR / "runbooks").glob("*.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            score = sum(1 for kw in keywords if kw in line.lower())
            if score > 0:
                matches.append(
                    {"file": path.name, "score": score, "snippet": line.strip()}
                )
    matches.sort(key=lambda x: x["score"], reverse=True)
    return {"query": query, "matches": matches[:5]}


def query_metrics(month: str, region: str) -> dict[str, Any]:
    records = json.loads((DATA_DIR / "metrics.json").read_text(encoding="utf-8"))
    for record in records:
        if record.get("month") == month and record.get("region") == region:
            return record
    raise ValueError(f"No metrics for {month} {region}")


def calculate(expression: str) -> dict[str, Any]:
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            r = _eval(node.right)
            if isinstance(node.op, ast.Div) and r == 0:
                raise ValueError("Division by zero")
            return ops[type(node.op)](_eval(node.left), r)
        raise ValueError("Invalid expression")

    return {
        "expression": expression,
        "result": round(_eval(ast.parse(expression, mode="eval")), 6),
    }


def create_scoped_tools(
    master_tools: dict[str, Any], allowed_names: set[str]
) -> dict[str, Any]:
    """Return a subset of master_tools containing only allowed_names."""
    return {
        name: fn for name, fn in master_tools.items() if name in allowed_names
    }


def _run_specialist(
    role: str,
    goal: str,
    prior_context: list[dict[str, Any]],
    llm: Any,
    scoped_tools: dict[str, Any],
    max_steps: int = 4,
) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": f"Role: {role}. Tools: {sorted(scoped_tools)}"},
        {
            "role": "user",
            "content": json.dumps({"goal": goal, "prior_context": prior_context}),
        },
    ]
    observations: list[dict[str, Any]] = []
    for step in range(1, max_steps + 1):
        raw = llm.chat(messages)
        messages.append({"role": "assistant", "content": raw})
        try:
            parsed = json.loads(raw.strip())
            if "final_answer" in parsed and parsed["final_answer"] is not None:
                return {
                    "role": role,
                    "answer": str(parsed["final_answer"]),
                    "observations": observations,
                    "steps": step,
                }
            action = parsed["action"]
            if action not in scoped_tools:
                raise PermissionError(
                    f"Role '{role}' is not permitted to invoke tool '{action}'"
                )
            res = scoped_tools[action](**parsed.get("action_input", {}))
            observations.append(
                {"agent": role, "tool": action, "result": res, "is_error": False}
            )
            messages.append(
                {"role": "user", "content": f"Observation: {json.dumps(res)}"}
            )
        except Exception as exc:
            observations.append(
                {"agent": role, "tool": "unknown", "error": str(exc), "is_error": True}
            )
            messages.append({"role": "user", "content": f"ToolError: {exc}"})

    return {
        "role": role,
        "answer": "Max specialist steps reached.",
        "observations": observations,
        "steps": max_steps,
    }


def run_multi_agent_workflow(
    query: str,
    planner_llm: Any,
    researcher_llm: Any,
    analyst_llm: Any,
    critic_llm: Any,
) -> dict[str, Any]:
    """Coordinate Planner -> Researcher -> Analyst -> Critic with scoped tools."""
    master_tools = {
        "search_docs": search_docs,
        "query_metrics": query_metrics,
        "calculate": calculate,
    }
    researcher_tools = create_scoped_tools(master_tools, {"search_docs"})
    analyst_tools = create_scoped_tools(master_tools, {"query_metrics", "calculate"})

    plan_payload = json.loads(
        planner_llm.chat([{"role": "user", "content": query}]).strip()
    )
    tasks = plan_payload["tasks"]

    trace: list[dict[str, Any]] = []
    all_observations: list[dict[str, Any]] = []
    role_outputs: list[dict[str, Any]] = []

    for task in tasks:
        role = task["role"]
        if role == "researcher":
            res = _run_specialist(
                "researcher", task["goal"], role_outputs, researcher_llm, researcher_tools
            )
        elif role == "analyst":
            res = _run_specialist(
                "analyst", task["goal"], role_outputs, analyst_llm, analyst_tools
            )
        else:
            raise ValueError(f"Unsupported specialist role: {role}")

        trace.append({"task_id": task["id"], "role": role, "steps": res["steps"]})
        all_observations.extend(res["observations"])
        role_outputs.append({"role": role, "answer": res["answer"]})

    draft_answer = " | ".join(item["answer"] for item in role_outputs)
    critic_verdict = json.loads(
        critic_llm.chat(
            [
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "query": query,
                            "observations": all_observations,
                            "draft_answer": draft_answer,
                        }
                    ),
                }
            ]
        ).strip()
    )

    return {
        "query": query,
        "trace": trace,
        "observations": all_observations,
        "approved": bool(critic_verdict.get("approved", False)),
        "final_answer": draft_answer,
    }


if __name__ == "__main__":
    class SeqLLM:
        def __init__(self, replies: list[str]) -> None:
            self._it = iter(replies)

        def chat(self, messages: list[dict[str, str]]) -> str:
            return next(self._it)

    planner = SeqLLM(
        [
            json.dumps(
                {
                    "tasks": [
                        {"id": 1, "goal": "Find SLA error threshold", "role": "researcher"},
                        {"id": 2, "goal": "Compute Nov us-east error rate", "role": "analyst"},
                    ]
                }
            )
        ]
    )
    researcher = SeqLLM(
        [
            '{"thought":"search sla","action":"search_docs","action_input":{"query":"SLA error rate"}}',
            '{"thought":"found","final_answer":"Max allowed error rate is 0.10% (SEV-1)."}',
        ]
    )
    analyst = SeqLLM(
        [
            '{"thought":"get metrics","action":"query_metrics","action_input":{"month":"2026-11","region":"us-east"}}',
            '{"thought":"compute pct","action":"calculate","action_input":{"expression":"(3600 / 1200000) * 100"}}',
            '{"thought":"done","final_answer":"Nov us-east error rate is 0.30%, breaching SLA."}',
        ]
    )
    critic = SeqLLM(['{"approved": true, "feedback": "All numbers match observations."}'])

    output = run_multi_agent_workflow(
        "Check Nov us-east SLA breach", planner, researcher, analyst, critic
    )
    assert output["approved"] is True
    assert [t["role"] for t in output["trace"]] == ["researcher", "analyst"]
    assert "0.30%" in output["final_answer"]
    assert len(create_scoped_tools({"search_docs": search_docs, "calculate": calculate}, {"search_docs"})) == 1
    print("Workflow output:", output["final_answer"])
