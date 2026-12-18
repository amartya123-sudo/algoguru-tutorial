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
                matches.append({"file": path.name, "score": score, "snippet": line.strip()})
    matches.sort(key=lambda x: x["score"], reverse=True)
    return {"query": query, "matches": matches[:5]}


def query_metrics(month: str, region: str) -> dict[str, Any]:
    records = json.loads((DATA_DIR / "metrics.json").read_text(encoding="utf-8"))
    for record in records:
        if record.get("month") == month and record.get("region") == region:
            return record
    raise ValueError(f"No metrics for {month} {region}")


def calculate(expression: str) -> dict[str, Any]:
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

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

    return {"expression": expression, "result": round(_eval(ast.parse(expression, mode="eval")), 6)}


def create_scoped_tools(
    master_tools: dict[str, Any], allowed_names: set[str]
) -> dict[str, Any]:
    """Return a subset of master_tools containing only allowed_names."""
    # TODO: Return dict of only permitted tools
    raise NotImplementedError("Implement create_scoped_tools")


def run_multi_agent_workflow(
    query: str,
    planner_llm: Any,
    researcher_llm: Any,
    analyst_llm: Any,
    critic_llm: Any,
) -> dict[str, Any]:
    """Coordinate Planner -> Researcher -> Analyst -> Critic with scoped tools."""
    # TODO:
    # 1. Create scoped registries: researcher={'search_docs'}, analyst={'query_metrics', 'calculate'}
    # 2. Ask planner_llm for sub-tasks
    # 3. Run each task with the corresponding specialist ReAct loop and collect trace
    # 4. Ask critic_llm to approve the synthesized final answer
    raise NotImplementedError("Implement run_multi_agent_workflow")


if __name__ == "__main__":
    print("Ready to wire run_multi_agent_workflow()")
