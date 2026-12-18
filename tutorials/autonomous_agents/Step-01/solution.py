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

_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ValueError("Division by zero is not allowed")
        return _ALLOWED_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return _ALLOWED_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


def search_docs(query: str) -> dict[str, Any]:
    """Search local runbook documents for lines matching query keywords."""
    keywords = [w.strip(".,?!").lower() for w in query.split() if len(w.strip()) > 2]
    runbooks_dir = DATA_DIR / "runbooks"
    matches: list[dict[str, Any]] = []

    for path in sorted(runbooks_dir.glob("*.txt")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            lower_line = line.lower()
            score = sum(1 for kw in keywords if kw in lower_line)
            if score > 0:
                matches.append(
                    {"file": path.name, "score": score, "snippet": line.strip()}
                )

    matches.sort(key=lambda item: item["score"], reverse=True)
    return {"query": query, "matches": matches[:5]}


def query_metrics(month: str, region: str) -> dict[str, Any]:
    """Fetch telemetry metrics for a given month and region from metrics.json."""
    records = json.loads((DATA_DIR / "metrics.json").read_text(encoding="utf-8"))
    for record in records:
        if record.get("month") == month and record.get("region") == region:
            return record
    raise ValueError(f"No metrics found for month={month}, region={region}")


def calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate a basic arithmetic expression without using eval()."""
    tree = ast.parse(expression.strip(), mode="eval")
    value = _eval_ast_node(tree)
    return {"expression": expression, "result": round(value, 6)}


if __name__ == "__main__":
    docs = search_docs("SLA uptime error rate")
    metrics = query_metrics("2026-11", "us-east")
    calc = calculate("(3600 / 1200000) * 100")

    assert len(docs["matches"]) > 0
    assert metrics["failed_requests"] == 3600
    assert calc["result"] == 0.3
    print("Docs:", docs)
    print("Metrics:", metrics)
    print("Calc:", calc)
