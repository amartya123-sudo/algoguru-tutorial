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
    """Search local runbook documents for lines matching query keywords."""
    # TODO: Scan DATA_DIR / "runbooks"/*.txt, score lines by keyword matches,
    # and return {"query": query, "matches": [{"file": ..., "score": ..., "snippet": ...}]}
    raise NotImplementedError("Implement search_docs")


def query_metrics(month: str, region: str) -> dict[str, Any]:
    """Fetch telemetry metrics for a given month and region from metrics.json."""
    # TODO: Read DATA_DIR / "metrics.json" and return the matching record dict
    # or {"error": f"No metrics found for {month} in {region}"}
    raise NotImplementedError("Implement query_metrics")


def calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate a basic arithmetic expression without using eval()."""
    # TODO: Parse expression with ast.parse(..., mode="eval") supporting +, -, *, /
    # and return {"expression": expression, "result": round(value, 6)}
    raise NotImplementedError("Implement calculate")


if __name__ == "__main__":
    docs = search_docs("SLA uptime error rate")
    metrics = query_metrics("2026-11", "us-east")
    calc = calculate("(3600 / 1200000) * 100")
    print("Docs:", docs)
    print("Metrics:", metrics)
    print("Calc:", calc)
