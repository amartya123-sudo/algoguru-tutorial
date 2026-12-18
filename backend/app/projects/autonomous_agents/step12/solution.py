from typing import Any, Callable


def evaluate_agent(
    test_cases: list[dict[str, Any]],
    workflow_fn: Callable[[str], dict[str, Any]],
) -> dict[str, Any]:
    """Benchmark an agent workflow on tool recall, step efficiency, and answer checks."""
    results: list[dict[str, Any]] = []
    total_recall = 0.0
    total_steps = 0
    total_recoveries = 0
    passed_count = 0

    for case in test_cases:
        run = workflow_fn(case["query"])
        observations = run.get("observations", [])
        final_answer = str(run.get("final_answer") or "")

        used_tools = {
            obs["tool"] for obs in observations if not obs.get("is_error", False)
        }
        expected_tools = set(case.get("expected_tools", []))
        tool_recall = (
            len(used_tools & expected_tools) / len(expected_tools)
            if expected_tools
            else 1.0
        )

        steps_taken = len(observations)
        within_budget = steps_taken <= case.get("max_steps", 10)
        answer_ok = all(
            sub.lower() in final_answer.lower()
            for sub in case.get("expected_substrings", [])
        )
        recoveries = sum(1 for obs in observations if obs.get("is_error", False))
        case_passed = (tool_recall == 1.0) and within_budget and answer_ok

        if case_passed:
            passed_count += 1
        total_recall += tool_recall
        total_steps += steps_taken
        total_recoveries += recoveries

        results.append(
            {
                "id": case["id"],
                "passed": case_passed,
                "tool_recall": round(tool_recall, 4),
                "steps_taken": steps_taken,
                "recoveries": recoveries,
            }
        )

    n = len(test_cases) or 1
    return {
        "total_cases": len(test_cases),
        "pass_rate": round(passed_count / n, 4),
        "avg_tool_recall": round(total_recall / n, 4),
        "avg_steps": round(total_steps / n, 2),
        "total_recoveries": total_recoveries,
        "results": results,
    }


if __name__ == "__main__":
    cases = [
        {
            "id": "case-1",
            "query": "Check Nov us-east SLA breach",
            "expected_tools": ["search_docs", "query_metrics", "calculate"],
            "max_steps": 6,
            "expected_substrings": ["0.30%", "0.10%"],
        }
    ]

    def mock_workflow(query: str) -> dict[str, Any]:
        return {
            "observations": [
                {"tool": "search_docs", "is_error": False},
                {"tool": "query_metrics", "is_error": False},
                {"tool": "calculate", "is_error": True},
                {"tool": "calculate", "is_error": False},
            ],
            "final_answer": "Nov us-east hit 0.30% error rate vs 0.10% SLA.",
        }

    report = evaluate_agent(cases, mock_workflow)
    assert report["pass_rate"] == 1.0
    assert report["avg_tool_recall"] == 1.0
    assert report["total_recoveries"] == 1
    print("Evaluation Report:", report)
