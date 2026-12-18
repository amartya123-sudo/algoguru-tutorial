from typing import Any, Callable


def evaluate_agent(
    test_cases: list[dict[str, Any]],
    workflow_fn: Callable[[str], dict[str, Any]],
) -> dict[str, Any]:
    """Benchmark an agent workflow on tool recall, step efficiency, and answer checks."""
    # TODO: Execute workflow_fn(case['query']) for each test case and return aggregate metrics:
    # {"total_cases": ..., "pass_rate": ..., "avg_tool_recall": ..., "avg_steps": ..., "total_recoveries": ..., "results": [...]}
    raise NotImplementedError("Implement evaluate_agent")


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

    print(evaluate_agent(cases, mock_workflow))
