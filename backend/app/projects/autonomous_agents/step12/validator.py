def validate(namespace):
    evaluate_agent = namespace.get("evaluate_agent")
    assert callable(evaluate_agent), "Define 'evaluate_agent'."
    cases = [{
        "id": "case-1",
        "query": "Check SLA breach",
        "expected_tools": ["search_docs", "query_metrics", "calculate"],
        "max_steps": 6,
        "expected_substrings": ["0.30%", "0.10%"],
    }]
    def mock_wf(q):
        return {
            "observations": [
                {"tool": "search_docs", "is_error": False},
                {"tool": "query_metrics", "is_error": False},
                {"tool": "calculate", "is_error": True},
                {"tool": "calculate", "is_error": False},
            ],
            "final_answer": "Error rate 0.30% vs 0.10% SLA.",
        }
    try:
        report = evaluate_agent(cases, mock_wf)
        assert report.get("pass_rate") == 1.0, "pass_rate must equal 1.0."
        assert report.get("avg_tool_recall") == 1.0, "avg_tool_recall must equal 1.0."
        assert report.get("total_recoveries") == 1, "total_recoveries must count error observations."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Evaluation harness validation failed: {exc}") from exc
    return "Congratulations! Autonomous Multi-Agent Trajectory Evaluation complete."
