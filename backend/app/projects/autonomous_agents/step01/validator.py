def validate(namespace):
    search_docs = namespace.get("search_docs")
    query_metrics = namespace.get("query_metrics")
    calculate = namespace.get("calculate")
    assert callable(search_docs), "Define a function named 'search_docs'."
    assert callable(query_metrics), "Define a function named 'query_metrics'."
    assert callable(calculate), "Define a function named 'calculate'."
    try:
        docs = search_docs("SLA uptime error rate")
        assert isinstance(docs, dict) and len(docs.get("matches", [])) > 0, "search_docs must return non-empty 'matches'."
        metrics = query_metrics("2026-11", "us-east")
        assert metrics.get("failed_requests") == 3600, "query_metrics('2026-11', 'us-east') must return failed_requests=3600."
        calc = calculate("(3600 / 1200000) * 100")
        assert abs(float(calc.get("result")) - 0.3) < 1e-6, "calculate('(3600 / 1200000) * 100') must return 0.3."
        unsafe_rejected = False
        try:
            calculate("__import__('os').system('echo hi')")
        except Exception:
            unsafe_rejected = True
        assert unsafe_rejected, "calculate() must reject non-arithmetic Python expressions safely via ast."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Tool execution failed: {exc}") from exc
    return "Excellent! All three deterministic agent tools work safely."
