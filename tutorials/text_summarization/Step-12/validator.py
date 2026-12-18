def validate(namespace):
    sum_fn = namespace.get("summarize")
    ev_fn = namespace.get("evaluate_summary")
    res = namespace.get("results")

    assert callable(sum_fn), "summarize must be a callable function."
    assert callable(ev_fn), "evaluate_summary must be a callable function."
    assert isinstance(res, list) and len(res) == 2, "results must be a list of 2 entries."
    for r in res:
        assert "input" in r and "summary" in r, "Each result entry must have 'input' and 'summary'."
        assert isinstance(r["summary"], str) and len(r["summary"].strip()) > 0, "summary must be non-empty."
    return "Congratulations! You completed the Text Summarization project."
