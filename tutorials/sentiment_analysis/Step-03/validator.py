def validate(namespace):
    results = namespace.get("results")

    assert results is not None, "Create variable results."
    assert isinstance(results, list), "results should be a list."
    assert len(results) == 3, "results should contain 3 predictions for the 3 input texts."
    for res in results:
        assert "label" in res, "Each result must have a 'label'."
        assert "score" in res, "Each result must have a 'score'."

    return "Great! Batch processing executed successfully."
