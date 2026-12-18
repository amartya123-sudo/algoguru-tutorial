def validate(namespace):
    results = namespace.get("results")

    assert results is not None, "Create a variable named results."
    assert isinstance(results, list), "results should be a list."
    assert len(results) > 0, "results should not be empty."

    return "Excellent! Object detection completed."
