def validate(namespace):
    results = namespace.get("results")
    result = namespace.get("result")

    assert results is not None, "Create a variable named results."
    assert result is not None, "Extract the first result into result."
    assert result.boxes is not None, "result should contain boxes."

    cls_ids = result.boxes.cls.tolist()
    for c in cls_ids:
        assert int(c) in [0, 2], f"Class {int(c)} detected, but expected 0 or 2."

    return "Excellent! Class filtering works."
