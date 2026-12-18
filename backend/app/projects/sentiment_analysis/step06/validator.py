def validate(namespace):
    id2label = namespace.get("id2label")
    label = namespace.get("label")
    confidence = namespace.get("confidence")

    assert id2label is not None, "Create variable id2label."
    assert isinstance(id2label, dict), "id2label must be a dictionary."
    assert label is not None, "Create variable label."
    assert label in ["POSITIVE", "NEGATIVE"], "label must be 'POSITIVE' or 'NEGATIVE'."
    assert confidence is not None, "Create variable confidence."
    assert isinstance(confidence, float), "confidence must be a float."
    assert 0.0 <= confidence <= 1.0, "confidence must be between 0.0 and 1.0."

    return "Awesome! Class indices mapped to human-readable labels."
