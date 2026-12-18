def validate(namespace):
    r1 = namespace.get("rouge1")
    r2 = namespace.get("rouge2")
    rL = namespace.get("rougeL")

    assert isinstance(r1, float) and 0.0 <= r1 <= 1.0, "rouge1 must be a float between 0 and 1."
    assert isinstance(r2, float) and 0.0 <= r2 <= 1.0, "rouge2 must be a float between 0 and 1."
    assert isinstance(rL, float) and 0.0 <= rL <= 1.0, "rougeL must be a float between 0 and 1."
    return "Excellent! ROUGE metrics computed successfully."
