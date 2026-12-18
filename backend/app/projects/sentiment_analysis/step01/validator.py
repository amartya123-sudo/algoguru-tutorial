def validate(namespace):
    pipeline = namespace.get("pipeline")
    torch = namespace.get("torch")

    assert pipeline is not None, "Import pipeline from transformers."
    assert callable(pipeline), "pipeline should be a callable function."
    assert torch is not None, "Import torch."

    return "Excellent! NLP libraries imported successfully."
