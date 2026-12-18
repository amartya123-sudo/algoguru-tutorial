from ultralytics import YOLO

def validate(namespace):
    model = namespace.get("model")
    train_results = namespace.get("train_results")

    assert model is not None, "Create variable model."
    assert isinstance(model, YOLO), "model must be a YOLO instance."
    assert train_results is not None, "Execute model.train and store in train_results."

    return "Excellent! Model trained successfully."
