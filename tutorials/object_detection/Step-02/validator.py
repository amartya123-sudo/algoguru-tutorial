from ultralytics import YOLO

def validate(namespace):
    model = namespace.get("model")

    assert model is not None, "Create a variable named model."
    assert isinstance(model, YOLO), "model must be a YOLO instance."

    return "Great! Pretrained YOLO model loaded."
