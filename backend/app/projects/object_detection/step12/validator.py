from collections import Counter
from ultralytics import YOLO

def validate(namespace):
    required = ["model", "results", "counts", "calculate_iou"]
    missing = [name for name in required if name not in namespace]

    assert not missing, "Missing required objects: " + ", ".join(missing)
    assert isinstance(namespace["model"], YOLO), "model must be a YOLO instance."
    assert isinstance(namespace["results"], list), "results must be a list."
    assert isinstance(namespace["counts"], Counter), "counts must be a Counter object."
    assert callable(namespace["calculate_iou"]), "calculate_iou must be a function."

    return "Congratulations! You completed the Object Detection project."
