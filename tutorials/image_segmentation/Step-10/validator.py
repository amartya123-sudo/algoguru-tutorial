def validate(namespace):
    fn = namespace.get("compute_iou")
    mean_iou = namespace.get("mean_iou")

    assert callable(fn), "compute_iou must be a function."
    assert isinstance(mean_iou, float), "mean_iou must be a float."
    assert 0.0 <= mean_iou <= 1.0, f"mean_iou must be between 0.0 and 1.0, got {mean_iou}."
    return "Superb! IoU metric evaluated across validation batches."
