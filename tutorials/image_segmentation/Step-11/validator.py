import numpy as np

def validate(namespace):
    pred_mask = namespace.get("pred_mask")
    inp_d = namespace.get("input_display")
    gt_d = namespace.get("gt_display")
    pred_d = namespace.get("pred_display")

    assert pred_mask is not None and pred_mask.shape == (1, 1, 64, 64), f"pred_mask shape must be (1, 1, 64, 64), got {pred_mask.shape if pred_mask is not None else None}."
    assert inp_d is not None and inp_d.ndim == 3, "input_display must be a 3D numpy array."
    assert gt_d is not None and gt_d.ndim == 2, "gt_display must be a 2D numpy array."
    assert pred_d is not None and pred_d.ndim == 2, "pred_display must be a 2D numpy array."
    assert set(np.unique(pred_d)).issubset({0.0, 1.0}), "pred_display must contain only 0.0 and 1.0."
    return "Excellent! Predictions prepared for visualization."
