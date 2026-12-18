import torch

def validate(namespace):
    fn = namespace.get("segment_image")
    result = namespace.get("result")
    res_sq = namespace.get("result_squeezed")

    assert callable(fn), "segment_image must be a function."
    assert isinstance(result, torch.Tensor) and result.shape == (1, 1, 64, 64), f"result shape must be (1, 1, 64, 64), got {result.shape if result is not None else None}."
    assert isinstance(res_sq, torch.Tensor) and res_sq.shape == (64, 64), f"result_squeezed shape must be (64, 64), got {res_sq.shape if res_sq is not None else None}."
    assert set(torch.unique(result).tolist()).issubset({0.0, 1.0}), "result must contain only binary values 0.0 and 1.0."
    return "Congratulations! You completed the Medical Image Segmentation project."
