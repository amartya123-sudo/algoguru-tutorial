import torch
from torch.utils.data import Dataset

def validate(namespace):
    cls = namespace.get("SyntheticSegDataset")
    dataset = namespace.get("dataset")
    sample_image = namespace.get("sample_image")
    sample_mask = namespace.get("sample_mask")

    assert cls is not None and issubclass(cls, Dataset), "SyntheticSegDataset must inherit from Dataset."
    assert dataset is not None and len(dataset) == 200, "dataset must have 200 samples."
    assert isinstance(sample_image, torch.Tensor) and sample_image.shape == (3, 64, 64), f"sample_image must be (3, 64, 64), got {sample_image.shape}."
    assert isinstance(sample_mask, torch.Tensor) and sample_mask.shape == (1, 64, 64), f"sample_mask must be (1, 64, 64), got {sample_mask.shape}."
    return "Excellent! Custom segmentation dataset created."
