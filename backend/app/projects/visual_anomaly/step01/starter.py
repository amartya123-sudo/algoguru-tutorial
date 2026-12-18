from pathlib import Path
import numpy as np
from PIL import Image
import torch


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/visual_anomaly"),
        Path("tutorials/visual_anomaly/data"),
        Path("data"),
    ):
        if (candidate / "labels.json").exists():
            return candidate
    if "__file__" in globals():
        here = Path(__file__).resolve()
        for parent in here.parents:
            cand1 = parent / "project_data" / "visual_anomaly"
            if (cand1 / "labels.json").exists():
                return cand1
            cand2 = parent / "data"
            if (cand2 / "labels.json").exists():
                return cand2
    return Path("/app/app/project_data/visual_anomaly")


DATA_DIR = resolve_data_dir()


def load_surface_split(
    split_name: str, data_dir: Path | str | None = None
) -> torch.Tensor:
    """Load PNG patches from a split directory into a normalized float32 tensor.

    Args:
        split_name: One of 'normal', 'val_clean', 'val_defect', or 'val_masks'.
        data_dir: Optional root directory containing the split subdirectories.

    Returns:
        For RGB splits: tensor of shape (N, 3, 32, 32) in [0.0, 1.0].
        For 'val_masks': binary float32 tensor of shape (N, 1, 32, 32) in {0.0, 1.0}.
    """
    # TODO: Validate split_name, locate sorted *.png files under base_dir / split_name,
    # load each image with PIL.Image.open (without cv2), convert RGB -> (3, H, W)
    # normalized to [0, 1], or val_masks -> binary (1, H, W), and stack into torch.float32.
    raise NotImplementedError("Implement load_surface_split")


if __name__ == "__main__":
    normal = load_surface_split("normal")
    val_clean = load_surface_split("val_clean")
    val_defect = load_surface_split("val_defect")
    print("normal:", tuple(normal.shape), normal.dtype, float(normal.min()), float(normal.max()))
    print("val_clean:", tuple(val_clean.shape))
    print("val_defect:", tuple(val_defect.shape))
