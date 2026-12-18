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
_VALID_SPLITS = {"normal", "val_clean", "val_defect", "val_masks"}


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
    if split_name not in _VALID_SPLITS:
        raise ValueError(
            f"Unsupported split '{split_name}'. Expected one of {sorted(_VALID_SPLITS)}."
        )

    base_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    split_dir = base_dir / split_name
    if not split_dir.is_dir():
        raise ValueError(f"Split directory not found: {split_dir}")

    paths = sorted(split_dir.glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG images found in split directory: {split_dir}")

    tensors: list[torch.Tensor] = []
    for img_path in paths:
        with Image.open(img_path) as img:
            if split_name == "val_masks":
                gray = np.asarray(img.convert("L"), dtype=np.float32)
                binary = (gray > 127.0).astype(np.float32)[None, :, :]
                tensors.append(torch.from_numpy(binary))
            else:
                rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
                chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
                tensors.append(torch.from_numpy(chw))

    return torch.stack(tensors, dim=0).to(dtype=torch.float32)


if __name__ == "__main__":
    normal = load_surface_split("normal")
    val_clean = load_surface_split("val_clean")
    val_defect = load_surface_split("val_defect")
    assert normal.shape == (30, 3, 32, 32)
    assert val_clean.shape == (8, 3, 32, 32)
    assert val_defect.shape == (8, 3, 32, 32)
    assert normal.dtype == torch.float32
    assert 0.0 <= float(normal.min()) and float(normal.max()) <= 1.0
    print("normal:", tuple(normal.shape), normal.dtype, float(normal.min()), float(normal.max()))
    print("val_clean:", tuple(val_clean.shape))
    print("val_defect:", tuple(val_defect.shape))
