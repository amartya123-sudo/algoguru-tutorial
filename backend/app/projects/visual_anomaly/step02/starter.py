import numpy as np
import torch


def inject_synthetic_defect(
    clean_tensor: torch.Tensor,
    defect_type: str = "spot",
    seed: int = 42,
    intensity: float = 0.92,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inject a deterministic synthetic defect and return (corrupted_tensor, binary_mask).

    Args:
        clean_tensor: Clean RGB patch tensor of shape (3, H, W) or batch (B, 3, H, W) in [0, 1].
        defect_type: Either 'spot' (circular pit/stain) or 'scratch' (linear gouge).
        seed: Random seed controlling deterministic defect placement.
        intensity: Target bright contrast value in [0, 1].

    Returns:
        Tuple of (corrupted_tensor, binary_mask) where binary_mask has shape
        (1, H, W) for single images or (B, 1, H, W) for batches, with values in {0.0, 1.0}.
    """
    # TODO: Clone clean_tensor (never mutate input in-place), validate defect_type in {'spot', 'scratch'},
    # create a deterministic binary mask using np.random.default_rng(seed), apply high-contrast defect
    # pixels inside the mask clamped to [0.0, 1.0], and return (corrupted_tensor, binary_mask).
    raise NotImplementedError("Implement inject_synthetic_defect")


if __name__ == "__main__":
    clean = torch.full((3, 32, 32), 0.25, dtype=torch.float32)
    spot_img, spot_mask = inject_synthetic_defect(clean, defect_type="spot", seed=42)
    scratch_img, scratch_mask = inject_synthetic_defect(clean, defect_type="scratch", seed=7)
    print("Spot pixels:", int(spot_mask.sum()), "shape:", tuple(spot_img.shape))
    print("Scratch pixels:", int(scratch_mask.sum()), "shape:", tuple(scratch_img.shape))
