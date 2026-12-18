import numpy as np
import torch


def _paint_single_defect(
    img: torch.Tensor,
    defect_type: str,
    rng: np.random.Generator,
    intensity: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if defect_type == "spot":
        cx = float(rng.integers(6, max(7, w - 6)))
        cy = float(rng.integers(6, max(7, h - 6)))
        radius = float(rng.uniform(2.6, 3.8))
        mask_np = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (radius ** 2)
    elif defect_type == "scratch":
        x0 = float(rng.integers(4, max(5, w // 2)))
        y0 = float(rng.integers(5, max(6, h - 5)))
        x1 = float(rng.integers(max(x0 + 6, w // 2), max(x0 + 7, w - 4)))
        y1 = float(rng.integers(5, max(6, h - 5)))
        vx, vy = x1 - x0, y1 - y0
        denom = max(vx * vx + vy * vy, 1e-6)
        t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / denom, 0.0, 1.0)
        dist = np.sqrt((xx - (x0 + t * vx)) ** 2 + (yy - (y0 + t * vy)) ** 2)
        mask_np = dist <= 1.35
    else:
        raise ValueError(f"Unsupported defect_type '{defect_type}'. Choose 'spot' or 'scratch'.")

    out = img.clone().to(dtype=torch.float32)
    mask_t = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0)

    patch_mean = float(out[:, mask_t.squeeze(0) > 0.5].mean().item()) if mask_np.any() else 0.5
    if patch_mean < 0.5:
        defect_color = torch.tensor(
            [intensity, max(0.0, intensity * 0.90), 0.22], dtype=torch.float32
        ).view(3, 1, 1)
    else:
        defect_color = torch.tensor([0.05, 0.05, 0.06], dtype=torch.float32).view(3, 1, 1)

    out = torch.where(mask_t > 0.5, defect_color.expand_as(out), out)
    out = torch.clamp(out, 0.0, 1.0)
    return out, mask_t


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
    if defect_type not in ("spot", "scratch"):
        raise ValueError(f"Unsupported defect_type '{defect_type}'. Choose 'spot' or 'scratch'.")

    rng = np.random.default_rng(seed)

    if clean_tensor.dim() == 3:
        return _paint_single_defect(clean_tensor, defect_type, rng, intensity)
    if clean_tensor.dim() == 4:
        corrupted_list: list[torch.Tensor] = []
        mask_list: list[torch.Tensor] = []
        for idx in range(clean_tensor.shape[0]):
            c_img, c_mask = _paint_single_defect(clean_tensor[idx], defect_type, rng, intensity)
            corrupted_list.append(c_img)
            mask_list.append(c_mask)
        return torch.stack(corrupted_list, dim=0), torch.stack(mask_list, dim=0)

    raise ValueError(f"Expected 3D or 4D image tensor, got shape {tuple(clean_tensor.shape)}.")


if __name__ == "__main__":
    clean = torch.full((3, 32, 32), 0.25, dtype=torch.float32)
    spot_img, spot_mask = inject_synthetic_defect(clean, defect_type="spot", seed=42)
    scratch_img, scratch_mask = inject_synthetic_defect(clean, defect_type="scratch", seed=7)
    assert spot_mask.shape == (1, 32, 32) and spot_mask.sum() > 0
    assert scratch_mask.shape == (1, 32, 32) and scratch_mask.sum() > 0
    assert torch.allclose(clean, torch.full((3, 32, 32), 0.25))
    print("Spot pixels:", int(spot_mask.sum()), "shape:", tuple(spot_img.shape))
    print("Scratch pixels:", int(scratch_mask.sum()), "shape:", tuple(scratch_img.shape))
