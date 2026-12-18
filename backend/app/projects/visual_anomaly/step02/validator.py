import torch


def validate(namespace):
    inject_synthetic_defect = namespace.get("inject_synthetic_defect")
    assert callable(inject_synthetic_defect), "Define a function named 'inject_synthetic_defect'."

    try:
        clean = torch.full((3, 32, 32), 0.25, dtype=torch.float32)
        clean_ref = clean.clone()

        spot_img, spot_mask = inject_synthetic_defect(clean, defect_type="spot", seed=42)
        assert torch.allclose(clean, clean_ref), "inject_synthetic_defect must not mutate clean_tensor in-place."
        assert spot_img.shape == (3, 32, 32), f"Expected (3, 32, 32) corrupted tensor, got {tuple(spot_img.shape)}."
        assert spot_mask.shape == (1, 32, 32), f"Expected (1, 32, 32) binary mask, got {tuple(spot_mask.shape)}."
        assert float(spot_img.min()) >= 0.0 and float(spot_img.max()) <= 1.0, "Corrupted tensor must remain in [0, 1]."
        unique_vals = set(spot_mask.unique().tolist())
        assert unique_vals.issubset({0.0, 1.0}) and float(spot_mask.sum()) >= 5.0, "Spot mask must be binary with positive area."

        unmasked = spot_mask.expand_as(clean) == 0.0
        assert torch.allclose(spot_img[unmasked], clean[unmasked]), "Pixels outside mask must stay untouched."
        assert not torch.allclose(spot_img, clean), "Corrupted image must differ from clean image inside the defect."

        spot_img_2, spot_mask_2 = inject_synthetic_defect(clean, defect_type="spot", seed=42)
        assert torch.equal(spot_mask, spot_mask_2) and torch.allclose(spot_img, spot_img_2), "Same seed must produce deterministic defects."

        scratch_img, scratch_mask = inject_synthetic_defect(clean, defect_type="scratch", seed=9)
        assert scratch_img.shape == (3, 32, 32) and scratch_mask.shape == (1, 32, 32), "Scratch outputs must preserve shape."
        assert float(scratch_mask.sum()) >= 5.0, "Scratch mask must mark nonzero defect pixels."

        bad_type_rejected = False
        try:
            inject_synthetic_defect(clean, defect_type="unknown_defect")
        except Exception:
            bad_type_rejected = True
        assert bad_type_rejected, "Unsupported defect_type must raise ValueError."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Synthetic defect validation failed: {exc}") from exc

    return "Great! Deterministic synthetic spot and scratch defect injection verified."
