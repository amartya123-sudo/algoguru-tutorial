import torch


def validate(namespace):
    load_surface_split = namespace.get("load_surface_split")
    assert callable(load_surface_split), "Define a function named 'load_surface_split'."

    try:
        normal = load_surface_split("normal")
        val_clean = load_surface_split("val_clean")
        val_defect = load_surface_split("val_defect")

        assert isinstance(normal, torch.Tensor), "load_surface_split must return a torch.Tensor."
        assert normal.shape == (30, 3, 32, 32), f"Expected normal shape (30, 3, 32, 32), got {tuple(normal.shape)}."
        assert val_clean.shape == (8, 3, 32, 32), f"Expected val_clean shape (8, 3, 32, 32), got {tuple(val_clean.shape)}."
        assert val_defect.shape == (8, 3, 32, 32), f"Expected val_defect shape (8, 3, 32, 32), got {tuple(val_defect.shape)}."
        assert normal.dtype == torch.float32, f"Expected float32 tensor, got {normal.dtype}."
        assert float(normal.min()) >= 0.0 and float(normal.max()) <= 1.0, "Normalized pixel values must stay in [0.0, 1.0]."
        assert float(normal.max()) > 0.1, "Loaded surface images appear blank/zero."

        invalid_rejected = False
        try:
            load_surface_split("nonexistent_split")
        except Exception:
            invalid_rejected = True
        assert invalid_rejected, "load_surface_split() must raise an error for unknown split names."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Surface dataset validation failed: {exc}") from exc

    return "Great! Surface patch splits loaded and normalized to (N, 3, 32, 32) float32 tensors."
