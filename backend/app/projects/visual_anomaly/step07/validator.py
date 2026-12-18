import torch
import torch.nn as nn


def validate(namespace):
    load_surface_split = namespace.get("load_surface_split")
    train_autoencoder = namespace.get("train_autoencoder")
    compute_anomaly_map = namespace.get("compute_anomaly_map")
    assert callable(compute_anomaly_map), "Define a function named 'compute_anomaly_map'."
    assert callable(load_surface_split) and callable(train_autoencoder), "Helper definitions are required."

    try:
        # 1. Verify exact 3x3 average smoothing behavior on a 1-pixel spike
        class ZeroReconModel(nn.Module):
            def forward(self, x):
                return torch.zeros_like(x), torch.zeros(x.shape[0], 32)

        spike_img = torch.zeros((3, 32, 32), dtype=torch.float32)
        spike_img[:, 16, 16] = 0.9  # squared error = 0.81 at (16, 16)
        amap_spike, spike_score = compute_anomaly_map(ZeroReconModel(), spike_img, kernel_size=3)
        assert isinstance(amap_spike, torch.Tensor) and amap_spike.shape == (32, 32), (
            f"Expected anomaly_map shape (32, 32), got {tuple(amap_spike.shape)}."
        )
        assert isinstance(spike_score, float), "Anomaly score must be a Python float."
        expected_avg = 0.81 / 9.0
        assert abs(spike_score - expected_avg) < 1e-4, (
            f"3x3 smoothing should average single-pixel spike 0.81 to {expected_avg:.4f}, got {spike_score:.4f}."
        )

        # 2. Verify clean vs defect separation with trained autoencoder
        normal = load_surface_split("normal")
        val_clean = load_surface_split("val_clean")
        val_defect = load_surface_split("val_defect")
        model, _ = train_autoencoder(normal, epochs=15)
        _, clean_score = compute_anomaly_map(model, val_clean[0])
        defect_map, defect_score = compute_anomaly_map(model, val_defect[0])
        assert defect_map.shape == (32, 32) and float(defect_map.min()) >= 0.0
        assert defect_score > clean_score * 3.0, (
            f"Defect score ({defect_score:.5f}) must clearly exceed clean score ({clean_score:.5f})."
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Anomaly map validation failed: {exc}") from exc

    return "Great! Pixel-wise residual maps and 3x3 spatial smoothing verified."
