import json
import tempfile
from pathlib import Path
import torch


def validate(namespace):
    build_prm_dataset = namespace.get("build_prm_dataset")
    assert callable(build_prm_dataset), "Define 'build_prm_dataset'."

    try:
        ds = build_prm_dataset()
        assert isinstance(ds, dict), "build_prm_dataset must return a dict."
        for key in ("X_train", "y_train", "X_val", "y_val", "feature_dim"):
            assert key in ds, f"Missing required key '{key}'."

        X_tr, y_tr = ds["X_train"], ds["y_train"]
        X_va, y_va = ds["X_val"], ds["y_val"]
        for name, t in (("X_train", X_tr), ("y_train", y_tr), ("X_val", X_va), ("y_val", y_va)):
            assert isinstance(t, torch.Tensor), f"{name} must be a torch.Tensor."
            assert t.dtype == torch.float32, f"{name} must have dtype float32."
            assert torch.isfinite(t).all(), f"{name} contains non-finite values."

        assert X_tr.ndim == 2 and X_va.ndim == 2
        assert X_tr.shape[1] == 8 and X_va.shape[1] == 8
        assert X_tr.shape[0] >= 100 and X_va.shape[0] >= 30
        assert y_tr.shape[0] == X_tr.shape[0] and y_va.shape[0] == X_va.shape[0]
        assert set(ds["train_problem_ids"]).isdisjoint(set(ds["val_problem_ids"])), (
            "Train and val problem_ids must be strictly disjoint."
        )
        assert 0.1 < float(y_tr.mean().item()) < 0.9
        assert 0.1 < float(y_va.mean().item()) < 0.9

        # Anti-cheat: test custom temporary JSON file with known values and verify leakage detection
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_path = Path(tmpdir) / "custom_prm.json"
            custom_payload = {
                "step_prefixes": [
                    {"problem_id": "p1", "split": "train", "features": [0.1] * 8, "step_valid": 1},
                    {"problem_id": "p2", "split": "train", "features": [0.9] * 8, "step_valid": 0},
                    {"problem_id": "p3", "split": "val", "features": [0.2] * 8, "step_valid": 1},
                ]
            }
            custom_path.write_text(json.dumps(custom_payload), encoding="utf-8")
            custom_ds = build_prm_dataset(custom_path)
            assert custom_ds["X_train"].shape == (2, 8)
            assert custom_ds["X_val"].shape == (1, 8)
            assert abs(float(custom_ds["feature_mean"][0].item()) - 0.5) < 1e-5, (
                "feature_mean must be computed solely from X_train, not X_val."
            )

            # Overlapping problem_id must raise ValueError
            leaky_path = Path(tmpdir) / "leaky.json"
            leaky_path.write_text(
                json.dumps(
                    {
                        "step_prefixes": [
                            {"problem_id": "shared", "split": "train", "features": [0.1] * 8, "step_valid": 1},
                            {"problem_id": "shared", "split": "val", "features": [0.2] * 8, "step_valid": 0},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            try:
                build_prm_dataset(leaky_path)
            except ValueError:
                pass
            else:
                raise AssertionError("Expected ValueError when train and val share a problem_id.")
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"PRM dataset validation failed: {exc}") from exc

    return "Great! Leakage-free Process Supervision dataset builder verified."
