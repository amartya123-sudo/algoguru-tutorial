import time
import torch
import torch.nn as nn


def validate(namespace):
    train_and_evaluate_prm = namespace.get("train_and_evaluate_prm")
    assert callable(train_and_evaluate_prm), "Define 'train_and_evaluate_prm'."

    try:
        t0 = time.perf_counter()
        report = train_and_evaluate_prm(epochs=100, lr=1e-2, hidden_dim=32, seed=42)
        wall = time.perf_counter() - t0

        assert isinstance(report, dict), "train_and_evaluate_prm must return a dict."
        model = report.get("model")
        assert isinstance(model, nn.Module), "Result must contain trained 'model' nn.Module."
        assert wall < 2.0, f"Training took {wall:.2f}s; expected fast CPU training (< 1.5s)."

        history = report.get("train_loss_history", [])
        assert len(history) == 100, f"Expected 100 training losses, got {len(history)}."
        assert report["final_loss"] < report["initial_loss"] * 0.6, (
            f"Training loss must drop substantially: {report['initial_loss']:.4f} -> {report['final_loss']:.4f}."
        )
        assert float(report["val_accuracy"]) > 0.85, (
            f"Expected validation accuracy > 0.85, got {report['val_accuracy']:.4f}."
        )
        assert float(report["val_auroc"]) > 0.88, (
            f"Expected validation AUROC > 0.88, got {report['val_auroc']:.4f}."
        )
        assert 0.0 <= float(report["val_ece"]) < 0.25, (
            f"Expected calibrated ECE < 0.25, got {report['val_ece']:.4f}."
        )

        # Anti-cheat: verify trained PRM separates an obvious valid exact-hit step from an invalid operator step
        probe_valid = torch.tensor([[0.0, 0.8, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]], dtype=torch.float32)
        probe_invalid = torch.tensor([[0.9, -0.3, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        p_val = float(model.predict_step_probs(probe_valid).item())
        p_inv = float(model.predict_step_probs(probe_invalid).item())
        assert p_val > 0.75 and p_inv < 0.25, (
            f"Trained PRM failed to separate valid ({p_val:.3f}) vs invalid ({p_inv:.3f}) steps."
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"PRM training validation failed: {exc}") from exc

    return "Excellent! PRM trained rapidly on CPU with >85% validation accuracy and calibrated step probabilities."
