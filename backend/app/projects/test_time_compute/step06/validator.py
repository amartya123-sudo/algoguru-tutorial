import torch
import torch.nn as nn


def validate(namespace):
    ProcessRewardModel = namespace.get("ProcessRewardModel")
    assert isinstance(ProcessRewardModel, type), "Define a class named 'ProcessRewardModel'."

    try:
        model = ProcessRewardModel(input_dim=8, hidden_dim=32)
        assert isinstance(model, nn.Module), "ProcessRewardModel must subclass nn.Module."

        x = torch.randn(6, 8)
        logits = model(x)
        assert isinstance(logits, torch.Tensor) and logits.shape == (6, 1), (
            f"forward() must return logits of shape (6, 1), got {tuple(logits.shape)}."
        )

        # Verify logits are raw (not sigmoid-clamped) by testing scaled input
        big_logits = model(x * 100.0)
        assert float(big_logits.abs().max().item()) > 1.0 or float(big_logits.min().item()) < 0.0, (
            "forward() must return raw logits without applying sigmoid inside forward()."
        )

        # Verify gradient flow under BCEWithLogitsLoss
        targets = torch.tensor([[1.0], [0.0], [1.0], [0.0], [1.0], [0.0]])
        loss = nn.BCEWithLogitsLoss()(logits, targets)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(float(g.abs().sum().item()) > 0.0 for g in grads)

        # Verify predict_step_probs
        model.train()
        probs = model.predict_step_probs(x)
        assert model.training is True, "predict_step_probs must restore training mode if model was training."
        assert probs.shape == (6,)
        assert ((probs > 0.0) & (probs < 1.0)).all()
        expected = torch.sigmoid(model(x).detach()).squeeze(-1)
        assert torch.allclose(probs, expected, atol=1e-5)

        # 1D single-sample check
        single_p = model.predict_step_probs(x[0])
        assert single_p.shape == (1,) and torch.allclose(single_p, expected[:1], atol=1e-5)
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"ProcessRewardModel validation failed: {exc}") from exc

    return "Awesome! ProcessRewardModel outputs raw logits for BCEWithLogitsLoss and calibrated probabilities."
