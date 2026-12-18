import torch
import torch.nn as nn
import torch.nn.functional as F


def validate(namespace):
    MiniGPT = namespace.get("MiniGPT")
    assert isinstance(MiniGPT, type) and issubclass(
        MiniGPT, nn.Module
    ), "Define a class 'MiniGPT' inheriting from nn.Module."

    try:
        torch.manual_seed(42)
        model = MiniGPT(vocab_size=65, d_model=64, n_heads=4, n_layers=2, block_size=32)

        # Verify weight-tied LM head
        assert hasattr(model, "lm_head"), "MiniGPT must define self.lm_head."
        lm_ptr = model.lm_head.weight.data_ptr()
        emb_ptrs = [
            m.weight.data_ptr()
            for m in model.modules()
            if isinstance(m, nn.Embedding) and tuple(m.weight.shape) == (65, 64)
        ]
        assert lm_ptr in emb_ptrs, (
            "lm_head.weight must be weight-tied to the token embedding weight."
        )

        idx = torch.randint(0, 65, (2, 16))
        logits, loss = model(idx)
        assert isinstance(logits, torch.Tensor) and logits.shape == (2, 16, 65), (
            f"Expected logits shape (2, 16, 65), got {tuple(logits.shape)}."
        )
        assert loss is None, "When targets=None, MiniGPT.forward must return (logits, None)."

        targets = torch.randint(0, 65, (2, 16))
        logits2, loss2 = model(idx, targets)
        assert isinstance(loss2, torch.Tensor) and loss2.ndim == 0, (
            "When targets are provided, loss must be a scalar Tensor."
        )
        expected_loss = F.cross_entropy(logits2.view(-1, 65), targets.view(-1))
        assert torch.allclose(loss2, expected_loss, atol=1e-5), (
            "Returned loss does not match cross_entropy(logits, targets)."
        )

        loss2.backward()
        assert model.lm_head.weight.grad is not None, "Backward pass must populate gradients."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"MiniGPT validation failed: {exc}") from exc

    return "Excellent! MiniGPT ties token embeddings to lm_head and computes autoregressive cross-entropy loss."
