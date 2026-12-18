import torch
import torch.nn as nn


def validate(namespace):
    TokenPositionEmbedding = namespace.get("TokenPositionEmbedding")
    assert isinstance(TokenPositionEmbedding, type) and issubclass(
        TokenPositionEmbedding, nn.Module
    ), "Define a class 'TokenPositionEmbedding' inheriting from nn.Module."

    try:
        torch.manual_seed(42)
        emb = TokenPositionEmbedding(vocab_size=65, d_model=64, block_size=32)
        idx = torch.randint(0, 65, (2, 16))
        out = emb(idx)
        assert isinstance(out, torch.Tensor), "forward() must return a torch.Tensor."
        assert out.shape == (2, 16, 64), f"Expected output shape (2, 16, 64), got {tuple(out.shape)}."

        # Same token at different positions must receive distinct representations
        repeated = torch.zeros((1, 8), dtype=torch.long)
        rep_out = emb(repeated)
        diff = (rep_out[0, 0] - rep_out[0, 1]).abs().max().item()
        assert diff > 1e-6, "Position embeddings must distinguish identical tokens at different positions."

        # Exceeding block_size must raise
        too_long = torch.zeros((1, 33), dtype=torch.long)
        rejected = False
        try:
            emb(too_long)
        except Exception:
            rejected = True
        assert rejected, "forward() must reject sequence lengths exceeding block_size."

        # Gradient flow check
        loss = out.sum()
        loss.backward()
        grads = [p.grad for p in emb.parameters() if p.grad is not None]
        assert len(grads) >= 2, "Both token and position embeddings must receive gradients."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"TokenPositionEmbedding validation failed: {exc}") from exc

    return "Well done! Token and position embeddings combine into (B, T, d_model) tensors."
