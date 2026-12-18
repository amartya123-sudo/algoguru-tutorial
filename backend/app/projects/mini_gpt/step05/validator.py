import torch
import torch.nn as nn


def validate(namespace):
    MultiHeadSelfAttention = namespace.get("MultiHeadSelfAttention")
    assert isinstance(MultiHeadSelfAttention, type) and issubclass(
        MultiHeadSelfAttention, nn.Module
    ), "Define a class 'MultiHeadSelfAttention' inheriting from nn.Module."

    try:
        invalid_rejected = False
        try:
            MultiHeadSelfAttention(d_model=65, n_heads=4, block_size=32)
        except Exception:
            invalid_rejected = True
        assert invalid_rejected, "Must reject d_model not divisible by n_heads."

        torch.manual_seed(42)
        mha = MultiHeadSelfAttention(d_model=64, n_heads=4, block_size=32, dropout=0.0)
        mha.eval()
        x = torch.randn(2, 12, 64)
        out = mha(x)
        if isinstance(out, tuple):
            out = out[0]
        assert isinstance(out, torch.Tensor), "forward() must return a torch.Tensor."
        assert out.shape == (2, 12, 64), f"Expected shape (2, 12, 64), got {tuple(out.shape)}."

        # Verify causal invariance across all heads
        x_future = x.clone()
        x_future[:, 6:, :] += 5.0
        out_future = mha(x_future)
        if isinstance(out_future, tuple):
            out_future = out_future[0]
        assert torch.allclose(out[:, :6, :], out_future[:, :6, :], atol=1e-6), (
            "Future tokens leaked into earlier positions in MultiHeadSelfAttention!"
        )

        # Verify linear projection parameters exist (Q, K, V, Out)
        linear_count = sum(1 for m in mha.modules() if isinstance(m, nn.Linear))
        assert linear_count >= 2, "MultiHeadSelfAttention must include attention and output projections."
        total_params = sum(p.numel() for p in mha.parameters())
        assert total_params >= 4 * 64 * 64, (
            f"Expected at least 4*d_model^2={4*64*64} projection parameters, found {total_params}."
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"MultiHeadSelfAttention validation failed: {exc}") from exc

    return "Excellent! MultiHeadSelfAttention splits heads cleanly and preserves causal masking."
