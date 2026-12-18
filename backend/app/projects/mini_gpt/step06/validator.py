import torch
import torch.nn as nn


def validate(namespace):
    FeedForward = namespace.get("FeedForward")
    assert isinstance(FeedForward, type) and issubclass(
        FeedForward, nn.Module
    ), "Define a class 'FeedForward' inheriting from nn.Module."

    try:
        torch.manual_seed(42)
        ffn = FeedForward(d_model=64, dropout=0.0)
        ffn.eval()

        linears = [m for m in ffn.modules() if isinstance(m, nn.Linear)]
        assert len(linears) >= 2, "FeedForward must contain two Linear layers."
        assert any(m.in_features == 64 and m.out_features == 256 for m in linears), (
            "First Linear layer must expand d_model (64) -> 4*d_model (256)."
        )
        assert any(m.in_features == 256 and m.out_features == 64 for m in linears), (
            "Second Linear layer must project 4*d_model (256) -> d_model (64)."
        )
        assert any(isinstance(m, nn.GELU) for m in ffn.modules()), (
            "FeedForward must use a nn.GELU activation."
        )

        x = torch.randn(2, 10, 64)
        out = ffn(x)
        assert isinstance(out, torch.Tensor) and out.shape == (2, 10, 64), (
            f"Expected output shape (2, 10, 64), got {tuple(out.shape)}."
        )

        # Position-wise independence check
        x_mod = x.clone()
        x_mod[:, 4, :] += 5.0
        out_mod = ffn(x_mod)
        assert torch.allclose(out[:, :4, :], out_mod[:, :4, :], atol=1e-6), (
            "FeedForward must act independently on each token position."
        )
        assert torch.allclose(out[:, 5:, :], out_mod[:, 5:, :], atol=1e-6), (
            "FeedForward must act independently on each token position."
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"FeedForward validation failed: {exc}") from exc

    return "Great! FeedForward applies the 4x GELU MLP independently at each position."
