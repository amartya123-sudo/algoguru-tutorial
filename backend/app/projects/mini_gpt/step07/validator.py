import torch
import torch.nn as nn


def validate(namespace):
    TransformerBlock = namespace.get("TransformerBlock")
    assert isinstance(TransformerBlock, type) and issubclass(
        TransformerBlock, nn.Module
    ), "Define a class 'TransformerBlock' inheriting from nn.Module."

    try:
        torch.manual_seed(42)
        block = TransformerBlock(d_model=64, n_heads=4, block_size=32, dropout=0.0)
        block.eval()

        ln_count = sum(1 for m in block.modules() if isinstance(m, nn.LayerNorm))
        assert ln_count >= 2, f"Expected at least 2 LayerNorm layers, found {ln_count}."

        x = torch.randn(2, 12, 64)
        out = block(x)
        if isinstance(out, tuple):
            out = out[0]
        assert isinstance(out, torch.Tensor) and out.shape == (2, 12, 64), (
            f"Expected output shape (2, 12, 64), got {tuple(out.shape)}."
        )

        # Causal invariance check
        x_future = x.clone()
        x_future[:, 6:, :] += 6.0
        out_future = block(x_future)
        if isinstance(out_future, tuple):
            out_future = out_future[0]
        assert torch.allclose(out[:, :6, :], out_future[:, :6, :], atol=1e-6), (
            "TransformerBlock must preserve causal masking across positions."
        )

        # Verify pre-LN residual stream: zeroing sublayer outputs leaves x untouched
        with torch.no_grad():
            if hasattr(block, "attn") and hasattr(block.attn, "out_proj"):
                block.attn.out_proj.weight.zero_()
            if hasattr(block, "ffn") and hasattr(block.ffn, "net"):
                for layer in reversed(list(block.ffn.net)):
                    if isinstance(layer, nn.Linear):
                        layer.weight.zero_()
                        if layer.bias is not None:
                            layer.bias.zero_()
                        break
            res_only = block(x)
            if isinstance(res_only, tuple):
                res_only = res_only[0]
            assert torch.allclose(res_only, x, atol=1e-6), (
                "Pre-LN residual connections must pass input x through unchanged when sublayers output zero."
            )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"TransformerBlock validation failed: {exc}") from exc

    return "Great job! Pre-norm TransformerBlock wires LayerNorm, causal attention, FFN, and residuals cleanly."
