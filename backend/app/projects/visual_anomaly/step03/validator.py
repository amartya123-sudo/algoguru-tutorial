import torch
import torch.nn as nn


def validate(namespace):
    ConvEncoder = namespace.get("ConvEncoder")
    assert ConvEncoder is not None and issubclass(ConvEncoder, nn.Module), "Define ConvEncoder as an nn.Module subclass."

    try:
        torch.manual_seed(42)
        enc = ConvEncoder(in_channels=3, latent_dim=32)
        x = torch.randn(4, 3, 32, 32)
        z = enc(x)
        assert isinstance(z, torch.Tensor), "ConvEncoder.forward must return a torch.Tensor."
        assert z.shape == (4, 32), f"Expected output shape (4, 32), got {tuple(z.shape)}."
        assert torch.isfinite(z).all(), "Encoder output contains non-finite values."

        enc_small = ConvEncoder(in_channels=3, latent_dim=16)
        x_single = torch.randn(1, 3, 32, 32)
        z_small = enc_small(x_single)
        assert z_small.shape == (1, 16), f"Expected custom latent shape (1, 16), got {tuple(z_small.shape)}."

        z_small.sum().backward()
        grads_present = any(p.grad is not None for p in enc_small.parameters())
        assert grads_present, "Gradients must flow through ConvEncoder parameters."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"ConvEncoder validation failed: {exc}") from exc

    return "Great! ConvEncoder compresses (B, 3, 32, 32) patches into compact latent embeddings."
