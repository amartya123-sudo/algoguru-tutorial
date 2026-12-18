import torch
import torch.nn as nn


def validate(namespace):
    ConvDecoder = namespace.get("ConvDecoder")
    assert ConvDecoder is not None and issubclass(ConvDecoder, nn.Module), "Define ConvDecoder as an nn.Module subclass."

    try:
        torch.manual_seed(42)
        dec = ConvDecoder(latent_dim=32, out_channels=3)
        z = torch.randn(4, 32)
        out = dec(z)
        assert isinstance(out, torch.Tensor), "ConvDecoder.forward must return a torch.Tensor."
        assert out.shape == (4, 3, 32, 32), f"Expected output shape (4, 3, 32, 32), got {tuple(out.shape)}."
        assert float(out.min().item()) >= 0.0 and float(out.max().item()) <= 1.0, "Decoder outputs must be bounded in [0.0, 1.0]."

        dec_small = ConvDecoder(latent_dim=16, out_channels=3)
        z_single = torch.randn(1, 16)
        out_single = dec_small(z_single)
        assert out_single.shape == (1, 3, 32, 32), f"Expected custom decoded shape (1, 3, 32, 32), got {tuple(out_single.shape)}."

        out_single.mean().backward()
        grads_present = any(p.grad is not None for p in dec_small.parameters())
        assert grads_present, "Gradients must flow through ConvDecoder parameters."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"ConvDecoder validation failed: {exc}") from exc

    return "Great! Symmetric ConvDecoder upsamples latent vectors back to (B, 3, 32, 32) in [0, 1]."
