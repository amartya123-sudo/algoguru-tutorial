import torch
import torch.nn as nn


def validate(namespace):
    ConvAutoencoder = namespace.get("ConvAutoencoder")
    reconstruction_loss = namespace.get("reconstruction_loss")
    assert ConvAutoencoder is not None and issubclass(ConvAutoencoder, nn.Module), "Define ConvAutoencoder as an nn.Module."
    assert callable(reconstruction_loss), "Define a function named 'reconstruction_loss'."

    try:
        torch.manual_seed(42)
        model = ConvAutoencoder(in_channels=3, latent_dim=32)
        x = torch.rand(2, 3, 32, 32)
        out = model(x)
        assert isinstance(out, tuple) and len(out) == 2, "ConvAutoencoder.forward must return (recon, latent)."
        recon, latent = out
        assert recon.shape == (2, 3, 32, 32), f"Expected recon shape (2, 3, 32, 32), got {tuple(recon.shape)}."
        assert latent.shape == (2, 32), f"Expected latent shape (2, 32), got {tuple(latent.shape)}."

        zero_loss = reconstruction_loss(x, x)
        assert isinstance(zero_loss, torch.Tensor) and zero_loss.dim() == 0, "reconstruction_loss must return a scalar Tensor."
        assert float(zero_loss.item()) < 1e-7, "Identical recon and target must yield ~0 loss."

        loss = reconstruction_loss(recon, x, grad_weight=0.2)
        assert float(loss.item()) > 0.0, "Non-identical recon and target must yield positive loss."
        loss_no_grad = reconstruction_loss(recon, x, grad_weight=0.0)
        assert float(loss.item()) > float(loss_no_grad.item()), "Gradient L1 term must contribute when grad_weight > 0."

        loss.backward()
        assert any(p.grad is not None for p in model.parameters()), "Loss backward must propagate gradients to ConvAutoencoder."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"ConvAutoencoder validation failed: {exc}") from exc

    return "Great! ConvAutoencoder and edge-preserving reconstruction loss verified."
