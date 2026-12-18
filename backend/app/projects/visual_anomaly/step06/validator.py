import torch.nn as nn


def validate(namespace):
    load_surface_split = namespace.get("load_surface_split")
    train_autoencoder = namespace.get("train_autoencoder")
    assert callable(load_surface_split), "load_surface_split helper must be defined."
    assert callable(train_autoencoder), "Define a function named 'train_autoencoder'."

    try:
        normal = load_surface_split("normal")
        model, history = train_autoencoder(normal, epochs=18, batch_size=10, lr=3e-3, latent_dim=32, seed=42)
        assert isinstance(model, nn.Module), "train_autoencoder must return an nn.Module as first element."
        assert isinstance(history, list) and len(history) == 18, f"Expected 18 epoch losses, got {len(history) if isinstance(history, list) else type(history)}."
        assert history[-1] < history[0] * 0.5, (
            f"Final training loss ({history[-1]:.5f}) must drop well below initial loss ({history[0]:.5f})."
        )
        assert not model.training, "Returned model must be switched to eval() mode after training."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Autoencoder training validation failed: {exc}") from exc

    return "Great! Normal-only autoencoder training converged cleanly on CPU."
