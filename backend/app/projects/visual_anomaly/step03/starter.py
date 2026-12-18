import torch
import torch.nn as nn


class ConvEncoder(nn.Module):
    """Downsampling convolutional encoder mapping (B, 3, 32, 32) -> (B, latent_dim)."""

    def __init__(self, in_channels: int = 3, latent_dim: int = 32) -> None:
        super().__init__()
        # TODO: Build three stride-2 Conv2d + ReLU downsampling blocks
        # (in_channels -> 16 -> 32 -> 64, spatial 32 -> 16 -> 8 -> 4),
        # flatten (64 * 4 * 4 = 1024), and project to latent_dim with nn.Linear.
        raise NotImplementedError("Implement ConvEncoder.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input image batch into compact latent vectors."""
        # TODO: Pass x through the convolutional encoder blocks and return (B, latent_dim).
        raise NotImplementedError("Implement ConvEncoder.forward")


if __name__ == "__main__":
    torch.manual_seed(42)
    encoder = ConvEncoder(in_channels=3, latent_dim=32)
    sample = torch.randn(4, 3, 32, 32)
    latent = encoder(sample)
    print("Latent shape:", tuple(latent.shape))
