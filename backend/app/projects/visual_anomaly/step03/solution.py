import torch
import torch.nn as nn


class ConvEncoder(nn.Module):
    """Downsampling convolutional encoder mapping (B, 3, 32, 32) -> (B, latent_dim)."""

    def __init__(self, in_channels: int = 3, latent_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input image batch into compact latent vectors."""
        return self.net(x)


if __name__ == "__main__":
    torch.manual_seed(42)
    encoder = ConvEncoder(in_channels=3, latent_dim=32)
    sample = torch.randn(4, 3, 32, 32)
    latent = encoder(sample)
    assert latent.shape == (4, 32)
    print("Latent shape:", tuple(latent.shape))
