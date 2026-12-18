import torch
import torch.nn as nn


class ConvDecoder(nn.Module):
    """Symmetric convolutional decoder mapping (B, latent_dim) -> (B, out_channels, 32, 32)."""

    def __init__(self, latent_dim: int = 32, out_channels: int = 3) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 64 * 4 * 4),
            nn.ReLU(inplace=True),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct normalized RGB images in [0, 1] from latent vectors."""
        h = self.fc(z).view(z.shape[0], 64, 4, 4)
        return self.deconv(h)


if __name__ == "__main__":
    torch.manual_seed(42)
    decoder = ConvDecoder(latent_dim=32, out_channels=3)
    z = torch.randn(4, 32)
    recon = decoder(z)
    assert recon.shape == (4, 3, 32, 32)
    assert 0.0 <= float(recon.min().item()) and float(recon.max().item()) <= 1.0
    print("Recon shape:", tuple(recon.shape), "range:", (float(recon.min().item()), float(recon.max().item())))
