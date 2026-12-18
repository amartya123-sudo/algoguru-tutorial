import torch
import torch.nn as nn
import torch.nn.functional as F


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
        return self.net(x)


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
        h = self.fc(z).view(z.shape[0], 64, 4, 4)
        return self.deconv(h)


class ConvAutoencoder(nn.Module):
    """Full convolutional autoencoder returning (reconstruction, latent_embedding)."""

    def __init__(self, in_channels: int = 3, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = ConvEncoder(in_channels=in_channels, latent_dim=latent_dim)
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=in_channels)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode x to latent and decode back to (recon, latent)."""
        latent = self.encoder(x)
        recon = self.decoder(latent)
        return recon, latent


def reconstruction_loss(
    recon: torch.Tensor, target: torch.Tensor, grad_weight: float = 0.2
) -> torch.Tensor:
    """Combine pixel MSE loss with L1 spatial gradient difference along X and Y axes."""
    mse = F.mse_loss(recon, target)
    dx_recon = recon[:, :, :, 1:] - recon[:, :, :, :-1]
    dx_target = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_recon = recon[:, :, 1:, :] - recon[:, :, :-1, :]
    dy_target = target[:, :, 1:, :] - target[:, :, :-1, :]
    grad_l1 = F.l1_loss(dx_recon, dx_target) + F.l1_loss(dy_recon, dy_target)
    return mse + grad_weight * grad_l1


if __name__ == "__main__":
    torch.manual_seed(42)
    model = ConvAutoencoder(in_channels=3, latent_dim=32)
    x = torch.rand(4, 3, 32, 32)
    recon, latent = model(x)
    loss = reconstruction_loss(recon, x)
    assert recon.shape == x.shape and latent.shape == (4, 32)
    assert float(reconstruction_loss(x, x).item()) < 1e-7
    print("Recon:", tuple(recon.shape), "Latent:", tuple(latent.shape), "Loss:", round(float(loss.item()), 5))
