import torch
import torch.nn as nn


class ConvDecoder(nn.Module):
    """Symmetric convolutional decoder mapping (B, latent_dim) -> (B, out_channels, 32, 32)."""

    def __init__(self, latent_dim: int = 32, out_channels: int = 3) -> None:
        super().__init__()
        # TODO: Project latent_dim -> 64 * 4 * 4 with ReLU, reshape to (B, 64, 4, 4),
        # and upsample symmetrically via three stride-2 ConvTranspose2d(kernel_size=4, padding=1)
        # stages (64 -> 32 -> 16 -> out_channels) ending with nn.Sigmoid().
        raise NotImplementedError("Implement ConvDecoder.__init__")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct normalized RGB images in [0, 1] from latent vectors."""
        # TODO: Decode z into shape (B, out_channels, 32, 32) bounded in [0, 1].
        raise NotImplementedError("Implement ConvDecoder.forward")


if __name__ == "__main__":
    torch.manual_seed(42)
    decoder = ConvDecoder(latent_dim=32, out_channels=3)
    z = torch.randn(4, 32)
    recon = decoder(z)
    print("Recon shape:", tuple(recon.shape), "range:", (float(recon.min().item()), float(recon.max().item())))
