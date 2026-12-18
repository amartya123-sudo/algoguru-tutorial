from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/visual_anomaly"),
        Path("tutorials/visual_anomaly/data"),
        Path("data"),
    ):
        if (candidate / "labels.json").exists():
            return candidate
    if "__file__" in globals():
        here = Path(__file__).resolve()
        for parent in here.parents:
            cand1 = parent / "project_data" / "visual_anomaly"
            if (cand1 / "labels.json").exists():
                return cand1
            cand2 = parent / "data"
            if (cand2 / "labels.json").exists():
                return cand2
    return Path("/app/app/project_data/visual_anomaly")


DATA_DIR = resolve_data_dir()


def load_surface_split(
    split_name: str, data_dir: Path | str | None = None
) -> torch.Tensor:
    base_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    split_dir = base_dir / split_name
    if not split_dir.is_dir():
        raise ValueError(f"Split directory not found: {split_dir}")
    tensors = []
    for p in sorted(split_dir.glob("*.png")):
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))))
    return torch.stack(tensors, dim=0).to(dtype=torch.float32)


class ConvEncoder(nn.Module):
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
    def __init__(self, latent_dim: int = 32, out_channels: int = 3) -> None:
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(latent_dim, 64 * 4 * 4), nn.ReLU(inplace=True))
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.deconv(self.fc(z).view(z.shape[0], 64, 4, 4))


class ConvAutoencoder(nn.Module):
    def __init__(self, in_channels: int = 3, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = ConvEncoder(in_channels=in_channels, latent_dim=latent_dim)
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=in_channels)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(x)
        return self.decoder(latent), latent


def reconstruction_loss(
    recon: torch.Tensor, target: torch.Tensor, grad_weight: float = 0.2
) -> torch.Tensor:
    mse = F.mse_loss(recon, target)
    dx_r = recon[:, :, :, 1:] - recon[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_r = recon[:, :, 1:, :] - recon[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return mse + grad_weight * (F.l1_loss(dx_r, dx_t) + F.l1_loss(dy_r, dy_t))


def train_autoencoder(
    normal_images: torch.Tensor,
    epochs: int = 20,
    batch_size: int = 10,
    lr: float = 3e-3,
    latent_dim: int = 32,
    seed: int = 42,
) -> tuple[ConvAutoencoder, list[float]]:
    """Train ConvAutoencoder strictly on defect-free normal patches on CPU."""
    if normal_images.dim() != 4 or normal_images.shape[0] == 0:
        raise ValueError("normal_images must be a non-empty 4D tensor (N, C, H, W).")

    torch.manual_seed(seed)
    device = torch.device("cpu")
    data = normal_images.to(device=device, dtype=torch.float32)

    model = ConvAutoencoder(in_channels=data.shape[1], latent_dim=latent_dim).to(device)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(data), batch_size=batch_size, shuffle=True, generator=gen)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: list[float] = []
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        total_samples = 0
        for (batch,) in loader:
            optimizer.zero_grad()
            recon, _ = model(batch)
            loss = reconstruction_loss(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * batch.shape[0]
            total_samples += batch.shape[0]
        history.append(epoch_loss / max(total_samples, 1))

    model.eval()
    return model, history


if __name__ == "__main__":
    normal = load_surface_split("normal")
    model, history = train_autoencoder(normal, epochs=20)
    assert history[-1] < history[0] * 0.5
    assert not model.training
    print(f"Initial loss: {history[0]:.5f} -> Final loss: {history[-1]:.5f}")
