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


def load_surface_split(split_name: str, data_dir: Path | str | None = None) -> torch.Tensor:
    base_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    tensors = []
    for p in sorted((base_dir / split_name).glob("*.png")):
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


def train_autoencoder(
    normal_images: torch.Tensor,
    epochs: int = 20,
    batch_size: int = 10,
    lr: float = 3e-3,
    latent_dim: int = 32,
    seed: int = 42,
) -> tuple[ConvAutoencoder, list[float]]:
    torch.manual_seed(seed)
    model = ConvAutoencoder(in_channels=normal_images.shape[1], latent_dim=latent_dim)
    loader = DataLoader(
        TensorDataset(normal_images),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    model.train()
    for _ in range(epochs):
        total, count = 0.0, 0
        for (batch,) in loader:
            opt.zero_grad()
            recon, _ = model(batch)
            loss = F.mse_loss(recon, batch)
            loss.backward()
            opt.step()
            total += float(loss.item()) * batch.shape[0]
            count += batch.shape[0]
        history.append(total / max(count, 1))
    model.eval()
    return model, history


def compute_anomaly_map(
    model: nn.Module, image: torch.Tensor, kernel_size: int = 3
) -> tuple[torch.Tensor, float]:
    """Compute a smoothed (H, W) residual MSE heatmap and scalar anomaly score."""
    if image.dim() == 3:
        x = image.unsqueeze(0)
    elif image.dim() == 4 and image.shape[0] == 1:
        x = image
    else:
        raise ValueError(f"Expected image shape (3, H, W) or (1, 3, H, W), got {tuple(image.shape)}.")

    model.eval()
    with torch.no_grad():
        output = model(x)
        recon = output[0] if isinstance(output, tuple) else output
        mse_map = ((x - recon) ** 2).mean(dim=1, keepdim=True)
        pad = kernel_size // 2
        smoothed = F.avg_pool2d(mse_map, kernel_size=kernel_size, stride=1, padding=pad)

    anomaly_map = smoothed.squeeze(0).squeeze(0)
    score = float(anomaly_map.max().item())
    return anomaly_map, score


if __name__ == "__main__":
    normal = load_surface_split("normal")
    val_clean = load_surface_split("val_clean")
    val_defect = load_surface_split("val_defect")
    model, _ = train_autoencoder(normal, epochs=20)
    clean_map, clean_score = compute_anomaly_map(model, val_clean[0])
    defect_map, defect_score = compute_anomaly_map(model, val_defect[0])
    assert clean_map.shape == (32, 32)
    assert defect_score > clean_score * 3.0
    print("Clean score:", round(clean_score, 5), "Defect score:", round(defect_score, 5))
