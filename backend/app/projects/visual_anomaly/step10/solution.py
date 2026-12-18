from collections import deque
from pathlib import Path
from typing import Any, Sequence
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
    split_dir = base_dir / split_name
    if not split_dir.is_dir():
        raise ValueError(f"Split directory not found: {split_dir}")
    tensors = []
    for p in sorted(split_dir.glob("*.png")):
        with Image.open(p) as im:
            if split_name == "val_masks":
                gray = np.asarray(im.convert("L"), dtype=np.float32)
                tensors.append(torch.from_numpy((gray > 127.0).astype(np.float32)[None, :, :]))
            else:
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


def reconstruction_loss(recon: torch.Tensor, target: torch.Tensor, grad_weight: float = 0.2) -> torch.Tensor:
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
    torch.manual_seed(seed)
    model = ConvAutoencoder(in_channels=normal_images.shape[1], latent_dim=latent_dim)
    loader = DataLoader(
        TensorDataset(normal_images),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[float] = []
    model.train()
    for _ in range(epochs):
        total, count = 0.0, 0
        for (batch,) in loader:
            opt.zero_grad()
            recon, _ = model(batch)
            loss = reconstruction_loss(recon, batch)
            loss.backward()
            opt.step()
            total += float(loss.item()) * batch.shape[0]
            count += batch.shape[0]
        history.append(total / max(count, 1))
    model.eval()
    return model, history


def compute_anomaly_map(model: nn.Module, image: torch.Tensor, kernel_size: int = 3) -> tuple[torch.Tensor, float]:
    x = image.unsqueeze(0) if image.dim() == 3 else image
    model.eval()
    with torch.no_grad():
        recon, _ = model(x)
        mse_map = ((x - recon) ** 2).mean(dim=1, keepdim=True)
        smoothed = F.avg_pool2d(mse_map, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    amap = smoothed.squeeze(0).squeeze(0)
    return amap, float(amap.max().item())


def calibrate_threshold(scores: Sequence[float], labels: Sequence[int]) -> dict[str, float]:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    uniq = np.unique(s)
    cands = [(float(uniq[0]) - 1e-6, 0.0)]
    for i in range(len(uniq) - 1):
        cands.append((float((uniq[i] + uniq[i + 1]) / 2.0), float(uniq[i + 1] - uniq[i])))
    cands.append((float(uniq[-1]) + 1e-6, 0.0))
    best_key = (-1.0, -1.0, -1.0)
    best: dict[str, float] = {}
    for thr, gap in cands:
        pred = (s >= thr).astype(np.int64)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / float(y.size)
        key = (round(f1, 12), round(acc, 12), gap)
        if key > best_key:
            best_key = key
            best = {"threshold": float(thr), "precision": prec, "recall": rec, "f1": f1, "accuracy": acc}
    return best


def extract_defect_boxes(
    anomaly_map: torch.Tensor | np.ndarray, threshold: float, min_area: int = 4
) -> list[tuple[int, int, int, int, float]]:
    arr = anomaly_map.detach().cpu().numpy().astype(np.float32) if isinstance(anomaly_map, torch.Tensor) else np.asarray(anomaly_map, dtype=np.float32)
    h, w = arr.shape
    fg = arr >= float(threshold)
    visited = np.zeros((h, w), dtype=bool)
    boxes: list[tuple[int, int, int, int, float]] = []
    for r in range(h):
        for c in range(w):
            if not fg[r, c] or visited[r, c]:
                continue
            q = deque([(r, c)])
            visited[r, c] = True
            coords = []
            while q:
                cr, cc = q.popleft()
                coords.append((cr, cc))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and fg[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            q.append((nr, nc))
            if len(coords) >= min_area:
                rs = [p[0] for p in coords]
                cs = [p[1] for p in coords]
                peak = max(float(arr[pr, pc]) for pr, pc in coords)
                boxes.append((int(min(cs)), int(min(rs)), int(max(cs)) + 1, int(max(rs)) + 1, peak))
    boxes.sort(key=lambda b: (-b[4], b[1], b[0]))
    return boxes


class AnomalyInspector:
    """End-to-end surface defect inspector combining training, calibration, and localization."""

    def __init__(
        self,
        latent_dim: int = 32,
        epochs: int = 20,
        batch_size: int = 10,
        lr: float = 3e-3,
        min_box_area: int = 4,
        seed: int = 42,
    ) -> None:
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.min_box_area = min_box_area
        self.seed = seed
        self.model: ConvAutoencoder | None = None
        self.threshold: float | None = None
        self.calibration: dict[str, float] | None = None

    def fit(self, data_dir: Path | str | None = None) -> dict[str, Any]:
        """Train on normal patches and calibrate threshold on val_clean + val_defect."""
        normal = load_surface_split("normal", data_dir=data_dir)
        val_clean = load_surface_split("val_clean", data_dir=data_dir)
        val_defect = load_surface_split("val_defect", data_dir=data_dir)

        model, history = train_autoencoder(
            normal,
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            latent_dim=self.latent_dim,
            seed=self.seed,
        )
        self.model = model

        clean_scores = [compute_anomaly_map(model, img)[1] for img in val_clean]
        defect_scores = [compute_anomaly_map(model, img)[1] for img in val_defect]
        labels = [0] * len(clean_scores) + [1] * len(defect_scores)
        cal = calibrate_threshold(clean_scores + defect_scores, labels)
        self.threshold = float(cal["threshold"])
        self.calibration = cal

        return {
            "epochs": self.epochs,
            "initial_loss": float(history[0]),
            "final_loss": float(history[-1]),
            "threshold": float(cal["threshold"]),
            "precision": float(cal["precision"]),
            "recall": float(cal["recall"]),
            "f1": float(cal["f1"]),
            "accuracy": float(cal["accuracy"]),
        }

    def predict(
        self,
        image: torch.Tensor,
        gt_mask: torch.Tensor | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Inspect a single (3, H, W) image patch and optionally score mask IoU."""
        if self.model is None or self.threshold is None:
            raise RuntimeError("AnomalyInspector must be fitted via fit() before predict().")

        anomaly_map, score = compute_anomaly_map(self.model, image)
        is_defective = bool(score >= self.threshold)
        boxes = extract_defect_boxes(
            anomaly_map, threshold=self.threshold, min_area=self.min_box_area
        )

        mask_iou: float | None = None
        if gt_mask is not None:
            gt_arr = (
                gt_mask.detach().cpu().numpy()
                if isinstance(gt_mask, torch.Tensor)
                else np.asarray(gt_mask)
            )
            gt_bool = np.squeeze(gt_arr) > 0.5
            pred_bool = anomaly_map.detach().cpu().numpy() >= self.threshold
            intersection = float(np.logical_and(pred_bool, gt_bool).sum())
            union = float(np.logical_or(pred_bool, gt_bool).sum())
            mask_iou = (intersection / union) if union > 0.0 else 1.0

        return {
            "is_defective": is_defective,
            "anomaly_score": float(score),
            "boxes": boxes,
            "mask_iou": mask_iou,
        }


if __name__ == "__main__":
    inspector = AnomalyInspector(epochs=20)
    summary = inspector.fit()
    val_clean = load_surface_split("val_clean")
    val_defect = load_surface_split("val_defect")
    val_masks = load_surface_split("val_masks")
    clean_pred = inspector.predict(val_clean[0])
    defect_pred = inspector.predict(val_defect[0], gt_mask=val_masks[0])
    assert summary["f1"] == 1.0
    assert clean_pred["is_defective"] is False and clean_pred["boxes"] == []
    assert defect_pred["is_defective"] is True and len(defect_pred["boxes"]) >= 1
    assert defect_pred["mask_iou"] is not None and defect_pred["mask_iou"] >= 0.5
    print("Calibration summary:", summary)
    print("Clean prediction:", clean_pred)
    print("Defect prediction:", defect_pred)
