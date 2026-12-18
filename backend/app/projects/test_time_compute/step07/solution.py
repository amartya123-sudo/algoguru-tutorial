import json
from pathlib import Path
import time
from typing import Any
import torch
import torch.nn as nn

torch.manual_seed(42)
torch.set_num_threads(1)


def resolve_data_dir() -> Path:
    candidates = [
        Path("app/project_data/test_time_compute"),
        Path("tutorials/test_time_compute/data"),
        Path("data"),
    ]
    if "__file__" in globals():
        here = Path(__file__).resolve()
        candidates.append(here.parent.parent / "data")
        candidates.append(here.parent.parent.parent.parent / "project_data" / "test_time_compute")
    candidates.append(Path("/app/app/project_data/test_time_compute"))
    for candidate in candidates:
        if (candidate / "prm_traces.json").exists():
            return candidate
    return Path("/app/app/project_data/test_time_compute")


DATA_DIR = resolve_data_dir()


def build_prm_dataset(data_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(data_path) if data_path is not None else (DATA_DIR / "prm_traces.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    prefixes = payload["step_prefixes"]
    train_rows = [row for row in prefixes if row.get("split") == "train"]
    val_rows = [row for row in prefixes if row.get("split") == "val"]
    X_train = torch.tensor([r["features"] for r in train_rows], dtype=torch.float32)
    y_train = torch.tensor([[float(r["step_valid"])] for r in train_rows], dtype=torch.float32)
    X_val = torch.tensor([r["features"] for r in val_rows], dtype=torch.float32)
    y_val = torch.tensor([[float(r["step_valid"])] for r in val_rows], dtype=torch.float32)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "feature_dim": int(X_train.shape[1]),
    }


class ProcessRewardModel(nn.Module):
    def __init__(self, input_dim: int = 8, hidden_dim: int = 32) -> None:
        super().__init__()
        mid_dim = max(4, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = x.unsqueeze(0) if x.dim() == 1 else x
        return self.net(inp)

    def predict_step_probs(self, x: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                probs = torch.sigmoid(self.forward(x)).squeeze(-1)
        finally:
            if was_training:
                self.train()
        return probs


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    p = probs.detach().reshape(-1)
    y = labels.detach().reshape(-1)
    if p.numel() == 0:
        return 0.0
    ece = 0.0
    edges = torch.linspace(0.0, 1.0, steps=n_bins + 1)
    for idx in range(n_bins):
        lo, hi = float(edges[idx].item()), float(edges[idx + 1].item())
        mask = (p >= lo) & (p <= hi if idx == n_bins - 1 else p < hi)
        if int(mask.sum().item()) > 0:
            bin_acc = float(y[mask].mean().item())
            bin_conf = float(p[mask].mean().item())
            ece += (float(mask.sum().item()) / float(p.numel())) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_auroc(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute exact Mann-Whitney U ROC-AUC without external dependencies."""
    p = probs.detach().reshape(-1).tolist()
    y = labels.detach().reshape(-1).tolist()
    pos = [pv for pv, yv in zip(p, y) if yv >= 0.5]
    neg = [pv for pv, yv in zip(p, y) if yv < 0.5]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for pv in pos:
        for nv in neg:
            if pv > nv:
                wins += 1.0
            elif pv == nv:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def train_and_evaluate_prm(
    data_path: Path | str | None = None,
    epochs: int = 100,
    lr: float = 1e-2,
    hidden_dim: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Train ProcessRewardModel with BCEWithLogitsLoss and evaluate calibration on validation split."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    dataset = build_prm_dataset(data_path)
    X_train, y_train = dataset["X_train"], dataset["y_train"]
    X_val, y_val = dataset["X_val"], dataset["y_val"]

    model = ProcessRewardModel(input_dim=dataset["feature_dim"], hidden_dim=hidden_dim)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    loss_history: list[float] = []
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val)
        val_loss = float(criterion(val_logits, y_val).item())
        val_probs = torch.sigmoid(val_logits).squeeze(-1)
        val_preds = (val_probs >= 0.5).to(torch.float32)
        val_accuracy = float((val_preds == y_val.squeeze(-1)).to(torch.float32).mean().item())
        val_ece = compute_ece(val_probs, y_val)
        val_auroc = compute_auroc(val_probs, y_val)

    elapsed = time.perf_counter() - t0
    return {
        "model": model,
        "train_loss_history": loss_history,
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_ece": val_ece,
        "val_auroc": val_auroc,
        "elapsed_seconds": elapsed,
    }


if __name__ == "__main__":
    report = train_and_evaluate_prm()
    assert report["final_loss"] < report["initial_loss"]
    assert report["val_accuracy"] > 0.85
    assert report["elapsed_seconds"] < 1.5
    print(
        f"Loss: {report['initial_loss']:.4f} -> {report['final_loss']:.4f} | "
        f"Val Acc: {report['val_accuracy']:.4f} | ECE: {report['val_ece']:.4f} | "
        f"AUROC: {report['val_auroc']:.4f} | Time: {report['elapsed_seconds']:.3f}s"
    )
