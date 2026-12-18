from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import torch

torch.manual_seed(42)
torch.set_num_threads(1)

FEATURE_DIM = 8
FEATURE_NAMES = (
    "norm_min_dist",
    "step_delta",
    "operator_validity",
    "depth_ratio",
    "branch_redundancy",
    "exact_hit",
    "remaining_ratio",
    "reachability_margin",
)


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


@dataclass(frozen=True)
class ReasoningState:
    numbers: tuple[int, ...]
    target: int
    history: tuple[str, ...] = ()
    depth: int = 0


def extract_step_features(
    prev_state: ReasoningState,
    next_state: ReasoningState,
    op: str,
    a: int,
    b: int,
    result: int,
    max_depth: int,
    operator_valid: bool = True,
) -> list[float]:
    """Compute the 8-dimensional process supervision feature vector for a step transition."""
    target = prev_state.target
    prev_dist = min(abs(x - target) for x in prev_state.numbers) if prev_state.numbers else abs(target)
    next_dist = min(abs(x - target) for x in next_state.numbers) if next_state.numbers else abs(target)
    scale = max(1.0, float(abs(target)))
    norm_min_dist = min(2.0, float(next_dist) / scale)
    step_delta = max(-1.0, min(1.0, float(prev_dist - next_dist) / max(1.0, float(prev_dist) + 1.0)))
    op_val = 1.0 if operator_valid else 0.0
    depth_ratio = min(1.0, float(next_state.depth) / max(1, max_depth))

    is_identity_op = (op == "*" and (a == 1 or b == 1)) or (op == "//" and b == 1)
    if is_identity_op or next_state.numbers == prev_state.numbers:
        redundancy = 1.0
    elif result == a or result == b or (result in prev_state.numbers and next_state.numbers.count(result) > 1):
        redundancy = 0.5
    else:
        redundancy = 0.0

    exact_hit = 1.0 if target in next_state.numbers else 0.0
    remaining_ratio = max(0.0, float(len(next_state.numbers) - 1) / max(1, max_depth))

    if exact_hit == 1.0:
        reachability = 1.0
    elif len(next_state.numbers) <= 1 or not operator_valid:
        reachability = 0.0
    elif len(next_state.numbers) == 2:
        x, y = next_state.numbers
        one_step = {x + y, x * y}
        if x > y:
            one_step.add(x - y)
        if y > x:
            one_step.add(y - x)
        if y > 0 and x % y == 0:
            one_step.add(x // y)
        if x > 0 and y % x == 0:
            one_step.add(y // x)
        reachability = 0.95 if target in one_step else 0.0
    else:
        max_val = 1
        for v in next_state.numbers:
            max_val = (max_val + v) if v <= 1 else min(1_000_000, max_val * v)
        upper = max(max_val, sum(next_state.numbers))
        if target > upper:
            reachability = 0.0
        else:
            best_pair_dist = next_dist
            nums = next_state.numbers
            for ii in range(len(nums)):
                for jj in range(ii + 1, len(nums)):
                    u, w = nums[ii], nums[jj]
                    cands = [u + w, u * w]
                    if u != w:
                        cands.append(abs(u - w))
                    if w > 0 and u % w == 0:
                        cands.append(u // w)
                    if u > 0 and w % u == 0:
                        cands.append(w // u)
                    for cv in cands:
                        best_pair_dist = min(best_pair_dist, abs(cv - target))
            reachability = 0.5 + 0.5 / (1.0 + float(best_pair_dist) / scale)

    return [
        round(norm_min_dist, 6),
        round(step_delta, 6),
        round(op_val, 6),
        round(depth_ratio, 6),
        round(redundancy, 6),
        round(exact_hit, 6),
        round(remaining_ratio, 6),
        round(reachability, 6),
    ]


def build_prm_dataset(data_path: Path | str | None = None) -> dict[str, Any]:
    """Load step-level supervision prefixes into leakage-free train/val PyTorch tensors."""
    path = Path(data_path) if data_path is not None else (DATA_DIR / "prm_traces.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    prefixes = payload["step_prefixes"]

    train_rows = [row for row in prefixes if row.get("split") == "train"]
    val_rows = [row for row in prefixes if row.get("split") == "val"]
    if not train_rows or not val_rows:
        raise ValueError("Dataset must contain both non-empty 'train' and 'val' splits.")

    train_pids = {str(r["problem_id"]) for r in train_rows if "problem_id" in r}
    val_pids = {str(r["problem_id"]) for r in val_rows if "problem_id" in r}
    overlap = train_pids & val_pids
    if overlap:
        raise ValueError(f"Leakage detected: overlapping problem_ids across splits: {sorted(overlap)}")

    X_train = torch.tensor([r["features"] for r in train_rows], dtype=torch.float32)
    y_train = torch.tensor([[float(r["step_valid"])] for r in train_rows], dtype=torch.float32)
    X_val = torch.tensor([r["features"] for r in val_rows], dtype=torch.float32)
    y_val = torch.tensor([[float(r["step_valid"])] for r in val_rows], dtype=torch.float32)

    if X_train.ndim != 2 or X_val.ndim != 2 or X_train.shape[1] != X_val.shape[1]:
        raise ValueError("Feature matrices must be 2D with matching feature dimension.")
    if not (torch.isfinite(X_train).all() and torch.isfinite(X_val).all()):
        raise ValueError("Feature tensors contain NaN or Inf values.")

    feature_mean = X_train.mean(dim=0)
    feature_std = X_train.std(dim=0, unbiased=False).clamp(min=1e-6)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "feature_dim": int(X_train.shape[1]),
        "train_size": int(X_train.shape[0]),
        "val_size": int(X_val.shape[0]),
        "pos_rate_train": float(y_train.mean().item()),
        "pos_rate_val": float(y_val.mean().item()),
        "train_problem_ids": sorted(train_pids),
        "val_problem_ids": sorted(val_pids),
    }


if __name__ == "__main__":
    ds = build_prm_dataset()
    assert ds["X_train"].shape == (133, 8)
    assert ds["X_val"].shape == (45, 8)
    assert set(ds["train_problem_ids"]).isdisjoint(set(ds["val_problem_ids"]))
    print(
        f"Train={ds['X_train'].shape} (pos={ds['pos_rate_train']:.3f}), "
        f"Val={ds['X_val'].shape} (pos={ds['pos_rate_val']:.3f})"
    )
