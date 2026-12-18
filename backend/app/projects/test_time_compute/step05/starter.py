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
    """Load step-level supervision prefixes into leakage-free train/val PyTorch tensors.

    Requirements:
    - Read JSON from data_path (defaulting to DATA_DIR / 'prm_traces.json') and extract 'step_prefixes'.
    - Partition records strictly by split ('train' vs 'val') and assert train/val problem_ids are disjoint.
    - Convert features to float32 tensors X_train (N_train, 8) and X_val (N_val, 8), and labels
      'step_valid' (0 or 1) to float32 tensors y_train (N_train, 1) and y_val (N_val, 1).
    - Compute train-only feature_mean and feature_std (clamped >= 1e-6) without touching val data.
    - Return dict containing X_train, y_train, X_val, y_val, feature_mean, feature_std,
      feature_dim, train_size, val_size, pos_rate_train, pos_rate_val,
      train_problem_ids, val_problem_ids.
    """
    # TODO: Load prm_traces.json, enforce split & problem_id isolation, validate shapes/values,
    # and build float32 PyTorch tensors plus train-only statistics.
    raise NotImplementedError("Implement build_prm_dataset")


if __name__ == "__main__":
    ds = build_prm_dataset()
    print(
        f"Train={ds['X_train'].shape} (pos={ds['pos_rate_train']:.3f}), "
        f"Val={ds['X_val'].shape} (pos={ds['pos_rate_val']:.3f})"
    )
