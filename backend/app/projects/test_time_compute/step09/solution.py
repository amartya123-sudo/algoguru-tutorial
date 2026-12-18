from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any
import torch
import torch.nn as nn

torch.manual_seed(42)
torch.set_num_threads(1)

VALID_OPS = ("+", "-", "*", "//")
STEP_PATTERN = re.compile(r"^\s*(-?\d+)\s*(\+|-|\*|//)\s*(-?\d+)\s*=\s*(-?\d+)\s*$")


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
        if (candidate / "problems.json").exists():
            return candidate
    return Path("/app/app/project_data/test_time_compute")


DATA_DIR = resolve_data_dir()


def load_problems(filename: str = "problems.json") -> list[dict[str, Any]]:
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))["problems"]


@dataclass(frozen=True)
class ReasoningState:
    numbers: tuple[int, ...]
    target: int
    history: tuple[str, ...] = ()
    depth: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "numbers", tuple(int(x) for x in self.numbers))
        object.__setattr__(self, "target", int(self.target))
        object.__setattr__(self, "history", tuple(str(h) for h in self.history))
        object.__setattr__(self, "depth", int(self.depth))


def apply_operation(state: ReasoningState, idx_a: int, idx_b: int, op: str) -> ReasoningState:
    n = len(state.numbers)
    if idx_a == idx_b or not (0 <= idx_a < n) or not (0 <= idx_b < n):
        raise ValueError("Invalid operand indices.")
    if op not in VALID_OPS:
        raise ValueError(f"Unsupported operator {op!r}.")
    a, b = state.numbers[idx_a], state.numbers[idx_b]
    if op == "+":
        result = a + b
    elif op == "-":
        if a - b <= 0:
            raise ValueError("Subtraction must produce positive integer.")
        result = a - b
    elif op == "*":
        result = a * b
    else:
        if b <= 0 or a % b != 0:
            raise ValueError("Exact integer division required.")
        result = a // b
    remaining = [val for k, val in enumerate(state.numbers) if k not in (idx_a, idx_b)]
    return ReasoningState(
        numbers=tuple(sorted(remaining + [result])),
        target=state.target,
        history=state.history + (f"{a} {op} {b} = {result}",),
        depth=state.depth + 1,
    )


def verify_solution_trace(
    initial_pool: list[int] | tuple[int, ...],
    target: int,
    trace: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    state = ReasoningState(numbers=tuple(sorted(int(x) for x in initial_pool)), target=int(target))
    for step_str in trace:
        match = STEP_PATTERN.match(str(step_str))
        if not match:
            return {"is_correct": False}
        a, op, b, claimed = int(match.group(1)), match.group(2), int(match.group(3)), int(match.group(4))
        try:
            idx_a = state.numbers.index(a)
        except ValueError:
            return {"is_correct": False}
        idx_b = next((pos for pos, val in enumerate(state.numbers) if pos != idx_a and val == b), None)
        if idx_b is None:
            return {"is_correct": False}
        try:
            nxt = apply_operation(state, idx_a, idx_b, op)
        except ValueError:
            return {"is_correct": False}
        if int(nxt.history[-1].split("=")[-1].strip()) != claimed:
            return {"is_correct": False}
        state = nxt
    return {"is_correct": state.target in state.numbers}


def enumerate_unique_transitions(state: ReasoningState) -> list[tuple[str, int, int, int, ReasoningState]]:
    seen: set[tuple[int, ...]] = set()
    transitions: list[tuple[str, int, int, int, ReasoningState]] = []
    n = len(state.numbers)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for op in VALID_OPS:
                if op in ("+", "*") and i > j:
                    continue
                try:
                    nxt = apply_operation(state, i, j, op)
                except ValueError:
                    continue
                if nxt.numbers not in seen:
                    seen.add(nxt.numbers)
                    res = int(nxt.history[-1].split("=")[-1].strip())
                    transitions.append((op, state.numbers[i], state.numbers[j], res, nxt))
    return transitions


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


def train_reference_prm(seed: int = 42) -> ProcessRewardModel:
    torch.manual_seed(seed)
    payload = json.loads((DATA_DIR / "prm_traces.json").read_text(encoding="utf-8"))
    train_rows = [r for r in payload["step_prefixes"] if r["split"] == "train"]
    X_tr = torch.tensor([r["features"] for r in train_rows], dtype=torch.float32)
    y_tr = torch.tensor([[float(r["step_valid"])] for r in train_rows], dtype=torch.float32)
    model = ProcessRewardModel(input_dim=X_tr.shape[1], hidden_dim=32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    for _ in range(100):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = crit(model(X_tr), y_tr)
        loss.backward()
        opt.step()
    model.eval()
    return model


def score_trajectory(step_probs: list[float], method: str = "min") -> float:
    if not step_probs:
        raise ValueError("step_probs must be non-empty.")
    if method == "min":
        return min(step_probs)
    if method == "prod":
        return math.prod(max(1e-6, min(1.0, p)) for p in step_probs)
    if method == "mean":
        return sum(step_probs) / float(len(step_probs))
    if method == "last":
        return step_probs[-1]
    raise ValueError(f"Unsupported aggregation method {method!r}.")


def solve_beam_search(
    problem: dict[str, Any],
    prm_model: ProcessRewardModel,
    beam_width: int = 4,
    branch_factor: int = 6,
    max_depth: int | None = None,
    agg_method: str = "min",
) -> dict[str, Any]:
    """Search the reasoning tree level-by-level with PRM-guided Beam Search."""
    if beam_width <= 0 or branch_factor <= 0:
        raise ValueError("beam_width and branch_factor must be positive.")

    pool = problem["pool"]
    target = int(problem["target"])
    depth_limit = int(max_depth if max_depth is not None else problem.get("max_depth", max(1, len(pool) - 1)))
    root = ReasoningState(numbers=tuple(sorted(int(x) for x in pool)), target=target)

    if target in root.numbers:
        return {
            "problem_id": problem.get("problem_id", ""),
            "solved": True,
            "is_correct": True,
            "trace": [],
            "best_score": 1.0,
            "nodes_expanded": 1,
            "beam_width": beam_width,
        }

    beam: list[tuple[float, list[float], ReasoningState]] = [(1.0, [], root)]
    visited: set[tuple[int, ...]] = {root.numbers}
    nodes_expanded = 0

    for _ in range(depth_limit):
        next_candidates: list[tuple[float, list[float], ReasoningState]] = []
        for _, step_hist, state in beam:
            transitions = enumerate_unique_transitions(state)
            if not transitions:
                continue
            feats = [
                extract_step_features(state, nxt, op, a, b, res, depth_limit, True)
                for op, a, b, res, nxt in transitions
            ]
            probs = prm_model.predict_step_probs(torch.tensor(feats, dtype=torch.float32)).tolist()

            local: list[tuple[float, int, list[float], ReasoningState]] = []
            for (_, _, _, _, nxt), prob in zip(transitions, probs):
                new_hist = step_hist + [float(prob)]
                path_score = score_trajectory(new_hist, method=agg_method)
                dist = min(abs(x - target) for x in nxt.numbers)
                local.append((path_score, -dist, new_hist, nxt))

            local.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for path_score, _, new_hist, nxt in local[:branch_factor]:
                nodes_expanded += 1
                if target in nxt.numbers:
                    trace = list(nxt.history)
                    ver = verify_solution_trace(pool, target, trace)
                    return {
                        "problem_id": problem.get("problem_id", ""),
                        "solved": True,
                        "is_correct": bool(ver["is_correct"]),
                        "trace": trace,
                        "best_score": float(path_score),
                        "nodes_expanded": nodes_expanded,
                        "beam_width": beam_width,
                    }
                if nxt.numbers not in visited:
                    visited.add(nxt.numbers)
                    next_candidates.append((float(path_score), new_hist, nxt))

        if not next_candidates:
            break
        next_candidates.sort(
            key=lambda item: (item[0], -min(abs(x - target) for x in item[2].numbers)),
            reverse=True,
        )
        beam = next_candidates[:beam_width]

    best_score, _, best_state = beam[0] if beam else (0.0, [], root)
    return {
        "problem_id": problem.get("problem_id", ""),
        "solved": False,
        "is_correct": False,
        "trace": list(best_state.history),
        "best_score": float(best_score),
        "nodes_expanded": nodes_expanded,
        "beam_width": beam_width,
    }


if __name__ == "__main__":
    prm = train_reference_prm()
    probs = load_problems()
    solved_cnt = sum(1 for p in probs if solve_beam_search(p, prm, beam_width=4)["is_correct"])
    assert solved_cnt >= 18, f"Expected >= 18 solved, got {solved_cnt}"
    print(f"Beam Search (width=4) solved: {solved_cnt}/{len(probs)}")
