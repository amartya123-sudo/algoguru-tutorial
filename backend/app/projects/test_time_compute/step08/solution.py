from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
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
        if (candidate / "prm_traces.json").exists():
            return candidate
    return Path("/app/app/project_data/test_time_compute")


DATA_DIR = resolve_data_dir()


def load_sample_trajectories(step_key: str = "step08") -> list[dict[str, Any]]:
    payload = json.loads((DATA_DIR / "prm_traces.json").read_text(encoding="utf-8"))
    return payload["sample_trajectories"][step_key]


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


def extract_trace_features(
    initial_pool: list[int] | tuple[int, ...],
    target: int,
    max_depth: int,
    trace: list[str] | tuple[str, ...],
) -> list[list[float]]:
    """Extract step feature vectors for any trace, flagging malformed/illegal steps cleanly."""
    curr = ReasoningState(numbers=tuple(sorted(int(x) for x in initial_pool)), target=int(target))
    feats: list[list[float]] = []
    for step_str in trace:
        match = STEP_PATTERN.match(str(step_str))
        if not match:
            feats.append(extract_step_features(curr, curr, "+", 0, 0, 0, max_depth, operator_valid=False))
            continue
        a, op, b, claimed = int(match.group(1)), match.group(2), int(match.group(3)), int(match.group(4))
        idx_a = curr.numbers.index(a) if a in curr.numbers else -1
        idx_b = next((pos for pos, val in enumerate(curr.numbers) if pos != idx_a and val == b), -1)
        if idx_a < 0 or idx_b < 0:
            bad = ReasoningState(numbers=curr.numbers[1:] if len(curr.numbers) > 1 else (), target=curr.target, depth=curr.depth + 1)
            feats.append(extract_step_features(curr, bad, op, a, b, claimed, max_depth, operator_valid=False))
            curr = bad
            continue
        try:
            nxt = apply_operation(curr, idx_a, idx_b, op)
            actual = int(nxt.history[-1].split("=")[-1].strip())
            if actual != claimed:
                feats.append(extract_step_features(curr, nxt, op, a, b, claimed, max_depth, operator_valid=False))
            else:
                feats.append(extract_step_features(curr, nxt, op, a, b, actual, max_depth, operator_valid=True))
            curr = nxt
        except ValueError:
            bad = ReasoningState(numbers=curr.numbers[1:] if len(curr.numbers) > 1 else (), target=curr.target, depth=curr.depth + 1)
            feats.append(extract_step_features(curr, bad, op, a, b, claimed, max_depth, operator_valid=False))
            curr = bad
    return feats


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


def _generate_candidates(problem: dict[str, Any], num_samples: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    max_depth = int(problem.get("max_depth", max(1, len(problem["pool"]) - 1)))
    target = int(problem["target"])
    scale = max(1.0, float(abs(target)))
    out: list[dict[str, Any]] = []
    for _ in range(num_samples):
        curr = ReasoningState(numbers=tuple(sorted(problem["pool"])), target=target)
        feats: list[list[float]] = []
        for _ in range(max_depth):
            if curr.target in curr.numbers or len(curr.numbers) < 2:
                break
            seen: set[tuple[int, ...]] = set()
            moves: list[tuple[float, str, int, int, int, ReasoningState]] = []
            for i in range(len(curr.numbers)):
                for j in range(len(curr.numbers)):
                    if i == j:
                        continue
                    for op in VALID_OPS:
                        if op in ("+", "*") and i > j:
                            continue
                        try:
                            nxt = apply_operation(curr, i, j, op)
                        except ValueError:
                            continue
                        if nxt.numbers not in seen:
                            seen.add(nxt.numbers)
                            hit = 8.0 if target in nxt.numbers else 0.0
                            dist = min(abs(x - target) for x in nxt.numbers)
                            res = int(nxt.history[-1].split("=")[-1].strip())
                            moves.append((hit - 4.0 * (dist / scale), op, curr.numbers[i], curr.numbers[j], res, nxt))
            if not moves:
                break
            logits = [m[0] / 0.55 for m in moves]
            m_max = max(logits)
            weights = [math.exp(lg - m_max) for lg in logits]
            draw = rng.random() * sum(weights)
            cum = 0.0
            pick = moves[-1]
            for mv, w in zip(moves, weights):
                cum += w
                if draw <= cum:
                    pick = mv
                    break
            _, op, a, b, res, nxt = pick
            feats.append(extract_step_features(curr, nxt, op, a, b, res, max_depth, True))
            curr = nxt
        ans = curr.target if curr.target in curr.numbers else min(curr.numbers, key=lambda x: abs(x - curr.target))
        out.append({"trace": list(curr.history), "final_answer": int(ans), "step_features": feats})
    return out


def score_trajectory(
    step_probs: list[float] | tuple[float, ...] | torch.Tensor,
    method: str = "min",
) -> float:
    """Aggregate per-step PRM probabilities into a single trajectory quality score."""
    if isinstance(step_probs, torch.Tensor):
        probs = [float(v) for v in step_probs.detach().reshape(-1).tolist()]
    else:
        probs = [float(v) for v in step_probs]

    if not probs:
        raise ValueError("step_probs must be non-empty.")

    if method == "min":
        return min(probs)
    if method == "prod":
        return math.prod(max(1e-6, min(1.0, p)) for p in probs)
    if method == "mean":
        return sum(probs) / float(len(probs))
    if method == "last":
        return probs[-1]
    raise ValueError(f"Unsupported aggregation method {method!r}; expected 'min', 'prod', 'mean', or 'last'.")


def solve_prm_best_of_n(
    problem: dict[str, Any],
    prm_model: ProcessRewardModel,
    candidate_trajectories: list[dict[str, Any]] | None = None,
    num_samples: int = 8,
    agg_method: str = "min",
    seed: int = 42,
) -> dict[str, Any]:
    """Select the highest-scoring trajectory from up to num_samples candidates using PRM Best-of-N."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")

    pool = problem["pool"]
    target = int(problem["target"])
    max_depth = int(problem.get("max_depth", max(1, len(pool) - 1)))

    if candidate_trajectories is not None:
        candidates = list(candidate_trajectories[:num_samples])
    else:
        candidates = _generate_candidates(problem, num_samples=num_samples, seed=seed)

    if not candidates:
        raise ValueError("At least one candidate trajectory is required.")

    candidate_scores: list[float] = []
    for cand in candidates:
        feats = cand.get("step_features")
        if not feats:
            feats = extract_trace_features(pool, target, max_depth, cand.get("trace", []))
        if feats:
            step_probs = prm_model.predict_step_probs(torch.tensor(feats, dtype=torch.float32))
            sc = score_trajectory(step_probs, method=agg_method)
        else:
            sc = 1.0 if target in pool else 0.0
        candidate_scores.append(float(sc))

    best_idx = max(range(len(candidates)), key=lambda idx: candidate_scores[idx])
    best_cand = candidates[best_idx]
    selected_trace = list(best_cand.get("trace", []))
    selected_answer = int(best_cand.get("final_answer", target if target in pool else 0))
    verification = verify_solution_trace(pool, target, selected_trace)

    return {
        "problem_id": problem.get("problem_id", ""),
        "selected_trace": selected_trace,
        "selected_answer": selected_answer,
        "selected_score": candidate_scores[best_idx],
        "candidate_scores": candidate_scores,
        "is_correct": bool(verification["is_correct"]),
        "num_candidates": len(candidates),
    }


if __name__ == "__main__":
    prm = train_reference_prm()
    samples = load_sample_trajectories("step08")
    solved = 0
    for item in samples:
        res = solve_prm_best_of_n(item, prm, candidate_trajectories=item["trajectories"], num_samples=8)
        solved += int(res["is_correct"])
        print(item["problem_id"], "score=", round(res["selected_score"], 3), "ans=", res["selected_answer"], "ok=", res["is_correct"])
    assert solved == len(samples)
