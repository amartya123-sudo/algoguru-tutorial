from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
from typing import Any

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


def load_sample_trajectories(step_key: str = "step04") -> list[dict[str, Any]]:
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
            raise ValueError("Subtraction must produce a positive integer.")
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
    for step_idx, step_str in enumerate(trace):
        match = STEP_PATTERN.match(str(step_str))
        if not match:
            return {"is_correct": False, "error": f"Malformed step {step_idx}"}
        a, op, b, claimed = int(match.group(1)), match.group(2), int(match.group(3)), int(match.group(4))
        try:
            idx_a = state.numbers.index(a)
        except ValueError:
            return {"is_correct": False, "error": f"Missing operand {a}"}
        idx_b = next((pos for pos, val in enumerate(state.numbers) if pos != idx_a and val == b), None)
        if idx_b is None:
            return {"is_correct": False, "error": f"Missing second operand {b}"}
        try:
            next_state = apply_operation(state, idx_a, idx_b, op)
        except ValueError as exc:
            return {"is_correct": False, "error": str(exc)}
        actual = int(next_state.history[-1].split("=")[-1].strip())
        if actual != claimed:
            return {"is_correct": False, "error": "Arithmetic mismatch"}
        state = next_state
    reached = state.target in state.numbers
    return {"is_correct": reached, "error": None if reached else "Target not reached"}


def propose_step_candidates(
    state: ReasoningState,
    num_candidates: int = 4,
    temperature: float = 0.55,
    rng: random.Random | None = None,
) -> list[ReasoningState]:
    if num_candidates <= 0 or len(state.numbers) < 2:
        return []
    seen: set[tuple[int, ...]] = set()
    scored: list[tuple[float, ReasoningState]] = []
    scale = max(1.0, float(abs(state.target)))
    for i in range(len(state.numbers)):
        for j in range(len(state.numbers)):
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
                    hit = 8.0 if state.target in nxt.numbers else 0.0
                    dist = min(abs(x - state.target) for x in nxt.numbers)
                    scored.append((hit - 4.0 * (dist / scale), nxt))
    if not scored:
        return []
    if temperature <= 0.0:
        scored.sort(key=lambda item: (-item[0], item[1].numbers))
        return [item[1] for item in scored[:num_candidates]]
    local_rng = rng if rng is not None else random.Random(42)
    pool = list(scored)
    selected: list[ReasoningState] = []
    for _ in range(min(num_candidates, len(pool))):
        logits = [sc / temperature for sc, _ in pool]
        m = max(logits)
        weights = [math.exp(lg - m) for lg in logits]
        draw = local_rng.random() * sum(weights)
        cum = 0.0
        idx_pick = len(pool) - 1
        for idx, w in enumerate(weights):
            cum += w
            if draw <= cum:
                idx_pick = idx
                break
        selected.append(pool.pop(idx_pick)[1])
    return selected


def generate_stochastic_trajectory(
    problem: dict[str, Any],
    temperature: float,
    rng: random.Random,
) -> dict[str, Any]:
    """Roll out a single stochastic reasoning trajectory up to problem['max_depth']."""
    max_depth = int(problem.get("max_depth", max(1, len(problem["pool"]) - 1)))
    curr = ReasoningState(numbers=tuple(sorted(problem["pool"])), target=int(problem["target"]))
    for _ in range(max_depth):
        if curr.target in curr.numbers:
            break
        cands = propose_step_candidates(curr, num_candidates=1, temperature=temperature, rng=rng)
        if not cands:
            break
        curr = cands[0]
    final_answer = (
        curr.target
        if curr.target in curr.numbers
        else min(curr.numbers, key=lambda x: abs(x - curr.target))
    )
    return {"trace": list(curr.history), "final_answer": int(final_answer)}


def solve_majority_vote(
    problem: dict[str, Any],
    num_samples: int = 8,
    temperature: float = 0.55,
    seed: int = 42,
    precomputed_trajectories: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Select the most frequent candidate final answer across num_samples trajectories."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")

    if precomputed_trajectories is not None:
        trajectories = list(precomputed_trajectories[:num_samples])
    else:
        rng = random.Random(seed)
        trajectories = [
            generate_stochastic_trajectory(problem, temperature=temperature, rng=rng)
            for _ in range(num_samples)
        ]

    if not trajectories:
        raise ValueError("At least one candidate trajectory is required for majority voting.")

    counts = Counter(int(traj["final_answer"]) for traj in trajectories)
    winning_answer, winning_votes = counts.most_common(1)[0]
    winning_traj = next(
        traj for traj in trajectories if int(traj["final_answer"]) == winning_answer
    )
    winning_trace = list(winning_traj["trace"])
    verification = verify_solution_trace(problem["pool"], problem["target"], winning_trace)

    return {
        "problem_id": problem.get("problem_id", ""),
        "winning_answer": int(winning_answer),
        "winning_trace": winning_trace,
        "vote_counts": {int(k): int(v) for k, v in counts.items()},
        "consensus_ratio": float(winning_votes) / float(len(trajectories)),
        "num_samples": len(trajectories),
        "is_correct": bool(verification["is_correct"]),
    }


if __name__ == "__main__":
    samples = load_sample_trajectories("step04")
    results = [
        solve_majority_vote(item, num_samples=8, precomputed_trajectories=item["trajectories"])
        for item in samples
    ]
    assert all(r["num_samples"] == 8 for r in results)
    assert any(r["is_correct"] for r in results)
    for item, res in zip(samples, results):
        print(item["problem_id"], "target=", item["target"], "->", res["winning_answer"], "ok=", res["is_correct"])
