from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

VALID_OPS = ("+", "-", "*", "//")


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
    payload = json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
    return payload["problems"]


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


def enumerate_valid_moves(state: ReasoningState) -> list[ReasoningState]:
    """Enumerate unique legal next ReasoningState transitions from state."""
    seen_numbers: set[tuple[int, ...]] = set()
    candidates: list[ReasoningState] = []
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
                if nxt.numbers not in seen_numbers:
                    seen_numbers.add(nxt.numbers)
                    candidates.append(nxt)
    return candidates


def propose_step_candidates(
    state: ReasoningState,
    num_candidates: int = 4,
    temperature: float = 0.55,
    seed: int | None = 42,
    rng: random.Random | None = None,
) -> list[ReasoningState]:
    """Propose up to num_candidates unique legal next states via seeded temperature sampling."""
    if num_candidates <= 0 or len(state.numbers) < 2:
        return []
    moves = enumerate_valid_moves(state)
    if not moves:
        return []

    scale = max(1.0, float(abs(state.target)))
    scored: list[tuple[float, ReasoningState]] = []
    for nxt in moves:
        hit_bonus = 8.0 if state.target in nxt.numbers else 0.0
        min_dist = min(abs(x - state.target) for x in nxt.numbers)
        score = hit_bonus - 4.0 * (float(min_dist) / scale)
        scored.append((score, nxt))

    if temperature <= 0.0:
        scored.sort(key=lambda item: (-item[0], item[1].numbers))
        return [item[1] for item in scored[:num_candidates]]

    local_rng = rng if rng is not None else random.Random(seed)
    pool = list(scored)
    selected: list[ReasoningState] = []
    k = min(num_candidates, len(pool))
    for _ in range(k):
        logits = [sc / temperature for sc, _ in pool]
        max_logit = max(logits)
        weights = [math.exp(lg - max_logit) for lg in logits]
        total_w = sum(weights)
        draw = local_rng.random() * total_w
        cumulative = 0.0
        chosen_idx = len(pool) - 1
        for idx, w in enumerate(weights):
            cumulative += w
            if draw <= cumulative:
                chosen_idx = idx
                break
        selected.append(pool.pop(chosen_idx)[1])
    return selected


if __name__ == "__main__":
    p0 = load_problems()[0]
    root = ReasoningState(numbers=tuple(sorted(p0["pool"])), target=p0["target"])
    cands_a = propose_step_candidates(root, num_candidates=4, temperature=0.55, seed=42)
    cands_b = propose_step_candidates(root, num_candidates=4, temperature=0.55, seed=42)
    assert cands_a == cands_b
    assert len({c.numbers for c in cands_a}) == len(cands_a)
    for c in cands_a:
        print(c.history[-1], "->", c.numbers)
