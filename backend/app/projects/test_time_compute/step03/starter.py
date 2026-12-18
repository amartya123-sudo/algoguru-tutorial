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
    """Propose up to num_candidates unique legal next states via seeded temperature sampling.

    - Return [] if num_candidates <= 0 or no legal moves exist.
    - Score each unique next state with hit bonus (8.0 if target in nxt.numbers else 0.0)
      minus 4.0 * min_dist / max(1.0, abs(state.target)).
    - When temperature <= 0.0, return top-k deterministically sorted by (-score, nxt.numbers).
    - Otherwise sample without replacement proportional to exp((score - max_score) / temperature)
      using rng (or random.Random(seed)).
    """
    # TODO: Implement deterministic greedy (temperature <= 0) and seeded softmax sampling without replacement.
    raise NotImplementedError("Implement propose_step_candidates")


if __name__ == "__main__":
    p0 = load_problems()[0]
    root = ReasoningState(numbers=tuple(sorted(p0["pool"])), target=p0["target"])
    cands = propose_step_candidates(root, num_candidates=4, temperature=0.55, seed=42)
    for c in cands:
        print(c.history[-1], "->", c.numbers)
