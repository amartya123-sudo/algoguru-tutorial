from dataclasses import dataclass
import json
from pathlib import Path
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


def is_goal_reached(state: ReasoningState) -> bool:
    """Return True if state.target is present in state.numbers."""
    # TODO: Check exact target membership in state.numbers.
    raise NotImplementedError("Implement is_goal_reached")


def verify_solution_trace(
    initial_pool: list[int] | tuple[int, ...],
    target: int,
    trace: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Independently replay and verify an entire reasoning trace from initial_pool.

    Must verify each step string ('a op b = claimed'):
    1. Matches STEP_PATTERN and uses a valid operator in VALID_OPS.
    2. Both operands a and b exist in the current multiset pool (distinct instances if a == b).
    3. Applying apply_operation() yields the exact claimed result.
    4. After all steps, target is present in the resulting pool.

    Returns dict with keys:
      is_correct (bool), valid_steps (bool), reached_target (bool),
      final_pool (tuple[int, ...]), steps_verified (int),
      first_invalid_step (int | None), error (str | None).
    """
    # TODO: Replay each step using ReasoningState and apply_operation without trusting claimed results.
    raise NotImplementedError("Implement verify_solution_trace")


if __name__ == "__main__":
    p0 = load_problems()[0]
    res = verify_solution_trace(p0["pool"], p0["target"], p0["optimal_trace"])
    print("Verification result:", res)
