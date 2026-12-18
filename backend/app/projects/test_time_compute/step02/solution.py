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
    return state.target in state.numbers


def verify_solution_trace(
    initial_pool: list[int] | tuple[int, ...],
    target: int,
    trace: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Independently replay and verify an entire reasoning trace from initial_pool."""
    state = ReasoningState(numbers=tuple(sorted(int(x) for x in initial_pool)), target=int(target))

    for step_idx, step_str in enumerate(trace):
        match = STEP_PATTERN.match(str(step_str))
        if not match:
            return {
                "is_correct": False,
                "valid_steps": False,
                "reached_target": False,
                "final_pool": state.numbers,
                "steps_verified": step_idx,
                "first_invalid_step": step_idx,
                "error": f"Malformed step syntax at index {step_idx}: {step_str!r}",
            }
        a_str, op, b_str, claimed_str = match.groups()
        a, b, claimed = int(a_str), int(b_str), int(claimed_str)

        try:
            idx_a = state.numbers.index(a)
        except ValueError:
            return {
                "is_correct": False,
                "valid_steps": False,
                "reached_target": False,
                "final_pool": state.numbers,
                "steps_verified": step_idx,
                "first_invalid_step": step_idx,
                "error": f"Operand {a} missing from pool {state.numbers} at step {step_idx}.",
            }

        idx_b: int | None = None
        for pos, val in enumerate(state.numbers):
            if pos != idx_a and val == b:
                idx_b = pos
                break
        if idx_b is None:
            return {
                "is_correct": False,
                "valid_steps": False,
                "reached_target": False,
                "final_pool": state.numbers,
                "steps_verified": step_idx,
                "first_invalid_step": step_idx,
                "error": f"Second operand {b} unavailable in pool {state.numbers} at step {step_idx}.",
            }

        try:
            next_state = apply_operation(state, idx_a, idx_b, op)
        except ValueError as exc:
            return {
                "is_correct": False,
                "valid_steps": False,
                "reached_target": False,
                "final_pool": state.numbers,
                "steps_verified": step_idx,
                "first_invalid_step": step_idx,
                "error": f"Illegal operation at step {step_idx}: {exc}",
            }

        actual = int(next_state.history[-1].split("=")[-1].strip())
        if actual != claimed:
            return {
                "is_correct": False,
                "valid_steps": False,
                "reached_target": False,
                "final_pool": state.numbers,
                "steps_verified": step_idx,
                "first_invalid_step": step_idx,
                "error": f"Arithmetic mismatch at step {step_idx}: expected {actual}, got {claimed}.",
            }
        state = next_state

    reached = is_goal_reached(state)
    return {
        "is_correct": reached,
        "valid_steps": True,
        "reached_target": reached,
        "final_pool": state.numbers,
        "steps_verified": len(trace),
        "first_invalid_step": None,
        "error": None if reached else f"Target {state.target} not reached in {state.numbers}.",
    }


if __name__ == "__main__":
    p0 = load_problems()[0]
    res = verify_solution_trace(p0["pool"], p0["target"], p0["optimal_trace"])
    assert res["is_correct"] is True
    assert res["error"] is None
    print("Verification result:", res)
