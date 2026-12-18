from dataclasses import dataclass
import json
from pathlib import Path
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
    """Load the bundled multi-step arithmetic reasoning problems."""
    payload = json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
    return payload["problems"]


@dataclass(frozen=True)
class ReasoningState:
    """Immutable symbolic reasoning state holding remaining integers and trace history."""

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
    """Apply a deterministic arithmetic transition (a op b) without mutating input state."""
    n = len(state.numbers)
    if idx_a == idx_b or not (0 <= idx_a < n) or not (0 <= idx_b < n):
        raise ValueError(f"Invalid distinct operand indices ({idx_a}, {idx_b}) for pool size {n}.")
    if op not in VALID_OPS:
        raise ValueError(f"Unsupported operator {op!r}; expected one of {VALID_OPS}.")

    a = state.numbers[idx_a]
    b = state.numbers[idx_b]
    if op == "+":
        result = a + b
    elif op == "-":
        if a - b <= 0:
            raise ValueError(f"Subtraction must yield a positive integer, got {a} - {b} = {a - b}.")
        result = a - b
    elif op == "*":
        result = a * b
    else:
        if b <= 0 or a % b != 0:
            raise ValueError(f"Exact integer division required, got {a} // {b}.")
        result = a // b

    remaining = [val for k, val in enumerate(state.numbers) if k not in (idx_a, idx_b)]
    next_numbers = tuple(sorted(remaining + [result]))
    step_str = f"{a} {op} {b} = {result}"
    return ReasoningState(
        numbers=next_numbers,
        target=state.target,
        history=state.history + (step_str,),
        depth=state.depth + 1,
    )


if __name__ == "__main__":
    problems = load_problems()
    sample = problems[0]
    root = ReasoningState(numbers=tuple(sample["pool"]), target=sample["target"])
    nxt = apply_operation(root, len(root.numbers) - 1, 0, "+")
    assert nxt.depth == 1
    assert len(nxt.numbers) == len(root.numbers) - 1
    print("Initial:", root)
    print("Next:", nxt)
