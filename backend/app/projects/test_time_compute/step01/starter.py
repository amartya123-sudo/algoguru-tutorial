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
        # TODO: Normalize self.numbers into tuple[int, ...], self.target into int,
        # self.history into tuple[str, ...], and self.depth into int using object.__setattr__.
        raise NotImplementedError("Implement ReasoningState.__post_init__")


def apply_operation(state: ReasoningState, idx_a: int, idx_b: int, op: str) -> ReasoningState:
    """Apply a deterministic arithmetic transition (a op b) without mutating input state.

    Rules:
    - idx_a != idx_b and both must be valid indices into state.numbers.
    - op must be one of ('+', '-', '*', '//').
    - Subtraction must produce a strictly positive integer (a - b > 0).
    - Division must have b > 0 and exact integer divisibility (a % b == 0).
    - Remove consumed operands, insert result, sort remaining numbers ascending,
      append 'a op b = result' to history, and increment depth by 1.
    """
    # TODO: Validate indices and operator, compute exact integer result,
    # and return a new immutable ReasoningState.
    raise NotImplementedError("Implement apply_operation")


if __name__ == "__main__":
    problems = load_problems()
    sample = problems[0]
    root = ReasoningState(numbers=tuple(sample["pool"]), target=sample["target"])
    nxt = apply_operation(root, len(root.numbers) - 1, 0, "+")
    print("Initial:", root)
    print("Next:", nxt)
