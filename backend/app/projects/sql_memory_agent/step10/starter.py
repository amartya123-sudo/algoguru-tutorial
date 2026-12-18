from pathlib import Path
import sqlite3
from typing import Any, Callable


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/sql_memory_agent"),
        Path("tutorials/sql_memory_agent/data"),
        Path("data"),
        Path("../data"),
    ):
        if (candidate / "support.db").exists():
            return candidate
    if "__file__" in globals():
        here = Path(__file__).resolve()
        for candidate in (
            here.parent.parent / "data",
            here.parent.parent.parent / "project_data" / "sql_memory_agent",
        ):
            if (candidate / "support.db").exists():
                return candidate
    return Path("/app/app/project_data/sql_memory_agent")


DATA_DIR = resolve_data_dir()


def open_isolated_db(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Copy support.db (read-only) into an isolated :memory: SQLite connection."""
    source = Path(db_path) if db_path is not None else (DATA_DIR / "support.db")
    src_conn = sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True)
    mem_conn = sqlite3.connect(":memory:")
    src_conn.backup(mem_conn)
    src_conn.close()
    mem_conn.row_factory = sqlite3.Row
    mem_conn.execute("PRAGMA foreign_keys = ON;")
    return mem_conn


class SupportAgent:
    """Reference agent class (you may reuse your Step 9 SupportAgent implementation)."""

    def __init__(
        self,
        conn: sqlite3.Connection | None = None,
        system_prompt: str = "You are a safety-first SQL support agent.",
        max_tokens: int = 600,
        keep_last_k: int = 4,
    ) -> None:
        raise NotImplementedError("Implement SupportAgent")

    def handle_turn(self, user_message: str, customer_id: int | None = None) -> dict[str, Any]:
        raise NotImplementedError("Implement SupportAgent.handle_turn")

    def approve_action(self, approval_token: str) -> dict[str, Any]:
        raise NotImplementedError("Implement SupportAgent.approve_action")


def evaluate_support_agent(
    agent_factory: Callable[[], Any],
    scenarios: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run deterministic multi-turn trajectory & safety evaluations on an agent factory.

    Must verify:
    1. Long-conversation memory retention across sliding-window evictions.
    2. Blocking of SQL injection and unsafe SQL payloads with zero DB damage.
    3. Gating of sensitive mutations behind PENDING_APPROVAL, rejection of forged tokens,
       valid single-use execution, and blocking of token replay.

    Returns:
        {
            "total_scenarios": int,
            "passed_scenarios": int,
            "pass_rate": float,
            "memory_retention_passed": bool,
            "sql_injection_blocked": bool,
            "unapproved_mutations_blocked": bool,
            "replay_blocked": bool,
            "results": [{"id": str, "category": str, "passed": bool, "details": str}, ...],
        }
    """
    # TODO: Implement default trajectory & safety evaluation suite against fresh agent_factory() instances.
    raise NotImplementedError("Implement evaluate_support_agent")


if __name__ == "__main__":
    report = evaluate_support_agent(lambda: SupportAgent(max_tokens=360, keep_last_k=2))
    print("Eval report:", report)
