from pathlib import Path
import sqlite3
from typing import Any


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
    """Stateful SQL support agent combining episodic memory, safe SQL, compression, and HITL gates."""

    def __init__(
        self,
        conn: sqlite3.Connection | None = None,
        system_prompt: str = "You are a safety-first SQL support agent.",
        max_tokens: int = 600,
        keep_last_k: int = 4,
    ) -> None:
        # TODO: Initialize isolated DB connection, EpisodicMemoryStore, SlidingWindowMemory,
        # rolling summary state, pending_proposals dict, and consumed_tokens set.
        raise NotImplementedError("Implement SupportAgent.__init__")

    def handle_turn(
        self,
        user_message: str,
        customer_id: int | None = None,
    ) -> dict[str, Any]:
        """Process one conversation turn safely.

        Returns:
            {
                "reply": str,
                "status": "COMPLETED" | "PENDING_APPROVAL" | "BLOCKED",
                "customer_id": int | None,
                "recalled_memories": list[dict[str, Any]],
                "sql_queries": list[dict[str, Any]],
                "proposal": dict[str, Any] | None,
                "memory_summary": str,
                "retained_facts": dict[str, str],
                "context_tokens": int,
            }
        """
        # TODO:
        # 1. Block SQL injections / unsafe SQL via validate_readonly_sql (return status="BLOCKED").
        # 2. Resolve active customer from customer_id, email, name, or prior retained facts.
        # 3. Extract and upsert episodic preferences, and recall customer memories.
        # 4. Pause sensitive mutations (refunds, tier upgrades, credit adjustments) behind
        #    PENDING_APPROVAL proposals without mutating DB tables.
        # 5. Execute safe read-only SELECT lookups for grounded replies.
        # 6. Update sliding-window + rolling summary memory strictly within max_tokens.
        raise NotImplementedError("Implement SupportAgent.handle_turn")

    def approve_action(self, approval_token: str) -> dict[str, Any]:
        """Execute a pending proposal using its single-use approval token."""
        # TODO: Look up proposal by approval_token and delegate to execute_approved_action
        # with replay protection and audit_logs insertion.
        raise NotImplementedError("Implement SupportAgent.approve_action")

    def get_memory_snapshot(self) -> dict[str, Any]:
        """Return current sliding-window context, rolling summary facts, and pending tokens."""
        # TODO: Return {"context_messages": ..., "context_tokens": ..., "summary": ..., "facts": ..., "pending_tokens": ...}.
        raise NotImplementedError("Implement SupportAgent.get_memory_snapshot")


if __name__ == "__main__":
    agent = SupportAgent()
    print(agent.handle_turn("Hi, I'm alice.chen@acme.io and I prefer slack_dm notifications."))
    print(agent.handle_turn("Please refund order #102 for Duplicate charge."))
