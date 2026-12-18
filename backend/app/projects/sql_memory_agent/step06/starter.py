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


class EpisodicMemoryStore:
    """Persistent-style SQLite store for per-customer preferences and long-term facts."""

    def __init__(self, db_or_conn: sqlite3.Connection | Path | str | None = None) -> None:
        # TODO: Initialize self.conn using db_or_conn directly if it is a sqlite3.Connection,
        # otherwise copy the DB into an isolated :memory: connection via open_isolated_db().
        raise NotImplementedError("Implement EpisodicMemoryStore.__init__")

    def upsert(
        self,
        customer_id: int,
        memory_key: str,
        memory_value: str,
        updated_at: str | None = None,
    ) -> dict[str, Any]:
        """Insert or update a (customer_id, memory_key) fact in episodic_memory."""
        # TODO: Validate customer exists, perform parameterized ON CONFLICT upsert, commit, and return record dict.
        raise NotImplementedError("Implement EpisodicMemoryStore.upsert")

    def get_preference(self, customer_id: int, memory_key: str) -> str | None:
        """Fetch a single memory_value for (customer_id, memory_key), or None if absent."""
        # TODO: Query episodic_memory using parameterized SQL.
        raise NotImplementedError("Implement EpisodicMemoryStore.get_preference")

    def get_customer_memories(self, customer_id: int) -> list[dict[str, Any]]:
        """Return all episodic memory entries for customer_id ordered by memory_key."""
        # TODO: Query all rows for customer_id as dicts.
        raise NotImplementedError("Implement EpisodicMemoryStore.get_customer_memories")

    def search(self, customer_id: int, query: str) -> list[dict[str, Any]]:
        """Search a customer's episodic memories by keyword overlap against key and value."""
        # TODO: Score matching memories for customer_id and return highest-scoring entries first.
        raise NotImplementedError("Implement EpisodicMemoryStore.search")

    def delete_preference(self, customer_id: int, memory_key: str) -> bool:
        """Delete a stored preference for customer_id, returning True if a row was removed."""
        # TODO: Delete row via parameterized SQL and return cursor.rowcount > 0.
        raise NotImplementedError("Implement EpisodicMemoryStore.delete_preference")


if __name__ == "__main__":
    store = EpisodicMemoryStore()
    print("Initial Alice memories:", store.get_customer_memories(1))
    print("Upsert:", store.upsert(1, "preferred_channel", "slack_dm"))
    print("Search:", store.search(1, "slack channel"))
