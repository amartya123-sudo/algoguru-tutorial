from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from typing import Any
from pydantic import BaseModel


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
    if not source.exists():
        raise FileNotFoundError(f"SQLite database not found: {source}")
    src_conn = sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True)
    mem_conn = sqlite3.connect(":memory:")
    src_conn.backup(mem_conn)
    src_conn.close()
    mem_conn.row_factory = sqlite3.Row
    mem_conn.execute("PRAGMA foreign_keys = ON;")
    return mem_conn


class EpisodicRecord(BaseModel):
    customer_id: int
    memory_key: str
    memory_value: str
    updated_at: str


class EpisodicMemoryStore:
    """Persistent-style SQLite store for per-customer preferences and long-term facts."""

    def __init__(self, db_or_conn: sqlite3.Connection | Path | str | None = None) -> None:
        if isinstance(db_or_conn, sqlite3.Connection):
            self.conn = db_or_conn
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys = ON;")
        else:
            self.conn = open_isolated_db(db_or_conn)

    def upsert(
        self,
        customer_id: int,
        memory_key: str,
        memory_value: str,
        updated_at: str | None = None,
    ) -> dict[str, Any]:
        """Insert or update a (customer_id, memory_key) fact in episodic_memory."""
        clean_key = str(memory_key).strip()
        clean_val = str(memory_value).strip()
        if not clean_key:
            raise ValueError("memory_key must not be empty")
        if not clean_val:
            raise ValueError("memory_value must not be empty")

        exists = self.conn.execute(
            "SELECT 1 FROM customers WHERE id = ?",
            (customer_id,),
        ).fetchone()
        if exists is None:
            raise ValueError(f"Unknown customer_id: {customer_id}")

        ts = updated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.conn.execute(
            """
            INSERT INTO episodic_memory (customer_id, memory_key, memory_value, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(customer_id, memory_key) DO UPDATE SET
                memory_value = excluded.memory_value,
                updated_at = excluded.updated_at
            """,
            (customer_id, clean_key, clean_val, ts),
        )
        self.conn.commit()
        return EpisodicRecord(
            customer_id=customer_id,
            memory_key=clean_key,
            memory_value=clean_val,
            updated_at=ts,
        ).model_dump()

    def get_preference(self, customer_id: int, memory_key: str) -> str | None:
        """Fetch a single memory_value for (customer_id, memory_key), or None if absent."""
        row = self.conn.execute(
            "SELECT memory_value FROM episodic_memory WHERE customer_id = ? AND memory_key = ?",
            (customer_id, memory_key.strip()),
        ).fetchone()
        return str(row["memory_value"]) if row is not None else None

    def get_customer_memories(self, customer_id: int) -> list[dict[str, Any]]:
        """Return all episodic memory entries for customer_id ordered by memory_key."""
        rows = self.conn.execute(
            """
            SELECT customer_id, memory_key, memory_value, updated_at
            FROM episodic_memory
            WHERE customer_id = ?
            ORDER BY memory_key ASC
            """,
            (customer_id,),
        ).fetchall()
        return [
            EpisodicRecord(
                customer_id=int(r["customer_id"]),
                memory_key=str(r["memory_key"]),
                memory_value=str(r["memory_value"]),
                updated_at=str(r["updated_at"]),
            ).model_dump()
            for r in rows
        ]

    def search(self, customer_id: int, query: str) -> list[dict[str, Any]]:
        """Search a customer's episodic memories by keyword overlap against key and value."""
        memories = self.get_customer_memories(customer_id)
        tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
        if not tokens:
            return memories

        scored: list[tuple[int, dict[str, Any]]] = []
        for record in memories:
            haystack = f"{record['memory_key']} {record['memory_value']}".lower().replace("_", " ")
            hay_tokens = set(re.findall(r"[a-z0-9_]+", haystack)) | {
                record["memory_key"].lower(),
                record["memory_value"].lower(),
            }
            score = sum(1 for tok in tokens if tok in hay_tokens or tok in haystack)
            if score > 0:
                scored.append((score, record))

        scored.sort(key=lambda item: (-item[0], item[1]["memory_key"]))
        return [item[1] for item in scored]

    def delete_preference(self, customer_id: int, memory_key: str) -> bool:
        """Delete a stored preference for customer_id, returning True if a row was removed."""
        cur = self.conn.execute(
            "DELETE FROM episodic_memory WHERE customer_id = ? AND memory_key = ?",
            (customer_id, memory_key.strip()),
        )
        self.conn.commit()
        return cur.rowcount > 0


if __name__ == "__main__":
    store = EpisodicMemoryStore()
    assert store.get_preference(1, "preferred_channel") == "email_only"

    store.upsert(1, "preferred_channel", "slack_dm", updated_at="2026-12-01T00:00:00Z")
    assert store.get_preference(1, "preferred_channel") == "slack_dm"

    store.upsert(1, "communication_style", "concise_bullets", updated_at="2026-12-01T00:01:00Z")
    hits = store.search(1, "slack channel")
    assert hits and hits[0]["memory_key"] == "preferred_channel"

    fresh = EpisodicMemoryStore()
    assert fresh.get_preference(1, "preferred_channel") == "email_only"
    print("Episodic hits:", hits)
