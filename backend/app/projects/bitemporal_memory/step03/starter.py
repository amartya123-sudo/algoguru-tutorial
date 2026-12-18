from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator, model_validator


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/bitemporal_memory"),
        Path("tutorials/bitemporal_memory/data"),
        Path("data"),
        Path("../data"),
    ):
        if (candidate / "memory.db").exists() or (candidate / "memory_episodes.json").exists():
            return candidate
    if "__file__" in globals():
        here = Path(__file__).resolve()
        for candidate in (
            here.parent.parent / "data",
            here.parent.parent.parent / "project_data" / "bitemporal_memory",
        ):
            if (candidate / "memory.db").exists() or (candidate / "memory_episodes.json").exists():
                return candidate
    return Path("/app/app/project_data/bitemporal_memory")


DATA_DIR = resolve_data_dir()

PREDICATE_CARDINALITY: dict[str, Literal["functional", "multi_valued"]] = {
    "office_city": "functional",
    "team": "functional",
    "role": "functional",
    "reports_to": "functional",
    "subscription_plan": "functional",
    "hq_city": "functional",
    "has_skill": "multi_valued",
    "works_on": "multi_valued",
}


def parse_utc_timestamp(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        dt = value
    else:
        raw = str(value).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def format_utc_timestamp(dt: datetime | str) -> str:
    return parse_utc_timestamp(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


class TemporalFact(BaseModel):
    id: str = ""
    subject: str
    predicate: str
    object: str
    cardinality: Literal["functional", "multi_valued"] | None = None
    valid_at: datetime
    invalid_at: datetime | None = None
    ingested_at: datetime
    expired_at: datetime | None = None
    superseded_by: str | None = None
    episode_id: str | None = None
    action: Literal["assert", "retract"] = "assert"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("valid_at", "ingested_at", mode="before")
    @classmethod
    def _parse_req(cls, v: datetime | str) -> datetime:
        return parse_utc_timestamp(v)

    @field_validator("invalid_at", "expired_at", mode="before")
    @classmethod
    def _parse_opt(cls, v: datetime | str | None) -> datetime | None:
        return None if v is None else parse_utc_timestamp(v)

    @model_validator(mode="after")
    def _sync_cardinality(self) -> "TemporalFact":
        expected = PREDICATE_CARDINALITY[self.predicate]
        if self.cardinality is None:
            self.cardinality = expected
        elif self.cardinality != expected:
            raise ValueError(f"Mismatched cardinality for {self.predicate}")
        return self


def open_isolated_db(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open memory.db via read-only URI (?mode=ro) and clone into an isolated :memory: connection."""
    # TODO:
    # 1. Resolve source path (default DATA_DIR / "memory.db").
    # 2. Connect using sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True).
    # 3. Create an isolated :memory: connection, call src_conn.backup(mem_conn), close src_conn.
    # 4. Set row_factory = sqlite3.Row and enable PRAGMA foreign_keys = ON.
    raise NotImplementedError("Implement open_isolated_db")


class BiTemporalStore:
    """Isolated SQLite bi-temporal graph store with entities, episodes, edges, and supersession_log."""

    def __init__(self, db_or_conn: sqlite3.Connection | Path | str | None = None) -> None:
        # TODO:
        # - If db_or_conn == ":memory:", create a fresh :memory: DB and initialize schema tables.
        # - If db_or_conn is a sqlite3.Connection, wrap it cleanly with row_factory = sqlite3.Row.
        # - Otherwise, clone from disk via open_isolated_db(db_or_conn).
        raise NotImplementedError("Implement BiTemporalStore.__init__")

    def schema_tables(self) -> set[str]:
        """Return all user table names in the SQLite store."""
        raise NotImplementedError("Implement BiTemporalStore.schema_tables")

    def ensure_entity(self, canonical_name: str, entity_type: str = "entity", first_seen_at: str | None = None) -> None:
        """Idempotently register a canonical entity node."""
        raise NotImplementedError("Implement BiTemporalStore.ensure_entity")

    def record_episode(self, episode: dict[str, Any], entities: list[str] | None = None) -> None:
        """Insert an episode row into the episodes table."""
        raise NotImplementedError("Implement BiTemporalStore.record_episode")

    def insert_edge(self, fact: TemporalFact | dict[str, Any]) -> str:
        """Insert a TemporalFact edge row and return its edge ID."""
        raise NotImplementedError("Implement BiTemporalStore.insert_edge")

    def get_edges(
        self,
        subject: str | None = None,
        predicate: str | None = None,
        include_inactive: bool = True,
    ) -> list[dict[str, Any]]:
        """Query edges optionally filtered by subject, predicate, and active status."""
        raise NotImplementedError("Implement BiTemporalStore.get_edges")

    def get_episodes(self) -> list[dict[str, Any]]:
        """Return all ingested episodes ordered by ingested_at, id."""
        raise NotImplementedError("Implement BiTemporalStore.get_episodes")

    def get_supersession_log(self) -> list[dict[str, Any]]:
        """Return all supersession_log entries ordered by id."""
        raise NotImplementedError("Implement BiTemporalStore.get_supersession_log")

    def counts(self) -> dict[str, int]:
        """Return row counts for entities, episodes, edges, and supersession_log."""
        raise NotImplementedError("Implement BiTemporalStore.counts")


if __name__ == "__main__":
    store = BiTemporalStore()
    print("Tables:", sorted(store.schema_tables()))
    print("Counts:", store.counts())
