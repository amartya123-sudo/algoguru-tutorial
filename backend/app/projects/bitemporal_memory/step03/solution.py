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

_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS entities (
    canonical_name TEXT PRIMARY KEY,
    entity_type TEXT NOT NULL DEFAULT 'entity',
    aliases_json TEXT NOT NULL DEFAULT '[]',
    first_seen_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    text TEXT NOT NULL,
    valid_at TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    entities_json TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS edges (
    id TEXT PRIMARY KEY,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object TEXT NOT NULL,
    cardinality TEXT NOT NULL CHECK (cardinality IN ('functional', 'multi_valued')),
    valid_at TEXT NOT NULL,
    invalid_at TEXT,
    ingested_at TEXT NOT NULL,
    expired_at TEXT,
    superseded_by TEXT,
    episode_id TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0,
    FOREIGN KEY (episode_id) REFERENCES episodes(id)
);
CREATE TABLE IF NOT EXISTS supersession_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    old_edge_id TEXT NOT NULL,
    new_edge_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    previous_invalid_at TEXT,
    new_invalid_at TEXT,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_edges_subj_pred ON edges (subject, predicate);
CREATE INDEX IF NOT EXISTS idx_edges_valid ON edges (valid_at, invalid_at);
CREATE INDEX IF NOT EXISTS idx_edges_system ON edges (ingested_at, expired_at);
CREATE INDEX IF NOT EXISTS idx_sup_old ON supersession_log (old_edge_id, recorded_at);
"""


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
    source = Path(db_path) if db_path is not None else (DATA_DIR / "memory.db")
    if not source.exists():
        raise FileNotFoundError(f"SQLite fixture not found: {source}")
    src_conn = sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True)
    mem_conn = sqlite3.connect(":memory:")
    try:
        src_conn.backup(mem_conn)
    finally:
        src_conn.close()
    mem_conn.row_factory = sqlite3.Row
    mem_conn.execute("PRAGMA foreign_keys = ON;")
    return mem_conn


class BiTemporalStore:
    """Isolated SQLite bi-temporal graph store with entities, episodes, edges, and supersession_log."""

    def __init__(self, db_or_conn: sqlite3.Connection | Path | str | None = None) -> None:
        if isinstance(db_or_conn, sqlite3.Connection):
            self.conn = db_or_conn
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys = ON;")
        elif str(db_or_conn) == ":memory:":
            self.conn = sqlite3.connect(":memory:")
            self.conn.row_factory = sqlite3.Row
            self.conn.executescript(_SCHEMA_SQL)
            self.conn.commit()
        else:
            self.conn = open_isolated_db(db_or_conn)

    def schema_tables(self) -> set[str]:
        """Return all user table names in the SQLite store."""
        rows = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return {str(r["name"]) for r in rows}

    def ensure_entity(self, canonical_name: str, entity_type: str = "entity", first_seen_at: str | None = None) -> None:
        """Idempotently register a canonical entity node."""
        seen_ts = format_utc_timestamp(first_seen_at) if first_seen_at else "2025-01-01T00:00:00Z"
        self.conn.execute(
            """
            INSERT OR IGNORE INTO entities (canonical_name, entity_type, aliases_json, first_seen_at)
            VALUES (?, ?, '[]', ?)
            """,
            (canonical_name.strip(), entity_type, seen_ts),
        )
        self.conn.commit()

    def has_episode(self, episode_id: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM episodes WHERE id = ?", (episode_id,)).fetchone()
        return row is not None

    def record_episode(self, episode: dict[str, Any], entities: list[str] | None = None) -> None:
        """Insert an episode row into the episodes table."""
        self.conn.execute(
            """
            INSERT OR IGNORE INTO episodes (id, source, text, valid_at, ingested_at, entities_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(episode["id"]),
                str(episode.get("source", "unknown")),
                str(episode["text"]),
                format_utc_timestamp(episode["valid_at"]),
                format_utc_timestamp(episode["ingested_at"]),
                json.dumps(sorted(set(entities or []))),
            ),
        )
        self.conn.commit()

    def insert_edge(self, fact: TemporalFact | dict[str, Any]) -> str:
        """Insert a TemporalFact edge row and return its edge ID."""
        model = fact if isinstance(fact, TemporalFact) else TemporalFact(**fact)
        edge_id = model.id or f"{model.episode_id or 'manual'}:{model.subject}:{model.predicate}:{model.object}"
        ep_id = model.episode_id or "manual"
        if not self.has_episode(ep_id):
            self.record_episode(
                {
                    "id": ep_id,
                    "source": "direct_insert",
                    "text": f"{model.subject} {model.predicate} {model.object}",
                    "valid_at": format_utc_timestamp(model.valid_at),
                    "ingested_at": format_utc_timestamp(model.ingested_at),
                },
                entities=[model.subject, model.object],
            )
        ts = format_utc_timestamp(model.ingested_at)
        self.ensure_entity(model.subject, first_seen_at=ts)
        self.ensure_entity(model.object, first_seen_at=ts)
        self.conn.execute(
            """
            INSERT INTO edges (
                id, subject, predicate, object, cardinality,
                valid_at, invalid_at, ingested_at, expired_at,
                superseded_by, episode_id, confidence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                edge_id,
                model.subject,
                model.predicate,
                model.object,
                model.cardinality,
                format_utc_timestamp(model.valid_at),
                format_utc_timestamp(model.invalid_at) if model.invalid_at is not None else None,
                format_utc_timestamp(model.ingested_at),
                format_utc_timestamp(model.expired_at) if model.expired_at is not None else None,
                model.superseded_by,
                ep_id,
                float(model.confidence),
            ),
        )
        self.conn.commit()
        return edge_id

    def get_edges(
        self,
        subject: str | None = None,
        predicate: str | None = None,
        include_inactive: bool = True,
    ) -> list[dict[str, Any]]:
        """Query edges optionally filtered by subject, predicate, and active status."""
        clauses: list[str] = []
        params: list[Any] = []
        if subject is not None:
            clauses.append("subject = ?")
            params.append(subject)
        if predicate is not None:
            clauses.append("predicate = ?")
            params.append(predicate)
        if not include_inactive:
            clauses.append("invalid_at IS NULL AND expired_at IS NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"SELECT * FROM edges {where} ORDER BY valid_at ASC, ingested_at ASC, id ASC",
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def get_episodes(self) -> list[dict[str, Any]]:
        """Return all ingested episodes ordered by ingested_at, id."""
        rows = self.conn.execute(
            "SELECT * FROM episodes ORDER BY ingested_at ASC, id ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_supersession_log(self) -> list[dict[str, Any]]:
        """Return all supersession_log entries ordered by id."""
        rows = self.conn.execute("SELECT * FROM supersession_log ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]

    def counts(self) -> dict[str, int]:
        """Return row counts for entities, episodes, edges, and supersession_log."""
        return {
            tbl: int(self.conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            for tbl in ("entities", "episodes", "edges", "supersession_log")
        }


if __name__ == "__main__":
    store = BiTemporalStore()
    assert {"entities", "episodes", "edges", "supersession_log"}.issubset(store.schema_tables())
    c0 = store.counts()
    assert c0["episodes"] == 12 and c0["edges"] == 33 and c0["supersession_log"] == 8

    store.insert_edge(
        {
            "id": "ep-test:f1",
            "subject": "Alice Chen",
            "predicate": "has_skill",
            "object": "SQLite",
            "valid_at": "2025-06-15T00:00:00Z",
            "ingested_at": "2025-06-15T10:00:00Z",
            "episode_id": "ep-test",
        }
    )
    assert store.counts()["edges"] == c0["edges"] + 1

    fresh = BiTemporalStore()
    assert fresh.counts()["edges"] == c0["edges"], "On-disk fixture must stay unmodified!"

    empty = BiTemporalStore(":memory:")
    assert empty.counts()["edges"] == 0
    print("Verified isolated BiTemporalStore:", c0)
