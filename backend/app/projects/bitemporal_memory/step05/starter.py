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
    source = Path(db_path) if db_path is not None else (DATA_DIR / "memory.db")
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
    def __init__(self, db_or_conn: sqlite3.Connection | Path | str | None = None) -> None:
        if isinstance(db_or_conn, sqlite3.Connection):
            self.conn = db_or_conn
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys = ON;")
        else:
            self.conn = open_isolated_db(db_or_conn)

    def has_episode(self, episode_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM episodes WHERE id = ?", (episode_id,)).fetchone() is not None

    def ensure_entity(self, canonical_name: str, first_seen_at: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO entities (canonical_name, entity_type, aliases_json, first_seen_at) VALUES (?, 'entity', '[]', ?)",
            (canonical_name, first_seen_at),
        )

    def record_episode(self, episode: dict[str, Any], entities: list[str] | None = None) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO episodes (id, source, text, valid_at, ingested_at, entities_json) VALUES (?, ?, ?, ?, ?, ?)",
            (
                str(episode["id"]),
                str(episode.get("source", "direct")),
                str(episode["text"]),
                format_utc_timestamp(episode["valid_at"]),
                format_utc_timestamp(episode["ingested_at"]),
                json.dumps(sorted(set(entities or []))),
            ),
        )
        self.conn.commit()

    def insert_edge(self, fact: TemporalFact) -> str:
        edge_id = fact.id or f"{fact.episode_id or 'manual'}:{fact.subject}:{fact.predicate}:{fact.object}"
        ep_id = fact.episode_id or "manual"
        ing_ts = format_utc_timestamp(fact.ingested_at)
        if not self.has_episode(ep_id):
            self.record_episode(
                {
                    "id": ep_id,
                    "source": "direct_insert",
                    "text": f"{fact.subject} {fact.predicate} {fact.object}",
                    "valid_at": format_utc_timestamp(fact.valid_at),
                    "ingested_at": ing_ts,
                },
                entities=[fact.subject, fact.object],
            )
        self.ensure_entity(fact.subject, ing_ts)
        self.ensure_entity(fact.object, ing_ts)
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
                fact.subject,
                fact.predicate,
                fact.object,
                fact.cardinality,
                format_utc_timestamp(fact.valid_at),
                format_utc_timestamp(fact.invalid_at) if fact.invalid_at else None,
                ing_ts,
                format_utc_timestamp(fact.expired_at) if fact.expired_at else None,
                fact.superseded_by,
                ep_id,
                float(fact.confidence),
            ),
        )
        self.conn.commit()
        return edge_id

    def get_edges(self, subject: str | None = None, predicate: str | None = None, include_inactive: bool = True) -> list[dict[str, Any]]:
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

    def get_supersession_log(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM supersession_log ORDER BY id ASC").fetchall()]


def upsert_with_supersession(
    store: BiTemporalStore,
    fact_input: TemporalFact | dict[str, Any],
) -> dict[str, Any]:
    """Insert a fact while non-destructively invalidating & logging any superseded prior edges.

    Rules:
    - Never DELETE historical edges from the edges table.
    - For multi_valued + action='assert': insert only if the same active triple does not
      already exist; never invalidate sibling objects.
    - For multi_valued + action='retract': close invalid_at on matching active edge(s)
      and record 'multi_valued_retraction' in supersession_log.
    - For functional + action='assert':
        * If the currently active edge already has the exact same object, return status='noop'.
        * Otherwise insert the new edge, close invalid_at = fact.valid_at and set
          superseded_by = new_edge_id on overlapping prior edge(s), and record an audit
          row in supersession_log.
    """
    # TODO: Implement non-destructive supersession and audit logging.
    raise NotImplementedError("Implement upsert_with_supersession")


if __name__ == "__main__":
    store = BiTemporalStore()
    res = upsert_with_supersession(
        store,
        {
            "id": "ep-013:f1",
            "episode_id": "ep-013",
            "subject": "Acme Corp",
            "predicate": "subscription_plan",
            "object": "Enterprise",
            "valid_at": "2025-07-01T00:00:00Z",
            "ingested_at": "2025-07-01T09:00:00Z",
        },
    )
    print("Upsert result:", res)
