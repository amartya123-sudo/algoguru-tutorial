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
    """Insert a fact while non-destructively invalidating & logging any superseded prior edges."""
    fact = fact_input if isinstance(fact_input, TemporalFact) else TemporalFact(**fact_input)
    valid_ts = format_utc_timestamp(fact.valid_at)
    ing_ts = format_utc_timestamp(fact.ingested_at)

    existing_rows = [
        row
        for row in store.get_edges(subject=fact.subject, predicate=fact.predicate, include_inactive=True)
        if row.get("expired_at") is None
    ]

    if fact.cardinality == "multi_valued":
        if fact.action == "retract":
            retracted: list[str] = []
            for row in existing_rows:
                if row["object"] != fact.object:
                    continue
                if row["invalid_at"] is None or parse_utc_timestamp(row["invalid_at"]) > fact.valid_at:
                    store.conn.execute(
                        "UPDATE edges SET invalid_at = ? WHERE id = ?",
                        (valid_ts, row["id"]),
                    )
                    store.conn.execute(
                        """
                        INSERT INTO supersession_log (
                            old_edge_id, new_edge_id, reason,
                            previous_invalid_at, new_invalid_at, recorded_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row["id"],
                            f"retract:{fact.episode_id or 'manual'}",
                            "multi_valued_retraction",
                            row["invalid_at"],
                            valid_ts,
                            ing_ts,
                        ),
                    )
                    retracted.append(row["id"])
            store.conn.commit()
            return {
                "edge_id": None,
                "status": "retracted" if retracted else "noop",
                "superseded_edge_ids": retracted,
            }

        for row in existing_rows:
            if row["object"] == fact.object and row["invalid_at"] is None:
                return {"edge_id": row["id"], "status": "noop", "superseded_edge_ids": []}
        new_id = store.insert_edge(fact)
        return {"edge_id": new_id, "status": "inserted", "superseded_edge_ids": []}

    # Functional predicate handling
    active_same = [
        row
        for row in existing_rows
        if row["object"] == fact.object and row["invalid_at"] is None
    ]
    if active_same:
        return {"edge_id": active_same[-1]["id"], "status": "noop", "superseded_edge_ids": []}

    new_id = store.insert_edge(fact)
    superseded_ids: list[str] = []

    for row in existing_rows:
        if row["object"] == fact.object:
            continue
        row_vt = parse_utc_timestamp(row["valid_at"])
        row_inv = parse_utc_timestamp(row["invalid_at"]) if row["invalid_at"] is not None else None
        if row_vt == fact.valid_at:
            store.conn.execute(
                "UPDATE edges SET invalid_at = ?, expired_at = ?, superseded_by = ? WHERE id = ?",
                (valid_ts, ing_ts, new_id, row["id"]),
            )
            store.conn.execute(
                """
                INSERT INTO supersession_log (
                    old_edge_id, new_edge_id, reason,
                    previous_invalid_at, new_invalid_at, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (row["id"], new_id, "retroactive_correction", row["invalid_at"], valid_ts, ing_ts),
            )
            superseded_ids.append(row["id"])
        elif row_vt < fact.valid_at and (row_inv is None or row_inv > fact.valid_at):
            store.conn.execute(
                "UPDATE edges SET invalid_at = ?, superseded_by = ? WHERE id = ?",
                (valid_ts, new_id, row["id"]),
            )
            store.conn.execute(
                """
                INSERT INTO supersession_log (
                    old_edge_id, new_edge_id, reason,
                    previous_invalid_at, new_invalid_at, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (row["id"], new_id, "functional_supersession", row["invalid_at"], valid_ts, ing_ts),
            )
            superseded_ids.append(row["id"])

    store.conn.commit()
    return {"edge_id": new_id, "status": "inserted", "superseded_edge_ids": superseded_ids}


if __name__ == "__main__":
    store = BiTemporalStore()
    before_count = len(store.get_edges(subject="Acme Corp", predicate="subscription_plan", include_inactive=True))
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
    assert res["status"] == "inserted" and res["superseded_edge_ids"] == ["ep-007:f1"]
    all_plans = store.get_edges(subject="Acme Corp", predicate="subscription_plan", include_inactive=True)
    assert len(all_plans) == before_count + 1, "Prior history must never be deleted!"
    pro = [e for e in all_plans if e["id"] == "ep-007:f1"][0]
    assert pro["invalid_at"] == "2025-07-01T00:00:00Z" and pro["superseded_by"] == "ep-013:f1"

    # Multi-valued skill leaves existing skills untouched
    upsert_with_supersession(
        store,
        {
            "id": "ep-019:f3",
            "episode_id": "ep-019",
            "subject": "Alice Chen",
            "predicate": "has_skill",
            "object": "Rust",
            "valid_at": "2025-10-15T00:00:00Z",
            "ingested_at": "2025-10-15T10:00:00Z",
        },
    )
    active_skills = {e["object"] for e in store.get_edges(subject="Alice Chen", predicate="has_skill", include_inactive=False)}
    assert active_skills == {"Python", "SQL", "Graphiti", "Rust"}
    print("Verified non-destructive supersession:", res)
