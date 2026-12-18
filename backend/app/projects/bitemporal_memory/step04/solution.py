from datetime import datetime, timezone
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

    def get_edges(
        self,
        subject: str | None = None,
        predicate: str | None = None,
        include_inactive: bool = True,
    ) -> list[dict[str, Any]]:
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


def intervals_overlap(
    start_a: datetime | str,
    end_a: datetime | str | None,
    start_b: datetime | str,
    end_b: datetime | str | None,
) -> bool:
    """Return True iff half-open valid intervals [start_a, end_a) and [start_b, end_b) overlap."""
    sa = parse_utc_timestamp(start_a)
    sb = parse_utc_timestamp(start_b)
    ea = parse_utc_timestamp(end_a) if end_a is not None else datetime.max.replace(tzinfo=timezone.utc)
    eb = parse_utc_timestamp(end_b) if end_b is not None else datetime.max.replace(tzinfo=timezone.utc)
    return sa < eb and sb < ea


def detect_contradictions(
    store: BiTemporalStore,
    candidate: TemporalFact | dict[str, Any],
) -> list[dict[str, Any]]:
    """Detect active/overlapping contradicting edges for a candidate TemporalFact."""
    fact = candidate if isinstance(candidate, TemporalFact) else TemporalFact(**candidate)
    existing_rows = [
        row
        for row in store.get_edges(subject=fact.subject, predicate=fact.predicate, include_inactive=True)
        if row.get("expired_at") is None
    ]

    conflicts: list[dict[str, Any]] = []
    if fact.cardinality == "multi_valued":
        if fact.action == "retract":
            for row in existing_rows:
                if row["object"] == fact.object and intervals_overlap(
                    row["valid_at"], row["invalid_at"], fact.valid_at, None
                ):
                    conflicts.append({**row, "conflict_type": "retraction_target"})
        return conflicts

    for row in existing_rows:
        if row["object"] == fact.object:
            continue
        if not intervals_overlap(row["valid_at"], row["invalid_at"], fact.valid_at, fact.invalid_at):
            continue
        row_vt = parse_utc_timestamp(row["valid_at"])
        if fact.valid_at == row_vt:
            ctype = "exact_timestamp_correction"
        elif fact.valid_at > row_vt:
            ctype = "chronological_supersession"
        else:
            ctype = "retroactive_overlap"
        conflicts.append({**row, "conflict_type": ctype})
    return conflicts


if __name__ == "__main__":
    store = BiTemporalStore()
    c1 = detect_contradictions(
        store,
        {
            "subject": "Alice Chen",
            "predicate": "office_city",
            "object": "Seattle",
            "valid_at": "2025-07-01T00:00:00Z",
            "ingested_at": "2025-07-01T09:00:00Z",
        },
    )
    assert len(c1) == 1 and c1[0]["object"] == "San Francisco" and c1[0]["conflict_type"] == "chronological_supersession"

    c_idempotent = detect_contradictions(
        store,
        {
            "subject": "Alice Chen",
            "predicate": "office_city",
            "object": "San Francisco",
            "valid_at": "2025-07-01T00:00:00Z",
            "ingested_at": "2025-07-01T09:00:00Z",
        },
    )
    assert c_idempotent == []

    c_skill = detect_contradictions(
        store,
        {
            "subject": "Alice Chen",
            "predicate": "has_skill",
            "object": "Rust",
            "valid_at": "2025-07-01T00:00:00Z",
            "ingested_at": "2025-07-01T09:00:00Z",
        },
    )
    assert c_skill == []
    print("Verified contradiction detection:", c1)
