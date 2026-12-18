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
    """Return True iff half-open valid intervals [start_a, end_a) and [start_b, end_b) overlap.

    An end bound of None represents +infinity (currently still valid).
    Adjacent intervals [T1, T2) and [T2, T3) do NOT overlap.
    """
    # TODO: Implement half-open interval overlap check with None treated as +infinity.
    raise NotImplementedError("Implement intervals_overlap")


def detect_contradictions(
    store: BiTemporalStore,
    candidate: TemporalFact | dict[str, Any],
) -> list[dict[str, Any]]:
    """Detect active/overlapping contradicting edges for a candidate TemporalFact.

    Rules:
    - Functional predicates: non-expired edges for the same (subject, predicate) with
      a different object whose valid interval overlaps [candidate.valid_at, candidate.invalid_at).
      Classify conflict_type as:
        * 'exact_timestamp_correction' if existing.valid_at == candidate.valid_at
        * 'chronological_supersession' if candidate.valid_at > existing.valid_at
        * 'retroactive_overlap' if candidate.valid_at < existing.valid_at
    - Multi-valued predicates:
        * action == 'assert': never contradict different objects (return []).
        * action == 'retract': return overlapping non-expired edges matching object with
          conflict_type == 'retraction_target'.
    """
    # TODO: Implement functional vs multi-valued contradiction detection.
    raise NotImplementedError("Implement detect_contradictions")


if __name__ == "__main__":
    store = BiTemporalStore()
    conflicts = detect_contradictions(
        store,
        {
            "subject": "Alice Chen",
            "predicate": "office_city",
            "object": "Seattle",
            "valid_at": "2025-07-01T00:00:00Z",
            "ingested_at": "2025-07-01T09:00:00Z",
        },
    )
    print("Detected conflicts:", conflicts)
