from datetime import datetime, timezone
import json
from pathlib import Path
import re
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

ENTITY_ALIASES: dict[str, str] = {
    "nyc": "New York",
    "new york city": "New York",
    "n.y.c.": "New York",
    "sf": "San Francisco",
    "san fran": "San Francisco",
    "bay area": "San Francisco",
    "atx": "Austin",
    "sea": "Seattle",
    "acme": "Acme Corp",
    "acme inc": "Acme Corp",
    "acme inc.": "Acme Corp",
    "acme corp.": "Acme Corp",
    "acme corporation": "Acme Corp",
    "alice": "Alice Chen",
    "alice c.": "Alice Chen",
    "bob": "Bob Patel",
    "bob p.": "Bob Patel",
    "carol": "Carol Wang",
    "carol w.": "Carol Wang",
    "dan": "Dan Rivera",
    "dan r.": "Dan Rivera",
    "platform eng": "Platform",
    "platform team": "Platform",
    "ai memory": "AI Agents",
    "ai agents team": "AI Agents",
    "memory systems": "AI Agents",
    "secops": "Security",
    "security team": "Security",
    "infra": "Infrastructure",
    "atlas": "Project Atlas",
    "helios": "Project Helios",
    "beacon": "Project Beacon",
    "sentinel": "Project Sentinel",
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


def canonicalize_entity(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name).strip()).rstrip(".,;:")
    return ENTITY_ALIASES.get(cleaned.lower(), cleaned)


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


_PREFIX_RE = re.compile(r"^(?:Correction|Audit backfill|HR backfill|CRM backfill|Update|Note)\s*:\s*", re.I)
_CLAUSE_PATTERNS: list[tuple[re.Pattern[str], str, Literal["assert", "retract"]]] = [
    (re.compile(r"^(.+?)\s+(?:(?:HQ|headquarters)\s+(?:is\s+in|moved\s+to|relocated\s+to)|(?:moved|relocated)\s+(?:HQ|headquarters)\s+to)\s+(.+)$", re.I), "hq_city", "assert"),
    (re.compile(r"^(.+?)\s+(?:started\s+on|is\s+on\s+the|upgraded\s+to|switched\s+to)\s+(.+?)\s+plan$", re.I), "subscription_plan", "assert"),
    (re.compile(r"^(.+?)\s+(?:works\s+in|is\s+based\s+in|moved\s+to|transferred\s+to|relocated\s+to)\s+(.+?)(?:\s+office)?$", re.I), "office_city", "assert"),
    (re.compile(r"^(.+?)\s+(?:joined|transferred\s+to|is\s+on)\s+(?:the\s+)?(.+?)\s+team$", re.I), "team", "assert"),
    (re.compile(r"^(.+?)\s+(?:serves\s+as|was\s+promoted\s+to|role\s+is)\s+(.+)$", re.I), "role", "assert"),
    (re.compile(r"^(.+?)\s+(?:now\s+)?reports\s+to\s+(.+)$", re.I), "reports_to", "assert"),
    (re.compile(r"^(.+?)\s+(?:has\s+skill|gained\s+skill|is\s+skilled\s+in|learned)\s+(.+)$", re.I), "has_skill", "assert"),
    (re.compile(r"^(.+?)\s+(?:left|rolled\s+off|no\s+longer\s+works\s+on)\s+(.+)$", re.I), "works_on", "retract"),
    (re.compile(r"^(.+?)\s+(?:works\s+on|joined|was\s+assigned\s+to)\s+(.+)$", re.I), "works_on", "assert"),
]


def extract_facts_from_episode(episode: dict[str, Any]) -> list[TemporalFact]:
    ep_id = str(episode["id"]).strip()
    protected = str(episode["text"]).replace("Inc.", "Inc<DOT>").replace("Corp.", "Corp<DOT>").replace("N.Y.C.", "N<DOT>Y<DOT>C<DOT>")
    parts = re.split(r"(?<=[.!?;])\s+|\s*;\s*", protected.strip())
    clauses = [_PREFIX_RE.sub("", p.replace("<DOT>", ".").strip().rstrip(".")).strip() for p in parts if p.strip()]
    facts: list[TemporalFact] = []
    for idx, clause in enumerate([c for c in clauses if c], start=1):
        for pattern, pred, action in _CLAUSE_PATTERNS:
            m = pattern.match(clause)
            if m:
                facts.append(
                    TemporalFact(
                        id=f"{ep_id}:f{idx}",
                        subject=canonicalize_entity(m.group(1)),
                        predicate=pred,
                        object=canonicalize_entity(m.group(2)),
                        valid_at=episode["valid_at"],
                        ingested_at=episode["ingested_at"],
                        episode_id=ep_id,
                        action=action,
                    )
                )
                break
        else:
            raise ValueError(f"Unrecognized clause in episode {ep_id}: {clause!r}")
    return facts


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


def ingest_with_chronological_repair(
    store: BiTemporalStore,
    fact_or_episode: TemporalFact | dict[str, Any],
) -> dict[str, Any]:
    """Ingest a fact or episode while repairing out-of-order valid_at chains chronologically.

    Critical guarantees:
    1. A backdated fact (valid_at < newest_edge.valid_at) MUST NOT overwrite current truth;
       instead it is bounded by the next chronological edge (invalid_at = next.valid_at,
       superseded_by = next.id), and any preceding edge is closed at the backdated valid_at.
    2. An exact-same-valid_at correction arriving at a later ingested_at expires the
       superseded earlier claim (expired_at = new.ingested_at, invalid_at = valid_at)
       and replaces its slot in the valid-time chain.
    3. Replaying an already-ingested episode_id is idempotent.
    """
    # TODO: Implement chronological valid-time chain repair for late-arriving facts & episodes.
    raise NotImplementedError("Implement ingest_with_chronological_repair")


if __name__ == "__main__":
    store = BiTemporalStore()
    episodes = json.loads((DATA_DIR / "memory_episodes.json").read_text(encoding="utf-8"))
    for ep in episodes:
        ingest_with_chronological_repair(store, ep)
    print("Bob team history:", store.get_edges("Bob Patel", "team"))
