from datetime import datetime, timezone
import json
from pathlib import Path
import re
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


def canonicalize_entity(name: str) -> str:
    """Normalize whitespace/punctuation and map known entity aliases to canonical names."""
    cleaned = re.sub(r"\s+", " ", str(name).strip()).rstrip(".,;:")
    return ENTITY_ALIASES.get(cleaned.lower(), cleaned)


_PREFIX_RE = re.compile(
    r"^(?:Correction|Audit backfill|HR backfill|CRM backfill|Update|Note)\s*:\s*",
    re.IGNORECASE,
)

_CLAUSE_PATTERNS: list[tuple[re.Pattern[str], str, Literal["assert", "retract"]]] = [
    (
        re.compile(r"^(.+?)\s+(?:(?:HQ|headquarters)\s+(?:is\s+in|moved\s+to|relocated\s+to)|(?:moved|relocated)\s+(?:HQ|headquarters)\s+to)\s+(.+)$", re.I),
        "hq_city",
        "assert",
    ),
    (
        re.compile(r"^(.+?)\s+(?:started\s+on|is\s+on\s+the|upgraded\s+to|switched\s+to)\s+(.+?)\s+plan$", re.I),
        "subscription_plan",
        "assert",
    ),
    (
        re.compile(r"^(.+?)\s+(?:works\s+in|is\s+based\s+in|moved\s+to|transferred\s+to|relocated\s+to)\s+(.+?)(?:\s+office)?$", re.I),
        "office_city",
        "assert",
    ),
    (
        re.compile(r"^(.+?)\s+(?:joined|transferred\s+to|is\s+on)\s+(?:the\s+)?(.+?)\s+team$", re.I),
        "team",
        "assert",
    ),
    (
        re.compile(r"^(.+?)\s+(?:serves\s+as|was\s+promoted\s+to|role\s+is)\s+(.+)$", re.I),
        "role",
        "assert",
    ),
    (
        re.compile(r"^(.+?)\s+(?:now\s+)?reports\s+to\s+(.+)$", re.I),
        "reports_to",
        "assert",
    ),
    (
        re.compile(r"^(.+?)\s+(?:has\s+skill|gained\s+skill|is\s+skilled\s+in|learned)\s+(.+)$", re.I),
        "has_skill",
        "assert",
    ),
    (
        re.compile(r"^(.+?)\s+(?:left|rolled\s+off|no\s+longer\s+works\s+on)\s+(.+)$", re.I),
        "works_on",
        "retract",
    ),
    (
        re.compile(r"^(.+?)\s+(?:works\s+on|joined|was\s+assigned\s+to)\s+(.+)$", re.I),
        "works_on",
        "assert",
    ),
]


def _split_clauses(text: str) -> list[str]:
    protected = (
        text.replace("Inc.", "Inc<DOT>")
        .replace("Corp.", "Corp<DOT>")
        .replace("N.Y.C.", "N<DOT>Y<DOT>C<DOT>")
    )
    parts = re.split(r"(?<=[.!?;])\s+|\s*;\s*", protected.strip())
    clauses: list[str] = []
    for part in parts:
        clause = part.replace("<DOT>", ".").strip().rstrip(".")
        clause = _PREFIX_RE.sub("", clause).strip()
        if clause:
            clauses.append(clause)
    return clauses


def extract_facts_from_episode(episode: dict[str, Any]) -> list[TemporalFact]:
    """Deterministically extract canonicalized TemporalFact triples from an episode dict."""
    ep_id = str(episode["id"]).strip()
    valid_at = episode["valid_at"]
    ingested_at = episode["ingested_at"]
    clauses = _split_clauses(str(episode["text"]))

    facts: list[TemporalFact] = []
    for idx, clause in enumerate(clauses, start=1):
        matched = False
        for pattern, predicate, action in _CLAUSE_PATTERNS:
            m = pattern.match(clause)
            if m:
                subj = canonicalize_entity(m.group(1))
                obj = canonicalize_entity(m.group(2))
                facts.append(
                    TemporalFact(
                        id=f"{ep_id}:f{idx}",
                        subject=subj,
                        predicate=predicate,
                        object=obj,
                        valid_at=valid_at,
                        ingested_at=ingested_at,
                        episode_id=ep_id,
                        action=action,
                    )
                )
                matched = True
                break
        if not matched:
            raise ValueError(f"Unrecognized clause in episode {ep_id}: {clause!r}")
    return facts


def extract_facts_from_episodes(episodes: list[dict[str, Any]]) -> list[TemporalFact]:
    """Extract TemporalFact instances across a sequence of episodes."""
    all_facts: list[TemporalFact] = []
    for episode in episodes:
        all_facts.extend(extract_facts_from_episode(episode))
    return all_facts


if __name__ == "__main__":
    assert canonicalize_entity("NYC") == "New York"
    assert canonicalize_entity("SF") == "San Francisco"
    assert canonicalize_entity("Alice") == "Alice Chen"

    episodes = json.loads((DATA_DIR / "memory_episodes.json").read_text(encoding="utf-8"))
    facts = extract_facts_from_episodes(episodes)
    assert len(episodes) == 19
    assert len(facts) >= 40
    assert any(f.subject == "Alice Chen" and f.predicate == "office_city" and f.object == "New York" for f in facts)
    assert any(f.subject == "Alice Chen" and f.predicate == "works_on" and f.object == "Project Atlas" and f.action == "retract" for f in facts)
    print(f"Extracted {len(facts)} canonical facts across {len(episodes)} episodes.")
