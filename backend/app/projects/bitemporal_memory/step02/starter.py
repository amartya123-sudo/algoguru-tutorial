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
    # TODO: Collapse whitespace, strip trailing punctuation (.,;:),
    # and resolve case-insensitive aliases via ENTITY_ALIASES.
    raise NotImplementedError("Implement canonicalize_entity")


def extract_facts_from_episode(episode: dict[str, Any]) -> list[TemporalFact]:
    """Deterministically extract canonicalized TemporalFact triples from an episode dict.

    Supports functional relations (hq_city, subscription_plan, office_city, team,
    role, reports_to) and multi-valued relations (has_skill, works_on including
    explicit departures like 'left Atlas' with action='retract').
    """
    # TODO:
    # 1. Split episode["text"] into clauses while protecting abbreviations (Inc., Corp., N.Y.C.).
    # 2. Strip optional prefixes like 'Correction:' or 'Audit backfill:'.
    # 3. Match deterministic patterns to produce TemporalFact(id=f"{episode_id}:f{idx}", ...).
    # 4. Canonicalize both subject and object via canonicalize_entity().
    raise NotImplementedError("Implement extract_facts_from_episode")


def extract_facts_from_episodes(episodes: list[dict[str, Any]]) -> list[TemporalFact]:
    """Extract TemporalFact instances across a sequence of episodes."""
    # TODO: Aggregate extract_facts_from_episode(ep) across all episodes.
    raise NotImplementedError("Implement extract_facts_from_episodes")


if __name__ == "__main__":
    sample = {
        "id": "ep-demo",
        "source": "hr_feed",
        "valid_at": "2025-01-12T00:00:00Z",
        "ingested_at": "2025-01-12T09:30:00Z",
        "text": "Alice works in NYC. Alice joined the Platform Eng team. Bob left Atlas.",
    }
    facts = extract_facts_from_episode(sample)
    for f in facts:
        print(f.subject, f.predicate, f.object, f.action)
