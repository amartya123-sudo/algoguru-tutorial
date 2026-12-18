from datetime import datetime, timezone
from pathlib import Path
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
    """Parse an ISO-8601 string or datetime into a timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Timestamp string must not be empty")
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    else:
        raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_utc_timestamp(dt: datetime) -> str:
    """Format a datetime as canonical UTC ISO-8601 string YYYY-MM-DDTHH:MM:SSZ."""
    utc_dt = parse_utc_timestamp(dt)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


class TemporalFact(BaseModel):
    """Bi-temporal knowledge graph edge tracking both valid-time and system-time intervals."""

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

    @field_validator("subject", "object")
    @classmethod
    def _non_empty_text(cls, value: str) -> str:
        cleaned = str(value).strip()
        if not cleaned:
            raise ValueError("Entity text must not be empty")
        return cleaned

    @field_validator("predicate")
    @classmethod
    def _known_predicate(cls, value: str) -> str:
        cleaned = str(value).strip()
        if cleaned not in PREDICATE_CARDINALITY:
            raise ValueError(f"Unknown predicate '{cleaned}'. Allowed: {sorted(PREDICATE_CARDINALITY)}")
        return cleaned

    @field_validator("valid_at", "ingested_at", mode="before")
    @classmethod
    def _parse_required_ts(cls, value: datetime | str) -> datetime:
        return parse_utc_timestamp(value)

    @field_validator("invalid_at", "expired_at", mode="before")
    @classmethod
    def _parse_optional_ts(cls, value: datetime | str | None) -> datetime | None:
        if value is None:
            return None
        return parse_utc_timestamp(value)

    @model_validator(mode="after")
    def _check_ontology_and_bounds(self) -> "TemporalFact":
        expected_card = PREDICATE_CARDINALITY[self.predicate]
        if self.cardinality is None:
            self.cardinality = expected_card
        elif self.cardinality != expected_card:
            raise ValueError(
                f"Predicate '{self.predicate}' requires cardinality '{expected_card}', got '{self.cardinality}'"
            )

        if self.invalid_at is not None and self.invalid_at < self.valid_at:
            raise ValueError("invalid_at must be >= valid_at")
        if self.expired_at is not None and self.expired_at < self.ingested_at:
            raise ValueError("expired_at must be >= ingested_at")
        return self

    def is_valid_at(self, valid_time: datetime | str) -> bool:
        """Return True iff valid_time lies in the half-open [valid_at, invalid_at) interval."""
        vt = parse_utc_timestamp(valid_time)
        return self.valid_at <= vt and (self.invalid_at is None or vt < self.invalid_at)

    def is_known_at(self, system_time: datetime | str) -> bool:
        """Return True iff system_time lies in the half-open [ingested_at, expired_at) interval."""
        st = parse_utc_timestamp(system_time)
        return self.ingested_at <= st and (self.expired_at is None or st < self.expired_at)

    def is_active_at(self, valid_time: datetime | str, system_time: datetime | str) -> bool:
        """Return True iff this fact is active on both valid-time and system-time axes."""
        return self.is_valid_at(valid_time) and self.is_known_at(system_time)

    def to_record(self) -> dict[str, Any]:
        """Serialize the TemporalFact into a JSON/SQLite-friendly dictionary."""
        return {
            "id": self.id,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "cardinality": self.cardinality,
            "valid_at": format_utc_timestamp(self.valid_at),
            "invalid_at": format_utc_timestamp(self.invalid_at) if self.invalid_at is not None else None,
            "ingested_at": format_utc_timestamp(self.ingested_at),
            "expired_at": format_utc_timestamp(self.expired_at) if self.expired_at is not None else None,
            "superseded_by": self.superseded_by,
            "episode_id": self.episode_id,
            "action": self.action,
            "confidence": self.confidence,
        }


if __name__ == "__main__":
    f_nyc = TemporalFact(
        id="ep-002:f1",
        subject="Alice Chen",
        predicate="office_city",
        object="New York",
        valid_at="2025-01-12T00:00:00Z",
        invalid_at="2025-05-01T00:00:00Z",
        ingested_at="2025-01-12T09:30:00Z",
    )
    assert f_nyc.cardinality == "functional"
    assert f_nyc.is_active_at("2025-03-01T00:00:00Z", "2025-06-01T00:00:00Z") is True
    assert f_nyc.is_active_at("2025-05-01T00:00:00Z", "2025-06-01T00:00:00Z") is False
    assert f_nyc.is_active_at("2025-03-01T00:00:00Z", "2025-01-12T09:00:00Z") is False

    f_skill = TemporalFact(
        id="ep-003:f1",
        subject="Alice Chen",
        predicate="has_skill",
        object="Python",
        valid_at="2025-01-15T00:00:00Z",
        ingested_at="2025-01-15T10:00:00Z",
    )
    assert f_skill.cardinality == "multi_valued"
    print("Verified TemporalFact schema:", f_nyc.to_record())
