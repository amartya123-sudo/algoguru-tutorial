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

# TODO: Separate functional predicates (single active value per subject at a valid time)
# from multi_valued predicates (multiple concurrent values allowed).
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
    # TODO: Handle strings ending in 'Z' or '+00:00', reject empty strings,
    # and convert/attach timezone.utc consistently.
    raise NotImplementedError("Implement parse_utc_timestamp")


def format_utc_timestamp(dt: datetime) -> str:
    """Format a datetime as canonical UTC ISO-8601 string YYYY-MM-DDTHH:MM:SSZ."""
    # TODO: Convert dt to UTC and format with trailing 'Z'.
    raise NotImplementedError("Implement format_utc_timestamp")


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
        # TODO: Strip whitespace and raise ValueError if empty.
        raise NotImplementedError("Validate subject and object")

    @field_validator("predicate")
    @classmethod
    def _known_predicate(cls, value: str) -> str:
        # TODO: Ensure predicate is in PREDICATE_CARDINALITY.
        raise NotImplementedError("Validate predicate")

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
        # TODO:
        # 1. Populate self.cardinality from PREDICATE_CARDINALITY[self.predicate] if None,
        #    or verify it matches if explicitly supplied.
        # 2. Enforce invalid_at >= valid_at when invalid_at is not None.
        # 3. Enforce expired_at >= ingested_at when expired_at is not None.
        raise NotImplementedError("Validate cardinality and temporal interval bounds")

    def is_valid_at(self, valid_time: datetime | str) -> bool:
        """Return True iff valid_time lies in the half-open [valid_at, invalid_at) interval."""
        raise NotImplementedError("Implement TemporalFact.is_valid_at")

    def is_known_at(self, system_time: datetime | str) -> bool:
        """Return True iff system_time lies in the half-open [ingested_at, expired_at) interval."""
        raise NotImplementedError("Implement TemporalFact.is_known_at")

    def is_active_at(self, valid_time: datetime | str, system_time: datetime | str) -> bool:
        """Return True iff this fact is active on both valid-time and system-time axes."""
        raise NotImplementedError("Implement TemporalFact.is_active_at")

    def to_record(self) -> dict[str, Any]:
        """Serialize the TemporalFact into a JSON/SQLite-friendly dictionary."""
        raise NotImplementedError("Implement TemporalFact.to_record")


if __name__ == "__main__":
    fact = TemporalFact(
        id="ep-002:f1",
        subject="Alice Chen",
        predicate="office_city",
        object="New York",
        valid_at="2025-01-12T00:00:00Z",
        invalid_at="2025-05-01T00:00:00Z",
        ingested_at="2025-01-12T09:30:00Z",
    )
    print("Fact cardinality:", fact.cardinality)
    print("Active on 2025-03-01:", fact.is_active_at("2025-03-01T00:00:00Z", "2025-06-01T00:00:00Z"))
